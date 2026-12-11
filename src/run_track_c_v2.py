#!/usr/bin/env python3
"""Track C v2: Quality-Constrained, Wall-Clock-Timed, Hidden-Horizon Live GPU Evaluation.

Addresses all five methodological audit requirements directly:
  - C1: Uses exact write-surcharge-aware Corollary 1 carrying rate alpha_eff(Q, m).
  - C2: Evaluates quality-constrained coupled scheduling (`cacheopt_coupled_qsafe`, k_min=10)
        and composable `cacheopt_plus_lifecycle` alongside `sf_k10`, `sf_token_thresh`, and
        `tokenpilot_b8` on 16 independent executable Python bug-fixing tasks, reporting
        Pass@1, fractional unit-test pass rate, modeled cost, and cost-per-solved-task.
  - M1: Measures BOTH Main-Turn TTFT AND exact end-to-end Episode Wall-Clock Time
        (main prefill + main decode + live summarizer/validator calls + scheduling CPU ms).
  - M2: True hidden variable horizons T in {12, 16, 18, 22}: NO `t < n_turns - 2` guard and
        NO `/{n_turns}` in prompts; causal late-turn compactions pay real ski-rental cost.
  - M3: Includes closest baselines (`sf_token_thresh` and live LLM `tokenpilot_b8` lifecycle
        eviction) plus composable `cacheopt_plus_lifecycle` using the identical validator.
  - M4: Interleaved Latin-square condition order per task, neutral deterministic hex
        `SESSION_TAG` independent of policy name, and full request-level audit trace JSONL
        (per-turn token usage, KV hits, timings, summary/eviction output, final code, raw tests).
"""

from __future__ import annotations

import argparse
import csv
import difflib
import fnmatch
import hashlib
import heapq
import json
import math
import random
import re
import statistics
import sys
import textwrap
import time
import urllib.parse
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cacheopt import (
    PROVIDERS,
    CacheOptMiddleware,
    ContextBlockSpec,
    PricingAwareCompactionController,
    ProviderPricing,
    optimal_breakpoints_dp,
)
from run_eval import _scrape_vllm_prefix_hits, call_openai_streaming
from run_real_coding_eval import (
    CODING_TASKS,
    CodingTask,
    _approx_tok,
    _get_real_stdlib_excerpt,
    build_unified_blocks,
    extract_python_code,
    grade_python_solution,
    verify_all_tasks_self_check,
)

# 4 additional diverse algorithmic/systems bug-fixing tasks -> 16 independent tasks total!
EXTRA_CODING_TASKS: List[CodingTask] = [
    CodingTask(
        task_id="rle_escape_codec",
        func_name="rle_decode",
        title="Run-Length Decoder with Escape Sequences",
        buggy_code=textwrap.dedent("""\
            def rle_decode(encoded: str) -> str:
                out = []
                i = 0
                while i < len(encoded):
                    ch = encoded[i]
                    if ch.isdigit():
                        n = int(ch)
                        out.append(encoded[i + 1] * n)
                        i += 2
                    else:
                        out.append(ch)
                        i += 1
                return "".join(out)
        """),
        reference_code=textwrap.dedent("""\
            def rle_decode(encoded: str) -> str:
                out = []
                i = 0
                n_len = len(encoded)
                while i < n_len:
                    if encoded[i] == "\\\\":
                        if i + 1 >= n_len:
                            raise ValueError("dangling escape")
                        out.append(encoded[i + 1])
                        i += 2
                    elif encoded[i].isdigit():
                        j = i
                        while j < n_len and encoded[j].isdigit():
                            j += 1
                        count = int(encoded[i:j])
                        if j >= n_len:
                            raise ValueError("dangling count")
                        if encoded[j] == "\\\\":
                            if j + 1 >= n_len:
                                raise ValueError("dangling escaped char")
                            ch = encoded[j + 1]
                            i = j + 2
                        else:
                            ch = encoded[j]
                            i = j + 1
                        if count > 0:
                            out.append(ch * count)
                    else:
                        out.append(encoded[i])
                        i += 1
                return "".join(out)
        """),
        clues=(
            "Clue 1: Multi-digit repeat counts (e.g. '12a') must be parsed in full, not just a single digit.",
            "Clue 2: A backslash '\\\\' escapes the next character literally (e.g. '\\\\3' -> '3', '\\\\\\\\' -> '\\\\', and '3\\\\2' -> '222').",
            "Clue 3: A repeat count of 0 (e.g. '0a') emits zero copies of the following character.",
            "Clue 4: A trailing count with no following character or a dangling trailing backslash must raise ValueError.",
        ),
        test_snippets=(
            "assert rle_decode('12a2b') == 'aaaaaaaaaaaabb'",
            "assert rle_decode('3\\\\2\\\\3') == '2223'",
            "assert rle_decode('2\\\\\\\\x') == '\\\\\\\\x'",
            "assert rle_decode('0a3b') == 'bbb'",
            "ok = False\ntry:\n    rle_decode('5')\nexcept ValueError:\n    ok = True\nassert ok",
        ),
    ),
    CodingTask(
        task_id="ini_section_parser",
        func_name="parse_ini",
        title="INI Config Parser with Comments & Inheritance",
        buggy_code=textwrap.dedent("""\
            def parse_ini(text: str) -> dict:
                res = {}
                sec = "default"
                res[sec] = {}
                for line in text.splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    if line.startswith("[") and line.endswith("]"):
                        sec = line[1:-1]
                        res[sec] = {}
                    elif "=" in line:
                        k, v = line.split("=")
                        res[sec][k.strip()] = v.strip()
                return res
        """),
        reference_code=textwrap.dedent("""\
            def parse_ini(text: str) -> dict:
                res = {}
                sec = "DEFAULT"
                for raw in text.splitlines():
                    line = raw.strip()
                    if not line or line.startswith("#") or line.startswith(";"):
                        continue
                    if line.startswith("[") and line.endswith("]"):
                        sec = line[1:-1].strip()
                        res.setdefault(sec, {})
                    elif "=" in line:
                        k, v = line.split("=", 1)
                        k = k.strip().lower()
                        v = v.strip()
                        if len(v) >= 2 and v[0] == v[-1] and v[0] in ('"', "'"):
                            v = v[1:-1]
                        else:
                            for c in (" #", " ;"):
                                if c in v:
                                    v = v.split(c, 1)[0].rstrip()
                        res.setdefault(sec, {})[k] = v
                return res
        """),
        clues=(
            "Clue 1: Lines starting with '#' or ';' are full-line comments and must be skipped; unquoted inline comments preceded by space (' #' or ' ;') must be stripped.",
            "Clue 2: Values may contain '=' (e.g. URLs/base64), so split only on the FIRST '='.",
            "Clue 3: Keys are normalized to lowercase, and if the same [section] header reappears later, merge keys instead of overwriting earlier keys.",
            "Clue 4: Matching surrounding single or double quotes on a value are stripped (preserving '#' or ';' inside quotes); keys before any header go under 'DEFAULT'.",
        ),
        test_snippets=(
            "assert parse_ini('a=1\\n# cmt\\n; cmt2') == {'DEFAULT': {'a': '1'}}",
            "assert parse_ini('[db]\\nURL = http://x?a=1&b=2 # note') == {'db': {'url': 'http://x?a=1&b=2'}}",
            "assert parse_ini('[s]\\nK=1\\n[s]\\nM=2') == {'s': {'k': '1', 'm': '2'}}",
            "assert parse_ini('[s]\\nmsg = \"a # b\"') == {'s': {'msg': 'a # b'}}",
            "assert parse_ini('[s]\\nHost = foo ; trailing') == {'s': {'host': 'foo'}}",
        ),
    ),
    CodingTask(
        task_id="ip_cidr_coalesce",
        func_name="coalesce_ipv4_ranges",
        title="IPv4 Range Coalescing & Contained Filtering",
        buggy_code=textwrap.dedent("""\
            def _to_int(ip: str) -> int:
                p = [int(x) for x in ip.split(".")]
                return (p[0] << 24) | (p[1] << 16) | (p[2] << 8) | p[3]

            def coalesce_ipv4_ranges(ranges: list) -> list:
                if not ranges:
                    return []
                out = [ranges[0]]
                for s, e in ranges[1:]:
                    if _to_int(s) <= _to_int(out[-1][1]):
                        out[-1] = (out[-1][0], e)
                    else:
                        out.append((s, e))
                return out
        """),
        reference_code=textwrap.dedent("""\
            def _to_int(ip: str) -> int:
                parts = ip.split(".")
                if len(parts) != 4:
                    raise ValueError(f"invalid ipv4: {ip}")
                vals = []
                for p in parts:
                    if not p.isdigit():
                        raise ValueError(f"invalid ipv4: {ip}")
                    v = int(p)
                    if v < 0 or v > 255:
                        raise ValueError(f"invalid ipv4: {ip}")
                    vals.append(v)
                return (vals[0] << 24) | (vals[1] << 16) | (vals[2] << 8) | vals[3]

            def _to_ip(v: int) -> str:
                return f"{(v >> 24) & 255}.{(v >> 16) & 255}.{(v >> 8) & 255}.{v & 255}"

            def coalesce_ipv4_ranges(ranges: list) -> list:
                if not ranges:
                    return []
                parsed = []
                for s, e in ranges:
                    si, ei = _to_int(s), _to_int(e)
                    if si > ei:
                        si, ei = ei, si
                    parsed.append((si, ei))
                parsed.sort()
                merged = [list(parsed[0])]
                for si, ei in parsed[1:]:
                    if si <= merged[-1][1] + 1:
                        if ei > merged[-1][1]:
                            merged[-1][1] = ei
                    else:
                        merged.append([si, ei])
                return [(_to_ip(a), _to_ip(b)) for a, b in merged]
        """),
        clues=(
            "Clue 1: Sort ranges numerically by 32-bit IPv4 integer value, and auto-swap any reversed pair (start > end).",
            "Clue 2: Adjacent contiguous IPv4 ranges (e.g. ending at .10 and starting at .11, i.e. next_start == prev_end + 1) must be merged into one range.",
            "Clue 3: Fully contained sub-ranges must NOT shrink the merged end IP (always take max(prev_end, curr_end)).",
            "Clue 4: Validate every IPv4 string has 4 decimal octets in 0..255, raising ValueError on malformed addresses.",
        ),
        test_snippets=(
            "assert coalesce_ipv4_ranges([('10.0.0.10', '10.0.0.20'), ('10.0.0.1', '10.0.0.9')]) == [('10.0.0.1', '10.0.0.20')]",
            "assert coalesce_ipv4_ranges([('10.0.0.1', '10.0.0.50'), ('10.0.0.5', '10.0.0.10')]) == [('10.0.0.1', '10.0.0.50')]",
            "assert coalesce_ipv4_ranges([('10.0.0.255', '10.0.0.250'), ('10.0.1.0', '10.0.1.2')]) == [('10.0.0.250', '10.0.1.2')]",
            "assert coalesce_ipv4_ranges([]) == []",
            "ok = False\ntry:\n    coalesce_ipv4_ranges([('10.0.0.256', '10.0.0.256')])\nexcept ValueError:\n    ok = True\nassert ok",
        ),
    ),
    CodingTask(
        task_id="template_mustache_render",
        func_name="render_template",
        title="Nested Mustache Template Renderer",
        buggy_code=textwrap.dedent("""\
            def render_template(tmpl: str, ctx: dict) -> str:
                out = tmpl
                for k, v in ctx.items():
                    out = out.replace("{{" + k + "}}", str(v))
                return out
        """),
        reference_code=textwrap.dedent("""\
            import re

            def render_template(tmpl: str, ctx: dict, strict: bool = False) -> str:
                pattern = re.compile(r"\\{\\{(.*?)\\}\\}")
                def _lookup(expr: str):
                    parts = expr.split("|", 1)
                    key_path = parts[0].strip()
                    default_val = parts[1].strip() if len(parts) > 1 else None
                    cur = ctx
                    found = True
                    for seg in key_path.split("."):
                        if isinstance(cur, dict) and seg in cur:
                            cur = cur[seg]
                        else:
                            found = False
                            break
                    if found:
                        return str(cur)
                    if default_val is not None:
                        return default_val
                    if strict:
                        raise KeyError(key_path)
                    return ""
                return pattern.sub(lambda m: _lookup(m.group(1)), tmpl)
        """),
        clues=(
            "Clue 1: Support dotted nested dictionary paths like '{{ user.name }}' with optional surrounding whitespace inside '{{ ... }}'.",
            "Clue 2: Support inline default values via pipe syntax '{{ user.role | guest }}' when the key path is missing.",
            "Clue 3: Perform single-pass regex substitution so replacement values containing '{{other}}' are NOT recursively re-expanded.",
            "Clue 4: Accept optional keyword `strict: bool = False`: missing keys without default return '' when strict=False and raise KeyError when strict=True.",
        ),
        test_snippets=(
            "assert render_template('Hi {{ user.name }}!', {'user': {'name': 'Ada'}}) == 'Hi Ada!'",
            "assert render_template('Role={{ user.role | guest }}', {'user': {}}) == 'Role=guest'",
            "assert render_template('{{a}}-{{b}}', {'a': '{{b}}', 'b': 'X'}) == '{{b}}-X'",
            "assert render_template('v={{missing}}', {}) == 'v='",
            "ok = False\ntry:\n    render_template('{{missing}}', {}, strict=True)\nexcept KeyError:\n    ok = True\nassert ok",
        ),
    ),
]

ALL_16_TASKS: List[CodingTask] = list(CODING_TASKS) + EXTRA_CODING_TASKS
HIDDEN_HORIZONS = [12, 16, 18, 22]  # 4 tasks per horizon -> mean 17.0 turns, hidden from model & scheduler


def verify_all_16_tasks() -> None:
    verify_all_tasks_self_check()
    for t in EXTRA_CODING_TASKS:
        b_rate, b_ok, _ = grade_python_solution(t.buggy_code, t)
        assert not b_ok, f"Extra task {t.task_id}: buggy unexpectedly passed ({b_rate})"
        r_rate, r_ok, err = grade_python_solution(t.reference_code, t)
        assert r_ok and r_rate == 1.0, f"Extra task {t.task_id}: reference failed ({r_rate}): {err}"
    print(f"[SELF-CHECK OK] All {len(ALL_16_TASKS)} coding tasks verified (buggy fails, reference passes 5/5).", flush=True)


def _neutral_session_id(seed: int, task_id: str, cond: str) -> str:
    """Neutral randomized hex session tag independent of readable condition names (fixes M4)."""
    h = hashlib.sha256(f"{seed}:{task_id}:{cond}:v2".encode("utf-8")).hexdigest()[:10]
    return f"sid-{h}"


def _run_lifecycle_validator(
    backend: str,
    base_url: str,
    model: str,
    tail_turns: List[Dict[str, Any]],
) -> Tuple[List[int], int, int, int, float, str]:
    """TokenPilot-style live LLM lifecycle validator: returns (keep_indices, ptok, htok, otok, wall_ms, raw_text).

    Both `tokenpilot_b8` and `cacheopt_plus_lifecycle` invoke this IDENTICAL function so the
    comparison isolates CacheOpt's 3 scheduling modules cleanly.
    """
    lines = []
    for idx, tr in enumerate(tail_turns, start=1):
        # Provide compact snippet of each turn (like TokenPilot's compressed view V_i)
        u_txt = tr["user_text"]
        # Keep lines containing findings or short summary lines up to 320 chars so validator sees signal
        if len(u_txt) > 360:
            head = u_txt[:100]
            tail_s = u_txt[-260:]
            snippet = f"{head} ... {tail_s}"
        else:
            snippet = u_txt
        lines.append(f"Step {idx}: {snippet}")

    val_msgs = [
        {
            "role": "system",
            "content": (
                "You are a context lifecycle validator for a Python debugging agent. "
                "Given numbered past investigation steps, identify ONLY the step numbers that contain "
                "actionable specification findings / bug clues still needed to write the final fix. "
                "Steps with only generic raw code/log dumps are evictable. "
                "Output ONLY comma-separated 1-based step numbers (e.g., '2, 6') or 'NONE'."
            ),
        },
        {"role": "user", "content": "\n\n".join(lines)},
    ]

    t0 = time.perf_counter()
    if backend == "mock":
        ptok = sum(_approx_tok(m["content"]) for m in val_msgs)
        htok = 0
        otok = 12
        # Mock validator identifies steps containing actionable specification clues
        keep_1b = [i for i, tr in enumerate(tail_turns, start=1) if "CRITICAL SPEC FINDING" in tr["user_text"]]
        raw_text = ", ".join(str(x) for x in keep_1b) if keep_1b else "NONE"
        wall_ms = 25.0 + ptok * 0.04
    else:
        hb = _scrape_vllm_prefix_hits(base_url)
        raw_text, _, _, ptok, ctok, otok = call_openai_streaming(
            base_url, "EMPTY", model, val_msgs, max_tokens=32
        )
        ha = _scrape_vllm_prefix_hits(base_url)
        htok = min(ptok, ha - hb) if (hb is not None and ha is not None and ha >= hb) else ctok
        wall_ms = (time.perf_counter() - t0) * 1000.0

    nums = [int(x) for x in re.findall(r"\b(\d+)\b", raw_text)]
    keep_0b = sorted({n - 1 for n in nums if 1 <= n <= len(tail_turns)})
    return keep_0b, ptok, htok, otok, wall_ms, raw_text.strip()


def run_unified_v2(args: argparse.Namespace) -> None:
    tasks = ALL_16_TASKS[: (4 if args.dry_run else args.episodes)]
    stacks = [
        "sf_k10",
        "sf_token_thresh",
        "cacheopt_coupled_qsafe",
        "tokenpilot_b8",
        "cacheopt_plus_lifecycle",
    ]
    if args.condition != "all":
        stacks = [c.strip() for c in args.condition.split(",")]

    out_path = Path(args.output)
    trace_path = Path(args.trace_output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    trace_path.parent.mkdir(parents=True, exist_ok=True)

    done = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("error") is None:
                done.add((r["model"], r["condition"], r["task_id"]))

    sonnet = PROVIDERS["anthropic_sonnet55"]
    deepseek = PROVIDERS["deepseek_v41_flash"]
    glm = PROVIDERS["zai_glm53_flash"]
    stdlib_mods = [difflib, csv, urllib.parse, textwrap, fnmatch, heapq]
    mut_probs = [("session_meta", 0.08), ("repo_map", 0.14), ("api_docs", 0.22), ("live_logs", 0.88)]

    # Maintain persistent online CacheOpt middleware per CacheOpt condition across tasks
    mw_map: Dict[str, CacheOptMiddleware] = {}
    for st in stacks:
        if st in ("cacheopt_coupled_qsafe", "cacheopt_plus_lifecycle"):
            mw = CacheOptMiddleware("anthropic_sonnet55")
            mw.compaction_controller = PricingAwareCompactionController(
                sonnet, min_period=(10 if st == "cacheopt_coupled_qsafe" else 6)
            )
            mw_map[st] = mw

    # Interleaved Latin-square execution order across tasks (fixes M4 thermal/clock drift!)
    for ep_idx, task in enumerate(tasks):
        n_turns = 10 if args.dry_run else HIDDEN_HORIZONS[ep_idx % len(HIDDEN_HORIZONS)]
        # 4 clues distributed strictly before final turn (n_turns - 1)
        clue_turns = {
            1: 0,
            max(2, n_turns // 3): 1,
            max(4, (2 * n_turns) // 3 - 1): 2,
            max(5, n_turns - 3): 3,
        }
        # Rotate condition order per task (Latin-square interleaving)
        rot = ep_idx % len(stacks)
        interleaved_stacks = stacks[rot:] + stacks[:rot]

        for st in interleaved_stacks:
            key = (args.model, st, task.task_id)
            if key in done:
                print(f"[SKIP] {key}")
                continue

            rng = random.Random(args.seed + ep_idx * 997)
            vers = {"session_meta": 0, "repo_map": 0, "api_docs": 0, "live_logs": 0}
            iso = _neutral_session_id(args.seed, task.task_id, st)
            is_co = st in mw_map
            is_lifecycle = st in ("tokenpilot_b8", "cacheopt_plus_lifecycle")
            mw = mw_map.get(st)

            if mw is not None:
                b0 = build_unified_blocks(task, ep_idx, 0, vers, iso)
                mw.start_session(b0)
                reorders_before = mw.order_scheduler.total_reorders
            else:
                reorders_before = 0

            ctrl_fixed = PricingAwareCompactionController(sonnet, min_period=10)
            summary_text = ""
            retained_turns: List[Dict[str, Any]] = []  # For lifecycle-eviction conditions
            tail_turns: List[Dict[str, Any]] = []      # Each item: {step, user_text, assistant_text}

            tot_in = tot_hit = tot_out = 0
            comp_calls = 0
            comp_in_tok = comp_hit_tok = comp_out_tok = 0
            comp_wall_ms = 0.0
            sched_cpu_ms = 0.0
            main_wall_ms = 0.0
            main_ttfts: List[float] = []
            sonnet_auto_usd = 0.0
            sonnet_bp_usd = 0.0
            prev_vers = dict(vers)
            final_text = ""
            turn_traces: List[dict] = []
            last_comp_turn = -1

            ep_t0 = time.perf_counter()

            for t in range(n_turns):
                if t > 0:
                    for bid, p in mut_probs:
                        if rng.random() < p:
                            vers[bid] += 1
                blocks = build_unified_blocks(task, ep_idx, t, vers, iso)

                # --- Module 1: Ordering (timed!) ---
                s_t0 = time.perf_counter()
                if st in ("sf_k10", "sf_token_thresh", "tokenpilot_b8"):
                    ordered = sorted(blocks, key=lambda b: (b.pin_group, b.p_mut, b.block_id))
                else:
                    assert mw is not None
                    pl = mw.build_openai_messages(blocks, [], remaining_turns=None)
                    bmap = {b.block_id: b for b in blocks}
                    ordered = [bmap[i] for i in pl["_cacheopt_meta"]["order"]]
                sched_cpu_ms += (time.perf_counter() - s_t0) * 1000.0

                sys_content = "\n\n".join(f"<{b.block_id}>\n{b.content}\n</{b.block_id}>" for b in ordered)
                is_final = (t == n_turns - 1)
                if not is_final:
                    mod_slice = _get_real_stdlib_excerpt(stdlib_mods[(ep_idx + t) % len(stdlib_mods)], 520 + (t % 3) * 120)
                    clue_str = f"\n[CRITICAL SPEC FINDING]: {task.clues[clue_turns[t]]}\n" if t in clue_turns else ""
                    # M2 FIX: NO `/{n_turns}` horizon leak in prompt!
                    user_q = (
                        f"Investigation Step {t+1} tool output:\n"
                        f"```text\n{mod_slice[:480]}\n```{clue_str}\n"
                        "Acknowledge key finding in <=20 words."
                    )
                    max_tok = 36
                else:
                    user_q = (
                        f"FINAL PATCH TURN: Implement the complete fixed `{task.func_name}` passing ALL 4 specification findings "
                        "from earlier steps / retained notes / anchored summary. Output ONLY one ```python code block."
                    )
                    max_tok = 512

                msgs: List[Dict[str, str]] = [{"role": "system", "content": sys_content}]
                if summary_text:
                    msgs.append({
                        "role": "user",
                        "content": f"[ANCHORED INVESTIGATION SUMMARY — PRESERVE ALL CLUES]:\n{summary_text}",
                    })
                    msgs.append({"role": "assistant", "content": "Acknowledged anchored summary."})
                for rt in retained_turns:
                    msgs.append({"role": "user", "content": rt["user_text"]})
                    msgs.append({"role": "assistant", "content": rt["assistant_text"]})
                for tt in tail_turns:
                    msgs.append({"role": "user", "content": tt["user_text"]})
                    msgs.append({"role": "assistant", "content": tt["assistant_text"]})
                msgs.append({"role": "user", "content": user_q})

                m_t0 = time.perf_counter()
                if args.backend == "mock":
                    ptok = sum(_approx_tok(m["content"]) for m in msgs)
                    if t == 0:
                        htok = 0
                    else:
                        htok = 0
                        all_matched = True
                        for blk in ordered:
                            if vers.get(blk.block_id, 0) == prev_vers.get(blk.block_id, 0):
                                htok += blk.size
                            else:
                                all_matched = False
                                break
                        if all_matched:
                            htok = min(ptok, int(ptok * 0.85))
                        htok = min(ptok, htok)
                    ttft = 45.0 + (ptok - htok) * 0.14
                    otok = 24 if not is_final else 180
                    m_wall = ttft + otok * 12.0
                    text = f"```python\n{task.reference_code}\n```" if is_final else f"Noted step {t+1}."
                else:
                    hb = _scrape_vllm_prefix_hits(args.base_url)
                    text, ttft, _, ptok, ctok, otok = call_openai_streaming(
                        args.base_url, "EMPTY", args.model, msgs, max_tokens=max_tok
                    )
                    ha = _scrape_vllm_prefix_hits(args.base_url)
                    htok = min(ptok, ha - hb) if (hb is not None and ha is not None and ha >= hb) else ctok
                    m_wall = (time.perf_counter() - m_t0) * 1000.0

                prev_vers = dict(vers)
                tot_in += ptok
                tot_hit += htok
                tot_out += otok
                main_ttfts.append(ttft)
                main_wall_ms += m_wall

                # Turn-level Modeled Sonnet Cost (explicit BP vs blanket auto) from vLLM measured hits
                miss_t = max(0, ptok - htok)
                sonnet_auto_usd += (htok * sonnet.hit_usd_per_m + miss_t * sonnet.write_usd_per_m + otok * sonnet.out_usd_per_m) / 1e6
                marked_tok = ptok
                hist_is_marked = True
                if is_co:
                    assert mw is not None
                    s_t1 = time.perf_counter()
                    dp_seq = [(b.block_id, b.size, mw.order_scheduler.estimate_p(b.block_id)) for b in ordered]
                    hist_tok_cur = max(0, ptok - sum(b.size for b in ordered))
                    if hist_tok_cur > 0:
                        dp_seq.append(("__history__", hist_tok_cur, 0.08))
                    bp = optimal_breakpoints_dp(dp_seq, sonnet, horizon_turns=20)
                    marked_tok = sum(sz for _, sz, _ in dp_seq[: bp.breakpoints[-1]]) if bp.breakpoints else 0
                    eff_h = min(htok, marked_tok)
                    write_t = max(0, marked_tok - eff_h)
                    unmarked_t = max(0, ptok - marked_tok)
                    sonnet_bp_usd += (
                        eff_h * sonnet.hit_usd_per_m
                        + write_t * sonnet.write_usd_per_m
                        + unmarked_t * sonnet.miss_usd_per_m
                        + otok * sonnet.out_usd_per_m
                    ) / 1e6
                    hist_is_marked = (len(ordered) + 1) in set(bp.breakpoints) if hist_tok_cur > 0 else True
                    mw._last_history_cached = hist_is_marked
                    sched_cpu_ms += (time.perf_counter() - s_t1) * 1000.0
                else:
                    sonnet_bp_usd = sonnet_auto_usd

                turn_rec: Dict[str, Any] = {
                    "model": args.model,
                    "task_id": task.task_id,
                    "condition": st,
                    "session_tag": iso,
                    "horizon_T": n_turns,
                    "turn": t,
                    "order": [b.block_id for b in ordered],
                    "prompt_tokens": ptok,
                    "cached_tokens": htok,
                    "output_tokens": otok,
                    "main_ttft_ms": round(ttft, 2),
                    "main_wall_ms": round(m_wall, 2),
                    "hist_marked": hist_is_marked,
                    "compaction_triggered": False,
                }

                if is_final:
                    final_text = text
                    turn_rec["final_output_len"] = len(text)
                    turn_traces.append(turn_rec)
                    break

                tail_turns.append({
                    "step": t + 1,
                    "user_text": user_q,
                    "assistant_text": text.strip()[:160],
                })
                new_growth = _approx_tok(user_q) + otok
                tail_tok = sum(_approx_tok(x["user_text"]) + _approx_tok(x["assistant_text"]) for x in tail_turns)
                sum_tok = (
                    (_approx_tok(summary_text) if summary_text else 0)
                    + sum(_approx_tok(x["user_text"]) + _approx_tok(x["assistant_text"]) for x in retained_turns)
                )

                # --- Module 3: Strictly Causal Compaction / Eviction Trigger (ZERO end-of-episode peeking!) ---
                do_comp = False
                alpha_eff_val = None
                if st == "sf_k10":
                    ctrl_fixed.observe_turn_growth(new_growth)
                    do_comp = ctrl_fixed.turns_since_compaction >= 10
                elif st == "sf_token_thresh":
                    ctrl_fixed.observe_turn_growth(new_growth)
                    do_comp = tail_tok >= 2200
                elif st == "tokenpilot_b8":
                    ctrl_fixed.observe_turn_growth(new_growth)
                    do_comp = ctrl_fixed.turns_since_compaction >= 8 and len(tail_turns) >= 4
                elif st == "cacheopt_coupled_qsafe":
                    assert mw is not None
                    q_ctx = mw.estimated_upstream_survival_q()
                    alpha_eff_val = mw.compaction_controller.effective_carry_rate(q_ctx, history_marked=hist_is_marked)
                    dec = mw.check_compaction(
                        new_growth, ptok, sum_tok, tail_tok, remaining_turns_estimate=None, coupled=True
                    )
                    do_comp = dec.should_compact
                elif st == "cacheopt_plus_lifecycle":
                    assert mw is not None
                    mw.compaction_controller.observe_turn_growth(new_growth)
                    q_ctx = mw.estimated_upstream_survival_q()
                    alpha_eff_val = mw.compaction_controller.effective_carry_rate(q_ctx, history_marked=hist_is_marked)
                    carry_usd = alpha_eff_val * sonnet.miss_usd_per_m
                    # Lightweight validator call bust cost + rewrite of retained turns (~25% of tail)
                    ret_est = int(0.25 * tail_tok)
                    val_call_usd = (800 * sonnet.miss_usd_per_m + 32 * sonnet.out_usd_per_m) / 1e6
                    rew_usd = (
                        ret_est * max(0.0, sonnet.write_usd_per_m - carry_usd) / 1e6
                        if hist_is_marked
                        else 0.0
                    )
                    c_bust_ev = val_call_usd + rew_usd
                    u_ema = mw.compaction_controller._u_ema or float(max(1, new_growth))
                    k_ev = max(6, int(round(math.sqrt(2.0 * max(1e-7, c_bust_ev) / max(1e-12, u_ema * carry_usd / 1e6)))))
                    saved_est = max(0, tail_tok - ret_est)
                    do_comp = (
                        mw.compaction_controller.turns_since_compaction >= k_ev
                        and (k_ev * saved_est * carry_usd / 1e6) > 1.15 * c_bust_ev
                        and len(tail_turns) >= 4
                    )

                turn_rec["alpha_eff"] = round(alpha_eff_val, 4) if alpha_eff_val is not None else None

                # M2 FIX: NO `and t < n_turns - 2` guard! If triggered on turn T-2, it runs and pays full cost!
                if do_comp:
                    turn_rec["compaction_triggered"] = True
                    last_comp_turn = t
                    if is_lifecycle:
                        keep_0b, c_ptok, c_htok, c_otok, c_wall, raw_val = _run_lifecycle_validator(
                            args.backend, args.base_url, args.model, tail_turns
                        )
                        retained_turns.extend(tail_turns[i] for i in keep_0b)
                        turn_rec["lifecycle_kept_steps"] = [tail_turns[i]["step"] for i in keep_0b]
                        turn_rec["lifecycle_validator_raw"] = raw_val
                        tail_turns = []
                    else:
                        comp_prompt = (
                            "Update the concise technical bullet list (<=180 words) by MERGING any existing "
                            "`[ANCHORED INVESTIGATION SUMMARY]` bullets with all new `[CRITICAL SPEC FINDING]` "
                            "edge-case clues from the turns above verbatim. Drop verbose raw code/log dumps."
                        )
                        comp_msgs = msgs + [
                            {"role": "assistant", "content": text.strip()[:160]},
                            {"role": "user", "content": comp_prompt},
                        ]
                        c_t0 = time.perf_counter()
                        if args.backend == "mock":
                            c_ptok = sum(_approx_tok(m["content"]) for m in comp_msgs)
                            c_htok = int(c_ptok * 0.90)
                            c_otok = 110
                            c_wall = 45.0 + (c_ptok - c_htok) * 0.14 + c_otok * 12.0
                            summary_text = "\n".join(task.clues)
                        else:
                            hb = _scrape_vllm_prefix_hits(args.base_url)
                            c_text, _, _, c_ptok, c_ctok, c_otok = call_openai_streaming(
                                args.base_url, "EMPTY", args.model, comp_msgs, max_tokens=260
                            )
                            ha = _scrape_vllm_prefix_hits(args.base_url)
                            c_htok = min(c_ptok, ha - hb) if (hb is not None and ha is not None and ha >= hb) else c_ctok
                            c_wall = (time.perf_counter() - c_t0) * 1000.0
                            summary_text = c_text.strip()
                        turn_rec["summary_preview"] = summary_text[:240]
                        tail_turns = []

                    tot_in += c_ptok
                    tot_hit += c_htok
                    tot_out += c_otok
                    comp_in_tok += c_ptok
                    comp_hit_tok += c_htok
                    comp_out_tok += c_otok
                    comp_wall_ms += c_wall
                    comp_calls += 1
                    turn_rec["comp_prompt_tokens"] = c_ptok
                    turn_rec["comp_cached_tokens"] = c_htok
                    turn_rec["comp_output_tokens"] = c_otok
                    turn_rec["comp_wall_ms"] = round(c_wall, 2)

                    c_miss_auto = max(0, c_ptok - c_htok)
                    sonnet_auto_usd += (
                        c_htok * sonnet.hit_usd_per_m
                        + c_miss_auto * sonnet.miss_usd_per_m
                        + c_otok * sonnet.out_usd_per_m
                    ) / 1e6
                    if is_co:
                        c_eff_h = min(c_htok, marked_tok) if not is_lifecycle else c_htok
                        c_miss_bp = max(0, c_ptok - c_eff_h)
                        sonnet_bp_usd += (
                            c_eff_h * sonnet.hit_usd_per_m
                            + c_miss_bp * sonnet.miss_usd_per_m
                            + c_otok * sonnet.out_usd_per_m
                        ) / 1e6
                    else:
                        sonnet_bp_usd = sonnet_auto_usd

                    if mw is not None:
                        mw.compaction_controller.notify_compacted()
                    else:
                        ctrl_fixed.notify_compacted()

                turn_traces.append(turn_rec)

            ep_wall_ms = (
                main_wall_ms + comp_wall_ms + sched_cpu_ms
                if args.backend == "mock"
                else (time.perf_counter() - ep_t0) * 1000.0
            )
            mid_reorders = (mw.order_scheduler.total_reorders - reorders_before) if mw is not None else 0
            code = extract_python_code(final_text)
            pass_rate, pass_all, err_note = grade_python_solution(code, task)
            miss_tok = max(0, tot_in - tot_hit)
            wasted_late_comp = int(last_comp_turn >= n_turns - 3)

            def _auto_bill(p: ProviderPricing) -> float:
                return round((miss_tok * p.miss_usd_per_m + tot_hit * p.hit_usd_per_m + tot_out * p.out_usd_per_m) / 1e6, 5)

            rec = {
                "track": "unified_v2",
                "model": args.model,
                "condition": st,
                "session_tag": iso,
                "ep_idx": ep_idx,
                "task_id": task.task_id,
                "horizon_T": n_turns,
                "compactions": comp_calls,
                "wasted_late_comp": wasted_late_comp,
                "mid_session_reorders": mid_reorders,
                "total_input_tokens": tot_in,
                "cached_tokens": tot_hit,
                "uncached_tokens": miss_tok,
                "cache_hit_rate_pct": round(100.0 * tot_hit / max(1, tot_in), 2),
                "output_tokens": tot_out,
                "comp_input_tokens": comp_in_tok,
                "comp_output_tokens": comp_out_tok,
                "main_avg_ttft_ms": round(sum(main_ttfts) / len(main_ttfts), 2),
                "main_wall_ms": round(main_wall_ms, 2),
                "comp_wall_ms": round(comp_wall_ms, 2),
                "sched_cpu_ms": round(sched_cpu_ms, 2),
                "episode_wall_ms": round(ep_wall_ms, 2),
                "cost_sonnet_auto_usd": round(sonnet_auto_usd, 5),
                "cost_sonnet_bp_usd": round(sonnet_bp_usd, 5),
                "cost_deepseek_usd": _auto_bill(deepseek),
                "cost_glm_usd": _auto_bill(glm),
                "unit_test_pass_rate": round(pass_rate, 4),
                "pass_at_1": int(pass_all),
                "err_note": err_note,
                "final_code": code,
                "error": None,
            }
            with out_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
                f.flush()
            with trace_path.open("a", encoding="utf-8") as tf:
                for tr in turn_traces:
                    tf.write(json.dumps(tr) + "\n")
                tf.flush()

            print(
                f"[V2] ep={ep_idx:02d} T={n_turns:2d} {st:23s} ({task.task_id:20s}) | "
                f"comp={comp_calls}(late={wasted_late_comp}) hit={rec['cache_hit_rate_pct']:5.1f}% "
                f"ttft={rec['main_avg_ttft_ms']:6.1f}ms wall={ep_wall_ms/1000:5.1f}s(cmp={comp_wall_ms/1000:4.1f}s) "
                f"SonBP=${rec['cost_sonnet_bp_usd']:.4f} DS=${rec['cost_deepseek_usd']:.5f} "
                f"pass@1={rec['pass_at_1']} ({pass_rate*100:5.1f}%)",
                flush=True,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Track C v2: Quality-Constrained Wall-Clock Hidden-Horizon Eval")
    parser.add_argument("--backend", choices=["mock", "vllm", "selfcheck"], default="mock")
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--model", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    parser.add_argument("--condition", default="all")
    parser.add_argument("--episodes", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--output", default="data/real_coding_unified_v2_vllm.jsonl")
    parser.add_argument("--trace-output", default="data/real_coding_unified_v2_turns.jsonl")
    args = parser.parse_args()

    verify_all_16_tasks()
    if args.backend == "selfcheck":
        return
    run_unified_v2(args)


if __name__ == "__main__":
    main()
