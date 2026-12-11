#!/usr/bin/env python3
"""Track C3: Factorized Attribution, Oracle-Retention Diagnostic, and Faithful
Conservative 3-State Lifecycle Eviction (active -> completed -> evictable, default-KEEP)
on Live vLLM (BF16).

Directly addresses every R2 audit finding (R1, R2, R3, R5, R6):
  1. Zero tag-policy confound: calls vLLM `POST /reset_prefix_cache` before every episode
     so ALL 6 conditions on task i share the EXACT SAME byte-for-byte `session_tag`.
  2. Factorized 3-pair design (6 conditions x 16 independent tasks = 96 episodes, hidden
     variable horizons T in {12, 16, 18, 22}, zero `t < T-2` guard, zero `/{T}` prompt leak,
     Latin-square interleaved condition order per task):
       - Pair A (Pure Module 1 Ordering Isolation + 7B Lossless Ceiling):
           * `no_comp_sf`: Static-First ordering, no compaction/eviction
           * `no_comp_cacheopt`: CacheOpt online Module 1 ordering ONLY, no compaction
       - Pair B (Diagnostic Oracle-Retention Upper Bound — clearly marked diagnostic!):
           * `oracle_evict_sf_b3`: Static-First + fixed B=3 lossless clue retention
           * `oracle_evict_cacheopt`: CacheOpt Module 1 + Module 3 coupled renewal + lossless retention
       - Pair C (Faithful Conservative 3-State Lifecycle Eviction, TokenPilot v2 Sec 3.3 & A.4):
           * `tp_safegate_sf_b3`: Static-First + B=3 3-state registry (active->completed->evictable)
           * `tp_safegate_cacheopt`: CacheOpt Module 1 + Module 3 coupled renewal + identical 3-state registry
  3. Deterministic multi-seed grading (`PYTHONHASHSEED in {0, 1, 2}`), per-test verdicts,
     and test-suite SHA-256 fingerprints.
  4. Complete reproducible manifest (`real_coding_v3_manifest.json`) and un-truncated
     per-request log (`real_coding_v3_requests.jsonl`) recording separate rows for every
     main turn and every validator call, exact marked tokens, breakpoints, and state registry.

Supports `--backend mock` (0-cost local dry-run) and `--backend vllm` (Colab L4 BF16).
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
import os
import platform
import random
import re
import subprocess
import sys
import textwrap
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cacheopt import (
    PROVIDERS,
    SENSITIVITY_PROVIDERS,
    CacheOptMiddleware,
    PricingAwareCompactionController,
    optimal_breakpoints_dp,
)
from run_real_coding_eval import (
    _approx_tok,
    _get_real_stdlib_excerpt,
    _scrape_vllm_prefix_hits,
    build_unified_blocks,
    call_openai_streaming,
    extract_python_code,
    grade_python_solution_detailed,
    task_test_suite_sha256,
)
from run_track_c_v2 import ALL_16_TASKS, HIDDEN_HORIZONS, verify_all_16_tasks

ROOT = Path(__file__).resolve().parents[1]

ALL_CONDITIONS = [
    "no_comp_sf",
    "no_comp_cacheopt",
    "oracle_evict_sf_b3",
    "oracle_evict_cacheopt",
    "tp_safegate_sf_b3",
    "tp_safegate_cacheopt",
]


def _shared_task_session_id(seed: int, task_id: str) -> str:
    """Identical byte-for-byte session tag shared across ALL conditions for task_id."""
    h = hashlib.sha256(f"{seed}:{task_id}:v3_shared".encode("utf-8")).hexdigest()[:10]
    return f"sid-{h}"


def _vllm_root_url(base_url: str) -> str:
    u = base_url.rstrip("/")
    if u.endswith("/v1"):
        u = u[:-3]
    return u


def reset_vllm_prefix_cache(base_url: str, backend: str) -> Tuple[bool, str]:
    """Reset vLLM prefix cache cleanly between episodes (requires VLLM_SERVER_DEV_MODE=1)."""
    if backend == "mock":
        return True, "mock_ok"
    url = _vllm_root_url(base_url) + "/reset_prefix_cache"
    last_err = ""
    for attempt in range(3):
        req = urllib.request.Request(url, data=b"", method="POST")
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                code = getattr(resp, "status", 200)
                if 200 <= code < 300:
                    return True, f"http_{code}"
                last_err = f"http_{code}"
        except Exception as exc:
            last_err = f"err:{exc}"
        time.sleep(0.3)
    return False, last_err


def _probe_runtime_manifest(args: argparse.Namespace, cache_reset_ok: bool, reset_note: str) -> Dict[str, Any]:
    """Capture complete runtime provenance manifest (R3 + R6)."""
    git_sha = ""
    try:
        git_sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        git_sha = "unknown"

    torch_ver = None
    gpu_name = None
    try:
        import torch  # type: ignore

        torch_ver = torch.__version__
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
    except Exception:
        pass

    vllm_ver = None
    try:
        import vllm  # type: ignore

        vllm_ver = vllm.__version__
    except Exception:
        pass

    model_info: Dict[str, Any] = {}
    if args.backend == "vllm":
        try:
            with urllib.request.urlopen(args.base_url.rstrip("/") + "/models", timeout=10) as resp:
                model_info = json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            model_info = {"probe_error": str(exc)}

    return {
        "track": "C3_factorized_safegate_v3",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit": git_sha,
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "torch_version": torch_ver,
        "vllm_version": vllm_ver,
        "gpu_name": gpu_name,
        "backend": args.backend,
        "model": args.model,
        "vllm_models_probe": model_info,
        "cache_reset_verified": cache_reset_ok,
        "cache_reset_note": reset_note,
        "primary_hash_seed": 0,
        "stability_hash_seeds": [0, 1, 2],
        "cli_args": vars(args),
        "test_suite_sha256_by_task": {t.task_id: task_test_suite_sha256(t) for t in ALL_16_TASKS},
    }


def _parse_safegate_json(raw_text: str, valid_steps: set[int]) -> Tuple[List[int], bool]:
    """Conservative default-KEEP JSON parser for 3-state lifecycle validator.

    Returns (flagged_step_numbers, parse_ok). Any malformed output returns ([], False)
    so ZERO turns transition toward eviction on parse failure.
    """
    m = re.search(r"\{.*?\}", raw_text, flags=re.S)
    if not m:
        return [], False
    try:
        obj = json.loads(m.group(0))
    except Exception:
        return [], False
    if not isinstance(obj, dict) or "evictable_steps" not in obj:
        return [], False
    raw_list = obj["evictable_steps"]
    if not isinstance(raw_list, list):
        return [], False
    flagged: List[int] = []
    for item in raw_list:
        if isinstance(item, int) and item in valid_steps:
            flagged.append(item)
        elif isinstance(item, str) and item.isdigit() and int(item) in valid_steps:
            flagged.append(int(item))
    return sorted(set(flagged)), True


def _run_safegate_validator(
    backend: str,
    base_url: str,
    model: str,
    candidate_turns: List[Dict[str, Any]],
) -> Tuple[List[int], bool, int, int, int, float, str, List[Dict[str, str]]]:
    """Faithful TokenPilot-style conservative default-KEEP JSON validator (Eq. 7-8).

    Returns:
      (flagged_steps, parse_ok, prompt_tokens, cached_tokens, output_tokens, wall_ms, raw_text, val_msgs)
    """
    lines = []
    valid_steps = set()
    for tr in candidate_turns:
        step_num = int(tr["step"])
        valid_steps.add(step_num)
        u_txt = tr["user_text"]
        if len(u_txt) > 440:
            snippet = f"{u_txt[:90]} ... {u_txt[-340:]}"
        else:
            snippet = u_txt
        lines.append(f"Step {step_num} [state={tr['state']}]: {snippet}")

    val_msgs = [
        {
            "role": "system",
            "content": (
                "You are a conservative context lifecycle validator for a Python debugging agent (default-KEEP). "
                "Each numbered step below is currently `active` or `completed`. "
                "Identify ONLY step numbers that contain ONLY routine raw Python stdlib code/log dumps "
                "with ZERO `[CRITICAL SPEC FINDING]`, specification rules, bug constraints, or edge-case clues, "
                "and therefore have zero residual utility for writing the final fix. "
                "If a step contains ANY specification finding or bug clue—or if you are unsure—DO NOT list it. "
                'Output ONLY valid JSON: {"evictable_steps": [<1-based step integers>]}. '
                'If no steps are safe to evict, output {"evictable_steps": []}.'
            ),
        },
        {"role": "user", "content": "\n\n".join(lines)},
    ]

    t0 = time.perf_counter()
    if backend == "mock":
        ptok = sum(_approx_tok(m["content"]) for m in val_msgs)
        htok = 0
        otok = 14
        ev_steps = [
            int(tr["step"])
            for tr in candidate_turns
            if "CRITICAL SPEC FINDING" not in tr["user_text"]
        ]
        raw_text = json.dumps({"evictable_steps": ev_steps})
        wall_ms = 22.0 + ptok * 0.04
    else:
        hb = _scrape_vllm_prefix_hits(base_url)
        raw_text, _, _, ptok, ctok, otok = call_openai_streaming(
            base_url, "EMPTY", model, val_msgs, max_tokens=96
        )
        ha = _scrape_vllm_prefix_hits(base_url)
        htok = min(ptok, ha - hb) if (hb is not None and ha is not None and ha >= hb) else ctok
        wall_ms = (time.perf_counter() - t0) * 1000.0

    flagged, parse_ok = _parse_safegate_json(raw_text, valid_steps)
    return flagged, parse_ok, ptok, htok, otok, wall_ms, raw_text.strip(), val_msgs


def _apply_3state_transition(
    history_turns: List[Dict[str, Any]],
    flagged_steps: List[int],
    oracle_mode: bool = False,
) -> Tuple[List[int], List[int]]:
    """Apply TokenPilot Eq. (8) gated transition: active -> completed -> evictable.

    - In `oracle_mode` (diagnostic upper bound), noise steps transition directly to evictable.
    - In conservative 3-state mode:
        * flagged & active    -> completed  (STILL RETAINED in context!)
        * flagged & completed -> evictable  (NOW PURGED from context!)
        * unflagged & completed -> active   (conservative restoration)
    Returns (newly_completed_steps, newly_evicted_steps).
    """
    flagged_set = set(flagged_steps)
    newly_completed: List[int] = []
    newly_evicted: List[int] = []
    for tr in history_turns:
        if tr["state"] == "evictable":
            continue
        step = int(tr["step"])
        if oracle_mode:
            if step in flagged_set:
                tr["state"] = "evictable"
                newly_evicted.append(step)
        else:
            if step in flagged_set:
                if tr["state"] == "active":
                    tr["state"] = "completed"
                    newly_completed.append(step)
                elif tr["state"] == "completed":
                    tr["state"] = "evictable"
                    newly_evicted.append(step)
            elif tr["state"] == "completed":
                tr["state"] = "active"
    return newly_completed, newly_evicted


def run_track_c_v3(args: argparse.Namespace) -> None:
    tasks = ALL_16_TASKS[: (4 if args.dry_run else args.episodes)]
    stacks = list(ALL_CONDITIONS) if args.condition == "all" else [c.strip() for c in args.condition.split(",")]

    out_path = Path(args.output)
    req_path = Path(args.requests_output)
    man_path = Path(args.manifest_output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    req_path.parent.mkdir(parents=True, exist_ok=True)
    man_path.parent.mkdir(parents=True, exist_ok=True)

    # Verify prefix-cache reset endpoint before running
    reset_ok, reset_note = reset_vllm_prefix_cache(args.base_url, args.backend)
    if args.backend == "vllm" and not reset_ok:
        raise RuntimeError(
            f"POST /reset_prefix_cache failed ({reset_note})! Launch vLLM with VLLM_SERVER_DEV_MODE=1."
        )
    print(f"[CACHE-RESET CHECK] verified={reset_ok} ({reset_note})", flush=True)

    manifest = _probe_runtime_manifest(args, reset_ok, reset_note)
    man_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    done = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("error") is None:
                done.add((r["model"], r["condition"], r["task_id"]))

    sonnet = PROVIDERS["anthropic_sonnet55"]
    sonnet_v2 = SENSITIVITY_PROVIDERS["anthropic_sonnet55_alpha005_l512"]
    deepseek = PROVIDERS["deepseek_v41_flash"]
    glm = PROVIDERS["zai_glm53_flash"]
    stdlib_mods = [difflib, csv, urllib.parse, textwrap, fnmatch, heapq]
    mut_probs = [("session_meta", 0.08), ("repo_map", 0.14), ("api_docs", 0.22), ("live_logs", 0.88)]

    mw_map: Dict[str, CacheOptMiddleware] = {}
    for st in stacks:
        if st in ("no_comp_cacheopt", "oracle_evict_cacheopt", "tp_safegate_cacheopt"):
            mw = CacheOptMiddleware("anthropic_sonnet55")
            mw.compaction_controller = PricingAwareCompactionController(sonnet, min_period=5)
            mw_map[st] = mw

    for ep_idx, task in enumerate(tasks):
        n_turns = 10 if args.dry_run else HIDDEN_HORIZONS[ep_idx % len(HIDDEN_HORIZONS)]
        clue_turns = {
            1: 0,
            max(2, n_turns // 3): 1,
            max(4, (2 * n_turns) // 3 - 1): 2,
            max(5, n_turns - 3): 3,
        }
        clue_steps = {t + 1 for t in clue_turns}
        rot = ep_idx % len(stacks)
        interleaved_stacks = stacks[rot:] + stacks[:rot]

        # IDENTICAL byte-for-byte session tag across ALL 6 conditions for this task!
        shared_iso = _shared_task_session_id(args.seed, task.task_id)

        for st in interleaved_stacks:
            key = (args.model, st, task.task_id)
            if key in done:
                print(f"[SKIP] {key}", flush=True)
                continue

            # Flush KV prefix cache cleanly before every episode (zero tag-policy confound!)
            ep_reset_ok, ep_reset_note = reset_vllm_prefix_cache(args.base_url, args.backend)
            if args.backend == "vllm" and not ep_reset_ok:
                raise RuntimeError(f"Episode prefix-cache reset failed for {key}: {ep_reset_note}")

            rng = random.Random(args.seed + ep_idx * 997)
            vers = {"session_meta": 0, "repo_map": 0, "api_docs": 0, "live_logs": 0}
            is_co = st in mw_map
            is_oracle = st in ("oracle_evict_sf_b3", "oracle_evict_cacheopt")
            is_safegate = st in ("tp_safegate_sf_b3", "tp_safegate_cacheopt")
            mw = mw_map.get(st)

            if mw is not None:
                b0 = build_unified_blocks(task, ep_idx, 0, vers, shared_iso)
                mw.start_session(b0)
                reorders_before = mw.order_scheduler.total_reorders
            else:
                reorders_before = 0

            turns_since_check = 0
            history_turns: List[Dict[str, Any]] = []
            tot_in = tot_hit = tot_out = 0
            val_calls = 0
            val_parse_ok_calls = 0
            val_in_tok = val_hit_tok = val_out_tok = 0
            val_wall_ms = 0.0
            sched_cpu_ms = 0.0
            main_wall_ms = 0.0
            main_ttfts: List[float] = []
            sonnet_auto_usd = 0.0
            sonnet_bp_usd = 0.0
            sonnet_v2_auto_usd = 0.0
            sonnet_v2_bp_usd = 0.0
            prev_vers = dict(vers)
            final_text = ""
            req_records: List[Dict[str, Any]] = []
            eviction_trigger_turns: List[int] = []
            last_comp_turn = -1

            ep_t0 = time.perf_counter()

            for t in range(n_turns):
                if t > 0:
                    for bid, p in mut_probs:
                        if rng.random() < p:
                            vers[bid] += 1
                blocks = build_unified_blocks(task, ep_idx, t, vers, shared_iso)

                # --- Module 1: Ordering ---
                s_t0 = time.perf_counter()
                if not is_co:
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
                    mod_slice = _get_real_stdlib_excerpt(
                        stdlib_mods[(ep_idx + t) % len(stdlib_mods)], 520 + (t % 3) * 120
                    )
                    clue_str = f"\n[CRITICAL SPEC FINDING]: {task.clues[clue_turns[t]]}\n" if t in clue_turns else ""
                    user_q = (
                        f"Investigation Step {t+1} tool output:\n"
                        f"```text\n{mod_slice[:480]}\n```{clue_str}\n"
                        "Acknowledge key finding in <=20 words."
                    )
                    max_tok = 36
                else:
                    user_q = (
                        f"FINAL PATCH TURN: Implement the complete fixed `{task.func_name}` passing ALL 4 specification findings "
                        "from earlier steps. Output ONLY one ```python code block."
                    )
                    max_tok = 512

                # Context construction: C' = {m in C | s_j(m) != evictable} (TokenPilot Eq. 9)
                msgs: List[Dict[str, str]] = [{"role": "system", "content": sys_content}]
                active_steps_in_prompt: List[int] = []
                for ht in history_turns:
                    if ht["state"] != "evictable":
                        msgs.append({"role": "user", "content": ht["user_text"]})
                        msgs.append({"role": "assistant", "content": ht["assistant_text"]})
                        active_steps_in_prompt.append(int(ht["step"]))
                msgs.append({"role": "user", "content": user_q})
                prompt_sha = hashlib.sha256(json.dumps(msgs, sort_keys=True).encode("utf-8")).hexdigest()[:16]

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

                # Offline Modeled Anthropic Pricing (Module 2 DP) — explicitly separated from GPU execution!
                miss_t = max(0, ptok - htok)
                sonnet_auto_usd += (htok * sonnet.hit_usd_per_m + miss_t * sonnet.write_usd_per_m + otok * sonnet.out_usd_per_m) / 1e6
                sonnet_v2_auto_usd += (htok * sonnet_v2.hit_usd_per_m + miss_t * sonnet_v2.write_usd_per_m + otok * sonnet_v2.out_usd_per_m) / 1e6

                marked_tok = ptok
                bp_indices: List[int] = []
                hist_is_marked = True
                marked_tok_v2 = ptok
                bp_indices_v2: List[int] = []

                if is_co:
                    assert mw is not None
                    s_t1 = time.perf_counter()
                    dp_seq = [(b.block_id, b.size, mw.order_scheduler.estimate_p(b.block_id)) for b in ordered]
                    hist_tok_cur = max(0, ptok - sum(b.size for b in ordered))
                    if hist_tok_cur > 0:
                        dp_seq.append(("__history__", hist_tok_cur, 0.08))
                    bp = optimal_breakpoints_dp(dp_seq, sonnet, horizon_turns=20)
                    bp_indices = list(bp.breakpoints)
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

                    # Also evaluate updated Sonnet schedule (alpha=0.05, L_min=512)
                    bp2 = optimal_breakpoints_dp(dp_seq, sonnet_v2, horizon_turns=20)
                    bp_indices_v2 = list(bp2.breakpoints)
                    marked_tok_v2 = sum(sz for _, sz, _ in dp_seq[: bp2.breakpoints[-1]]) if bp2.breakpoints else 0
                    eff_h2 = min(htok, marked_tok_v2)
                    write_t2 = max(0, marked_tok_v2 - eff_h2)
                    unmarked_t2 = max(0, ptok - marked_tok_v2)
                    sonnet_v2_bp_usd += (
                        eff_h2 * sonnet_v2.hit_usd_per_m
                        + write_t2 * sonnet_v2.write_usd_per_m
                        + unmarked_t2 * sonnet_v2.miss_usd_per_m
                        + otok * sonnet_v2.out_usd_per_m
                    ) / 1e6
                    sched_cpu_ms += (time.perf_counter() - s_t1) * 1000.0
                else:
                    sonnet_bp_usd = sonnet_auto_usd
                    sonnet_v2_bp_usd = sonnet_v2_auto_usd

                req_records.append({
                    "request_kind": "main",
                    "model": args.model,
                    "task_id": task.task_id,
                    "condition": st,
                    "session_tag": shared_iso,
                    "horizon_T": n_turns,
                    "turn": t,
                    "is_final": is_final,
                    "order": [b.block_id for b in ordered],
                    "active_steps_in_prompt": active_steps_in_prompt,
                    "prompt_sha256_16": prompt_sha,
                    "prompt_tokens": ptok,
                    "cached_tokens": htok,
                    "output_tokens": otok,
                    "main_ttft_ms": round(ttft, 2),
                    "wall_ms": round(m_wall, 2),
                    "marked_tokens_sonnet": marked_tok,
                    "breakpoints_sonnet": bp_indices,
                    "marked_tokens_sonnet_v2": marked_tok_v2,
                    "breakpoints_sonnet_v2": bp_indices_v2,
                    "hist_marked": hist_is_marked,
                    "assistant_response": text if not is_final else f"<final_code_len={len(text)}>",
                })

                if is_final:
                    final_text = text
                    break

                history_turns.append({
                    "step": t + 1,
                    "is_clue": (t in clue_turns),
                    "state": "active",
                    "user_text": user_q,
                    "assistant_text": text.strip()[:160],
                })
                new_growth = _approx_tok(user_q) + otok
                turns_since_check += 1
                if mw is not None:
                    mw.compaction_controller.observe_turn_growth(new_growth)

                # --- Module 3: Strictly Causal Lifecycle Eviction Trigger (ZERO t < T-2 peeking!) ---
                do_evict_check = False
                alpha_eff_val = None
                non_evicted = [ht for ht in history_turns if ht["state"] != "evictable"]
                non_evicted_tok = sum(_approx_tok(x["user_text"]) + _approx_tok(x["assistant_text"]) for x in non_evicted)

                if st in ("oracle_evict_sf_b3", "tp_safegate_sf_b3"):
                    # TokenPilot v2 Appendix A.4 exact batch window B = 3!
                    do_evict_check = turns_since_check >= 3 and len(non_evicted) >= 3
                elif st in ("oracle_evict_cacheopt", "tp_safegate_cacheopt"):
                    assert mw is not None
                    q_ctx = mw.estimated_upstream_survival_q()
                    alpha_eff_val = mw.compaction_controller.effective_carry_rate(q_ctx, history_marked=hist_is_marked)
                    carry_usd = alpha_eff_val * sonnet.miss_usd_per_m
                    ret_est = int(0.30 * non_evicted_tok)
                    # Lightweight JSON validator call (or zero-cost oracle diagnostic) + rewrite of retained turns
                    val_call_usd = (
                        (900 * sonnet.miss_usd_per_m + 48 * sonnet.out_usd_per_m) / 1e6
                        if is_safegate
                        else (150 * sonnet.miss_usd_per_m) / 1e6
                    )
                    rew_usd = (
                        ret_est * max(0.0, sonnet.write_usd_per_m - carry_usd) / 1e6
                        if hist_is_marked
                        else 0.0
                    )
                    c_bust_ev = val_call_usd + rew_usd
                    u_ema = mw.compaction_controller._u_ema or float(max(1, new_growth))
                    k_ev = max(5, int(round(math.sqrt(2.0 * max(1e-7, c_bust_ev) / max(1e-12, u_ema * carry_usd / 1e6)))))
                    saved_est = max(0, non_evicted_tok - ret_est)
                    do_evict_check = (
                        turns_since_check >= k_ev
                        and (k_ev * saved_est * carry_usd / 1e6) > 1.15 * c_bust_ev
                        and len(non_evicted) >= 4
                    )

                if do_evict_check:
                    turns_since_check = 0
                    last_comp_turn = t
                    eviction_trigger_turns.append(t)

                    if is_oracle:
                        flagged_steps = [int(tr["step"]) for tr in non_evicted if not tr["is_clue"]]
                        newly_comp, newly_ev = _apply_3state_transition(history_turns, flagged_steps, oracle_mode=True)
                        req_records.append({
                            "request_kind": "oracle_diagnostic_evict",
                            "model": args.model,
                            "task_id": task.task_id,
                            "condition": st,
                            "session_tag": shared_iso,
                            "horizon_T": n_turns,
                            "turn": t,
                            "alpha_eff": round(alpha_eff_val, 4) if alpha_eff_val is not None else None,
                            "flagged_steps": flagged_steps,
                            "newly_completed_steps": newly_comp,
                            "newly_evicted_steps": newly_ev,
                            "state_registry": {int(x["step"]): x["state"] for x in history_turns},
                            "prompt_tokens": 0,
                            "cached_tokens": 0,
                            "output_tokens": 0,
                            "wall_ms": 0.0,
                        })
                    elif is_safegate:
                        flagged_steps, parse_ok, v_ptok, v_htok, v_otok, v_wall, raw_val, v_msgs = _run_safegate_validator(
                            args.backend, args.base_url, args.model, non_evicted
                        )
                        newly_comp, newly_ev = _apply_3state_transition(history_turns, flagged_steps, oracle_mode=False)
                        val_calls += 1
                        if parse_ok:
                            val_parse_ok_calls += 1
                        val_in_tok += v_ptok
                        val_hit_tok += v_htok
                        val_out_tok += v_otok
                        val_wall_ms += v_wall
                        tot_in += v_ptok
                        tot_hit += v_htok
                        tot_out += v_otok

                        v_miss = max(0, v_ptok - v_htok)
                        v_usd_old = (v_htok * sonnet.hit_usd_per_m + v_miss * sonnet.miss_usd_per_m + v_otok * sonnet.out_usd_per_m) / 1e6
                        v_usd_new = (v_htok * sonnet_v2.hit_usd_per_m + v_miss * sonnet_v2.miss_usd_per_m + v_otok * sonnet_v2.out_usd_per_m) / 1e6
                        sonnet_auto_usd += v_usd_old
                        sonnet_bp_usd += v_usd_old
                        sonnet_v2_auto_usd += v_usd_new
                        sonnet_v2_bp_usd += v_usd_new

                        req_records.append({
                            "request_kind": "validator",
                            "model": args.model,
                            "task_id": task.task_id,
                            "condition": st,
                            "session_tag": shared_iso,
                            "horizon_T": n_turns,
                            "turn": t,
                            "alpha_eff": round(alpha_eff_val, 4) if alpha_eff_val is not None else None,
                            "validator_prompt_user": v_msgs[1]["content"],
                            "validator_raw_output": raw_val,
                            "validator_parse_ok": parse_ok,
                            "flagged_steps": flagged_steps,
                            "newly_completed_steps": newly_comp,
                            "newly_evicted_steps": newly_ev,
                            "state_registry": {int(x["step"]): x["state"] for x in history_turns},
                            "prompt_tokens": v_ptok,
                            "cached_tokens": v_htok,
                            "output_tokens": v_otok,
                            "wall_ms": round(v_wall, 2),
                        })

            ep_wall_ms = (time.perf_counter() - ep_t0) * 1000.0
            code = extract_python_code(final_text)
            grade = grade_python_solution_detailed(code, task, hash_seeds=(0, 1, 2))

            hit_pct = (tot_hit / tot_in * 100.0) if tot_in > 0 else 0.0
            uncached_tok = max(0, tot_in - tot_hit)
            ds_usd = (tot_hit * deepseek.hit_usd_per_m + uncached_tok * deepseek.miss_usd_per_m + tot_out * deepseek.out_usd_per_m) / 1e6
            glm_usd = (tot_hit * glm.hit_usd_per_m + uncached_tok * glm.miss_usd_per_m + tot_out * glm.out_usd_per_m) / 1e6

            reorders = (mw.order_scheduler.total_reorders - reorders_before) if mw is not None else 0
            wasted_late = 1 if last_comp_turn >= (n_turns - 3) else 0

            # Exact forensic clue & noise retention counts at final patch turn
            retained_steps_final = {int(ht["step"]) for ht in history_turns if ht["state"] != "evictable"}
            clues_retained_final = len(clue_steps & retained_steps_final)
            false_evicted_clues = sorted(clue_steps - retained_steps_final)
            noise_steps_total = {int(ht["step"]) for ht in history_turns if not ht["is_clue"]}
            noise_evicted_count = len(noise_steps_total - retained_steps_final)

            rec = {
                "track": "C3_factorized_safegate_v3",
                "model": args.model,
                "condition": st,
                "is_diagnostic_oracle": is_oracle,
                "session_tag": shared_iso,
                "cache_reset_ok": ep_reset_ok,
                "ep_idx": ep_idx,
                "task_id": task.task_id,
                "horizon_T": n_turns,
                "eviction_checks": len(eviction_trigger_turns),
                "eviction_trigger_turns": eviction_trigger_turns,
                "validator_calls": val_calls,
                "validator_parse_ok_calls": val_parse_ok_calls,
                "wasted_late_evict": wasted_late,
                "mid_session_reorders": reorders,
                "clues_retained_final": clues_retained_final,
                "total_clues": len(clue_steps),
                "false_evicted_clues": false_evicted_clues,
                "noise_evicted_count": noise_evicted_count,
                "noise_steps_total": len(noise_steps_total),
                "total_input_tokens": tot_in,
                "cached_tokens": tot_hit,
                "uncached_tokens": uncached_tok,
                "cache_hit_rate_pct": round(hit_pct, 2),
                "output_tokens": tot_out,
                "validator_input_tokens": val_in_tok,
                "validator_cached_tokens": val_hit_tok,
                "validator_output_tokens": val_out_tok,
                "main_avg_ttft_ms": round(sum(main_ttfts) / max(1, len(main_ttfts)), 2),
                "main_wall_ms": round(main_wall_ms, 2),
                "validator_wall_ms": round(val_wall_ms, 2),
                "sched_cpu_ms": round(sched_cpu_ms, 3),
                "episode_wall_ms": round(ep_wall_ms, 2),
                "cost_sonnet_auto_usd": round(sonnet_auto_usd, 6),
                "cost_sonnet_bp_usd": round(sonnet_bp_usd, 6),
                "cost_sonnet_v2_auto_usd": round(sonnet_v2_auto_usd, 6),
                "cost_sonnet_v2_bp_usd": round(sonnet_v2_bp_usd, 6),
                "cost_deepseek_usd": round(ds_usd, 6),
                "cost_glm_usd": round(glm_usd, 6),
                "unit_test_pass_rate": grade["unit_test_pass_rate"],
                "pass_at_1": grade["pass_at_1"],
                "ut_by_seed": grade["ut_by_seed"],
                "seed_stable": grade["seed_stable"],
                "primary_hash_seed": grade["primary_hash_seed"],
                "test_suite_sha256": grade["test_suite_sha256"],
                "per_test_results": grade["per_test_results"],
                "err_note": grade["err_note"],
                "final_code": code,
                "error": None,
            }
            with out_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
            with req_path.open("a", encoding="utf-8") as tfh:
                for tr_rec in req_records:
                    tfh.write(json.dumps(tr_rec) + "\n")

            print(
                f"[C3][{st:22s}][ep={ep_idx:02d} {task.task_id:24s} T={n_turns:2d}] "
                f"hit={hit_pct:5.1f}% ttft={rec['main_avg_ttft_ms']:6.1f}ms "
                f"ep_wall={ep_wall_ms/1000.0:5.1f}s (val={val_wall_ms/1000.0:4.1f}s/{val_calls}) "
                f"sonnet=${sonnet_bp_usd:.4f} clues={clues_retained_final}/4 "
                f"noise_ev={noise_evicted_count}/{len(noise_steps_total)} "
                f"UT={grade['unit_test_pass_rate']*100:5.1f}% pass={int(grade['pass_at_1'])} "
                f"stable={int(grade['seed_stable'])}",
                flush=True,
            )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["mock", "vllm"], default="mock")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    ap.add_argument("--condition", default="all")
    ap.add_argument("--episodes", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--output", default=str(ROOT / "data" / "real_coding_v3_episodes.jsonl"))
    ap.add_argument("--requests-output", default=str(ROOT / "data" / "real_coding_v3_requests.jsonl"))
    ap.add_argument("--manifest-output", default=str(ROOT / "data" / "real_coding_v3_manifest.json"))
    args = ap.parse_args()

    verify_all_16_tasks()
    run_track_c_v3(args)


if __name__ == "__main__":
    main()
