#!/usr/bin/env python3
"""
Resumable Live Hardware (vLLM --enable-prefix-caching) & Commercial API Evaluator for CacheOpt.

Measures RQ3 directly:
1. Streaming Time-to-First-Token (TTFT, ms) & End-to-End Latency (ms)
2. Provider/Engine-reported Prompt Tokens, Cached Hit Tokens, and Real Billed USD
3. End-to-End Multi-Turn Task Accuracy (verifying ZERO accuracy loss under CacheOpt block ordering!)

Supports:
- --backend mock (0-cost local smoke verification)
- --backend vllm (local vLLM server with --enable-prefix-caching on Colab T4/L4/A100)
- --backend openai_compatible (DeepSeek / OpenAI / Qwen / OpenRouter APIs with usage.prompt_tokens_details)
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cacheopt import (
    PROVIDERS,
    CacheOptMiddleware,
    ContextBlockSpec,
    bill_turn_explicit_or_auto,
    optimal_block_order,
)


def load_completed_keys(output_path: Path) -> set[tuple[str, str, str, str]]:
    completed: set[tuple[str, str, str, str]] = set()
    if not output_path.exists():
        return completed
    with output_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if rec.get("error") is None:
                    completed.add((
                        str(rec["sample_id"]),
                        str(rec["model"]),
                        str(rec.get("workload", "w1_coding")),
                        str(rec["condition"]),
                    ))
            except json.JSONDecodeError:
                continue
    return completed


def _approx_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def _pad_text(header: str, fact_line: str, target_tokens: int, seed_tag: str) -> str:
    """Create deterministic, realistic structured context block padded to ~target_tokens."""
    lines = [header, f"IMPORTANT FACT -> {fact_line}", "Reference notes:"]
    cur_len = sum(len(x) + 1 for x in lines)
    target_chars = int(target_tokens * 4.3)
    idx = 0
    while cur_len < target_chars:
        filler = (
            f"- Note {idx:03d} ({seed_tag}): service component checks request schema, "
            f"enforces timeout budget {20 + (idx % 50)}ms, and records structured telemetry."
        )
        lines.append(filler)
        cur_len += len(filler) + 1
        idx += 1
    lines.append(f"Summary reminder -> {fact_line}")
    return "\n".join(lines)


def _scrape_vllm_prefix_hits(base_url: str) -> int | None:
    """Read cumulative prefix-cache hit tokens from vLLM Prometheus /metrics."""
    metrics_url = re.sub(r"/v1/?$", "", base_url.rstrip("/")) + "/metrics"
    try:
        with urllib.request.urlopen(metrics_url, timeout=3) as resp:
            text = resp.read().decode("utf-8", errors="ignore")
    except Exception:
        return None
    for prefix in ("vllm:prefix_cache_hits_total", "vllm:gpu_prefix_cache_hits_total"):
        total = 0.0
        found = False
        for line in text.splitlines():
            if line.startswith(prefix) and not line.startswith(prefix + "_created"):
                parts = line.rsplit(None, 1)
                if len(parts) == 2:
                    try:
                        total += float(parts[1])
                        found = True
                    except ValueError:
                        continue
        if found:
            return int(round(total))
    return None


WORKLOAD_SPECS: Dict[str, List[Tuple[str, int, float]]] = {
    "w1_coding": [
        ("sys_prompt", 500, 0.00),
        ("core_tools", 700, 0.00),
        ("session_meta", 120, 0.10),
        ("repo_map", 3200, 0.16),
        ("rag_docs", 1600, 0.25),
        ("live_logs", 2400, 0.88),
    ],
    "w5_volatile_large": [
        ("sys_prompt", 500, 0.00),
        ("core_tools", 700, 0.00),
        ("session_meta", 120, 0.08),
        ("repo_map", 2600, 0.14),
        ("rag_docs", 1600, 0.22),
        ("live_logs", 4200, 0.88),
    ],
}


def build_episode_turns(
    episode_idx: int,
    n_turns: int,
    scale_tokens: float = 1.0,
    seed: int = 42,
    isolation_tag: str = "",
    workload: str = "w1_coding",
) -> List[Dict[str, Any]]:
    """Build deterministic multi-turn coding/ops episode with ground-truth facts across blocks."""
    rng = random.Random(seed + episode_idx * 997)
    base_specs = WORKLOAD_SPECS[workload]
    specs = [(bid, int(sz * scale_tokens), p) for bid, sz, p in base_specs]

    vers = {bid: 0 for bid, _, _ in specs}
    fact_vals = {
        "session_meta": f"BR-{episode_idx:02d}-V0",
        "repo_map": f"ERR_{4000 + episode_idx * 10}",
        "rag_docs": f"LIMIT_{100 + episode_idx}",
        "live_logs": f"TRACE_{episode_idx:02d}_00",
    }

    turns: List[Dict[str, Any]] = []
    for t in range(n_turns):
        if t > 0:
            for bid, _, p in specs:
                if rng.random() < p:
                    vers[bid] += 1
                    if bid == "session_meta":
                        fact_vals[bid] = f"BR-{episode_idx:02d}-V{vers[bid]}"
                    elif bid == "repo_map":
                        fact_vals[bid] = f"ERR_{4000 + episode_idx * 10 + vers[bid]}"
                    elif bid == "rag_docs":
                        fact_vals[bid] = f"LIMIT_{100 + episode_idx + vers[bid] * 5}"
                    elif bid == "live_logs":
                        fact_vals[bid] = f"TRACE_{episode_idx:02d}_{t:02d}"

        blocks: List[ContextBlockSpec] = []
        for bid, sz, p in specs:
            if bid == "sys_prompt":
                iso_prefix = f"SESSION_TAG={isolation_tag}-ep{episode_idx:04d} | " if isolation_tag else ""
                content = _pad_text(
                    f"{iso_prefix}SYSTEM: You are a precise engineering assistant. Answer with ONLY the exact token requested.",
                    "RULE: Always read the latest value from the tagged context blocks.",
                    sz,
                    f"sys_{episode_idx}",
                )
            elif bid == "core_tools":
                content = _pad_text(
                    "TOOLS: query_service, inspect_repo, check_logs, verify_quota",
                    "SCHEMA_VERSION: v2.4-stable",
                    sz,
                    f"tools_{episode_idx}",
                )
            else:
                content = _pad_text(
                    f"BLOCK={bid} VERSION={vers[bid]}",
                    f"CURRENT_KEY_{bid.upper()}: {fact_vals[bid]}",
                    sz,
                    f"{bid}_{episode_idx}_v{vers[bid]}",
                )
            pin = 0 if bid == "sys_prompt" else (1 if bid == "core_tools" else 2)
            blocks.append(ContextBlockSpec(bid, _approx_tokens(content), p, pin_group=pin, content=content))

        # Cycle target query across all 4 mutable blocks so accuracy tests full-context attention
        target_block = ["repo_map", "rag_docs", "session_meta", "live_logs"][t % 4]
        expected_answer = fact_vals[target_block]
        user_q = (
            f"Turn {t+1}: Look up CURRENT_KEY_{target_block.upper()} inside <{target_block}> "
            f"and output ONLY that exact string (no markdown, no explanation)."
        )
        turns.append({
            "turn": t,
            "blocks": blocks,
            "versions": dict(vers),
            "question": user_q,
            "target_block": target_block,
            "expected": expected_answer,
        })
    return turns


def order_blocks_for_condition(
    blocks: Sequence[ContextBlockSpec],
    condition: str,
    middleware: CacheOptMiddleware | None,
    remaining_turns: int,
) -> List[ContextBlockSpec]:
    if condition == "naive_order":
        order_ids = ["sys_prompt", "live_logs", "session_meta", "core_tools", "repo_map", "rag_docs"]
        bmap = {b.block_id: b for b in blocks}
        return [bmap[i] for i in order_ids if i in bmap]
    if condition == "static_first":
        return sorted(blocks, key=lambda b: (b.pin_group, b.p_mut, b.block_id))
    if condition == "size_desc":
        return sorted(blocks, key=lambda b: (b.pin_group, 0 if b.p_mut == 0 else 1, -b.size, b.block_id))
    if condition == "cacheopt_oracle":
        return optimal_block_order(blocks)
    if condition == "cacheopt_online":
        assert middleware is not None
        payload = middleware.build_openai_messages(blocks, [], remaining_turns=remaining_turns)
        order_ids = payload["_cacheopt_meta"]["order"]
        bmap = {b.block_id: b for b in blocks}
        return [bmap[i] for i in order_ids]
    raise ValueError(f"Unknown condition: {condition}")


def call_openai_streaming(
    base_url: str,
    api_key: str,
    model: str,
    messages: List[Dict[str, str]],
    max_tokens: int = 32,
) -> Tuple[str, float, float, int, int, int]:
    """Stream Chat Completions API and return (text, ttft_ms, total_ms, prompt_tok, cached_tok, out_tok)."""
    url = base_url.rstrip("/") + "/chat/completions"
    body = json.dumps({
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )

    t0 = time.perf_counter()
    ttft_ms: float | None = None
    chunks: List[str] = []
    prompt_tok = 0
    cached_tok = 0
    out_tok = 0

    with urllib.request.urlopen(req, timeout=180) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                evt = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            choices = evt.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                content = delta.get("content")
                if content:
                    if ttft_ms is None:
                        ttft_ms = (time.perf_counter() - t0) * 1000.0
                    chunks.append(content)
            usage = evt.get("usage")
            if usage:
                if usage.get("prompt_tokens") is not None:
                    prompt_tok = int(usage["prompt_tokens"])
                if usage.get("completion_tokens") is not None:
                    out_tok = int(usage["completion_tokens"])
                details = usage.get("prompt_tokens_details") or {}
                if details.get("cached_tokens") is not None:
                    cached_tok = int(details["cached_tokens"])
                elif usage.get("prompt_cache_hit_tokens") is not None:
                    cached_tok = int(usage["prompt_cache_hit_tokens"])

    total_ms = (time.perf_counter() - t0) * 1000.0
    if ttft_ms is None:
        ttft_ms = total_ms
    return "".join(chunks).strip(), round(ttft_ms, 2), round(total_ms, 2), prompt_tok, cached_tok, out_tok


def check_exact_match(output: str, expected: str) -> float:
    return 1.0 if re.search(re.escape(expected), output) else 0.0


def run_episode(
    episode_idx: int,
    model: str,
    condition: str,
    backend: str,
    provider_key: str,
    base_url: str,
    api_key: str,
    n_turns: int,
    scale_tokens: float,
    seed: int,
    shared_middleware: CacheOptMiddleware | None,
    workload: str = "w1_coding",
) -> Dict[str, Any]:
    prov = PROVIDERS[provider_key]
    turns = build_episode_turns(
        episode_idx,
        n_turns=n_turns,
        scale_tokens=scale_tokens,
        seed=seed,
        isolation_tag=f"{workload}-{condition}",
        workload=workload,
    )
    if shared_middleware is not None:
        shared_middleware.start_session(turns[0]["blocks"])

    conv_history: List[Dict[str, str]] = []
    prev_seq: List[Tuple[str, int, int]] = []

    ttfts: List[float] = []
    latencies: List[float] = []
    scores: List[float] = []
    total_prompt = 0
    total_cached = 0
    total_out = 0
    sim_cost_usd = 0.0

    for item in turns:
        t = item["turn"]
        ordered = order_blocks_for_condition(
            item["blocks"], condition, shared_middleware, remaining_turns=n_turns - t
        )
        curr_seq = [(b.block_id, item["versions"][b.block_id], b.size) for b in ordered]
        for ht in range(t):
            curr_seq.append((f"hist_{ht}", 0, 40))

        sys_text = "\n\n".join(f"<{b.block_id}>\n{b.content}\n</{b.block_id}>" for b in ordered)
        messages = [{"role": "system", "content": sys_text}] + conv_history + [
            {"role": "user", "content": item["question"]}
        ]

        if backend == "mock":
            tb = bill_turn_explicit_or_auto(prev_seq, curr_seq, 16, prov)
            p_tok = tb.total_input_tokens
            c_tok = tb.hit_tokens
            o_tok = 16
            # Simulate realistic TTFT proportional to uncached prefill tokens
            miss_tok = max(0, p_tok - c_tok)
            ttft_ms = round(18.0 + 0.035 * miss_tok + 0.002 * c_tok, 2)
            tot_ms = round(ttft_ms + 35.0, 2)
            ans = item["expected"]
            sim_cost_usd += tb.cost_usd
        else:
            hits_before = _scrape_vllm_prefix_hits(base_url) if backend == "vllm" else None
            ans, ttft_ms, tot_ms, p_tok, c_tok, o_tok = call_openai_streaming(
                base_url=base_url,
                api_key=api_key,
                model=model,
                messages=messages,
                max_tokens=32,
            )
            if backend == "vllm" and c_tok == 0 and hits_before is not None:
                hits_after = _scrape_vllm_prefix_hits(base_url)
                if hits_after is not None and hits_after > hits_before:
                    c_tok = min(p_tok, hits_after - hits_before)
            # Compute billed cost from real provider-reported tokens if available, else prefix estimate
            if p_tok > 0:
                miss_tok = max(0, p_tok - c_tok)
                sim_cost_usd += (
                    c_tok * prov.hit_usd_per_m
                    + miss_tok * prov.write_usd_per_m
                    + o_tok * prov.out_usd_per_m
                ) / 1e6
            else:
                tb = bill_turn_explicit_or_auto(prev_seq, curr_seq, max(1, o_tok), prov)
                p_tok, c_tok = tb.total_input_tokens, tb.hit_tokens
                sim_cost_usd += tb.cost_usd

        sc = check_exact_match(ans, item["expected"])
        scores.append(sc)
        ttfts.append(ttft_ms)
        latencies.append(tot_ms)
        total_prompt += p_tok
        total_cached += c_tok
        total_out += o_tok
        prev_seq = curr_seq

        conv_history.append({"role": "user", "content": item["question"]})
        conv_history.append({"role": "assistant", "content": ans})

    hit_rate = round(100.0 * total_cached / max(1, total_prompt), 2)
    sorted_ttft = sorted(ttfts)
    p50_idx = len(sorted_ttft) // 2
    p95_idx = min(len(sorted_ttft) - 1, int(0.95 * (len(sorted_ttft) - 1)))
    return {
        "sample_id": f"ep_{episode_idx:04d}",
        "model": model,
        "workload": workload,
        "condition": condition,
        "backend": backend,
        "provider_pricing": provider_key,
        "turns": n_turns,
        "score": round(sum(scores) / len(scores), 4),
        "input_tokens": total_prompt,
        "cached_tokens": total_cached,
        "cache_hit_rate_pct": hit_rate,
        "output_tokens": total_out,
        "cost_usd": round(sim_cost_usd, 6),
        "avg_ttft_ms": round(sum(ttfts) / len(ttfts), 2),
        "p50_ttft_ms": round(sorted_ttft[p50_idx], 2),
        "p95_ttft_ms": round(sorted_ttft[p95_idx], 2),
        "per_turn_ttft_ms": [round(x, 2) for x in ttfts],
        "latency_ms": round(sum(latencies) / len(latencies), 2),
        "last_expected": turns[-1]["expected"],
        "last_answer": conv_history[-1]["content"][:64] if conv_history else "",
        "error": None,
        "timestamp": int(time.time()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Resumable CacheOpt live vLLM / API evaluator")
    parser.add_argument("--output", type=Path, default=Path("data/results.jsonl"))
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument(
        "--condition",
        type=str,
        default="all",
        help="One of naive_order|static_first|size_desc|cacheopt_oracle|cacheopt_online|all",
    )
    parser.add_argument("--backend", type=str, default="mock", choices=["mock", "vllm", "openai_compatible"])
    parser.add_argument("--workload", type=str, default="w1_coding", choices=sorted(WORKLOAD_SPECS))
    parser.add_argument("--provider", type=str, default="anthropic_sonnet55", choices=sorted(PROVIDERS))
    parser.add_argument("--base-url", type=str, default="http://localhost:8000/v1")
    parser.add_argument("--api-key", type=str, default=os.environ.get("OPENAI_API_KEY", "EMPTY"))
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--turns", type=int, default=12)
    parser.add_argument("--scale-tokens", type=float, default=1.0, help="Scale block sizes (e.g. 0.5 for T4 8K ctx)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true", help="5 episodes x 6 turns smoke test")
    parser.add_argument("--overwrite", action="store_true", help="Clear existing output JSONL before running")
    args = parser.parse_args()

    n_episodes = 5 if args.dry_run else args.episodes
    n_turns = 6 if args.dry_run else args.turns
    conditions = (
        ["naive_order", "static_first", "size_desc", "cacheopt_oracle", "cacheopt_online"]
        if args.condition == "all"
        else [args.condition]
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.overwrite and args.output.exists():
        args.output.unlink()
    completed = load_completed_keys(args.output)
    ran = 0

    with args.output.open("a", encoding="utf-8") as fout:
        for cond in conditions:
            shared_mw = CacheOptMiddleware(provider_key=args.provider) if cond == "cacheopt_online" else None
            for ep in range(n_episodes):
                sid = f"ep_{ep:04d}"
                key = (sid, args.model, args.workload, cond)
                if key in completed:
                    continue
                try:
                    rec = run_episode(
                        episode_idx=ep,
                        model=args.model,
                        condition=cond,
                        backend=args.backend,
                        provider_key=args.provider,
                        base_url=args.base_url,
                        api_key=args.api_key,
                        n_turns=n_turns,
                        scale_tokens=args.scale_tokens,
                        seed=args.seed,
                        shared_middleware=shared_mw,
                        workload=args.workload,
                    )
                except Exception as exc:  # noqa: BLE001
                    rec = {
                        "sample_id": sid,
                        "model": args.model,
                        "workload": args.workload,
                        "condition": cond,
                        "backend": args.backend,
                        "score": None,
                        "error": repr(exc),
                        "timestamp": int(time.time()),
                    }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                ran += 1
                if rec.get("error"):
                    print(f"[ERR] {args.workload} | {sid} | {cond}: {rec['error']}", flush=True)
                else:
                    print(
                        f"[OK] {args.workload} | {sid} | {cond:15s} | acc={rec['score']*100:5.1f}% "
                        f"| hit={rec['cache_hit_rate_pct']:5.1f}% | ttft={rec['avg_ttft_ms']:6.1f}ms "
                        f"| cost=${rec['cost_usd']:.5f}",
                        flush=True,
                    )

    print(
        f"[DONE] backend={args.backend} model={args.model} conditions={conditions} "
        f"newly_ran={ran} output={args.output}"
    )


if __name__ == "__main__":
    main()
