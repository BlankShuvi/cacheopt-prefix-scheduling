#!/usr/bin/env python3
"""
单一数据真源汇总脚本：读取原始 JSONL 实验日志，自动计算均值、稳态指标与
配对 95% Bootstrap 置信区间，直接生成可 \\input 的 LaTeX 表格，杜绝手抄数字。
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple


def paired_bootstrap_rel_delta_pct(
    base_vals: List[float],
    cand_vals: List[float],
    n_boot: int = 2000,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Return (mean_rel_pct, ci_low_pct, ci_high_pct) for (cand - base) / base * 100."""
    n = min(len(base_vals), len(cand_vals))
    if n == 0:
        return 0.0, 0.0, 0.0
    base_mean = statistics.mean(base_vals[:n])
    cand_mean = statistics.mean(cand_vals[:n])
    obs = 100.0 * (cand_mean - base_mean) / max(1e-12, base_mean)
    if n == 1:
        return obs, obs, obs
    rng = random.Random(seed)
    boots: List[float] = []
    for _ in range(n_boot):
        idxs = [rng.randrange(n) for _ in range(n)]
        bm = sum(base_vals[i] for i in idxs) / n
        cm = sum(cand_vals[i] for i in idxs) / n
        boots.append(100.0 * (cm - bm) / max(1e-12, bm))
    boots.sort()
    return obs, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze CacheOpt JSONL results and emit LaTeX table")
    parser.add_argument("--input", type=Path, default=Path("data/results.jsonl"))
    parser.add_argument("--table-out", type=Path, default=Path("manuscript/tables/main_results.tex"))
    parser.add_argument("--summary-out", type=Path, default=None)
    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(f"找不到原始结果文件: {args.input}")

    grouped: Dict[Tuple[str, str, str], List[dict]] = defaultdict(list)
    with args.input.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("error") is None and rec.get("score") is not None:
                wl = str(rec.get("workload", "w1_coding"))
                grouped[(str(rec["model"]), wl, str(rec["condition"]))].append(rec)

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{lllccccc}",
        r"\toprule",
        r"Model & Workload & Condition & N & Acc (\%) & Hit (\%) & Avg TTFT (ms) & Cost (\$) \\",
        r"\midrule",
    ]

    order_rank = {
        "naive_order": 0,
        "size_desc": 1,
        "static_first": 2,
        "cacheopt_online": 3,
        "cacheopt_oracle": 4,
    }

    sorted_keys = sorted(grouped.keys(), key=lambda k: (k[0], k[1], order_rank.get(k[2], 99)))
    summary_rows: List[dict] = []

    for model, wl, cond in sorted_keys:
        recs = sorted(grouped[(model, wl, cond)], key=lambda r: str(r["sample_id"]))
        acc = statistics.mean(float(r["score"]) * 100.0 for r in recs)
        hit = statistics.mean(float(r.get("cache_hit_rate_pct", 0.0)) for r in recs)
        ttft = statistics.mean(float(r.get("avg_ttft_ms", r.get("latency_ms", 0.0))) for r in recs)
        cost = statistics.mean(float(r.get("cost_usd", 0.0)) for r in recs)
        safe_model = model.split("/")[-1].replace("_", r"\_")
        safe_wl = wl.replace("_", r"\_")
        safe_cond = cond.replace("_", r"\_")
        lines.append(
            f"{safe_model} & {safe_wl} & {safe_cond} & {len(recs)} & {acc:.1f} & {hit:.1f} & {ttft:.1f} & {cost:.4f} \\\\"
        )
        summary_rows.append({
            "model": model,
            "workload": wl,
            "condition": cond,
            "n": len(recs),
            "acc_pct": round(acc, 2),
            "hit_pct": round(hit, 2),
            "avg_ttft_ms": round(ttft, 2),
            "cost_usd": round(cost, 5),
        })

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{End-to-end accuracy, prefix-cache hit rate, streaming TTFT, and billed cost generated directly from raw JSONL logs.}",
        r"\label{tab:main_results}",
        r"\end{table}",
    ])

    args.table_out.parent.mkdir(parents=True, exist_ok=True)
    args.table_out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[OK] Wrote LaTeX table to {args.table_out} ({len(grouped)} rows)")

    # Print paired 95% bootstrap CIs vs static_first and vs naive_order (and steady-state ep>=2)
    mw_pairs = sorted({(m, w) for m, w, _ in grouped})
    ci_report: Dict[str, dict] = {}
    for model, wl in mw_pairs:
        print(f"\n=== Paired 95% Bootstrap CI: {model} | {wl} ===")
        base_sf = {r["sample_id"]: r for r in grouped.get((model, wl, "static_first"), [])}
        base_nv = {r["sample_id"]: r for r in grouped.get((model, wl, "naive_order"), [])}
        for cond in ("cacheopt_online", "cacheopt_oracle", "size_desc"):
            cand = {r["sample_id"]: r for r in grouped.get((model, wl, cond), [])}
            common_sf = sorted(set(base_sf) & set(cand))
            if common_sf:
                ttft_d, ttft_lo, ttft_hi = paired_bootstrap_rel_delta_pct(
                    [float(base_sf[s]["avg_ttft_ms"]) for s in common_sf],
                    [float(cand[s]["avg_ttft_ms"]) for s in common_sf],
                )
                cost_d, cost_lo, cost_hi = paired_bootstrap_rel_delta_pct(
                    [float(base_sf[s]["cost_usd"]) for s in common_sf],
                    [float(cand[s]["cost_usd"]) for s in common_sf],
                )
                print(
                    f"  {cond:15s} vs static_first (n={len(common_sf)}): "
                    f"dTTFT={ttft_d:+.2f}% [{ttft_lo:+.2f}%, {ttft_hi:+.2f}%], "
                    f"dCost={cost_d:+.2f}% [{cost_lo:+.2f}%, {cost_hi:+.2f}%]"
                )
                ci_report[f"{model}|{wl}|{cond}_vs_static_first"] = {
                    "n": len(common_sf),
                    "delta_ttft_pct": [round(ttft_d, 2), round(ttft_lo, 2), round(ttft_hi, 2)],
                    "delta_cost_pct": [round(cost_d, 2), round(cost_lo, 2), round(cost_hi, 2)],
                }
            # Steady-state (exclude cold-start ep_0000, ep_0001)
            steady_sf = [s for s in common_sf if s not in ("ep_0000", "ep_0001")]
            if cond == "cacheopt_online" and steady_sf:
                ttft_d, ttft_lo, ttft_hi = paired_bootstrap_rel_delta_pct(
                    [float(base_sf[s]["avg_ttft_ms"]) for s in steady_sf],
                    [float(cand[s]["avg_ttft_ms"]) for s in steady_sf],
                )
                cost_d, cost_lo, cost_hi = paired_bootstrap_rel_delta_pct(
                    [float(base_sf[s]["cost_usd"]) for s in steady_sf],
                    [float(cand[s]["cost_usd"]) for s in steady_sf],
                )
                print(
                    f"  {cond:15s} [steady ep>=2, n={len(steady_sf)}] vs static_first: "
                    f"dTTFT={ttft_d:+.2f}% [{ttft_lo:+.2f}%, {ttft_hi:+.2f}%], "
                    f"dCost={cost_d:+.2f}% [{cost_lo:+.2f}%, {cost_hi:+.2f}%]"
                )
            common_nv = sorted(set(base_nv) & set(cand))
            if cond in ("cacheopt_online", "cacheopt_oracle") and common_nv:
                ttft_d, ttft_lo, ttft_hi = paired_bootstrap_rel_delta_pct(
                    [float(base_nv[s]["avg_ttft_ms"]) for s in common_nv],
                    [float(cand[s]["avg_ttft_ms"]) for s in common_nv],
                )
                cost_d, cost_lo, cost_hi = paired_bootstrap_rel_delta_pct(
                    [float(base_nv[s]["cost_usd"]) for s in common_nv],
                    [float(cand[s]["cost_usd"]) for s in common_nv],
                )
                print(
                    f"  {cond:15s} vs naive_order  (n={len(common_nv)}): "
                    f"dTTFT={ttft_d:+.2f}% [{ttft_lo:+.2f}%, {ttft_hi:+.2f}%], "
                    f"dCost={cost_d:+.2f}% [{cost_lo:+.2f}%, {cost_hi:+.2f}%]"
                )

    if args.summary_out:
        args.summary_out.parent.mkdir(parents=True, exist_ok=True)
        args.summary_out.write_text(
            json.dumps({"rows": summary_rows, "bootstrap_ci": ci_report}, indent=2),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
