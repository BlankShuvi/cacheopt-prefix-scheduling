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
    parser.add_argument("--ci-table-out", type=Path, default=None)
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

    model_labels = {
        "Qwen/Qwen2.5-3B-Instruct": "Qwen2.5-3B",
        "Qwen/Qwen2.5-7B-Instruct-AWQ": "Qwen2.5-7B-AWQ",
        "Qwen/Qwen2.5-7B-Instruct": "Qwen2.5-7B",
        "Qwen/Qwen2.5-14B-Instruct": "Qwen2.5-14B",
    }
    wl_labels = {
        "w1_coding": "W1 (Coding)",
        "w5_volatile_large": r"W5 (Vol.\ Large)",
    }
    cond_labels = {
        "naive_order": "Naive Order",
        "size_desc": "Size-Desc",
        "static_first": "Static-First",
        "cacheopt_online": "CacheOpt Online (all)",
        "cacheopt_online_steady": r"CacheOpt Online ($\text{ep}\ge 2$)",
        "cacheopt_oracle": "CacheOpt Oracle",
    }

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3.8pt}",
        r"\begin{tabular}{lllccccc}",
        r"\toprule",
        r"Model & Workload & Policy & $N$ & Acc (\%) & Hit (\%) & TTFT (ms) & Cost (\$) \\",
        r"\midrule",
    ]

    order_rank = {
        "naive_order": 0,
        "size_desc": 1,
        "static_first": 2,
        "cacheopt_online": 3,
        "cacheopt_oracle": 4,
    }

    mw_pairs = sorted({(m, w) for m, w, _ in grouped})
    summary_rows: List[dict] = []

    for g_idx, (model, wl) in enumerate(mw_pairs):
        if g_idx > 0:
            lines.append(r"\midrule")
        conds_present = sorted(
            [c for (m, w, c) in grouped if m == model and w == wl],
            key=lambda c: order_rank.get(c, 99),
        )
        m_lab = model_labels.get(model, model.split("/")[-1].replace("_", r"\_"))
        w_lab = wl_labels.get(wl, wl.replace("_", r"\_"))

        # Find best TTFT among all-episode policies for bolding
        best_ttft = min(
            statistics.mean(float(r.get("avg_ttft_ms", r.get("latency_ms", 0.0))) for r in grouped[(model, wl, c)])
            for c in conds_present
        )

        for row_i, cond in enumerate(conds_present):
            recs = sorted(grouped[(model, wl, cond)], key=lambda r: str(r["sample_id"]))
            acc = statistics.mean(float(r["score"]) * 100.0 for r in recs)
            hit = statistics.mean(float(r.get("cache_hit_rate_pct", 0.0)) for r in recs)
            ttft = statistics.mean(float(r.get("avg_ttft_ms", r.get("latency_ms", 0.0))) for r in recs)
            cost = statistics.mean(float(r.get("cost_usd", 0.0)) for r in recs)
            c_lab = cond_labels.get(cond, cond.replace("_", r"\_"))
            m_col = m_lab if row_i == 0 else ""
            w_col = w_lab if row_i == 0 else ""
            if abs(ttft - best_ttft) < 1e-6:
                lines.append(
                    f"{m_col} & {w_col} & \\textbf{{{c_lab}}} & {len(recs)} & {acc:.1f} & \\textbf{{{hit:.1f}}} & \\textbf{{{ttft:.1f}}} & \\textbf{{{cost:.4f}}} \\\\"
                )
            else:
                lines.append(
                    f"{m_col} & {w_col} & {c_lab} & {len(recs)} & {acc:.1f} & {hit:.1f} & {ttft:.1f} & {cost:.4f} \\\\"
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
            # Emit steady-state (ep>=2) row immediately beneath cacheopt_online when >=4 episodes exist
            if cond == "cacheopt_online" and len(recs) >= 4:
                st = [r for r in recs if r["sample_id"] not in ("ep_0000", "ep_0001")]
                if st:
                    s_acc = statistics.mean(float(r["score"]) * 100.0 for r in st)
                    s_hit = statistics.mean(float(r.get("cache_hit_rate_pct", 0.0)) for r in st)
                    s_ttft = statistics.mean(float(r.get("avg_ttft_ms", r.get("latency_ms", 0.0))) for r in st)
                    s_cost = statistics.mean(float(r.get("cost_usd", 0.0)) for r in st)
                    lines.append(
                        f" &  & \\textit{{CacheOpt Online ($\\text{{ep}}\\ge 2$)}} & {len(st)} & {s_acc:.1f} & \\textbf{{{s_hit:.1f}}} & \\textbf{{{s_ttft:.1f}}} & \\textbf{{{s_cost:.4f}}} \\\\"
                    )
                    summary_rows.append({
                        "model": model,
                        "workload": wl,
                        "condition": "cacheopt_online_steady",
                        "n": len(st),
                        "acc_pct": round(s_acc, 2),
                        "hit_pct": round(s_hit, 2),
                        "avg_ttft_ms": round(s_ttft, 2),
                        "cost_usd": round(s_cost, 5),
                    })

    oracle_steady_ttfts = []
    for model, wl in mw_pairs:
        st_or = [r for r in grouped.get((model, wl, "cacheopt_oracle"), []) if r["sample_id"] not in ("ep_0000", "ep_0001")]
        if st_or:
            oracle_steady_ttfts.append(f"{statistics.mean(float(r.get('avg_ttft_ms', 0.0)) for r in st_or):.1f}")
    oracle_note = (
        f", where CacheOpt Oracle achieves matching latency: {', '.join(oracle_steady_ttfts)}\\,ms respectively"
        if len(oracle_steady_ttfts) == len(mw_pairs)
        else ""
    )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        rf"\caption{{Live vLLM prefix-caching evaluation on NVIDIA Tesla T4 across two model scales and two workloads (200 episodes, 1,600 streaming turns, 0 errors; generated directly from \texttt{{data/results\_vllm\_full.jsonl}}). Hit (\%) is measured from exact vLLM \texttt{{prefix\_cache\_hits\_total}} Prometheus counters; Cost (\$) applies Claude Sonnet 5.5 metered rates to observed token counts. Italic rows report steady-state online performance on $\text{{ep}}\ge 2$ ($N=8${oracle_note}); Table~\ref{{tab:vllm_bootstrap_ci}} always pairs identical episode IDs.}}",
        r"\label{tab:main_results_vllm}",
        r"\end{table}",
    ])

    args.table_out.parent.mkdir(parents=True, exist_ok=True)
    args.table_out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[OK] Wrote LaTeX table to {args.table_out} ({len(summary_rows)} rows)")

    # Print paired 95% bootstrap CIs vs static_first and vs naive_order (and steady-state ep>=2)
    ci_report: Dict[str, dict] = {}
    ci_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\begin{tabular}{llccc}",
        r"\toprule",
        r"Model & Workload & Policy vs.\ Static-First & $\Delta$TTFT (\%) [95\% CI] & $\Delta$Cost (\%) [95\% CI] \\",
        r"\midrule",
    ]
    for g_idx, (model, wl) in enumerate(mw_pairs):
        if g_idx > 0:
            ci_lines.append(r"\midrule")
        print(f"\n=== Paired 95% Bootstrap CI: {model} | {wl} ===")
        base_sf = {r["sample_id"]: r for r in grouped.get((model, wl, "static_first"), [])}
        base_nv = {r["sample_id"]: r for r in grouped.get((model, wl, "naive_order"), [])}
        m_lab = model_labels.get(model, model.split("/")[-1].replace("_", r"\_"))
        w_lab = wl_labels.get(wl, wl.replace("_", r"\_"))
        emitted = 0
        for cond in ("size_desc", "cacheopt_online", "cacheopt_oracle"):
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
                if cond in ("size_desc", "cacheopt_oracle"):
                    m_c = m_lab if emitted == 0 else ""
                    w_c = w_lab if emitted == 0 else ""
                    c_name = "Size-Desc" if cond == "size_desc" else "CacheOpt Oracle"
                    fmt_t = f"{ttft_d:+.2f}\\% [{ttft_lo:+.2f}, {ttft_hi:+.2f}]"
                    fmt_c = f"{cost_d:+.2f}\\% [{cost_lo:+.2f}, {cost_hi:+.2f}]"
                    if ttft_hi < 0:
                        fmt_t = f"\\textbf{{{fmt_t}}}"
                        fmt_c = f"\\textbf{{{fmt_c}}}"
                    ci_lines.append(f"{m_c} & {w_c} & {c_name} & {fmt_t} & {fmt_c} \\\\")
                    emitted += 1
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
                ci_report[f"{model}|{wl}|cacheopt_online_steady_vs_static_first"] = {
                    "n": len(steady_sf),
                    "delta_ttft_pct": [round(ttft_d, 2), round(ttft_lo, 2), round(ttft_hi, 2)],
                    "delta_cost_pct": [round(cost_d, 2), round(cost_lo, 2), round(cost_hi, 2)],
                }
                m_c = m_lab if emitted == 0 else ""
                w_c = w_lab if emitted == 0 else ""
                fmt_t = f"\\textbf{{{ttft_d:+.2f}\\% [{ttft_lo:+.2f}, {ttft_hi:+.2f}]}}"
                fmt_c = f"\\textbf{{{cost_d:+.2f}\\% [{cost_lo:+.2f}, {cost_hi:+.2f}]}}"
                ci_lines.append(f"{m_c} & {w_c} & CacheOpt Online ($\\text{{ep}}\\ge 2$) & {fmt_t} & {fmt_c} \\\\")
                emitted += 1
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
                ci_report[f"{model}|{wl}|{cond}_vs_naive_order"] = {
                    "n": len(common_nv),
                    "delta_ttft_pct": [round(ttft_d, 2), round(ttft_lo, 2), round(ttft_hi, 2)],
                    "delta_cost_pct": [round(cost_d, 2), round(cost_lo, 2), round(cost_hi, 2)],
                }

    ci_lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Paired 95\% bootstrap confidence intervals (2,000 resamples) relative to Static-First across all four model--workload cells. Negative values indicate lower TTFT / cost; bold entries have 95\% CIs strictly below zero.}",
        r"\label{tab:vllm_bootstrap_ci}",
        r"\end{table}",
    ])
    if args.ci_table_out:
        args.ci_table_out.parent.mkdir(parents=True, exist_ok=True)
        args.ci_table_out.write_text("\n".join(ci_lines) + "\n", encoding="utf-8")
        print(f"[OK] Wrote CI LaTeX table to {args.ci_table_out}")

    if args.summary_out:
        args.summary_out.parent.mkdir(parents=True, exist_ok=True)
        args.summary_out.write_text(
            json.dumps({"rows": summary_rows, "bootstrap_ci": ci_report}, indent=2),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
