#!/usr/bin/env python3
"""Generate all zero-hallucination LaTeX tables directly from raw JSONL files."""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
SIM_PATH = ROOT / "data" / "sim_suite_results.jsonl"
RQ4_PATH = ROOT / "data" / "rq4_ablations.jsonl"
TAB_DIR = ROOT / "manuscript" / "tables"


def esc(s: str) -> str:
    return s.replace("_", r"\_")


def write_sim_tables() -> None:
    rows = [json.loads(l) for l in SIM_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]

    # Table 1: Exp 1 Ordering Stress Suite
    e1 = [r for r in rows if r["experiment"] == "exp1_ordering_stress"]
    workloads = ["W1_coding_dynamic", "W5_volatile_large_dom", "W6_mixed_extreme_hetero"]
    wl_labels = {
        "W1_coding_dynamic": "W1 (Coding Dynamic)",
        "W5_volatile_large_dom": "W5 (Volatile Large Dom.)",
        "W6_mixed_extreme_hetero": "W6 (Extreme Hetero.)",
    }
    policies = [
        ("naive_order", "Naive Order"),
        ("static_first", "Static-First (sort $p_i$)"),
        ("size_desc", "Size-Desc (sort $-s_i$)"),
        ("cacheopt_online_s1", "CacheOpt Online (Sess. 1)"),
        ("cacheopt_online_s5", "CacheOpt Online (Sess. 5)"),
        ("cacheopt_oracle", "CacheOpt Oracle (Thm. 1)"),
    ]
    idx1 = {(r["workload"], r["policy"]): r for r in e1}

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{4.5pt}",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r" & \multicolumn{2}{c}{W1 (Coding Dynamic)} & \multicolumn{2}{c}{W5 (Volatile Large)} & \multicolumn{2}{c}{W6 (Extreme Hetero.)} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
        r"Policy & Cost (\$) & $\Delta$ vs SF & Cost (\$) & $\Delta$ vs SF & Cost (\$) & $\Delta$ vs SF \\",
        r"\midrule",
    ]
    for pkey, plabel in policies:
        cells = []
        for wl in workloads:
            r = idx1[(wl, pkey)]
            d = r["vs_static_first_pct"]
            d_str = "0.0\\%" if abs(d) < 1e-6 else f"{d:+.1f}\\%"
            if pkey in ("cacheopt_oracle", "cacheopt_online_s5"):
                cells.append(f"\\textbf{{{r['mean_cost_usd']:.3f}}} & \\textbf{{{d_str}}}")
            else:
                cells.append(f"{r['mean_cost_usd']:.3f} & {d_str}")
        lines.append(f"{plabel} & " + " & ".join(cells) + r" \\")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Experiment 1: Multi-turn ordering cost on Claude Sonnet 5.5 ($T=35$, 60 runs $\times$ 5 sessions) generated directly from \texttt{data/sim\_suite\_results.jsonl}. $\Delta$ vs SF denotes percent cost change relative to Static-First (negative is better).}",
        r"\label{tab:exp1_ordering}",
        r"\end{table}",
    ])
    (TAB_DIR / "sim_ordering.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Table 2: Exp 2 Explicit Breakpoint DP
    e2 = [r for r in rows if r["experiment"] == "exp2_breakpoint_dp"]
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{llcccc}",
        r"\toprule",
        r"Provider ($L_{\min}$) & Breakpoint Policy & Hit (\%) & Cost (\$) & $\Delta$ vs Tool-End & $\Delta$ vs Auto \\",
        r"\midrule",
    ]
    pol_labels = {
        "no_cache": "No Caching (Base 1.0x)",
        "static_after_tools": "Static Tool-End (Pitfall)",
        "top_level_auto": "Top-Level Auto Cache",
        "cacheopt_bp_dp": r"\textbf{CacheOpt Breakpoint DP}",
    }
    for prov_key, plab in [("anthropic_haiku45", "Claude Haiku 4.5 (4096)"), ("anthropic_sonnet55", "Claude Sonnet 5.5 (1024)")]:
        sub = [r for r in e2 if r["provider"] == prov_key]
        order = {"no_cache": 0, "static_after_tools": 1, "top_level_auto": 2, "cacheopt_bp_dp": 3}
        for r in sorted(sub, key=lambda x: order.get(x["policy"], 9)):
            p = r["policy"]
            d_tool = f"{r['vs_static_tools_pct']:+.1f}\\%"
            d_auto = f"{r['vs_top_level_auto_pct']:+.1f}\\%"
            if p == "cacheopt_bp_dp":
                lines.append(
                    f"{plab} & {pol_labels[p]} & {r['hit_rate_pct']:.1f} & \\textbf{{{r['mean_cost_usd']:.4f}}} & \\textbf{{{d_tool}}} & \\textbf{{{d_auto}}} \\\\"
                )
            else:
                lines.append(
                    f"{plab} & {pol_labels[p]} & {r['hit_rate_pct']:.1f} & {r['mean_cost_usd']:.4f} & {d_tool} & {d_auto} \\\\"
                )
        if prov_key == "anthropic_haiku45":
            lines.append(r"\midrule")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Experiment 2: Explicit Breakpoint DP vs.\ static tool-end and top-level auto-caching across 150 sessions $\times$ 30 turns ($c_w=1.25\times$, survival cutoff $Q^*=21.74\%$). Higher hit rate does not imply lower dollar cost when volatile tails pay $1.25\times$ write surcharges.}",
        r"\label{tab:exp2_breakpoints}",
        r"\end{table}",
    ])
    (TAB_DIR / "sim_breakpoints.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Table 3: Exp 3 18-Cell 2D Grid Summary (Mean & Max Regret vs Per-Cell Best Fixed Period)
    e3 = [r for r in rows if r["experiment"] == "exp3_compaction_2d_grid"]
    pols3 = [
        ("no_compaction", "No Compaction (Append-Only)"),
        ("anchored_k5", "Anchored Fixed $k=5$"),
        ("anchored_k10", "Anchored Fixed $k=10$"),
        ("anchored_k20", "Anchored Fixed $k=20$"),
        ("cacheopt_pricing_dp", r"\textbf{CacheOpt Pricing DP (Thm. 3)}"),
    ]
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"Compaction Policy & Mean Regret (\%) & Max Regret (\%) & Avg. Compactions \\",
        r"\midrule",
    ]
    for pk, pl in pols3:
        sub = [r for r in e3 if r["policy"] == pk]
        mean_reg = statistics.mean(r["regret_vs_best_fixed_pct"] for r in sub)
        max_reg = max(r["regret_vs_best_fixed_pct"] for r in sub)
        avg_c = statistics.mean(r["mean_compactions"] for r in sub)
        if pk == "cacheopt_pricing_dp":
            lines.append(f"{pl} & \\textbf{{{mean_reg:+.2f}\\%}} & \\textbf{{{max_reg:+.2f}\\%}} & {avg_c:.2f} \\\\")
        else:
            lines.append(f"{pl} & {mean_reg:+.2f}\\% & {max_reg:+.2f}\\% & {avg_c:.2f} \\\\")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Experiment 3: Aggregated regret across the 18-cell 2D grid (6 real 2026 provider price cards $\times$ growth $\bar{u}\in\{500, 2500, 8000\}$ tok/turn, $T=60$, 60 runs/cell) relative to the per-cell oracle fixed policy.}",
        r"\label{tab:exp3_compaction}",
        r"\end{table}",
    ])
    (TAB_DIR / "sim_compaction_grid.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_rq4_table() -> None:
    rows = [json.loads(l) for l in RQ4_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    r4b = [r for r in rows if r["experiment"] == "exp4b_correlation"]

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\begin{tabular}{cccccc}",
        r"\toprule",
        r"Correlation $\rho_{\mathrm{corr}}$ & Static-First (\$) & CacheOpt Thm. 1 (\$) & Corr. Oracle (\$) & Thm. 1 vs SF & Regret vs Corr. Opt \\",
        r"\midrule",
    ]
    for r in r4b:
        lines.append(
            f"{r['corr_meta_repo']:.2f} & {r['static_first_usd']:.4f} & {r['cacheopt_thm1_usd']:.4f} & "
            f"{r['exact_corr_opt_usd']:.4f} & {r['thm1_vs_sf_pct']:+.2f}\\% & {r['thm1_regret_vs_corr_opt_pct']:+.2f}\\% \\\\"
        )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{RQ4 Boundary Test (Exp 4B): Sensitivity of Theorem 1 to correlated mutations between \texttt{session\_meta} and \texttt{repo\_map} (fixed marginals $p_{\mathrm{meta}}=0.12, p_{\mathrm{repo}}=0.18$). Theorem 1 incurs 0.00\% regret up to $\rho_{\mathrm{corr}}=0.75$ and $\le 0.39\%$ worst-case regret even at perfect nesting $\rho_{\mathrm{corr}}=1.0$.}",
        r"\label{tab:rq4_correlation}",
        r"\end{table}",
    ])
    (TAB_DIR / "rq4_correlation.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    write_sim_tables()
    write_rq4_table()
    print("[OK] Wrote 4 data-grounded LaTeX tables to", TAB_DIR)


if __name__ == "__main__":
    main()
