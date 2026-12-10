#!/usr/bin/env python3
"""Generate publication-quality 3-panel simulation overview figure directly from data/sim_suite_results.jsonl."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "legend.fontsize": 7.4,
    "legend.frameon": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.16,
    "grid.linestyle": "-",
})

OUR_COLOR = "#E76F51"      # Coral accent (CacheOpt)
ONLINE_COLOR = "#F4A261"   # Sandy orange (CacheOpt-Online)
TEAL = "#2A9D8F"
DEEP_TEAL = "#264653"
GRAY = "#90A4AE"


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    data_path = root / "data" / "sim_suite_results.jsonl"
    recs = [json.loads(line) for line in data_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.65))

    # --- Panel A: Exp 1 Dynamic Block Ordering (Cost % vs Static-First) ---
    ax = axes[0]
    exp1 = [r for r in recs if r["experiment"] == "exp1_ordering_stress"]
    workloads = ["W1_coding_dynamic", "W5_volatile_large_dom", "W6_mixed_extreme_hetero"]
    w_labels = ["W1\nCoding", "W5\nVolatile DOM", "W6\nMixed"]
    pols = ["size_desc", "cacheopt_online_s5", "cacheopt_oracle"]
    p_labels = ["Size-Desc", "CacheOpt-Online", "CacheOpt-Oracle"]
    p_colors = [DEEP_TEAL, ONLINE_COLOR, OUR_COLOR]

    lookup1 = {(r["workload"], r["policy"]): r["vs_static_first_pct"] for r in exp1}
    x = np.arange(len(workloads))
    width = 0.27
    ax.axhline(0.0, color="#444444", linewidth=0.9, linestyle="--", zorder=2)
    for i, (pol, lbl, col) in enumerate(zip(pols, p_labels, p_colors)):
        vals = [lookup1[(w, pol)] for w in workloads]
        bars = ax.bar(
            x + (i - 1) * width, vals, width * 0.88,
            label=lbl, color=col, edgecolor="white", linewidth=0.5, zorder=3
        )
        for b, v in zip(bars, vals):
            va = "bottom" if v >= 0 else "top"
            offset = 1.2 if v >= 0 else -1.4
            ax.text(
                b.get_x() + b.get_width() / 2, v + offset, f"{v:+.1f}",
                ha="center", va=va, fontsize=6.6, color="#222"
            )

    ax.set_xticks(x)
    ax.set_xticklabels(w_labels)
    ax.set_ylabel("Billed Cost vs. Static-First (%)")
    ax.set_title("(a) Dynamic Block Ordering", pad=22)
    ax.set_ylim(-24, 44)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), ncol=3, handlelength=1.1, columnspacing=0.8)

    # --- Panel B: Exp 2 Explicit Breakpoint DP (Anthropic Haiku & Sonnet) ---
    ax = axes[1]
    exp2 = [r for r in recs if r["experiment"] == "exp2_breakpoint_dp"]
    provs = ["anthropic_haiku45", "anthropic_sonnet55"]
    prov_lbls = ["Claude Haiku 4.5\n($L_{\\min}=4096$)", "Claude Sonnet 5.5\n($L_{\\min}=1024$)"]
    bp_pols = ["static_after_tools", "top_level_auto", "cacheopt_bp_dp"]
    bp_lbls = ["Tools BP", "Top-Level Auto", "CacheOpt BP-DP"]
    bp_cols = [GRAY, TEAL, OUR_COLOR]

    lookup2 = {(r["provider"], r["policy"]): r["mean_cost_usd"] for r in exp2}
    x2 = np.arange(len(provs))
    width2 = 0.25
    for i, (pol, lbl, col) in enumerate(zip(bp_pols, bp_lbls, bp_cols)):
        vals = [100.0 * lookup2[(p, pol)] / lookup2[(p, "static_after_tools")] for p in provs]
        bars = ax.bar(
            x2 + (i - 1) * width2, vals, width2 * 0.88,
            label=lbl, color=col, edgecolor="white", linewidth=0.5, zorder=3
        )
        for b, v in zip(bars, vals):
            ax.text(
                b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}%",
                ha="center", va="bottom", fontsize=7.0, color="#222"
            )

    ax.set_xticks(x2)
    ax.set_xticklabels(prov_lbls)
    ax.set_ylabel("Relative Cost (% of Tools BP)")
    ax.set_title("(b) Explicit Breakpoint DP", pad=22)
    ax.set_ylim(0, 118)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), ncol=3, handlelength=1.1, columnspacing=0.8)

    # --- Panel C: Exp 3 2D Compaction Grid Worst-Case vs Mean Regret ---
    ax = axes[2]
    exp3 = [r for r in recs if r["experiment"] == "exp3_compaction_2d_grid"]
    comp_pols = ["no_compaction", "anchored_k5", "anchored_k20", "anchored_k10", "cacheopt_pricing_dp"]
    comp_lbls = ["No Comp.", "Fixed k=5", "Fixed k=20", "Fixed k=10", "CacheOpt DP"]
    by_pol = defaultdict(list)
    for r in exp3:
        by_pol[r["policy"]].append(r["regret_vs_best_fixed_pct"])

    max_regs = [max(by_pol[p]) for p in comp_pols]
    mean_regs = [sum(by_pol[p]) / len(by_pol[p]) for p in comp_pols]
    y = np.arange(len(comp_pols))
    bar_cols = [GRAY, GRAY, GRAY, TEAL, OUR_COLOR]

    bars = ax.barh(y, max_regs, color=bar_cols, height=0.55, edgecolor="white", linewidth=0.5, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels(comp_lbls)
    ax.invert_yaxis()
    ax.set_xlabel("Worst-Case Regret Across 18 Cells (%)")
    ax.set_title("(c) Pricing-Aware Compaction", pad=22)
    ax.set_xlim(0, 365)
    for bar, mx, mn in zip(bars, max_regs, mean_regs):
        ax.text(
            mx + 6.0,
            bar.get_y() + bar.get_height() / 2,
            f"max {mx:+.1f}% (avg {mn:+.1f}%)",
            va="center",
            fontsize=6.9,
            color="#222",
        )

    fig.tight_layout(w_pad=2.2)
    out_pdf = root / "figures" / "fig_sim_overview.pdf"
    out_png = root / "figures" / "fig_sim_overview.png"
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf)
    fig.savefig(out_png, dpi=300)
    print(f"[OK] Saved {out_pdf} and {out_png}")


if __name__ == "__main__":
    main()
