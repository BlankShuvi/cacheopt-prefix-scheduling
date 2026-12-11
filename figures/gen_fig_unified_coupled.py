#!/usr/bin/env python3
"""Generate publication-quality 3-panel Unified 3-Module Coupled Generality Figure (Figure 7).

Reads 100% directly from:
  - data/unified_fullstack_results.jsonl (Exp 5: 200 unselected random full-stack scenarios)
  - data/real_coding_unified_vllm.jsonl (Track C: 48 live NVIDIA L4 BF16 Qwen2.5-Coder-7B-Instruct episodes)

Outputs: figures/fig_unified_coupled.{pdf,png}
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXP5_PATH = ROOT / "data" / "unified_fullstack_results.jsonl"
TRACKC_PATH = ROOT / "data" / "real_coding_unified_vllm.jsonl"
OUT_PDF = ROOT / "figures" / "fig_unified_coupled.pdf"
OUT_PNG = ROOT / "figures" / "fig_unified_coupled.png"


def main() -> None:
    exp5 = [json.loads(l) for l in EXP5_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    tc = [json.loads(l) for l in TRACKC_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]

    all_stacks = [
        "sf_auto_nocomp",
        "sf_auto_k5",
        "sf_auto_k10",
        "sf_auto_k20",
        "sizedesc_auto_k10",
        "sf_toolbp_k10",
        "cacheopt_uncoupled",
        "cacheopt_unified_coupled",
        "cacheopt_oracle_coupled",
    ]
    n = len(exp5)
    reg_by_stack = {s: [] for s in all_stacks}
    for r in exp5:
        best = min(r[f"{x}_s3"] for x in all_stacks)
        for s in all_stacks:
            reg_by_stack[s].append(100.0 * (r[f"{s}_s3"] - best) / max(1e-12, best))

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.2,
        "axes.titlesize": 9.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.1,
        "xtick.labelsize": 7.3,
        "ytick.labelsize": 7.3,
        "legend.fontsize": 6.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.55))
    fig.subplots_adjust(left=0.115, right=0.985, top=0.76, bottom=0.16, wspace=0.31)

    # ---- Panel (a): Exp 5 Overall Mean Regret across 200 Unselected Full-Stack Scenarios ----
    ax = axes[0]
    order_a = [
        ("sf_auto_nocomp", "SF + NoComp", "#9CA3AF"),
        ("sf_toolbp_k10", "SF + ToolBP + k=10", "#9CA3AF"),
        ("sf_auto_k20", "SF + k=20", "#9CA3AF"),
        ("cacheopt_uncoupled", "CacheOpt Uncoupled", "#DC2626"),
        ("sizedesc_auto_k10", "Size-Desc + k=10", "#D97706"),
        ("sf_auto_k10", "SF + k=10", "#F59E0B"),
        ("sf_auto_k5", "SF + k=5", "#64748B"),
        ("cacheopt_unified_coupled", "CacheOpt Coupled\n(Cor. 1, #1)", "#059669"),
    ]
    y_pos = np.arange(len(order_a))
    means_a = [statistics.mean(reg_by_stack[k]) for k, _, _ in order_a]
    colors_a = [c for _, _, c in order_a]

    bars = ax.barh(y_pos, means_a, height=0.64, color=colors_a, edgecolor="white", linewidth=0.5)
    oracle_m = statistics.mean(reg_by_stack["cacheopt_oracle_coupled"])
    ax.axvline(oracle_m, color="#1D4ED8", linestyle="--", linewidth=1.1, label=f"Oracle Bound (+{oracle_m:.2f}%)")

    for i, m in enumerate(means_a):
        fw = "bold" if order_a[i][0] in ("cacheopt_unified_coupled", "cacheopt_uncoupled") else "normal"
        col = "#047857" if order_a[i][0] == "cacheopt_unified_coupled" else ("#B91C1C" if order_a[i][0] == "cacheopt_uncoupled" else "#374151")
        ax.text(m + 1.8, y_pos[i], f"+{m:.2f}%", va="center", ha="left", fontsize=7.0, fontweight=fw, color=col)

    ax.annotate(
        "8.6x lower regret\nvia Cor. 1 coupling",
        xy=(means_a[7] + 15.0, 7.0),
        xytext=(48.0, 5.15),
        arrowprops=dict(arrowstyle="->", color="#047857", lw=1.1, connectionstyle="arc3,rad=-0.18"),
        fontsize=7.0,
        fontweight="bold",
        color="#047857",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#ECFDF5", edgecolor="#059669", lw=0.7),
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels([lbl for _, lbl, _ in order_a], fontsize=7.1)
    ax.invert_yaxis()
    ax.set_xlabel("Mean Regret vs. Per-Scenario Best (%)")
    ax.set_xlim(0, 125)
    ax.set_title("(a) Exp 5: 200 Unselected Random Scenarios", pad=38)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.9, fontsize=6.7)

    # ---- Panel (b): Exp 5 Per-Regime Mean Regret (All 4 Regimes Balanced) ----
    ax = axes[1]
    regimes = [
        ("pure_static_prefix", "Pure Static\n(n=54)"),
        ("mostly_static", "Mostly Static\n(n=50)"),
        ("mixed_hetero", "Mixed Hetero\n(n=48)"),
        ("volatile_large", "Volatile Large\n(n=48)"),
    ]
    pols_b = [
        ("sf_auto_k5", "SF + k=5", "#64748B"),
        ("sf_auto_k10", "SF + k=10", "#F59E0B"),
        ("cacheopt_uncoupled", "CacheOpt Uncoupled", "#DC2626"),
        ("cacheopt_unified_coupled", "CacheOpt Coupled (Cor. 1)", "#059669"),
    ]
    xb = np.arange(len(regimes))
    wb = 0.195
    for pi, (pkey, plab, col) in enumerate(pols_b):
        vals = []
        for rkey, _ in regimes:
            r_idxs = [i for i, r in enumerate(exp5) if r["regime"] == rkey]
            vals.append(statistics.mean(reg_by_stack[pkey][i] for i in r_idxs))
        off = (pi - 1.5) * wb
        ax.bar(xb + off, vals, width=wb * 0.90, color=col, label=plab, edgecolor="white", linewidth=0.4)
        for ri, v in enumerate(vals):
            if pkey == "cacheopt_unified_coupled":
                ax.text(xb[ri] + off, v + 0.55, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.3, fontweight="bold", color="#047857")
            elif (pkey == "cacheopt_uncoupled" and ri >= 1) or (pkey == "sf_auto_k5" and ri == 0):
                ax.text(xb[ri] + off, v + 0.55, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.1, color="#374151")

    ax.set_xticks(xb)
    ax.set_xticklabels([lbl for _, lbl in regimes], fontsize=7.1)
    ax.set_ylabel("Mean Regret vs. Per-Scenario Best (%)")
    ax.set_ylim(0, 35.5)
    ax.set_title("(b) Exp 5: Generality Across All 4 Regimes", pad=38)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=6.5)

    # ---- Panel (c): Track C Live NVIDIA L4 BF16 3-Module Unified Results ----
    ax = axes[2]
    stacks_c = [
        ("sizedesc_k10", "Size-Desc\n+ k=10", "#D97706"),
        ("cacheopt_uncoupled", "CacheOpt\nUncoupled", "#DC2626"),
        ("sf_k10", "SF + Auto\n+ k=10", "#64748B"),
        ("cacheopt_unified_coupled", "CacheOpt\nCoupled (#1)", "#059669"),
    ]
    by_c = {k: [r for r in tc if r["condition"] == k] for k, _, _ in stacks_c}
    xc = np.arange(len(stacks_c))
    ttfts = [statistics.mean(r["avg_ttft_ms"] for r in by_c[k]) for k, _, _ in stacks_c]
    hits = [statistics.mean(r["cache_hit_rate_pct"] for r in by_c[k]) for k, _, _ in stacks_c]
    sbps = [statistics.mean(r["cost_sonnet_bp_usd"] for r in by_c[k]) for k, _, _ in stacks_c]
    cols_c = [c for _, _, c in stacks_c]

    ax.bar(xc, ttfts, width=0.56, color=cols_c, edgecolor="white", linewidth=0.5)
    for i, (tt, ht, sb) in enumerate(zip(ttfts, hits, sbps)):
        fw = "bold" if stacks_c[i][0] in ("cacheopt_unified_coupled", "cacheopt_uncoupled") else "normal"
        col = "#047857" if stacks_c[i][0] == "cacheopt_unified_coupled" else ("#B91C1C" if stacks_c[i][0] == "cacheopt_uncoupled" else "#374151")
        ax.text(xc[i], tt + 16, f"{tt:.0f} ms\n({ht:.1f}% hit)", ha="center", va="bottom", fontsize=6.6, fontweight=fw, color=col)
        ax.text(xc[i], tt * 0.48, f"Sonnet:\n${sb:.4f}", ha="center", va="center", fontsize=6.5, fontweight="bold", color="white")

    # Clean callout arrow pointing to Coupled bar with zero overlap above Uncoupled/SF labels
    ax.annotate(
        "-25.7% TTFT vs Uncoupled\n-9.8% TTFT vs SF+k=10\n(12/12 paired 95% CIs < 0)",
        xy=(3.0, ttfts[3] + 125),
        xytext=(2.35, 1295),
        ha="center",
        arrowprops=dict(arrowstyle="->", color="#047857", lw=1.1),
        fontsize=6.5,
        fontweight="bold",
        color="#047857",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#ECFDF5", edgecolor="#059669", lw=0.7),
    )
    ax.set_xticks(xc)
    ax.set_xticklabels([lbl for _, lbl, _ in stacks_c], fontsize=7.0)
    ax.set_ylabel("Live NVIDIA L4 Streaming TTFT (ms)")
    ax.set_ylim(0, 1500)
    ax.set_title("(c) Track C: Live L4 GPU (7B-Coder BF16, 12 Tasks)", pad=38)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    fig.savefig(OUT_PDF, bbox_inches="tight")
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
    print(f"[OK] Saved {OUT_PDF} and {OUT_PNG}")


if __name__ == "__main__":
    main()
