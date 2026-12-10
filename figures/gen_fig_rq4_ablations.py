#!/usr/bin/env python3
"""Generate publication-quality 3-panel RQ4 Ablation & Boundary Figure from data/rq4_ablations.jsonl."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "rq4_ablations.jsonl"
OUT_PDF = ROOT / "figures" / "fig_rq4_ablations.pdf"
OUT_PNG = ROOT / "figures" / "fig_rq4_ablations.png"


def main() -> None:
    rows = [json.loads(l) for l in DATA_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    r4a = [r for r in rows if r["experiment"] == "exp4a_hysteresis"]
    r4b = [r for r in rows if r["experiment"] == "exp4b_correlation"]
    r4c = [r for r in rows if r["experiment"] == "exp4c_horizon"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.45))
    fig.subplots_adjust(left=0.055, right=0.985, top=0.73, bottom=0.16, wspace=0.30)

    # ---- Panel (a): Hysteresis Guard Trade-off (Reorders vs S0/S1 Cost) ----
    ax = axes[0]
    online_cfgs = [r for r in r4a if r["config"].startswith("online_")]
    sf_row = next(r for r in r4a if r["config"] == "static_first")
    or_row = next(r for r in r4a if r["config"] == "cacheopt_oracle")

    labels = ["h=0.0\n(No Guard)", "h=0.5", "h=1.0", "h=1.6\n(Default)", "h=3.0", "Inter-Sess\nOnly"]
    x = np.arange(len(online_cfgs))
    s0_vals = [r["s0_mean_usd"] for r in online_cfgs]
    s1_vals = [r["s1_mean_usd"] for r in online_cfgs]
    reorders = [r["avg_reorders_per_run"] for r in online_cfgs]

    ax.plot(x, s0_vals, marker="o", lw=1.9, color="#D97706", label="Cold-Start S0 ($)")
    ax.plot(x, s1_vals, marker="s", lw=2.0, color="#1D4ED8", label="Warm S1 ($)")
    ax.axhline(sf_row["s1_mean_usd"], ls="--", lw=1.1, color="#6B7280", label="Static-First S1")
    ax.axhline(or_row["s1_mean_usd"], ls=":", lw=1.2, color="#059669", label="Oracle S1")

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.bar(x, reorders, width=0.42, alpha=0.22, color="#DC2626", label="Mid-Sess Reorders")
    ax2.set_ylabel("Mid-Session Reorders / Run", color="#B91C1C", fontsize=8.0)
    ax2.tick_params(axis="y", labelcolor="#B91C1C", labelsize=7.5)
    ax2.set_ylim(0, 12.2)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.0)
    ax.set_ylabel("Mean Episode Cost (USD)")
    ax.set_ylim(0.54, 0.89)
    ax.set_title("(a) Reordering Hysteresis Guard Ablation", pad=46)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=6.9)

    # ---- Panel (b): Correlated Block Mutations (Breaking Independence) ----
    ax = axes[1]
    corrs = [r["corr_meta_repo"] for r in r4b]
    sf_b = [r["static_first_usd"] for r in r4b]
    thm1_b = [r["cacheopt_thm1_usd"] for r in r4b]
    opt_b = [r["exact_corr_opt_usd"] for r in r4b]
    regrets = [r["thm1_regret_vs_corr_opt_pct"] for r in r4b]

    ax.plot(corrs, sf_b, marker="^", lw=1.8, color="#6B7280", ls="--", label="Static-First")
    ax.plot(corrs, thm1_b, marker="o", lw=2.1, color="#1D4ED8", label="CacheOpt (Theorem 1)")
    ax.plot(corrs, opt_b, marker="x", lw=1.5, color="#059669", ls=":", label="Exact Correlated Opt")
    ax.fill_between(corrs, thm1_b, sf_b, where=[t <= s for t, s in zip(thm1_b, sf_b)], color="#93C5FD", alpha=0.25)

    ax.annotate(
        "0.00% regret\nup to corr=0.75",
        xy=(0.50, thm1_b[2]),
        xytext=(0.15, 0.707),
        arrowprops=dict(arrowstyle="->", color="#1E40AF", lw=1.0),
        fontsize=7.4,
        fontweight="bold",
        color="#1E40AF",
    )
    ax.annotate(
        f"Max regret\n+{regrets[-1]:.2f}% @ 1.0",
        xy=(1.0, thm1_b[-1]),
        xytext=(0.64, 0.758),
        arrowprops=dict(arrowstyle="->", color="#B91C1C", lw=1.0),
        fontsize=7.3,
        color="#B91C1C",
    )

    ax.set_xlabel(r"Mutation Correlation $\rho_{\mathrm{corr}}$ (session_meta $\rightarrow$ repo_map)")
    ax.set_ylabel("Mean Episode Cost (USD)")
    ax.set_ylim(0.70, 0.785)
    ax.set_title("(b) Robustness to Correlated Mutations", pad=46)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=7.0)

    # ---- Panel (c): Horizon Crossover T* Across Provider Discounts ----
    ax = axes[2]
    prov_styles = [
        ("deepseek_v41_flash", "DeepSeek (50x)", "#059669", "o"),
        ("anthropic_sonnet55", "Claude Sonnet (10x)", "#1D4ED8", "s"),
        ("zai_glm53_flash", "GLM-5.3 (5x)", "#D97706", "^"),
    ]
    for pkey, plabel, col, mk in prov_styles:
        sub = sorted([r for r in r4c if r["provider"] == pkey], key=lambda z: z["horizon_T"])
        Ts = [r["horizon_T"] for r in sub]
        co_pct = [r["cacheopt_vs_nocomp_pct"] for r in sub]
        k10_pct = [r["k10_vs_nocomp_pct"] for r in sub]
        ax.plot(Ts, co_pct, marker=mk, lw=2.0, color=col, label=f"CacheOpt: {plabel}")
        ax.plot(Ts, k10_pct, marker=mk, ms=3.5, lw=1.1, ls="--", alpha=0.55, color=col)

    ax.axhline(0.0, color="#111827", lw=0.9)
    ax.annotate(
        "Dashed = Fixed k=10\n(+14.8% overspend on DeepSeek)",
        xy=(15, 14.84),
        xytext=(24, 9.0),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=0.9),
        fontsize=6.9,
        color="#065F46",
    )
    ax.set_xlabel("Trajectory Horizon $T$ (turns, $\\bar{u}=2500$ tok/turn)")
    ax.set_ylabel("Cost Change vs No-Compaction (%)")
    ax.set_ylim(-75, 22)
    ax.set_title("(c) Horizon Crossover $T^*$ (Solid=CacheOpt)", pad=46)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=1, frameon=False, fontsize=6.9)

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, dpi=300)
    fig.savefig(OUT_PNG, dpi=220)
    plt.close(fig)
    print(f"[OK] Saved {OUT_PDF} and {OUT_PNG}")


if __name__ == "__main__":
    main()
