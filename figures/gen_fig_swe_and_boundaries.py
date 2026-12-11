#!/usr/bin/env python3
"""Generate publication-quality 3-panel Main-Venue Real SWE-smith Trace & Boundary Figure.

Reads 100% directly from:
- data/swe_trace_results.jsonl (100 real NeurIPS 2025 SWE-smith coding-agent trajectories)
- data/main_venue_ablations.jsonl (Exp 4D horizon-agnostic, Exp 4E Radix-Tree, Exp 4F Joint gap)

Outputs: figures/fig_swe_and_boundaries.{pdf,png}
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SWE_PATH = ROOT / "data" / "swe_trace_results.jsonl"
MV_PATH = ROOT / "data" / "main_venue_ablations.jsonl"
OUT_PDF = ROOT / "figures" / "fig_swe_and_boundaries.pdf"
OUT_PNG = ROOT / "figures" / "fig_swe_and_boundaries.png"


def main() -> None:
    swe_rows = [json.loads(l) for l in SWE_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    mv_rows = [json.loads(l) for l in MV_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.4,
        "axes.titlesize": 9.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.3,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 6.9,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.55))
    fig.subplots_adjust(left=0.055, right=0.985, top=0.73, bottom=0.17, wspace=0.28)

    # ---- Panel (a): 100 Real SWE-smith Trajectories Compaction Regret Across 6 Providers ----
    ax = axes[0]
    swe_cmp = [r for r in swe_rows if r["experiment"] == "swe_real_compaction"]
    prov_order = [
        ("deepseek_v41_flash", "DeepSeek\n50x"),
        ("anthropic_sonnet55", "Sonnet\n10x"),
        ("openai_gpt6_luna", "OpenAI\n10x"),
        ("alibaba_qwen38_flash", "Qwen\n9.4x"),
        ("zai_glm53_flash", "GLM\n5x"),
    ]
    idx_cmp = {(r["provider"], r["policy"]): r["regret_vs_best_fixed_pct"] for r in swe_cmp}
    pols = [
        ("anchored_k5", "Fixed k=5", "#DC2626"),
        ("anchored_k10", "Fixed k=10", "#D97706"),
        ("anchored_k20", "Fixed k=20", "#9CA3AF"),
        ("cacheopt_agnostic", "CacheOpt Agnostic (No T)", "#1D4ED8"),
        ("cacheopt_oracle_T", "CacheOpt Oracle-T", "#059669"),
    ]
    x = np.arange(len(prov_order))
    w = 0.16
    for pi, (pkey, plab, col) in enumerate(pols):
        vals = [idx_cmp[(pr, pkey)] for pr, _ in prov_order]
        off = (pi - 2) * w
        ax.bar(x + off, vals, width=w * 0.9, color=col, label=plab, edgecolor="white", linewidth=0.4)
        if pkey == "cacheopt_agnostic":
            for xi, v in enumerate(vals):
                ax.text(xi + off, max(v, 0) + 1.8, f"+{v:.1f}%", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color="#1E40AF")

    ax.axhline(0.0, color="#374151", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([pl for _, pl in prov_order], fontsize=7.4)
    ax.set_ylabel("Regret vs. Best Fixed Policy (%)")
    ax.set_ylim(-9, 80)
    ax.set_title("(a) 100 Real SWE-smith Traces (Unknown T)", pad=46)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=6.7)

    # ---- Panel (b): Exp 4E Radix-Tree Finite Cardinality Boundary ----
    ax = axes[1]
    r4e = [r for r in mv_rows if r["experiment"] == "exp4e_radix_cardinality"]
    cards = [r["small_block_cardinality"] for r in r4e]
    sf_usd = [r["static_first_usd"] for r in r4e]
    co_usd = [r["cacheopt_usd"] for r in r4e]
    deltas = [r["cacheopt_vs_sf_pct"] for r in r4e]

    xb = np.arange(len(cards))
    ax.plot(xb, sf_usd, marker="^", lw=1.9, ls="--", color="#D97706", label="Static-First (Radix Tree)")
    ax.plot(xb, co_usd, marker="o", lw=2.1, color="#1D4ED8", label="CacheOpt (Radix Tree)")
    ax.fill_between(xb, co_usd, sf_usd, color="#93C5FD", alpha=0.25)

    for xi in (0, 2, 5):
        tx = 0.22 if xi == 0 else xi
        ax.annotate(
            f"{deltas[xi]:.1f}%",
            xy=(xi, co_usd[xi]),
            xytext=(tx, co_usd[xi] - 0.075),
            ha="center",
            fontsize=7.2,
            fontweight="bold",
            color="#1E40AF",
        )
    ax.text(
        2.5,
        1.075,
        "Upstream small toggles fragment\ndownstream 18K repo KV cache",
        ha="center",
        va="center",
        fontsize=6.9,
        style="italic",
        color="#374151",
        bbox=dict(boxstyle="round,pad=0.25", fc="#F9FAFB", ec="#D1D5DB", lw=0.7),
    )

    ax.set_xticks(xb)
    ax.set_xticklabels([f"C={c}" for c in cards], fontsize=7.4)
    ax.set_xlabel("Small-Block State Cardinality C (RadixAttention)")
    ax.set_ylabel("Mean Episode Cost (USD, Sonnet 5.5)")
    ax.set_ylim(0.84, 1.32)
    ax.set_title("(b) Radix-Tree Multi-Branch Boundary (Exp 4E)", pad=46)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=1, frameon=False, fontsize=7.1)

    # ---- Panel (c): Exp 4F Joint (pi, B) Decoupling Gap (100 Random Instances) ----
    ax = axes[2]
    r4f = [r for r in mv_rows if r["experiment"] == "exp4f_joint_gap"]
    haiku = next(r for r in r4f if r["provider"] == "anthropic_haiku45")
    sonnet = next(r for r in r4f if r["provider"] == "anthropic_sonnet55")

    groups = ["Sonnet 5.5\n(L_min=1024)", "Haiku 4.5\n(L_min=4096)"]
    xc = np.arange(len(groups))
    w3 = 0.24

    sf_mean = [sonnet["static_first_mean_gap_pct"], haiku["static_first_mean_gap_pct"]]
    sf_max = [sonnet["static_first_max_gap_pct"], haiku["static_first_max_gap_pct"]]
    dec_mean = [sonnet["decoupled_mean_gap_pct"], haiku["decoupled_mean_gap_pct"]]
    dec_p95 = [sonnet["decoupled_p95_gap_pct"], haiku["decoupled_p95_gap_pct"]]

    b1 = ax.bar(xc - w3 * 0.65, sf_mean, width=w3, color="#D97706", label="Static-First + Exact DP (Mean)")
    b2 = ax.bar(xc + w3 * 0.65, dec_mean, width=w3, color="#1D4ED8", label="CacheOpt Decoupled (Mean)")
    # Overlay p95 markers for Decoupled & max markers for both cleanly
    ax.scatter(xc + w3 * 0.65, dec_p95, marker="D", s=34, color="#059669", zorder=5, label="CacheOpt Decoupled (p95)")

    for i in range(2):
        ax.text(xc[i] - w3 * 0.65, sf_mean[i] + 0.25, f"+{sf_mean[i]:.2f}%\n(max +{sf_max[i]:.1f}%)", ha="center", va="bottom", fontsize=6.6, color="#92400E", fontweight="bold")
        ax.text(xc[i] + w3 * 0.65, dec_p95[i] + 0.35, f"mean +{dec_mean[i]:.2f}%\np95 +{dec_p95[i]:.2f}%", ha="center", va="bottom", fontsize=6.6, color="#1E40AF", fontweight="bold")

    ax.set_xticks(xc)
    ax.set_xticklabels(groups, fontsize=7.8)
    ax.set_ylabel("Suboptimality Gap vs. Brute-Force Joint Opt (%)")
    ax.set_ylim(0, 8.8)
    ax.set_title("(c) Joint (pi, B) Decoupling Gap (Exp 4F, N=100)", pad=46)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=1, frameon=False, fontsize=6.7)

    fig.savefig(OUT_PDF, bbox_inches="tight")
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
    print(f"[OK] Saved {OUT_PDF} and {OUT_PNG}")


if __name__ == "__main__":
    main()
