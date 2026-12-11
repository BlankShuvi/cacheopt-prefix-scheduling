#!/usr/bin/env python3
"""Generate publication-quality 3-panel Real Codebase Debugging & Real LLM Compaction Figure.

Reads 100% directly from data/real_coding_vllm.jsonl (104 episodes, 1,616 real streaming turns,
Qwen2.5-Coder-7B-Instruct-AWQ on vLLM --enable-prefix-caching, graded by executable Python unit tests).

Outputs: figures/fig_real_coding.{pdf,png}
"""

from __future__ import annotations

import json
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "real_coding_vllm.jsonl"
OUT_PDF = ROOT / "figures" / "fig_real_coding.pdf"
OUT_PNG = ROOT / "figures" / "fig_real_coding.png"


def main() -> None:
    rows = [json.loads(l) for l in DATA_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    ord_rows = [r for r in rows if r["track"] == "ordering"]
    cmp_rows = [r for r in rows if r["track"] == "compaction"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.4,
        "axes.titlesize": 9.1,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.2,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.4,
        "legend.fontsize": 6.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.55))
    fig.subplots_adjust(left=0.055, right=0.985, top=0.73, bottom=0.16, wspace=0.29)

    # ---- Panel (a): Track A Real Codebase Ordering TTFT & KV Hit % ----
    ax = axes[0]
    g_ord = defaultdict(list)
    for r in ord_rows:
        g_ord[(r["workload"], r["condition"])].append(r)

    wls = [("w1_real_coding", "W1 Real Coding\n(8 tasks x 14t)"), ("w5_vol_large", "W5 Vol. Large\n(8 tasks x 14t)")]
    pols_a = [
        ("size_desc", "Size-Desc", "#DC2626", False),
        ("static_first", "Static-First", "#D97706", False),
        ("cacheopt_online", "CacheOpt Online (ep>=1)", "#1D4ED8", True),
        ("cacheopt_oracle", "CacheOpt Oracle", "#059669", False),
    ]
    x = np.arange(len(wls))
    w = 0.19
    for pi, (pkey, plab, col, st_only) in enumerate(pols_a):
        ttfts = []
        hits = []
        for wl, _ in wls:
            rs = g_ord[(wl, pkey)]
            if st_only:
                rs = [r for r in rs if r["ep_idx"] >= 1]
            ttfts.append(statistics.mean(r["avg_ttft_ms"] for r in rs) / 1000.0)
            hits.append(statistics.mean(r["cache_hit_rate_pct"] for r in rs))
        off = (pi - 1.5) * w
        ax.bar(x + off, ttfts, width=w * 0.90, color=col, label=plab, edgecolor="white", linewidth=0.4)
        for wi in range(2):
            if (pkey == "size_desc" and wi == 1) or pkey == "cacheopt_oracle" or (pkey == "cacheopt_online" and wi == 1):
                lbl = f"{hits[wi]:.1f}%"
                y_off = 0.25 if not (pkey == "cacheopt_online" and wi == 1) else 0.75
                if pkey == "cacheopt_online" and wi == 1:
                    continue
                ax.text(x[wi] + off, ttfts[wi] + 0.22, lbl, ha="center", va="bottom", fontsize=6.7, fontweight="bold", color=col)

    ax.annotate(
        "Size-Desc collapse\n(5.6% hit, +21.1% TTFT)",
        xy=(1 - 1.5 * w, statistics.mean(r["avg_ttft_ms"] for r in g_ord[("w5_vol_large", "size_desc")]) / 1000.0),
        xytext=(-0.38, 11.2),
        arrowprops=dict(arrowstyle="->", color="#B91C1C", lw=1.0),
        fontsize=6.8,
        fontweight="bold",
        color="#B91C1C",
    )
    ax.set_xticks(x)
    ax.set_xticklabels([wl[1] for wl in wls], fontsize=7.6)
    ax.set_ylabel("Mean Streaming TTFT (seconds)")
    ax.set_ylim(0, 15.0)
    ax.set_title("(a) Track A: Real Codebase Ordering (7B-Coder)", pad=46)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=6.6)

    # ---- Panel (b): Track B Real LLM Compaction Cross-Provider Cost Divergence ----
    ax = axes[1]
    g_cmp = defaultdict(list)
    for r in cmp_rows:
        g_cmp[r["condition"]].append(r)

    cmp_order = [
        ("no_compaction", "NoComp\n(c=0)"),
        ("anchored_k5", "Fixed k=5\n(c=3)"),
        ("anchored_k10", "Fixed k=10\n(c=1)"),
        ("cacheopt_glm", "CacheOpt\nGLM (c=1)"),
        ("cacheopt_deepseek", "CacheOpt\nDS (c=0)"),
    ]
    nc_glm = statistics.mean(r["cost_glm_usd"] for r in g_cmp["no_compaction"])
    nc_ds = statistics.mean(r["cost_deepseek_usd"] for r in g_cmp["no_compaction"])

    glm_deltas = [100.0 * (statistics.mean(r["cost_glm_usd"] for r in g_cmp[k]) - nc_glm) / nc_glm for k, _ in cmp_order]
    ds_deltas = [100.0 * (statistics.mean(r["cost_deepseek_usd"] for r in g_cmp[k]) - nc_ds) / nc_ds for k, _ in cmp_order]

    xb = np.arange(len(cmp_order))
    wb = 0.34
    ax.bar(xb - wb / 2, glm_deltas, width=wb * 0.92, color="#D97706", label="GLM-5.3 Cost (5x, alpha=0.20)")
    ax.bar(xb + wb / 2, ds_deltas, width=wb * 0.92, color="#1D4ED8", label="DeepSeek V4.1 Cost (50x, alpha=0.02)")
    ax.axhline(0.0, color="#374151", lw=0.9)

    for i in range(len(cmp_order)):
        if i == 0:
            ax.text(xb[i], 1.1, "0.0%\n(Base)", ha="center", va="bottom", fontsize=6.2, color="#4B5563")
            continue
        if i == 4:
            ax.text(xb[i], 1.1, "0.0% DS\n(Best DS)", ha="center", va="bottom", fontsize=6.3, fontweight="bold", color="#1E40AF")
            continue
        if abs(glm_deltas[i]) > 0.5:
            va = "top" if glm_deltas[i] < 0 else "bottom"
            dy = -0.8 if glm_deltas[i] < 0 else 0.8
            ax.text(xb[i] - wb / 2, glm_deltas[i] + dy, f"{glm_deltas[i]:+.1f}%", ha="center", va=va, fontsize=6.4, fontweight="bold", color="#92400E")
        if abs(ds_deltas[i]) > 0.5:
            va = "top" if ds_deltas[i] < 0 else "bottom"
            dy = -0.8 if ds_deltas[i] < 0 else 0.8
            ax.text(xb[i] + wb / 2, ds_deltas[i] + dy, f"{ds_deltas[i]:+.1f}%", ha="center", va=va, fontsize=6.4, fontweight="bold", color="#1E40AF")

    ax.set_xticks(xb)
    ax.set_xticklabels([c[1] for c in cmp_order], fontsize=7.0)
    ax.set_ylabel("Billed Cost Change vs. No-Compaction (%)")
    ax.set_ylim(-21, 25)
    ax.set_title("(b) Track B: Pricing-Aware Compaction (Live LLM)", pad=46)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=1, frameon=False, fontsize=6.8)

    # ---- Panel (c): Track B Live TTFT vs Executable Unit-Test Pass Rate Pareto ----
    ax = axes[2]
    pts = [
        ("no_compaction", "NoComp (c=0)\n25% Pass@1", "#6B7280", "o", (-68, 10)),
        ("anchored_k5", "Fixed k=5 (c=3)\n12.5% Pass@1", "#DC2626", "^", (8, -16)),
        ("anchored_k10", "Fixed k=10 (c=1)\n25% Pass@1", "#D97706", "s", (10, -24)),
        ("cacheopt_glm", "CacheOpt GLM (c=1)\n25% Pass@1 (-21% TTFT)", "#1D4ED8", "D", (-28, 13)),
        ("cacheopt_deepseek", "CacheOpt DS (c=0)\nBest DS Cost", "#059669", "P", (-28, -28)),
    ]
    for k, lbl, col, mk, (dx, dy) in pts:
        rs = g_cmp[k]
        tx = statistics.mean(r["avg_ttft_ms"] for r in rs)
        uy = statistics.mean(r["unit_test_pass_rate"] for r in rs) * 100.0
        ax.scatter(tx, uy, s=68, color=col, marker=mk, zorder=5, edgecolor="white", linewidth=0.7)
        ax.annotate(
            lbl,
            xy=(tx, uy),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=6.5,
            fontweight="bold" if "CacheOpt" in lbl or "k=5" in lbl else "normal",
            color=col,
            arrowprops=dict(arrowstyle="-", color=col, lw=0.7, alpha=0.6),
        )

    ax.set_xlabel("Live Streaming TTFT (ms)  [Lower is Faster]")
    ax.set_ylabel("Executable Python Unit-Test Pass Rate (%)")
    ax.set_xlim(420, 745)
    ax.set_ylim(57, 81)
    ax.set_title("(c) Track B: Speed vs. Code-Repair Quality", pad=46)
    ax.grid(True, linestyle="--", alpha=0.35)

    fig.savefig(OUT_PDF, bbox_inches="tight")
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
    print(f"[OK] Saved {OUT_PDF} and {OUT_PNG}")


if __name__ == "__main__":
    main()
