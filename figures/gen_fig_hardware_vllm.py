#!/usr/bin/env python3
"""Generate publication-quality 3-panel live vLLM hardware figure directly from data/results_vllm_full.jsonl."""

from __future__ import annotations

import json
import random
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "results_vllm_full.jsonl"
OUT_PDF = ROOT / "figures" / "fig_hardware_vllm.pdf"
OUT_PNG = ROOT / "figures" / "fig_hardware_vllm.png"


def paired_bootstrap_rel_delta_pct(
    base_vals: List[float],
    cand_vals: List[float],
    n_boot: int = 2000,
    seed: int = 42,
) -> Tuple[float, float, float]:
    n = min(len(base_vals), len(cand_vals))
    bm0 = statistics.mean(base_vals[:n])
    cm0 = statistics.mean(cand_vals[:n])
    obs = 100.0 * (cm0 - bm0) / max(1e-12, bm0)
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        idxs = [rng.randrange(n) for _ in range(n)]
        bm = sum(base_vals[i] for i in idxs) / n
        cm = sum(cand_vals[i] for i in idxs) / n
        boots.append(100.0 * (cm - bm) / max(1e-12, bm))
    boots.sort()
    return obs, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)]


def main() -> None:
    rows = [
        json.loads(l)
        for l in DATA_PATH.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    rows = [r for r in rows if r.get("error") is None]

    grouped: Dict[Tuple[str, str, str], List[dict]] = defaultdict(list)
    for r in rows:
        grouped[(r["model"], r["workload"], r["condition"])].append(r)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9.3,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.4,
        "xtick.labelsize": 7.7,
        "ytick.labelsize": 7.7,
        "legend.fontsize": 7.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.55))
    fig.subplots_adjust(left=0.055, right=0.985, top=0.73, bottom=0.15, wspace=0.28)

    # ---- Panel (a): Streaming TTFT (ms) across 2 Model Scales x 2 Workloads ----
    ax = axes[0]
    cells = [
        ("Qwen/Qwen2.5-3B-Instruct", "w1_coding", "3B\nW1 Coding"),
        ("Qwen/Qwen2.5-3B-Instruct", "w5_volatile_large", "3B\nW5 Vol. Large"),
        ("Qwen/Qwen2.5-7B-Instruct-AWQ", "w1_coding", "7B-AWQ\nW1 Coding"),
        ("Qwen/Qwen2.5-7B-Instruct-AWQ", "w5_volatile_large", "7B-AWQ\nW5 Vol. Large"),
    ]
    pol_specs = [
        ("naive_order", "Naive Order", "#9CA3AF"),
        ("size_desc", "Size-Desc", "#DC2626"),
        ("static_first", "Static-First", "#D97706"),
        ("cacheopt_online", "CacheOpt Online", "#1D4ED8"),
        ("cacheopt_oracle", "CacheOpt Oracle", "#059669"),
    ]

    x = np.arange(len(cells))
    width = 0.162
    for idx_p, (pkey, plab, color) in enumerate(pol_specs):
        vals = []
        hits = []
        for m, w, _ in cells:
            # Matched steady-state episodes (ep>=2, N=8) across all 5 policies for exact apples-to-apples bars
            recs = [r for r in grouped[(m, w, pkey)] if r["sample_id"] not in ("ep_0000", "ep_0001")]
            vals.append(statistics.mean(r["avg_ttft_ms"] for r in recs))
            hits.append(statistics.mean(r["cache_hit_rate_pct"] for r in recs))
        offset = (idx_p - 2) * width
        ax.bar(x + offset, vals, width=width * 0.90, color=color, label=plab, edgecolor="white", linewidth=0.4)
        # Annotate Size-Desc collapse on W5 and CacheOpt Online hit rates cleanly
        if pkey == "size_desc":
            for ci in (1, 3):
                ax.text(
                    x[ci] + offset,
                    vals[ci] + 120,
                    f"{hits[ci]:.0f}%",
                    ha="center",
                    va="bottom",
                    fontsize=6.6,
                    fontweight="bold",
                    color="#B91C1C",
                )
        if pkey == "cacheopt_online":
            for ci in (0, 1, 2, 3):
                ax.text(
                    x[ci] + offset + 0.03,
                    vals[ci] + 135,
                    f"{hits[ci]:.0f}%",
                    ha="center",
                    va="bottom",
                    fontsize=6.6,
                    fontweight="bold",
                    color="#1E40AF",
                )

    ax.set_xticks(x)
    ax.set_xticklabels([c[2] for c in cells], fontsize=7.5)
    ax.set_ylabel("Mean Streaming TTFT (ms)")
    ax.set_ylim(0, 5450)
    ax.set_title("(a) Steady-State TTFT & KV Hit % (ep>=2, Matched)", pad=46)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=6.9)

    # ---- Panel (b): Episode-by-Episode Online Convergence on 7B-AWQ ----
    ax = axes[1]
    m7 = "Qwen/Qwen2.5-7B-Instruct-AWQ"
    w5 = "w5_volatile_large"
    eps = list(range(10))

    def ep_series(model: str, wl: str, cond: str) -> List[float]:
        by_id = {int(r["sample_id"].split("_")[-1]): r["avg_ttft_ms"] for r in grouped[(model, wl, cond)]}
        return [by_id[e] for e in eps]

    sf_w5 = ep_series(m7, w5, "static_first")
    sd_w5 = ep_series(m7, w5, "size_desc")
    on_w5 = ep_series(m7, w5, "cacheopt_online")
    or_w5 = ep_series(m7, w5, "cacheopt_oracle")

    sf_w1 = ep_series(m7, "w1_coding", "static_first")
    on_w1 = ep_series(m7, "w1_coding", "cacheopt_online")

    rel = lambda c, b: [100.0 * (ci - bi) / bi for ci, bi in zip(c, b)]

    ax.axhline(0.0, color="#D97706", ls="--", lw=1.2, label="Static-First (0% baseline)")
    ax.plot(eps, rel(sd_w5, sf_w5), marker="^", ms=4.5, lw=1.6, color="#DC2626", ls="-.", label="Size-Desc (W5 collapse)")
    ax.plot(eps, rel(on_w5, sf_w5), marker="o", ms=4.8, lw=2.0, color="#1D4ED8", label="CacheOpt Online (W5)")
    ax.plot(eps, rel(or_w5, sf_w5), marker="x", ms=4.5, lw=1.3, color="#059669", ls=":", label="CacheOpt Oracle (W5)")
    ax.plot(eps, rel(on_w1, sf_w1), marker="s", ms=4.4, lw=1.8, color="#0284C7", ls="-", label="CacheOpt Online (W1)")

    ax.axvspan(-0.35, 1.4, color="#FEF3C7", alpha=0.45, zorder=0)
    ax.text(0.52, 41.5, "Cold\nstart", ha="center", va="top", fontsize=6.9, color="#92400E", fontweight="bold")
    ax.annotate(
        "Matches Oracle\nfrom ep 3+ (W5)\n& ep 2+ (W1)",
        xy=(4, rel(on_w5, sf_w5)[4]),
        xytext=(3.9, 6.2),
        arrowprops=dict(arrowstyle="->", color="#1E40AF", lw=1.0),
        fontsize=6.9,
        fontweight="bold",
        color="#1E40AF",
    )

    ax.set_xticks(eps)
    ax.set_xticklabels([f"ep{e}" for e in eps], fontsize=7.2)
    ax.set_xlabel("Sequential Episode Index (7B-AWQ)")
    ax.set_ylabel("Paired $\\Delta$TTFT vs. Static-First (%)")
    ax.set_ylim(-19, 45)
    ax.set_title("(b) Cross-Session Online Convergence (7B-AWQ)", pad=46)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=6.7)

    # ---- Panel (c): Paired 95% Bootstrap CI Forest Plot (Delta TTFT % vs Static-First) ----
    ax = axes[2]
    curr_y = 0.0
    group_centers = []
    row_specs = [
        ("size_desc", "Size-Desc (N=10)", "#DC2626", "^", False),
        ("cacheopt_online", "CacheOpt Online (ep>=2)", "#1D4ED8", "o", True),
        ("cacheopt_oracle", "CacheOpt Oracle (N=10)", "#059669", "s", False),
    ]

    legend_done = set()
    for m, w, label in reversed(cells):
        base_sf = {r["sample_id"]: r for r in grouped[(m, w, "static_first")]}
        g_ys = []
        for pkey, plab, color, marker, steady_only in reversed(row_specs):
            cand = {r["sample_id"]: r for r in grouped[(m, w, pkey)]}
            common = sorted(set(base_sf) & set(cand))
            if steady_only:
                common = [s for s in common if s not in ("ep_0000", "ep_0001")]
            obs, lo, hi = paired_bootstrap_rel_delta_pct(
                [base_sf[s]["avg_ttft_ms"] for s in common],
                [cand[s]["avg_ttft_ms"] for s in common],
            )
            lbl = plab if pkey not in legend_done else None
            legend_done.add(pkey)
            ax.errorbar(
                obs,
                curr_y,
                xerr=[[obs - lo], [hi - obs]],
                fmt=marker,
                color=color,
                ecolor=color,
                elinewidth=1.6,
                capsize=3.0,
                ms=5.0,
                label=lbl,
            )
            if obs >= 0:
                ax.text(hi + 1.0, curr_y, f"{obs:+.1f}%", va="center", ha="left", fontsize=6.8, color=color, fontweight="bold")
            else:
                ax.text(lo - 1.0, curr_y, f"{obs:+.1f}%", va="center", ha="right", fontsize=6.8, color=color, fontweight="bold")
            g_ys.append(curr_y)
            curr_y += 0.72
        group_centers.append((statistics.mean(g_ys), label))
        curr_y += 0.65

    ax.axvline(0.0, color="#374151", ls="--", lw=1.1)
    ax.axvspan(-21.0, 0.0, color="#ECFDF5", alpha=0.45, zorder=0)
    ax.axvspan(0.0, 40.0, color="#FEF2F2", alpha=0.35, zorder=0)
    ax.text(-10.5, curr_y - 0.15, "Faster than SF", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color="#065F46")
    ax.text(20.0, curr_y - 0.15, "Slower than SF", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color="#991B1B")
    ax.set_yticks([yc for yc, _ in group_centers])
    ax.set_yticklabels([yl for _, yl in group_centers], fontsize=7.4)
    ax.set_xlim(-21.0, 40.0)
    ax.set_ylim(-0.6, curr_y + 0.45)
    ax.set_xlabel("Paired $\\Delta$TTFT vs. Static-First (%) [95% CI]")
    ax.set_title("(c) Paired 95% Bootstrap CIs (All 4 Cells)", pad=46)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=6.7)

    fig.savefig(OUT_PDF, bbox_inches="tight")
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
    print(f"[OK] Saved {OUT_PDF} and {OUT_PNG}")


if __name__ == "__main__":
    main()
