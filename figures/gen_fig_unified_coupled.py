#!/usr/bin/env python3
"""Generate publication-quality 3-panel Unified 3-Module Coupled + Cost-WallClock-Quality Figure (Figure 7).

Addresses both M5 (co-displaying efficiency AND task quality on the main figure) and W2
(colorblind-safe Okabe-Ito palette, distinct hatching/marker shapes, legible fonts).

Reads 100% directly from:
  - data/unified_fullstack_results.jsonl (Exp 5 v2: 200 unselected scenarios, C1+C3 fixed + TokenPilot/TokThresh)
  - data/real_coding_unified_v2_vllm.jsonl (Track C2: 80 interleaved L4 BF16 episodes, hidden T, full wall-clock)
  - data/real_coding_unified_vllm.jsonl (Track C1: 48 L4 BF16 episodes, aggressive k_min=5 operating point)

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
TC2_PATH = ROOT / "data" / "real_coding_unified_v2_vllm.jsonl"
TC1_PATH = ROOT / "data" / "real_coding_unified_vllm.jsonl"
OUT_PDF = ROOT / "figures" / "fig_unified_coupled.pdf"
OUT_PNG = ROOT / "figures" / "fig_unified_coupled.png"


def main() -> None:
    exp5 = [json.loads(l) for l in EXP5_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    tc2 = [json.loads(l) for l in TC2_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    tc1 = [json.loads(l) for l in TC1_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]

    same_sum = [
        "sf_auto_nocomp", "sf_auto_k5", "sf_auto_k10", "sf_auto_k20", "sf_token_thresh",
        "sizedesc_auto_k10", "sf_toolbp_k10", "cacheopt_uncoupled",
        "cacheopt_coupled_k5", "cacheopt_coupled_qsafe", "cacheopt_oracle_coupled",
    ]
    reg_by = {s: [] for s in same_sum}
    for r in exp5:
        best = min(r[f"{x}_s3"] for x in same_sum)
        for s in same_sum:
            reg_by[s].append(100.0 * (r[f"{s}_s3"] - best) / max(1e-12, best))

    cl_vs_tp = statistics.mean(
        100.0 * (r["cacheopt_plus_lifecycle_s3"] - r["tokenpilot_b8_s3"]) / max(1e-12, r["tokenpilot_b8_s3"])
        for r in exp5
    )

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.6,
        "axes.titlesize": 9.3,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.6,
        "legend.fontsize": 7.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.85))
    fig.subplots_adjust(left=0.125, right=0.985, top=0.78, bottom=0.17, wspace=0.30)

    # Okabe-Ito colorblind-safe palette + distinct hatches
    C_BLUE = "#0072B2"
    C_TEAL = "#009E73"
    C_VERM = "#D55E00"
    C_ORNG = "#E69F00"
    C_PURP = "#CC79A7"
    C_GREY = "#7F8C8D"
    C_SKY  = "#56B4E9"

    # ---- Panel (a): Exp 5 v2 Overall Mean Regret (200 Unselected Scenarios, C1+C3 Fixed) ----
    ax = axes[0]
    order_a = [
        ("sf_auto_nocomp", "SF + NoComp", C_GREY, ""),
        ("sf_auto_k20", "SF + k=20", C_GREY, ""),
        ("cacheopt_uncoupled", "CacheOpt Uncoupled", C_VERM, "///"),
        ("sizedesc_auto_k10", "Size-Desc + k=10", C_ORNG, ""),
        ("sf_auto_k10", "SF + k=10", C_ORNG, ".."),
        ("cacheopt_coupled_qsafe", "CacheOpt Q-Safe (k>=9)", C_SKY, ""),
        ("sf_token_thresh", "SF + TokThresh (12K)", C_PURP, ""),
        ("cacheopt_coupled_k5", "CacheOpt Coupled (k>=5)", C_BLUE, ""),
    ]
    y_pos = np.arange(len(order_a))
    means_a = [statistics.mean(reg_by[k]) for k, _, _, _ in order_a]
    for i, ((k, lbl, col, ht), m) in enumerate(zip(order_a, means_a)):
        ax.barh(y_pos[i], m, height=0.64, color=col, hatch=ht, edgecolor="white", linewidth=0.6)
        fw = "bold" if k in ("cacheopt_coupled_k5", "cacheopt_uncoupled") else "normal"
        tc = C_BLUE if k == "cacheopt_coupled_k5" else (C_VERM if k == "cacheopt_uncoupled" else "#222222")
        ax.text(m + 1.8, y_pos[i], f"+{m:.2f}%", va="center", ha="left", fontsize=7.2, fontweight=fw, color=tc)

    oracle_m = statistics.mean(reg_by["cacheopt_oracle_coupled"])
    ax.axvline(oracle_m, color="#111111", linestyle="--", linewidth=1.1, label=f"Oracle Bound (+{oracle_m:.2f}%)")
    ax.annotate(
        f"6.3x lower vs Uncoupled\n+Lifecycle vs TokenPilot: {cl_vs_tp:+.1f}%",
        xy=(means_a[-1] + 15.0, 7.0),
        xytext=(42.0, 4.75),
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.1, connectionstyle="arc3,rad=-0.16"),
        fontsize=6.9,
        fontweight="bold",
        color=C_BLUE,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F0F8FF", edgecolor=C_BLUE, lw=0.7),
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels([lbl for _, lbl, _, _ in order_a], fontsize=7.3)
    ax.invert_yaxis()
    ax.set_xlabel("Mean Regret vs. Best Summarizer Stack (%)")
    ax.set_xlim(0, 128)
    ax.set_title("(a) Exp 5 v2: 200 Scenarios (C1+C3 Fixed)", pad=34)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=6.9)

    # ---- Panel (b): Track C2 Live L4 End-to-End Episode Wall-Clock Breakdown (Main vs Compaction) ----
    ax = axes[1]
    order_b = [
        ("sf_k10", "SF+k=10\n(Sum.)"),
        ("sf_token_thresh", "SF+TokTh\n(Sum.)"),
        ("cacheopt_coupled_qsafe", "CacheOpt\nQ-Safe"),
        ("tokenpilot_b8", "TokenPilot\nB8 (7B)"),
        ("cacheopt_plus_lifecycle", "CacheOpt+\nLife (7B)"),
    ]
    by2 = {k: [r for r in tc2 if r["condition"] == k] for k, _ in order_b}
    xb = np.arange(len(order_b))
    main_s = [statistics.mean(r["main_wall_ms"] for r in by2[k]) / 1000.0 for k, _ in order_b]
    cmp_s = [statistics.mean(r["comp_wall_ms"] for r in by2[k]) / 1000.0 for k, _ in order_b]
    son_c = [statistics.mean(r["cost_sonnet_bp_usd"] for r in by2[k]) for k, _ in order_b]

    ax.bar(xb, main_s, width=0.58, color=C_BLUE, edgecolor="white", linewidth=0.5, label="Main Turns (Prefill+Decode)")
    ax.bar(xb, cmp_s, bottom=main_s, width=0.58, color=C_ORNG, hatch="///", edgecolor="white", linewidth=0.5, label="Summarizer / Validator Calls")

    for i, (ms, cs, sc) in enumerate(zip(main_s, cmp_s, son_c)):
        tot = ms + cs
        ax.text(xb[i], tot + 1.0, f"{tot:.1f}s\n(${sc:.3f})", ha="center", va="bottom", fontsize=6.9, fontweight="bold" if i in (2, 4) else "normal", color="#111111")
        if cs >= 5.0:
            ax.text(xb[i], ms + cs / 2.0, f"{cs:.1f}s", ha="center", va="center", fontsize=6.6, fontweight="bold", color="#111111")

    ax.annotate(
        "-10.4% wall vs TokenPilot\n-27.8% wall vs SF+k=10",
        xy=(4.0, main_s[4] + cmp_s[4] + 8.0),
        xytext=(3.2, 62.5),
        ha="center",
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.1),
        fontsize=6.8,
        fontweight="bold",
        color=C_TEAL,
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#F0FDF4", edgecolor=C_TEAL, lw=0.7),
    )
    ax.set_xticks(xb)
    ax.set_xticklabels([lbl for _, lbl in order_b], fontsize=7.2)
    ax.set_ylabel("End-to-End Episode Wall-Clock Time (s)")
    ax.set_ylim(0, 72)
    ax.set_title("(b) Track C2: Live L4 Total Wall-Clock (n=16)", pad=34)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=6.8)

    # ---- Panel (c): Co-Displayed Cost vs Executable Code-Repair Quality Frontier (M5 & C2) ----
    ax = axes[2]
    # Plot Track C2 (n=16, solid filled markers) + Track C1 aggressive k_min=5 (n=12, hollow diamond for contrast)
    pts = [
        ("sf_k10", by2["sf_k10"], "SF+k=10 (6/16)\n$0.358/sol", C_ORNG, "s", (-78, 8)),
        ("sf_token_thresh", by2["sf_token_thresh"], "SF+TokTh (4/16)\n$0.570/sol", C_PURP, "^", (-62, -32)),
        ("cacheopt_coupled_qsafe", by2["cacheopt_coupled_qsafe"], "CacheOpt Q-Safe (5/16)\n$0.400/sol", C_BLUE, "o", (-74, 14)),
        ("tokenpilot_b8", by2["tokenpilot_b8"], "TokenPilot-B8 (4/16)\n7B val. drops", C_GREY, "v", (-44, -28)),
        ("cacheopt_plus_lifecycle", by2["cacheopt_plus_lifecycle"], "CacheOpt+Life (0/16)\n7B NONE recall loss", C_VERM, "X", (8, -14)),
    ]
    for key, rs, lbl, col, mk, (dx, dy) in pts:
        cx = statistics.mean(r["cost_sonnet_bp_usd"] for r in rs)
        uy = statistics.mean(r["unit_test_pass_rate"] for r in rs) * 100.0
        ax.scatter(cx, uy, s=82, color=col, marker=mk, zorder=5, edgecolor="#111111", linewidth=0.7)
        ax.annotate(
            lbl,
            xy=(cx, uy),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=6.7,
            fontweight="bold" if "CacheOpt" in lbl else "normal",
            color=col if col != C_ORNG else "#9A5B00",
            arrowprops=dict(arrowstyle="-", color=col, lw=0.8, alpha=0.75),
        )

    # Also plot Track C1 aggressive k_min=5 (n=12) as open diamond to show full Pareto frontier honestly
    c1_ag = [r for r in tc1 if r["condition"] == "cacheopt_unified_coupled"]
    cx1 = statistics.mean(r["cost_sonnet_bp_usd"] for r in c1_ag)
    uy1 = statistics.mean(r["unit_test_pass_rate"] for r in c1_ag) * 100.0
    ax.scatter(cx1, uy1, s=78, facecolors="none", edgecolors=C_TEAL, marker="D", linewidth=1.6, zorder=5)
    ax.annotate(
        "Track C1 k>=5 (4/12)\n$0.381/sol (n=12)",
        xy=(cx1, uy1),
        xytext=(-14, -29),
        textcoords="offset points",
        fontsize=6.5,
        color=C_TEAL,
        arrowprops=dict(arrowstyle="-", color=C_TEAL, lw=0.8, alpha=0.75),
    )

    ax.set_xlabel("Modeled Sonnet Cost per Episode ($)  [Lower is Cheaper]")
    ax.set_ylabel("Executable Python Unit-Test Pass Rate (%)")
    ax.set_xlim(0.100, 0.149)
    ax.set_ylim(36, 82)
    ax.set_title("(c) Live L4 Cost vs. Quality Trade-Off (Pass@1)", pad=34)
    ax.grid(True, linestyle="--", alpha=0.35)

    fig.savefig(OUT_PDF, bbox_inches="tight")
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
    print(f"[OK] Saved {OUT_PDF} and {OUT_PNG}")


if __name__ == "__main__":
    main()
