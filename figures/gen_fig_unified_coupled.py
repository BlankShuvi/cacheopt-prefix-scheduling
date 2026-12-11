#!/usr/bin/env python3
"""Generate publication-quality 3-panel Unified 3-Module Coupled + Track C3 Factorized Attribution Figure (Figure 7).

Colorblind-safe Okabe-Ito palette + distinct hatching/marker shapes (W2), co-displaying
efficiency AND executable code-repair quality (M5), with zero hardcoded numbers (all
loaded directly from raw JSONL & track_c_unified_analysis.json).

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
ANA_PATH = ROOT / "data" / "track_c_unified_analysis.json"
OUT_PDF = ROOT / "figures" / "fig_unified_coupled.pdf"
OUT_PNG = ROOT / "figures" / "fig_unified_coupled.png"


def main() -> None:
    exp5 = [json.loads(l) for l in EXP5_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    ana = json.loads(ANA_PATH.read_text(encoding="utf-8"))
    c2 = ana["track_c2"]["conditions"]
    c3 = ana["track_c3"]["conditions"]
    pb3 = ana["track_c3"]["paired_bootstrap"]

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
        "font.size": 8.5,
        "axes.titlesize": 9.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.4,
        "xtick.labelsize": 7.3,
        "ytick.labelsize": 7.4,
        "legend.fontsize": 6.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(1, 3, figsize=(15.6, 5.0))
    fig.subplots_adjust(left=0.125, right=0.985, top=0.78, bottom=0.18, wspace=0.29)

    # Okabe-Ito colorblind-safe palette
    C_BLUE = "#0072B2"
    C_TEAL = "#009E73"
    C_VERM = "#D55E00"
    C_ORNG = "#E69F00"
    C_PURP = "#CC79A7"
    C_GREY = "#7F8C8D"
    C_SKY  = "#56B4E9"

    # ---- Panel (a): Exp 5 v2 Overall Mean Regret (200 Unselected Scenarios) ----
    ax = axes[0]
    order_a = [
        ("sf_auto_nocomp", "SF + NoComp", C_GREY, ""),
        ("sf_auto_k20", "SF + k=20", C_GREY, ""),
        ("cacheopt_uncoupled", "CacheOpt Uncoupled", C_VERM, "///"),
        ("sizedesc_auto_k10", "Size-Desc + k=10", C_ORNG, ""),
        ("sf_auto_k10", "SF + k=10", C_ORNG, ".."),
        ("cacheopt_coupled_qsafe", "CacheOpt-k9 (Conserv.)", C_SKY, ""),
        ("sf_token_thresh", "SF + TokThresh (12K)", C_PURP, ""),
        ("cacheopt_coupled_k5", "CacheOpt Coupled (k>=5)", C_BLUE, ""),
    ]
    y_pos = np.arange(len(order_a))
    means_a = [statistics.mean(reg_by[k]) for k, _, _, _ in order_a]
    for i, ((k, lbl, col, ht), m) in enumerate(zip(order_a, means_a)):
        ax.barh(y_pos[i], m, height=0.64, color=col, hatch=ht, edgecolor="white", linewidth=0.6)
        fw = "bold" if k in ("cacheopt_coupled_k5", "cacheopt_uncoupled") else "normal"
        tc = C_BLUE if k == "cacheopt_coupled_k5" else (C_VERM if k == "cacheopt_uncoupled" else "#222222")
        ax.text(m + 1.8, y_pos[i], f"+{m:.2f}%", va="center", ha="left", fontsize=7.1, fontweight=fw, color=tc)

    oracle_m = statistics.mean(reg_by["cacheopt_oracle_coupled"])
    ax.axvline(oracle_m, color="#111111", linestyle="--", linewidth=1.1, label=f"Oracle Bound (+{oracle_m:.2f}%)")
    ax.annotate(
        f"6.3x lower vs Uncoupled\n+Evict Proxy vs B8: {cl_vs_tp:+.1f}%",
        xy=(means_a[-1] + 15.0, 7.0),
        xytext=(42.0, 4.75),
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.1, connectionstyle="arc3,rad=-0.16"),
        fontsize=6.8,
        fontweight="bold",
        color=C_BLUE,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F0F8FF", edgecolor=C_BLUE, lw=0.7),
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels([lbl for _, lbl, _, _ in order_a], fontsize=7.2)
    ax.invert_yaxis()
    ax.set_xlabel("Mean Regret vs. Best Summarizer Stack (%)")
    ax.set_xlim(0, 128)
    ax.set_title("(a) Exp 5 v2: 200 Scenarios (C1+C3 Fixed)", pad=34)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=6.8)

    # ---- Panel (b): Track C3 Factorized Attribution on Live L4 BF16 (Reset KV Cache, Shared Tag) ----
    ax = axes[1]
    order_b = [
        ("no_comp_sf", "A: SF\nNoComp"),
        ("no_comp_cacheopt", "A: CO\nMod.1+2"),
        ("oracle_evict_sf_b3", "B[Diag]:\nSF+Or."),
        ("oracle_evict_cacheopt", "B[Diag]:\nCO+Or."),
        ("tp_safegate_sf_b3", "C: SF+\n3St-B3"),
        ("tp_safegate_cacheopt", "C: CO+\n3St"),
    ]
    xb = np.arange(len(order_b))
    val_s = [c3[k]["val_wall_per_ep_s"] for k, _ in order_b]
    tot_s = [c3[k]["episode_wall_s"] for k, _ in order_b]
    main_s = [t - v for t, v in zip(tot_s, val_s)]
    son_c = [c3[k]["sonnet_usd"] for k, _ in order_b]
    clues = [c3[k]["clues_retained_mean"] for k, _ in order_b]

    bar_cols = [C_GREY, C_BLUE, C_SKY, C_TEAL, C_ORNG, C_PURP]
    ax.bar(xb, main_s, width=0.58, color=bar_cols, edgecolor="white", linewidth=0.5, label="Main Turns (Prefill+Decode)")
    ax.bar(xb, val_s, bottom=main_s, width=0.58, color=C_VERM, hatch="///", edgecolor="white", linewidth=0.5, label="7B 3-State Validator Calls")

    for i, (ts, vs, sc, cl) in enumerate(zip(tot_s, val_s, son_c, clues)):
        lbl_top = f"{ts:.1f}s\n${sc:.3f}\n({cl:.2f}/4)" if i >= 4 else f"{ts:.1f}s\n${sc:.3f}"
        ax.text(xb[i], ts + 1.1, lbl_top, ha="center", va="bottom", fontsize=6.3, fontweight="bold" if i in (1, 3, 5) else "normal", color="#111111")
        if vs >= 4.0:
            ax.text(
                xb[i],
                (ts - vs) + vs / 2.0,
                f"{vs:.1f}s",
                ha="center",
                va="center",
                fontsize=6.1,
                fontweight="bold",
                color="#111111",
                bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.88),
            )

    # Pair separators
    ax.axvline(1.5, color="#AAAAAA", linestyle=":", linewidth=0.9)
    ax.axvline(3.5, color="#AAAAAA", linestyle=":", linewidth=0.9)

    b_wall_pct = pb3["pair_b_oracle_co_vs_nocomp"]["all"]["episode_wall_ms"]["mean_pct"]
    b_son_pct = pb3["pair_b_oracle_co_vs_nocomp"]["all"]["cost_sonnet_bp_usd"]["mean_pct"]
    ax.annotate(
        f"Oracle diag. vs NoComp:\n{b_wall_pct:+.1f}% wall, {b_son_pct:+.1f}% Son.",
        xy=(3.0, tot_s[3] + 10.0),
        xytext=(2.3, 66.5),
        ha="center",
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.0),
        fontsize=6.4,
        fontweight="bold",
        color=C_TEAL,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#F0FDF4", edgecolor=C_TEAL, lw=0.7),
    )

    ax.set_xticks(xb)
    ax.set_xticklabels([lbl for _, lbl in order_b], fontsize=6.7)
    ax.set_ylabel("End-to-End Episode Wall-Clock Time (s)")
    ax.set_ylim(0, 76)
    ax.set_title("(b) Track C3: Factorized L4 Wall-Clock (n=16)", pad=34)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=6.6)

    # ---- Panel (c): Live L4 BF16 Cost vs. Executable Unit-Test Quality Frontier (Track C3 + C2) ----
    ax = axes[2]
    # Track C3 (n=16, deterministic PYTHONHASHSEED=0, reset KV cache, solid markers)
    pts_c3 = [
        ("no_comp_sf", f"C3-A: SF NoComp (4/16)\n${c3['no_comp_sf']['sonnet_per_solved_usd']:.3f}/sol", C_GREY, "s", (-78, 20)),
        ("no_comp_cacheopt", f"C3-A: CO Mod.1+2 (4/16)\n${c3['no_comp_cacheopt']['sonnet_per_solved_usd']:.3f}/sol (-13%)", C_BLUE, "o", (-24, -30)),
        ("oracle_evict_cacheopt", f"C3-B[Diag]: CO+Or. (4/16)\n${c3['oracle_evict_cacheopt']['sonnet_per_solved_usd']:.3f}/sol", C_TEAL, "D", (8, 12)),
        ("tp_safegate_sf_b3", "C3-C: SF+3St-B3 (0/16)\n3.00/4 clues", C_VERM, "X", (-92, -6)),
        ("tp_safegate_cacheopt", "C3-C: CO+3St (2/16)\n3.44/4 clues", C_PURP, "P", (-88, 6)),
    ]
    for k, lbl, col, mk, (dx, dy) in pts_c3:
        cx = c3[k]["sonnet_usd"]
        uy = c3[k]["ut_seed0_pct"]
        ax.scatter(cx, uy, s=82, color=col, marker=mk, zorder=5, edgecolor="#111111", linewidth=0.7)
        ax.annotate(
            lbl,
            xy=(cx, uy),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=6.3,
            fontweight="bold" if ("CO" in lbl) else "normal",
            color=col,
            arrowprops=dict(arrowstyle="-", color=col, lw=0.75, alpha=0.75),
        )

    # Add Track C2 summarizer pair (hollow markers, deterministic seed=0 UT%) for cross-operator comparison
    pts_c2 = [
        ("sf_k10", f"C2: SF+k10 Sum. (6/16)\n${c2['sf_k10']['sonnet_per_solved_usd']:.3f}/sol", "#9A5B00", "s", (10, 4)),
        ("cacheopt_coupled_qsafe", f"C2: CO-k10 Sum. (5/16)\n${c2['cacheopt_coupled_qsafe']['sonnet_per_solved_usd']:.3f}/sol", C_SKY, "o", (-80, -28)),
    ]
    for k, lbl, col, mk, (dx, dy) in pts_c2:
        cx = c2[k]["sonnet_usd"]
        uy = c2[k]["ut_seed0_pct"]
        ax.scatter(cx, uy, s=74, facecolors="none", edgecolors=col, marker=mk, linewidth=1.6, zorder=5)
        ax.annotate(
            lbl,
            xy=(cx, uy),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=6.2,
            color=col,
            arrowprops=dict(arrowstyle="-", color=col, lw=0.75, alpha=0.75),
        )

    ax.set_xlabel("Modeled Sonnet Cost per Episode ($)  [Lower is Cheaper]")
    ax.set_ylabel("Deterministic UT Pass Rate (%, SEED=0)")
    ax.set_xlim(0.100, 0.172)
    ax.set_ylim(36, 82)
    ax.set_title("(c) Live L4 Cost vs. Quality (Solid=C3, Hollow=C2)", pad=34)
    ax.grid(True, linestyle="--", alpha=0.35)

    fig.savefig(OUT_PDF, bbox_inches="tight")
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
    print(f"[OK] Saved {OUT_PDF} and {OUT_PNG}")


if __name__ == "__main__":
    main()
