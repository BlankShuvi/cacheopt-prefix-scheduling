#!/usr/bin/env python3
"""Generate publication-quality Vector System Architecture Diagram (Figure 1) for CacheOpt."""

from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT_PDF = ROOT / "figures" / "fig_architecture.pdf"
OUT_PNG = ROOT / "figures" / "fig_architecture.png"


def draw_box(ax, x, y, w, h, title, body, fc, ec, title_color="#111827", body_color="#374151", lw=1.4, body_fs=7.3):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.02",
        facecolor=fc, edgecolor=ec, linewidth=lw,
    )
    ax.add_patch(box)
    n_title_lines = title.count("\n") + 1
    title_top = y + h - 0.032
    body_top = title_top - (0.062 * n_title_lines + 0.022)
    ax.text(x + w / 2, title_top, title, ha="center", va="top", fontsize=8.7, fontweight="bold", color=title_color)
    ax.text(x + w / 2, body_top, body, ha="center", va="top", fontsize=body_fs, color=body_color, linespacing=1.32)


def draw_arrow(ax, x1, y1, x2, y2, label="", color="#374151", dy=0.036, dx=0.0):
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>,head_length=0.58,head_width=0.33", color=color, lw=1.45),
    )
    if label:
        mx, my = (x1 + x2) / 2 + dx, (y1 + y2) / 2 + dy
        ax.text(
            mx, my, label, ha="center", va="center", fontsize=7.2, color=color, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.92),
        )


def main() -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig, ax = plt.subplots(figsize=(12.8, 4.5))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Outer container for CacheOpt Middleware Proxy
    outer = FancyBboxPatch(
        (0.215, 0.125), 0.565, 0.835,
        boxstyle="round,pad=0.012,rounding_size=0.025",
        facecolor="#F8FAFC", edgecolor="#1D4ED8", linewidth=1.6, linestyle="--",
    )
    ax.add_patch(outer)
    ax.text(
        0.4975, 0.945,
        "CacheOpt Client-Side Scheduling Middleware (Zero Inference-Engine Changes)",
        ha="center", va="top", fontsize=9.2, fontweight="bold", color="#1E3A8A",
    )

    # Left: Multi-Turn Agent Inputs
    draw_box(
        ax, 0.012, 0.21, 0.172, 0.65,
        "Multi-Turn Agent\nContext Blocks",
        "Heterogeneous blocks:\n• System & Tools (p=0)\n• Session Meta (small)\n• Repo Map / RAG (large)\n• Live Logs / DOM (high p)\n• Append-Only History\n\nTracks content hashes\nacross turns & sessions",
        fc="#FEF3C7", ec="#D97706", title_color="#92400E", body_fs=7.1,
    )

    # Module 1: Theorem 1 Ordering
    draw_box(
        ax, 0.235, 0.535, 0.240, 0.345,
        "1. Dynamic Block Scheduler",
        "Theorem 1 (Odds-to-Size):\n  sort asc  ρ_i = p_i / (s_i (1 - p_i))\nCross-Session Beta Posterior p̂_i(t)\n+ Hysteresis Guard (anti-thrash)",
        fc="#DBEAFE", ec="#2563EB", title_color="#1E40AF", body_fs=7.2,
    )

    # Module 2: Theorem 2 Explicit Breakpoint DP
    draw_box(
        ax, 0.520, 0.535, 0.240, 0.345,
        "2. Explicit Breakpoint DP",
        "Theorem 2  O(K N²) Exact DP:\n• Enforces provider L_min gate\n• Write-surcharge cutoff:\n  Q* = (c_w - 1) / (c_w - α)\n• Leaves volatile tails unmarked",
        fc="#E0E7FF", ec="#4F46E5", title_color="#3730A3", body_fs=7.2,
    )

    # Module 3: Theorem 3 Pricing-Aware Renewal Controller
    draw_box(
        ax, 0.235, 0.155, 0.525, 0.295,
        "3. Pricing-Aware Anchored Compaction Controller",
        "Theorem 3 (Square-Root Renewal Law):   k* = sqrt( 2 C_bust / (α · ū) )\n"
        "Inputs: Price Card (α, c_w, L_min, K) + Online EMA Growth ū_t + Remaining Horizon T-t\n"
        "Declines compaction when T < T* (0% regret on 50× APIs); renews summary when T > T*",
        fc="#DCFCE7", ec="#059669", title_color="#065F46", body_fs=7.1,
    )

    # Right: Downstream Providers & Engines
    draw_box(
        ax, 0.815, 0.545, 0.172, 0.335,
        "Commercial APIs",
        "Anthropic (cache_control)\nOpenAI / DeepSeek\nQwen / GLM\n(5× – 50× price cards)",
        fc="#FEE2E2", ec="#DC2626", title_color="#991B1B", body_fs=7.2,
    )
    draw_box(
        ax, 0.815, 0.155, 0.172, 0.315,
        "Self-Hosted Engines",
        "vLLM (Auto Prefix Cache)\nSGLang (RadixAttention)\nStreaming TTFT & KV Hit\n(0 engine changes)",
        fc="#F3E8FF", ec="#7C3AED", title_color="#5B21B6", body_fs=7.2,
    )

    # Clean orthogonal / straight arrows
    draw_arrow(ax, 0.196, 0.70, 0.223, 0.70, label="Blocks", color="#B45309", dy=0.048)
    draw_arrow(ax, 0.487, 0.70, 0.508, 0.70, label="π*", color="#1D4ED8", dy=0.048)
    draw_arrow(ax, 0.355, 0.523, 0.355, 0.462, label="Prefix", color="#047857", dy=0.0, dx=-0.042)
    draw_arrow(ax, 0.640, 0.462, 0.640, 0.523, label="Compact?", color="#047857", dy=0.0, dx=0.055)
    draw_arrow(ax, 0.772, 0.70, 0.803, 0.70, label="Wire", color="#991B1B", dy=0.048)
    draw_arrow(ax, 0.772, 0.30, 0.803, 0.30, label="v1 API", color="#5B21B6", dy=0.048)

    # Clean orthogonal feedback rail along bottom (never crossing Box 3!)
    rail_y = 0.068
    ax.plot([0.901, 0.901, 0.098, 0.098], [0.143, rail_y, rail_y, 0.198], color="#6B7280", lw=1.25, ls="--")
    ax.annotate("", xy=(0.098, 0.200), xytext=(0.098, 0.165),
                arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.33", color="#6B7280", lw=1.25))
    ax.text(
        0.50, 0.028,
        "Telemetry Feedback Loop: provider usage (prompt_tokens, cached_tokens) & block content hashes",
        ha="center", va="center", fontsize=7.5, style="italic", color="#4B5563",
    )

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, dpi=300, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(OUT_PNG, dpi=220, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"[OK] Saved {OUT_PDF} and {OUT_PNG}")


if __name__ == "__main__":
    main()
