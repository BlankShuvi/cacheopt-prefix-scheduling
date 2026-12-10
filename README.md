# CacheOpt: Optimal Dynamic Context Ordering and Pricing-Aware Prefix-Cache Scheduling for Multi-Turn LLM Agents

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BlankShuvi/cacheopt-prefix-scheduling/blob/main/notebooks/colab_runner.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**CacheOpt** is a zero-dependency Python scheduling library, drop-in OpenAI/Anthropic/vLLM middleware, and reproducible evaluation suite for minimizing real billed dollar cost and Time-to-First-Token (TTFT) latency in multi-turn LLM agents under heterogeneous prefix-cache pricing.

## Core Contributions

1. **Theorem 1 — Optimal Dynamic Context Block Ordering (Disproving "Static-First")**:
   - Standard practice sorts mutable prompt blocks ascending by mutation probability $p_i$ (*Static-First*).
   - Via an exact adjacent-exchange proof, we show that when block sizes $s_i$ are heterogeneous, the globally optimal left-to-right prefix order sorts ascending by the **Odds-to-Size index**:
     $$\rho_i = \frac{p_i}{s_i (1 - p_i)}$$
   - Paired with a zero-prior **Cross-Session Empirical-Bayes Online Scheduler + Reordering Hysteresis Guard**, `CacheOpt-Online` converges to within **0.4%–0.5%** of the oracle optimum by Session 5 without prior mutation labels.

2. **Theorem 2 — Exact $O(K N^2)$ Explicit Breakpoint DP (`L_min` & Write-Surcharge Cutoff)**:
   - Under explicit-breakpoint APIs with write surcharges $c_w > 1$ and read discount $\alpha$ (e.g., Anthropic $c_w = 1.25, \alpha = 0.10$), any suffix with cumulative survival probability below $Q^* = \frac{c_w - 1}{c_w - \alpha}$ (**21.74%** on Anthropic) **loses money if cached**.
   - Exact DP avoids both `< L_min` dead breakpoints and unprofitable write surcharges, beating Anthropic's blanket `top_level_auto` by **10.9%–11.2%** even while deliberately lowering hit rate on volatile tails.

3. **Theorem 3 — Square-Root Cache-Renewal Law for Pricing-Aware Anchored Compaction**:
   - Across heterogeneous 2026 provider price cards (5×–50× cache discounts), the optimal anchored compaction period satisfies:
     $$k^* = \sqrt{\frac{2\, C_{\text{bust}}}{\alpha\, u}} \propto \frac{1}{\sqrt{\alpha\, u}}$$
   - Across an 18-cell `(6 Providers × 3 Growth Rates)` grid, `CacheOpt` achieves **-0.27% mean regret** and **+0.85% worst-case regret** vs. the per-cell oracle fixed period (compared to `+24.6%` to `+217.3%` worst-case regret for fixed/no-compaction baselines).

![CacheOpt Simulation Overview](figures/fig_sim_overview.png)

## Quick Start & Reproducibility

```bash
# 1. Verify exact brute-force optimality tests (Theorem 1 & Theorem 2 DP)
python3 tests/test_cacheopt.py

# 2. Reproduce full 6-provider stress suite -> data/sim_suite_results.jsonl
python3 src/run_sim_suite.py

# 3. Regenerate publication figures -> figures/fig_sim_overview.{pdf,png}
python3 figures/gen_fig_sim_overview.py

# 4. Run 0-cost local dry-run smoke test + LaTeX table generation
python3 src/run_eval.py --dry-run --backend mock --condition all --output data/dry_run_mock.jsonl
python3 src/analyze_and_plot.py --input data/dry_run_mock.jsonl --table-out manuscript/tables/dry_run_mock.tex
```

## Live GPU Evaluation (Google Colab + vLLM `--enable-prefix-caching`)

Click the **Open in Colab** badge above to launch [`notebooks/colab_runner.ipynb`](notebooks/colab_runner.ipynb) directly on a free T4/L4 GPU (`--dry-run`) or Colab Ultra A100 (full run with Google Drive JSONL checkpointing & `runtime.unassign()`).

## Repository Layout

- `src/cacheopt/` — Core zero-dependency library (`pricing.py`, `ordering.py`, `breakpoints.py`, `compaction.py`, `proxy.py`)
- `tests/test_cacheopt.py` — Brute-force global optimality & middleware unit tests
- `src/run_sim_suite.py` — 6-provider billing & 18-cell compaction grid simulation
- `src/run_eval.py` — Resumable streaming TTFT + accuracy evaluator (`mock`, `vllm`, `openai_compatible`)
- `src/analyze_and_plot.py` — Raw JSONL → LaTeX table generator
- `notebooks/colab_runner.ipynb` — End-to-end Google Colab runner
- `data/` — Raw JSONL experiment logs (single source of truth)
- `figures/` — Vector PDF & 300 DPI PNG figures + generator scripts
