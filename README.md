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

## Live GPU Hardware Validation (vLLM `--enable-prefix-caching`, 1,600 Streaming Turns)

We evaluated `CacheOpt` on live NVIDIA Tesla T4 hardware running `vllm serve --enable-prefix-caching` across **2 model scales** (`Qwen2.5-3B-Instruct` FP16 and `Qwen2.5-7B-Instruct-AWQ` 4-bit) × **2 workloads** (`w1_coding` and adversarial `w5_volatile_large`) × **5 policies** × **10 episodes × 8 turns** (**200 episodes, 1,600 turns, 0 errors**, raw logs in [`data/results_vllm_full.jsonl`](data/results_vllm_full.jsonl)):

- **W1 (Coding Dynamic)**: `CacheOpt Oracle` cuts streaming TTFT by **-31.2%** (3B) and **-32.7%** (7B-AWQ) vs. `Naive Order` and **-6.0% to -6.7%** vs. `Static-First`; steady-state `CacheOpt Online` (`ep>=2`) matches Oracle within **0.3–2.1 ms** and beats `Static-First` by **-7.6% to -8.3%** TTFT (**-9.1% to -9.4%** metered cost).
- **W5 (Adversarial Volatile-Large)**: `Size-Desc` collapses to **18.9%–19.7%** KV hit rate (**+21.7% to +24.6%** slower TTFT, **+31.4% to +31.7%** higher cost vs. `Static-First`), while `CacheOpt Oracle` and steady-state `CacheOpt Online` beat `Static-First` with every paired 95% bootstrap CI strictly below zero.
- **Zero Online Accuracy Loss**: Pooled `CacheOpt Online` attains **90.9%** exact-match accuracy (**94.1%** steady-state `ep>=2`; **92.5%** on both 7B-AWQ workloads), statistically indistinguishable from `Static-First` (92.2%, 95% CI `[-4.69, +2.19]` pp).

![Live vLLM Hardware Validation](figures/fig_hardware_vllm.png)

## Real Production SWE-smith Traces & Real Codebase Debugging + Live LLM Compaction (Main-Venue Suite)

1. **100 Real SWE-agent Production Trajectories (`SWE-bench/SWE-smith-trajectories`, NeurIPS 2025)** (`data/swe_trace_results.jsonl`):
   - **Horizon-Agnostic Compaction (Zero knowledge of $T$)**: Caps worst-case regret at **+1.63%** across all 6 commercial price cards (vs. **+71.83%** for fixed `k=5` and **+30.94%** for `k=10` on DeepSeek; saves **-18.4%** over append-only on GLM-5.3).
   - **Empirical Workspace Ordering**: Saves **-9.05%** Oracle (**-6.15%** online) over `Static-First` on empirical SWE-agent block transitions.
2. **Real Python Codebase Debugging & End-to-End Live LLM Anchored Compaction** (`Qwen2.5-Coder-7B-Instruct-AWQ` on vLLM, **104 episodes / 1,616 streaming turns / 0 errors**, graded by isolated subprocess Python unit tests, `data/real_coding_vllm.jsonl`):
   - **Track A (Real Codebase Ordering + Live Hysteresis)**: Cuts TTFT by **-3.03%** and cost by **-4.30%** vs. `Static-First` on W1, avoids `Size-Desc`'s **5.6% hit / +21.1% TTFT collapse** on W5, triggers a live mid-session hysteresis reorder (`reorders=1`) during cold-start `ep0` (100% Pass@1), and preserves/exceeds `Static-First` on executable unit tests (**60.0%** Online / **55.0%** Oracle vs. **53.8%** `Static-First`).
   - **Track B (Live LLM Anchored Compaction + Quality)**: Aggressive `k=5` degrades executable unit-test pass rate by **-12.5 pp** (`75.0% -> 62.5%`) and overspends **+18.4%** on DeepSeek. Horizon-agnostic `CacheOpt` cuts live GLM input tokens by **-27.0%**, streaming TTFT by **-21.0%**, and cost by **-13.7%** while keeping **25.0% Pass@1 (70.0% unit tests)**, and skips wasteful compaction on DeepSeek (**-16.0%** vs. `k=5`).

![Real Codebase Debugging and Live LLM Compaction](figures/fig_real_coding.png)

## Quick Start & Reproducibility

```bash
# 1. Verify exact brute-force optimality tests (Theorem 1 & Theorem 2 DP)
python3 tests/test_cacheopt.py

# 2. Reproduce full 6-provider stress suite & RQ4 ablations
python3 src/run_sim_suite.py
python3 src/run_rq4_ablations.py

# 3. Regenerate all LaTeX tables and publication figures from raw JSONL logs
python3 src/gen_paper_tables.py
python3 src/analyze_and_plot.py --input data/results_vllm_full.jsonl \
  --table-out manuscript/tables/main_results_vllm.tex \
  --ci-table-out manuscript/tables/vllm_bootstrap_ci.tex \
  --summary-out data/summary_vllm.json
python3 figures/gen_fig_architecture.py
python3 figures/gen_fig_sim_overview.py
python3 figures/gen_fig_rq4_ablations.py
python3 figures/gen_fig_hardware_vllm.py
```

## Live GPU Evaluation (Google Colab + vLLM `--enable-prefix-caching`)

Click the **Open in Colab** badge above to launch [`notebooks/colab_runner.ipynb`](notebooks/colab_runner.ipynb) directly on Colab T4 / L4 / A100 with Google Drive JSONL checkpointing & automatic `runtime.unassign()`.

## Repository Layout

- `manuscript/main.tex` & `manuscript/main.pdf` — Complete 16-page paper manuscript (zero warnings, formal proofs in Appendix A)
- `src/cacheopt/` — Core zero-dependency library (`pricing.py`, `ordering.py`, `breakpoints.py`, `compaction.py`, `proxy.py`)
- `tests/test_cacheopt.py` — Brute-force global optimality & middleware unit tests (6/6 passing)
- `src/run_sim_suite.py` & `src/run_rq4_ablations.py` — 6-provider billing stress suite, 18-cell compaction grid, and RQ4 boundary ablations
- `src/run_eval.py` — Resumable streaming TTFT + Prometheus KV-hit + accuracy evaluator (`mock`, `vllm`, `openai_compatible`)
- `src/analyze_and_plot.py` & `src/gen_paper_tables.py` — Raw JSONL → zero-hallucination LaTeX table generators (with paired 95% bootstrap CIs)
- `notebooks/colab_runner.ipynb` — End-to-end Google Colab runner with Drive persistence & auto GPU release
- `data/` — Raw JSONL experiment logs (`sim_suite_results.jsonl`, `rq4_ablations.jsonl`, `results_vllm_full.jsonl`, `summary_vllm.json`)
- `figures/` — 4 vector PDF & 300 DPI PNG figures + generator scripts
