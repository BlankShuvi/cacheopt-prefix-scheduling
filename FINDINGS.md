# 实验发现与证据映射（Claim–Evidence Map）

> 铁律：本文件所有数字均直接来自 `data/*.jsonl` 脚本原始输出，严禁手工编造。当前已落盘 **Phase-0/1 精确计费与暴力最优性验证**（真实 vLLM 硬件与商用 API 实测待 Gate 2 后补齐）。

## 一、已完成的核心发现（数据真源：`data/sim_suite_results.jsonl` & `tests/test_cacheopt.py`）

- **Finding 1（定理 1 与定理 2 的精确暴力最优性验证）**：
  - 数据源：`tests/test_cacheopt.py`（6/6 测试全通过，0.029s）。
  - 结论：在 40 组随机异构块实例（穷举 $6!=720$ 排列）上，Odds-to-Size 排序 $\rho_i=\frac{p_i}{s_i(1-p_i)}$ **100% 匹配全局最优**；在 45 组跨 Anthropic/Qwen 随机实例上，$O(K N^2)$ 显式断点 DP **100% 匹配全子集暴力穷举最优**，并精确复现写入倍率 $c_w=1.25$ 下的断点存活阈值 $Q^* = \frac{c_w-1}{c_w-\alpha} \approx 21.74\%$。

- **Finding 2（`Static-First` 与 `Size-Desc` 各有致命死穴，仅 `CacheOpt` 全域占优且跨会话快速收敛）**：
  - 数据源：`data/sim_suite_results.jsonl`（`exp1_ordering_stress`，Claude Sonnet 5.5，$T=35$，60 runs × 5 sessions）。
  - 结论：
    - `W1_coding_dynamic`：`cacheopt_oracle` 比 `static_first` 省 **15.7%**（$1.6827 vs $1.9959），零先验跨会话 `cacheopt_online_s5` 收敛至 **-15.3%**（距 Oracle 仅 0.4 个百分点）。
    - `W5_volatile_large_dom`（含 15K 易变大块 $p=0.90$）：`size_desc` 直接崩盘 **+34.1%**（命中率跌至 12.2%），而 `cacheopt_oracle` / `cacheopt_online_s5` 依然优于 `static_first`（**-1.7%** / **-1.3%**），比 `size_desc` 省 **26.7%**。
    - `W6_mixed_extreme_hetero`：`cacheopt_oracle` 省 **10.3%**，`cacheopt_online_s5` 收敛至 **-9.8%**。

- **Finding 3（更高缓存命中率 ≠ 更低账单：显式断点 DP 击败 Anthropic 自带 `top_level_auto` 达 10.9%–11.2%）**：
  - 数据源：`data/sim_suite_results.jsonl`（`exp2_breakpoint_dp`，150 sessions × 30 turns）。
  - 结论：
    - Claude Haiku 4.5（$L_{\min}=4096$）：工具末尾静态断点命中率 **0.0%**（$1.1985，复现 `arXiv:2612.15434` Pitfall 2）；`top_level_auto` 命中率 **49.7%**（$0.8255）；**`cacheopt_bp_dp` 命中率虽略低（46.3%），但账单仅 $0.7352，比静态工具断点省 38.7%，比 `top_level_auto` 再省 10.9%**——因为 `top_level_auto` 对存活率 $<21.74\%$ 的 18K 易变尾部白交了 $1.25\times$ 写费！
    - Claude Sonnet 5.5（$L_{\min}=1024$）：`cacheopt_bp_dp`（$1.4587）比静态工具断点省 **35.4%**，比 `top_level_auto`（$1.6416）再省 **11.2%**。

- **Finding 4（跨越 6 家服务商 × 3 档增长率 $\bar{u} \in \{500, 2500, 8000\}$ 共 18 格，没有任何固定压缩周期能通吃，`CacheOpt` 最坏遗憾率仅 +0.85%）**：
  - 数据源：`data/sim_suite_results.jsonl`（`exp3_compaction_2d_grid`，60 sessions × $T=60$）。
  - 结论（相对每格最优 Oracle 固定周期的遗憾率）：
    - `no_compaction`：均值 **+61.63%**，最坏 **+217.29%**；
    - `anchored_k5`：均值 **+15.95%**，最坏 **+61.67%**；
    - `anchored_k10`：均值 **+5.08%**，最坏 **+24.62%**；
    - `anchored_k20`：均值 **+10.32%**，最坏 **+52.34%**；
    - **`cacheopt_pricing_dp`**：均值 **-0.27%**（平均优于每格最优固定周期！），最坏仅 **+0.85%**。

## 二、Gate 2 真实 GPU 硬件冒烟证据（Colab Tesla T4 + vLLM `--enable-prefix-caching`，`manuscript/tables/dry_run_t4_vllm.tex`）
- **Finding 5（真实 vLLM 引擎实测：零先验在线调度 1 局收敛至 Oracle，真实 TTFT 与账单同步下降）**：
  - 数据源：Colab Tesla T4（15 GB VRAM）实测 `Qwen/Qwen2.5-3B-Instruct`（`--enable-prefix-caching --dtype half`，5 episodes × 6 turns × 5 conditions = 150 次真实流式推理，0 报错，`scale_tokens=0.25`，命中数取自 vLLM `/metrics` `vllm:prefix_cache_hits_total` 精确引擎增量）。
  - 5 条件聚合结果：
    - `naive_order`：Acc **80.0%**，Hit **7.0%**，Avg TTFT **2194.2 ms**，Cost **$0.0388**
    - `size_desc`：Acc **86.7%**，Hit **34.2%**，Avg TTFT **1869.3 ms**，Cost **$0.0285**
    - `static_first`：Acc **96.7%**，Hit **35.2%**，Avg TTFT **1799.5 ms**，Cost **$0.0282**
    - `cacheopt_online`：Acc **93.3%**，Hit **38.3%**，Avg TTFT **1747.7 ms**，Cost **$0.0271**（冷启动 `ep_0000` 命中 16.3%，从 `ep_0001` 起后 4 局稳态命中 **43.8%** 与 Oracle **43.8%** 完全一致，稳态 TTFT **1628.1 ms**）
    - `cacheopt_oracle`：Acc **90.0%**，Hit **42.3%**，Avg TTFT **1670.8 ms**，Cost **$0.0255**（相对 `naive_order` 降 TTFT **-23.9%** / 省费 **-34.3%**；相对 `static_first` 降 TTFT **-7.2%** / 省费 **-9.6%**）
  - 科学审慎说明：3B 小模型在仅 $N=5$ 局（30 轮）上各组准确率波动 1–2 题（90.0%–96.7%），需在 Gate 2 批准后的 Colab Ultra A100 全量实验（`Qwen2.5-7B` + `14B`，$N=25 \times 14 = 350$ 轮/条件）上做严格配对统计检验（McNemar / Bootstrap CI）。

## 三、待实测证据（Gate 2 批准 → P2 阶段补齐）
- Colab Ultra A100 全量 vLLM 实测（`Qwen2.5-7B-Instruct` + `Qwen2.5-14B-Instruct`，`scale_tokens=1.0`，25 episodes × 14 turns × 5 conditions），落盘 Google Drive 原始 JSONL 并输出置信区间。
- ≤¥250 商业 API（DeepSeek / Anthropic / OpenAI / Qwen）真实 usage block 账单核对（验证计费模型与实付误差 < 1%）。
