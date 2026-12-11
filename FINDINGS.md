# 实验发现与证据映射（Claim–Evidence Map）

> 铁律：本文件所有数字均直接来自 `data/*.jsonl` 脚本原始输出，严禁手工编造。当前已完整落盘 **Phase-0/1 六服务商精确计费、RQ4 全套消融、以及 200 局 1,600 轮真实 GPU vLLM 双尺度×双负载全量实测**（均已编译入 `manuscript/main.pdf`）。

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

## 三、RQ4 边界条件与消融发现（数据真源：`data/rq4_ablations.jsonl`，图：`figures/fig_rq4_ablations.pdf`）
- **Finding 6（Exp 4A 重排滞后守卫消融）**：去掉守卫（`h=0`）导致每 2 局触发 **10.14** 次局内震荡重排（自毁 4,830 tokens）；完全禁止局内重排（`inter_sess_only`）导致冷启动 S0 锁定劣序（$0.8353，比 `static_first` 贵 +35.7%）；默认守卫 `h=1.6` 将局内重排砍掉 **89%**（10.14 → 1.12），稳态 S1 达 **$0.5861**（距 Oracle $0.5824 仅 0.6%）。
- **Finding 7（Exp 4B 打破独立性假设：块变异相关压测）**：保持边缘变异率固定（$p_{\mathrm{meta}}=0.12, p_{\mathrm{repo}}=0.18$），将条件相关性 $\rho_{\mathrm{corr}}$ 从 `0.00` 扫到 `1.00`，定理 1 在 $\rho_{\mathrm{corr}} \le 0.75$ 内相对暴力相关最优 **遗憾率恒为 0.00%** 且仍严格优于 `static_first`（-1.14% ~ -5.83%）；即使在极端完全嵌套（$\rho_{\mathrm{corr}}=1.00$）下最坏遗憾率也仅 **+0.39%**。
- **Finding 8（Exp 4C 有限步长交点 $T^*$ 跨服务商检验）**：在 $\bar{u}=2500$ 下，固定 `k=10` 在 DeepSeek 50× 折扣短程任务上倒亏 **+14.84%**（$T=15$）与 **+13.91%**（$T=25$）；`CacheOpt` 有限步长盈利守卫在所有短程 $T < T^*$ 上精确保持 **0.00% 遗憾**，长程 $T=100$ 自动切换并省费 **-21.33%**（DeepSeek）、**-51.39%**（Claude Sonnet）与 **-68.50%**（GLM-5.3）。

## 四、P2 真实 GPU 多尺度×双负载全量硬件实测（数据真源：`data/results_vllm_full.jsonl`，SHA-256 `efed160dc1e68c3d21e7f1ecd3defdd79755e0ae26377287ece78d18c6b31d31`，表：`main_results_vllm.tex` & `vllm_bootstrap_ci.tex`，图：`figures/fig_hardware_vllm.pdf`）
- **Finding 9（200 局 = 1,600 轮真实流式 vLLM 硬件实测，0 报错，全部 4 格稳态 95% Bootstrap CI 严格小于 0）**：
  - 硬件与配置：NVIDIA Tesla T4（15 GB VRAM）+ vLLM `--enable-prefix-caching --dtype half --max-model-len 8192`，覆盖 **2 模型尺度**（`Qwen2.5-3B-Instruct` FP16 + `Qwen2.5-7B-Instruct-AWQ` 4-bit）× **2 对抗负载**（`w1_coding` + `w5_volatile_large`）× **5 策略** × **10 episodes × 8 turns = 1,600 轮**，每局独立 `SESSION_TAG` 防 KV 串扰，命中数直接抓 vLLM Prometheus `vllm:prefix_cache_hits_total`。
  - **W1（Coding）真实硬件收益**（配对 95% Bootstrap CI，2,000 次重采样）：
    - `Qwen2.5-3B`：`cacheopt_oracle` 相对 `naive_order` 降 TTFT **-31.22%** `[-34.14, -27.63]`（1453.0 vs 2112.6 ms），相对 `static_first` 降 **-6.73%** `[-10.06, -3.35]`；稳态 `cacheopt_online`（$\text{ep}\ge 2, N=8$）降 TTFT **-8.30%** `[-11.22, -5.13]`、省费 **-9.38%** `[-12.96, -5.40]`，命中率 **52.3%** 与 Oracle（52.2%，1411.5 ms）重合至 0.3 ms 内。
    - `Qwen2.5-7B-AWQ`：`cacheopt_oracle` 相对 `naive_order` 降 TTFT **-32.65%** `[-35.94, -28.95]`（2728.7 vs 4051.4 ms），相对 `static_first` 降 **-6.00%** `[-9.58, -2.33]`；稳态 `cacheopt_online`（$\text{ep}\ge 2$）降 TTFT **-7.61%** `[-10.85, -4.06]`、省费 **-9.13%** `[-12.63, -5.25]`，命中率 **51.9%** 与 Oracle（51.9%，2646.8 ms）重合至 **2.1 ms** 内。
  - **W5（Volatile Large 对抗负载）真机验证 `Size-Desc` 崩盘**：
    - `size_desc` 命中率雪崩至 **19.7%**（3B）/ **18.9%**（7B-AWQ），真实 TTFT 相对 `static_first` 倒退 **+21.74%** `[+17.07, +26.48]` 与 **+24.55%** `[+19.62, +29.68]`（账单暴涨 **+31.4%–+31.7%**）。
    - `cacheopt_oracle`（**-3.31%** / **-2.53%**）与稳态 `cacheopt_online`（**-3.54%** / **-2.88%**）在两模型上 95% CI 均严格小于 0，且在线策略仅经 2 局冷启动即精确识别并后置易变大块。
  - **任务精度与诚实边界分析（40 局 = 320 轮汇总）**：
    - `cacheopt_online` 总准确率 **90.9%**（稳态 $\text{ep}\ge 2$ 达 **94.1%**，7B-AWQ 双负载均为 **92.5%**），与 `static_first`（92.2%，配对 $\Delta=-1.25$ pp, 95% CI `[-4.69, +2.19]`）和 `naive_order`（90.6%，$\Delta=+0.31$ pp）无统计差异。
    - 透明披露：`cacheopt_oracle`（86.6%，$\Delta=-5.62$ pp）与 `size_desc`（85.6%，$\Delta=-6.56$ pp）在小模型早期回合偶现回声旧助手回复的近因偏置（如输出 `TRACE_00_03` 而非最新 `TRACE_00_07`），已在正文 §6.6 与 §7 完整归因并指出通过 `pin_group` 锚定被查询的实时易变块即可消除。

## 五、主会级加强实验（解决全部 10 条自我质疑，`main_venue_ablations.jsonl` + `swe_trace_results.jsonl` + `real_coding_vllm.jsonl`）
- **Finding 10（Exp 4D/4E/4F 边界压测，[main_venue_ablations.jsonl](file:///Users/admin/project/paper/papers/01-cacheopt-prefix-scheduling/data/main_venue_ablations.jsonl)）**：
  - **Exp 4D（无上帝视角未知步长 $T$，42 格）**：完全不知 $T$ 的 Horizon-Agnostic `CacheOpt` 均遗憾 `+1.93%`、最坏 `+10.00%`（严格优于所有固定 $k$ 的 `+14.80%`–`+252.80%`）；剩余轮数错估 `-50%`~`+100%` 时均遗憾仅 `+0.12%`–`+0.96%`。
  - **Exp 4E（RadixAttention 多分支前缀树有限基数 $C$）**：即使上游小块仅在 $C=2$ 两个离散值间切换，`CacheOpt` 仍省 **-18.02%**（$70.50\%$ vs $61.58\%$ 命中率），因上游开关会把下游大仓库缓存分裂为 $C_1\times C_2$ 份冷写。
  - **Exp 4F（联合 $(\pi, B)$ 暴力全局最优间隙，100 随机实例）**：两阶段解耦均差距仅 **+0.30%**（Sonnet）/ **+0.72%**（Haiku，p95 +5.44%，max +12.35% 门槛反例），较 `Static-First + Exact DP`（+5.19% / +6.21%，max +39.4%）降 8.6×–17×。
- **Finding 11（100 条真实生产 SWE-smith 轨迹，[swe_trace_results.jsonl](file:///Users/admin/project/paper/papers/01-cacheopt-prefix-scheduling/data/swe_trace_results.jsonl)，NeurIPS 2025 `SWE-bench/SWE-smith-trajectories`）**：
  - 真实轨迹步长中位数 21 轮（max 119 轮），观察长度 p95 = 2,509 tokens。**Horizon-Agnostic `CacheOpt`（零 $T$ 知识）** 在全部 6 家服务商上最坏遗憾仅 **+1.63%**（DeepSeek 上 `k=5` 达 +71.83%、`k=10` 达 +30.94%；GLM 上省 **-18.4%**）。
  - 真实工作区经验 $(s_i, p_i)$ 排序回放：`CacheOpt Oracle` 省 **-9.05%**（$0.1555 vs $0.1710），零先验 `Online` 省 **-6.15%**。
- **Finding 12（真实 Python 代码库排障 + 活体 LLM 锚定压缩真机实测，[real_coding_vllm.jsonl](file:///Users/admin/project/paper/papers/01-cacheopt-prefix-scheduling/data/real_coding_vllm.jsonl)，SHA-256 `6c2138e1...58ef4681`，104 局 = 1,616 轮，0 报错，`Qwen2.5-Coder-7B-Instruct-AWQ`）**：
  - **Track A（8 项真实算法/系统 Bug 修复 × 14 轮，Python 标准库真实源码上下文，子进程执行 5 项单测判分）**：`W1` 上 `CacheOpt Oracle` 降 TTFT **-3.03%** `[-5.31, -0.90]`、降成本 **-4.30%** `[-6.68, -1.65]`；`W5` 上 `Size-Desc` 崩盘至 **5.6% 命中**（TTFT **+21.06%**、成本 **+31.42%**），`CacheOpt Online` 在 `ep0` **真机实测触发局内滞后重排（`reorders=1`）** 并拿到 `ttl_lru_cache` **100% Pass@1**；汇总单测通过率 `Online` **60.0%**、`Oracle` **55.0%** 均高于 `Static-First`（**53.8%**），**实证真实代码修复零掉点**。
  - **Track B（18 轮调试 + 活体 vLLM 模型执行真实锚定摘要压缩，零 $T$ 知识）**：激进固定 `k=5`（3 次压缩）使单测通过率骤降 **-12.5 pp（75.0% → 62.5%，Pass@1 25% → 12.5%）** 且在 DeepSeek 倒亏 **+18.4%**；Horizon-Agnostic `CacheOpt (GLM 5x)` 自动压缩 1 次，砍总输入 token **-26.96%**、降真实 TTFT **-20.97%**、省 GLM 费 **-13.65%** 同时保住 **25.0% Pass@1（单测 70.0%，压缩组最高）**；`CacheOpt (DeepSeek 50x)` 自动跳过压缩（0 次），拿最低 DeepSeek 账单（省 **-15.97%** vs `k=5`、**-5.99%** vs `k=10`）。

- **Finding 13（Corollary 1 跨模块耦合律 + Exp 5 200 未筛选全栈通用性基准，[unified_fullstack_results.jsonl](file:///Users/admin/project/paper/papers/01-cacheopt-prefix-scheduling/data/unified_fullstack_results.jsonl)）**：
  - 当 3 个模块同时开启且上游存在可变上下文块时，旧版未耦合 Theorem 3（假设历史始终享 $\alpha$ 折扣，$Q_{\mathrm{ctx}}=1$）平均 regret 恶化至 **+18.63%**（p95 +81.36%，max +112.69%；DeepSeek 达 +52.03%），反而输给简单 `Static-First + k=10`（+11.62%）。
  - 推导出 **Corollary 1 跨模块耦合更新律** $\alpha_{\mathrm{eff}} = Q_{\mathrm{eff}}\alpha + (1 - Q_{\mathrm{eff}})$ + 全 Prompt 历史感知 Breakpoint DP 后，**单一固定零调参策略**（零先验 $p_i$、零 $T$ 知识）将 200 未筛选随机场景平均 regret 砍 **8.6× 至 +2.17%**（p95 **+8.98%**、max **+31.69%**、冷启动 S1 **+3.47%**），在 **4 种负载形态全部第一**（`pure_static_prefix` **+1.35%** vs `k=5` +17.77% / NoComp +28.18%；`mostly_static` +2.44%；`mixed_hetero` +2.83%；`volatile_large` +2.17%）且在 **6 家商业服务商全部第一**（Qwen +0.46%、GLM +1.10%、DeepSeek +1.28%、OpenAI +2.72%、Haiku +3.14%、Sonnet +4.36%）。
- **Finding 14（Track C：NVIDIA L4 BF16 满血 7B-Coder 三模块全栈真机实测，[real_coding_unified_vllm.jsonl](file:///Users/admin/project/paper/papers/01-cacheopt-prefix-scheduling/data/real_coding_unified_vllm.jsonl)，SHA-256 `80592e1d...89447d7`，48 局 = 864 轮流式推理 + 活体 LLM 摘要，0 报错）**：
  - 在 12 道真实 Python 单测修复任务 × 18 轮上，三模块同时开启：未耦合 `CacheOpt`（`comp=0`）使输入膨胀至 `84,643` tok、实测 TTFT 恶化至 `1,076.8 ms`（慢于 `sf_k10` 的 `887.8 ms` 达 +21.3%）；`sizedesc_k10` 命中率塌陷至 `17.9%`（`1,044.2 ms`）。
  - 耦合版 `CacheOpt Unified Coupled` 将实时 KV 命中率提至 **39.3%**（并在冷启动 `ep0` 触发 `reorders=1`），实测 L4 TTFT 降至 **799.9 ms**，**12/12 项配对 95% Bootstrap CI 全部严格 < 0**：相对 `sf_k10` 降 TTFT **-9.80%** `[-12.60, -6.78]`、省 Sonnet BP **-9.86%**、省 DeepSeek **-8.64%**、省 GLM **-6.55%**；相对未耦合 `CacheOpt` 降 TTFT **-25.74%**、省 DeepSeek **-23.40%**；相对 `sizedesc_k10` 降 TTFT **-23.13%**。
  - **诚实质量权衡披露**：`Pass@1` 为 **33.3%**（4/12，与 `sizedesc_k10` 与 `uncoupled` 持平，较 `sf_k10` 41.7% 少 1 题）；但在高上游抖动下 18 轮执行 `2.4` 次 7B 活体摘要压缩使细分单测通过率从 `78.3%`（`sf_k10`）降至 `61.7%`，印证了质量敏感场景可通过提高 `min_period`（如 $k_{\min}\in[8,10]$）或更强摘要模型控制权衡，已如实写入正文 §6.9 与 §7。

- **Finding 15（ICML 冷审第 1 轮整改：C1/C3 修正 + Exp 5 v2 + Track C2 L4 BF16 80 局 / 1,360 主请求 + 108 嵌入式辅助调用，[real_coding_unified_v2_vllm.jsonl](file:///Users/admin/project/paper/papers/01-cacheopt-prefix-scheduling/data/real_coding_unified_v2_vllm.jsonl) + [real_coding_unified_v2_turns.jsonl](file:///Users/admin/project/paper/papers/01-cacheopt-prefix-scheduling/data/real_coding_unified_v2_turns.jsonl)）**：
  - **C1/C3 修复验证**：确定性验证 `(Q=0.5, alpha=0.10, c_w=1.25, m=1) -> 0.675`（与 `bill_turn_explicit_or_auto` 精确一致）及增长对话移动断点向前查表。
  - **Exp 5 v2（200 场景）**：同摘要算子下 Corollary 1 将 regret 降 **6.3×**（`+20.49% -> +3.28%`，胜 `TokThresh` `+8.37%` 与 `SF+k=10` `+13.35%`）；同 TokenPilot-inspired 淘汰代理算子下 **`CacheOpt+Evict Proxy` 胜独立 `Proxy-B8` 达 `-8.40%`（88.0% 胜/平率）**。
  - **Track C2（NVIDIA L4 BF16，16 独立任务 × 5 交错条件，隐藏可变步长 `T in {12,16,18,22}`，中性随机 Hex Tag，含摘要/验证器端到端总墙钟；`PYTHONHASHSEED=0` 离线确定性复评 Pass@1 全一致，检出 2/80 `topo_sort_dag` 哈希种子敏感样本）**：
    - `CacheOpt-k10`（保守 $k_{\min}=10$ 变体）vs `SF+TokThresh`：改善 Pass@1（`5/16 vs 4/16`）、Main TTFT（`-8.46%`）、Sonnet 折算（`-12.49%`）、每解题成本（`-29.8%`, `$0.400 vs $0.570`）及每解题总墙钟（`-17.7%`）；而原始 UT%（`60.0% vs 70.0%` at seed=0）与单局均墙钟（`53.1s vs 51.6s`）偏向 `TokThresh`。
    - `CacheOpt-k10` vs `SF+k=10`（全部 16 题压缩触发时刻完全一致）：全样本（$n=16$）Sonnet 折算 `-6.96% [-9.66%, -4.29%]`、TTFT `-1.58% [-3.98%, +0.97%]`（稳态 $ep\ge 1$: `-2.40% [-4.55%, -0.42%]`）、总墙钟 `+0.41% [-5.36%, +6.77%]`（被单局累计 `12.6s / 12.1s` 即 `10.04 / 9.70 s/call` 7B 摘要解码掩盖）；Pass@1 `5/16 vs 6/16`（每解题成本 `+11.8%`），未确立对 `SF+k=10` 的质量约束净胜。
    - **简化 7B keep/drop 代理（非完整 TokenPilot）失败模式**：`0.54 / 0.30 s/call` 验证显著降总墙钟（`-27.75%` vs `SF+k=10`），但因默认删除未列出步导致 7B `NONE` 误删线索使 Pass@1 崩至 `4/16` / `0/16`。

- **Finding 16（Codex R2 全面整改：R3 确定性多随机种子评分 + R4 Claude 更新价卡敏感性 + Track C3 L4 BF16 96 局因子化归因实测，[real_coding_v3_episodes.jsonl](file:///Users/admin/project/paper/papers/01-cacheopt-prefix-scheduling/data/real_coding_v3_episodes.jsonl) + [real_coding_v3_requests.jsonl](file:///Users/admin/project/paper/papers/01-cacheopt-prefix-scheduling/data/real_coding_v3_requests.jsonl) + [real_coding_v3_manifest.json](file:///Users/admin/project/paper/papers/01-cacheopt-prefix-scheduling/data/real_coding_v3_manifest.json) + [pricing_update_sensitivity.json](file:///Users/admin/project/paper/papers/01-cacheopt-prefix-scheduling/data/pricing_update_sensitivity.json)）**：
  - **R4 价格更新敏感性（`alpha=0.10, L_min=1024` vs 更新版 Claude `alpha=0.05, c_w=1.25, L_min=512`）**：验证降 $\alpha$ 与 $L_{\min}$ **不具比例不变性**——SWE-smith 上固定周期/阈值大幅恶化（`k=5` `+38.23% -> +56.13%`、`Tok10K` `+6.74% -> +13.65%`），而 `CacheOpt` 自动降频（`0.66 -> 0.31`）并将 regret 由 `+5.29%` 降至 `+4.68%`（Exp 5 保持 `+1.34% -> +1.36%`）。
  - **Track C3（NVIDIA L4 BF16, vLLM `0.35.0`, Python `3.13.18`, 96 局 / 1,632 主请求 + 128 独立验证器调用 = 1,760 调用，每局 `POST /reset_prefix_cache` 清空缓存 + 同题共享字节一致 `session_tag` + 多随机种子 `PYTHONHASHSEED∈{0,1,2}` `95/96` 稳定）**：
    - **Pair A（纯 Module 1+2 无损隔离 + 7B 全量上下文上限）**：`no_comp_cacheopt` 严格保住 Pass@1（**`4/16 = 4/16`**，`16/16` 种子稳定），全样本 Sonnet 折算省 **`-13.26% [-15.57%, -10.99%]`**（更新版 SonV2 **`-13.33%`**），每解题成本降 **`-13.1%`**（`$0.646 -> $0.562`），稳态 TTFT 降 **`-1.88% [-3.38%, -0.46%]`**；同时确立 7B 即使保留 4/4 全线索仍有 12/16 题超编码上限（`62.5% UT`）。
    - **Pair B（诊断性 Oracle-Retention 无损上界，非部署基线）**：`oracle_evict_cacheopt` 对比 `no_comp_sf` 持平 Pass@1（`4/16`, UT `65.0% vs 62.5%`）并同步砍掉 TTFT **`-21.78%`**、总墙钟 **`-12.04% [-18.01%, -5.90%]`**、Sonnet **`-31.48%`**（每解题 **`-32.7%`**）及 DeepSeek **`-22.59%`**；对比固定 $B=3$ 减少校验 `5 -> 3` 次、Sonnet 再省 **`-9.58%`**。
    - **Pair C（忠实 TokenPilot v2 三态默认保留门控 `active -> completed -> evictable`, $B=3$, 100.0% 合法 JSON）**：`tp_safegate_cacheopt` 降校验频次 `5 -> 3` 次，直接减少 7B 误剔暴露并全面优于固定 $B=3$（保留线索 **`3.44/4 vs 3.00/4`**、满线索 `9/16 vs 4/16`、Pass@1 **`2/16 vs 0/16`**、UT `47.5% vs 42.5%`、Sonnet **`-7.72%`**）；但即使 100% 合法 JSON + 二阶段保守门控，本地 7B 零样本验证器仍有 7/16 题误删线索并引入 `1.88 s/call` 延迟（总墙钟 `+12.93%` vs NoComp），明确界定了调度器与轻量 7B 语义验证器的因果边界。

## 六、可选后续增强（非 Gate 3 阻塞项）
- 若有个人商业 API 预算（¥10–¥20），可补跑真实 DeepSeek/DashScope 官方云端 `usage` 回包核验；本文已于 §7 坦诚标明商业价目表映射边界。
