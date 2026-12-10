# CacheOpt 数学理论、系统架构与实验蓝图（Gate 1 锁死版）

> **论文全称**：*CacheOpt: Optimal Dynamic Context Ordering and Pricing-Aware Prefix-Cache Scheduling for Multi-Turn LLM Agents*
> **定位**：兼具**严格数学证明（定理 1 + 定理 2）**、**零侵入开源透明代理中间件（`cacheopt`）**与**跨 5 家真实价目表 + Colab vLLM/API 端到端实证**的高性价比硬核论文（L1 arXiv + GitHub → L2 顶会 Agent/Systems Workshop → L3 TMLR / COLM / MLSys）。

---

## 一、核心科学洞察（打破两个行业迷思）

1. **迷思 1：“Static-First（按稳定性/变异率 $p_i$ 从低到高排块）是最优前缀布局”**
   - `Don't Break the Cache`（`2601.06007`）与主流工程实践一律教人按 $p_i$ 排序。
   - **定理 1 证明这是错的**：当上下文块大小 $s_i$ 异构时（真实 Agent 常态：20K 的代码仓/RAG 块 vs 200 tokens 的状态/技能块），全局最优序是按 **Odds-to-Size 指标**升序排列：
     $$\rho_i = \frac{p_i}{s_i (1 - p_i)}$$
     **证明概要（相邻交换论证）**：对任意排列 $\pi$，期望前缀命中 Token 数为 $V(\pi) = \sum_{k=1}^N s_{\pi_k} \prod_{j=1}^k (1 - p_{\pi_j})$（末尾追加历史块的命中率 $\prod_{j=1}^N (1-p_j)$ 与排列无关）。交换相邻块 $A, B$ 后，$(A, B)$ 严格优于 $(B, A)$ 当且仅当：
     $$s_A (1-p_A) + s_B (1-p_A)(1-p_B) > s_B (1-p_B) + s_A (1-p_A)(1-p_B) \iff \frac{p_A}{s_A(1-p_A)} < \frac{p_B}{s_B(1-p_B)}$$
   - **在线落地（`CacheOpt-Online`）**：真实运行时 $p_i$ 未知且可能非平稳 → 用 **Beta 经验贝叶斯滑动窗口估计** $\hat{p}_i(t)$，并引入**重排滞后保护闸门（Reordering Hysteresis Guard）**：仅当新排列在剩余期望轮次中的累积收益**严格大于一次重排本身引发的缓存冷写惩罚**时才执行换序，保证最坏情况无震荡劣化！

2. **迷思 2：“一套固定的上下文压缩/淘汰策略在所有 LLM API 上都省钱”**
   - `arXiv:2612.15434`（2026-12-09）实测 5 家服务商缓存折扣跨越一个数量级（DeepSeek 50× $\alpha=0.02$，OpenAI/Anthropic 10× $\alpha=0.10$ 且 Anthropic 写缓存另收 $c_w=1.25$，GLM 5× $\alpha=0.20$）。
   - **定理 2（Square-Root Cache-Renewal Law · 上下文经济订货量定律）**：
     - 保留不可变/低 $\rho_i$ 锚定前缀 $P_0$ 永不压缩（永久吃缓存读折扣），对每轮增长 $u$ tokens 的易变对话尾，每 $k$ 轮触发一次锚定压缩的均摊单位轮成本为：
       $$f(k) = \frac{\alpha u}{2}(k - 1) + \frac{C_{\text{bust}}}{k} + \text{const}$$
       其中 $C_{\text{bust}} = (c_w - \alpha) S_{\text{run}} + c_{\text{fixed}}$ 为单次压缩引发的摘要冷写与调用固定代价。
     - 最优压缩更新周期满足闭式解：
       $$k^* = \sqrt{\frac{2\, C_{\text{bust}}}{\alpha\, u}} \propto \frac{1}{\sqrt{\alpha}}$$
     - **惊人推论**：在 DeepSeek（$\alpha=0.02$）上最优压缩间隔应比 GLM（$\alpha=0.20$）长 **$\sqrt{10} \approx 3.16\times$**！盲目沿用固定 $k=5/10$ 压缩策略，在 DeepSeek 上反而因冷写与摘要输出费亏钱，在 GLM 上却因未及时压缩白交二次方缓存读账单。
   - **显式断点动态规划（针对 Anthropic / 阿里云等 $K \le 4$ 显式断点 + $L_{\min}$ 最低门槛接口）**：在已排序的块序列上用 $O(K N^2)$ 精确 DP 决定是否打断点以及打在哪些块尾，彻底杜绝 `2612.15434` 踩到的“断点低于 $L_{\min}$ 失效”或“给高频易变后缀白交 $1.25\times$ 写费”的隐性亏钱坑。

---

## 二、真实 5 家服务商计费矩阵（直接援引 `arXiv:2612.15434` Table 1）

| 服务商 / 代表模型 | Uncached Miss ($/M) | Cache Write 倍率 $c_w$ | Cache Hit ($/M) | 缓存读折扣 $\alpha$ | Output ($/M) | 缓存机制 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **DeepSeek** (`V4.1 Flash`) | $0.15 | 1.00× | $0.003 | **0.020 (50×)** | $0.60 | Automatic |
| **OpenAI** (`gpt-6-luna`) | $0.10 | 1.00× | $0.010 | **0.100 (10×)** | $0.50 | Automatic |
| **Anthropic** (`Claude Sonnet 5.5`) | $2.00 | **1.25×** ($2.50) | $0.200 | **0.100 (10×)** | $10.00 | Explicit ($K \le 4, L_{\min}$) + Top-Level |
| **Anthropic** (`Claude Haiku 4.5`) | $1.00 | **1.25×** ($1.25) | $0.100 | **0.100 (10×)** | $5.00 | Explicit ($K \le 4, L_{\min}=4096$) + Top-Level |
| **Alibaba Cloud** (`Qwen3.8-Flash`) | $0.15 | 1.00× | $0.016 | **0.107 (9.4×)** | $0.47 | Explicit Breakpoint |
| **Z.ai** (`GLM-5.3-Flash`) | $0.15 | 1.00× | $0.030 | **0.200 (5×)** | $0.50 | Automatic |

---

## 三、分阶段验证路线（坚持“先证伪，再开大卡”）

1. **Phase 0（今天立即执行 · 0 API 费）—— 5 家真实价目表精确计费证伪仿真（`src/pilot_falsification.py`）**：
   - 仿真 A（动态块排序）：在多类异构 Agent 负载 + 均匀退化负载 + 相关变异负载 + 突变非平稳负载下，实测 `CacheOpt-Oracle` 与 `CacheOpt-Online` 相对 `default_naive` / `static_first` / `size_desc` 的真实账单与冷 Prefill 降幅。
   - 仿真 B（计费感知在线更新周期 $k^*$）：在 5 家真实价目表 × 轨迹长度 $T \in \{20, 40, 60, 80\}$ 下，实测 `CacheOpt-DP-Online` 相对 `no_compaction`、`fixed_k5`、`fixed_k10`、`tokenpilot_heuristic` 的真实总美元降幅。
   - **熔断标准**：若在合理多块异构负载下 `CacheOpt-Online` 相对 `Static-First` 账单降幅 < 10%，或在 5 家价目表跨度上 `CacheOpt-DP-Online` 无法稳定击败固定周期基线，必须审慎修正理论或止损！
2. **Phase 1（Week 2 · Gate 2）—— 开源透明代理 `cacheopt` + 真实公开轨迹回放 + Colab T4/L4 5 样本 Dry-Run**：
   - 将 `CacheOpt` 封装成 OpenAI/Anthropic 兼容的轻量透明中间件，接上公开多轮 Coding / Tool-Use 轨迹与 5 任务 live 冒烟，验证 **0 报错 + 准确率无掉点**。
3. **Phase 2（Week 3 · Colab Ultra A100 + ≤¥250 商用 API）**：
   - **自建硬件实测**：Colab A100 上开 vLLM `--enable-prefix-caching`，实测真实 **TTFT（ms）与 GPU Prefill 吞吐提升** + 端到端任务准确率（验证重排块序对大模型/小模型精度是否零损！）。
   - **商业 API 账单核验**：用 ≤¥250 API 预算在真实 DeepSeek / Anthropic / OpenAI / Qwen 接口上抓 provider 原生 usage block，验证仿真账单与实付账单误差 <1%！
4. **Phase 3–5（Week 4–6）**：脚本直出矢量图与 LaTeX 表格 → 成稿 → `paper-polish` 去 AI 味 + `pre-submission-reviewer` 冷审 → 开源 `cacheopt` + arXiv + Workshop/TMLR 投稿 + 面试 15 问演练。
