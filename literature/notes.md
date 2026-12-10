# 文献调研笔记（MCP 真实检索核验版）

> 所有列入本文件的论文均已于 **2026-12-10** 通过 `arxiv` MCP 实时检索与原文/摘要核验（含精确 arXiv ID、作者与发布日期），严禁凭记忆手写或编造任何条目。

## 一、核心相关论文对比矩阵

| Citation Key | 标题 | arXiv ID & 日期 | 作者 | 核心方法 / 实测发现 | 与 CacheOpt 的精确差异（Gap） |
| :--- | :--- | :---: | :--- | :--- | :--- |
| `reischl2026sixpitfalls` | Six Pitfalls in Measuring the Cost of Coding Agents: Evidence from a Cross-provider Study of Code Mode | `2612.15434` (2026-12-09) | Max Reischl, Alexander Feurer | 跨 5 家服务商 6 模型（8,520 组）实测真实缓存账单；揭示 5×–50× 异构缓存折扣表（DeepSeek 50×、OpenAI/Anthropic 10×、Qwen 9.4×、GLM 5×），并证明断点低于 `L_min` 导致 3.4× 成本差（而 Anthropic 顶层自动缓存在纯追加下可达 99.9%） | 侧重成本测量避坑与审计，**未提出动态可变块排序理论或计费感知在线压缩/断点调度算法** |
| `he2026prefixsorting` | Prefix Sharing Is a Sorting Problem | `2609.13692` (2026-09-12) | Rong He | 证明多请求离线批处理场景下固定全局块序次优（$\Theta(n^2)$ vs $\Theta(n \log n)$），提出基于请求交集层次树的离线 RAG 片段重排（省 17%–36% prefill） | 研究**跨独立请求的离线批量重排**（要求提前知晓整批请求并按 DFS 调度）；**不涉及单会话在线多轮 Agent 中块按概率 $p_i$ 随轮次动态变异的顺序决策与压缩周期调度** |
| `khailo2026keepalive` | Keeping the Cache Warm Pays: Keepalive Economics for Agentic Workloads | `2607.19214` (2026-07-21) | Maxim Khailo | 推导空闲等待期间定时发 Keepalive 心跳的最优频率（如 Anthropic 5min TTL 下约 4min 发一次）与盈亏平衡空闲时长 | 仅针对**固定不变前缀在空闲暂停期的保活**；不处理活跃执行轮次中的可变块排序、二次方读取成本增长与锚定压缩调度 |
| `xu2026tokenpilot` | TokenPilot: Cache-Efficient Context Management for LLM Agents | `2606.17016` (2026-06-15) | Buqiang Xu et al. | 双粒度上下文管理（入口压缩 + 启发式分批淘汰），平衡文本稀疏度与前缀缓存连续性 | 采用**服务商无关的启发式分批淘汰策略**；未推导显式依赖 $(\alpha, c_w, \gamma, L_{\min})$ 的最优更新周期 $k^*$，也未推翻 Static-First 块排序假设 |
| `lumer2026dontbreak` | Don't Break the Cache: An Evaluation of Prompt Caching for Long-Horizon Agentic Tasks | `2601.06007` (2026-01-09) | Elias Lumer et al. | 跨 OpenAI/Anthropic/Google 评测长程 Agent 缓存（降本 41%–80%、降 TTFT 13%–31%），提出把动态内容放末尾的 **Static-First 工程原则** | 将“静态优先（仅按变异率 $p_i$ 排序）”视为启发式经验；**CacheOpt 证明当块大小 $s_i$ 异构时 Static-First 严格次优，应按 $\rho_i = \frac{p_i}{s_i(1-p_i)}$ 排序** |
| `zhang2026silentcostly` | Silent and Costly: Characterizing and Detecting Prompt-Caching Mis-Integration in LLM Agents | `2610.34817` (2026-10-26) | Ying Zhang et al. | 审计 10 个开源 Agent 框架的 120 个缓存相关 PR，推出基于 CodeQL 的静态集成 Bug 检测器 `CACHELINT` | 聚焦静态代码 Bug 审计，不涉及运行时在线调度优化 |
| `shi2026carta` | CARTA: Coordinating Session Admission, Context Compaction, and Cache Eviction for Memory-Constrained LLM Agent Serving | `2612.14381` (2026-12-09) | Yanhang Shi, Jian Li, Yong Liu | 服务端多会话准入控制、上下文压缩与 GPU KV 驱逐协同调度 | 面向**服务端集群内存管理**；CacheOpt 面向**客户端/代理层透明调度**，同时兼容商业闭源 API 计费矩阵与开源 vLLM |
| `hemanth2026toolprune` | Tool-Prune: Calibrated Schema Pruning, Sub-Millisecond Offline Quantized Retrieval, and Confidence-Gated Tool Routing for AI Agents | `2612.12523` (2026-12-08) | Hemanth HM | 指出每轮动态改动 MCP 工具目录会破坏 Prefix Cache，提出置信度门控工具裁剪 | 仅聚焦工具目录子问题；CacheOpt 将工具集、技能、代码仓视图、记忆块统一纳入 Odds-to-Size 排序与计费调度框架 |
| `chang2026autocache` | AutoCache: Agentic Search for LLM Prefix Cache Compression | `2612.03651` (2026-12-02) | Chi-Chih Chang et al. | 自动搜索 KV Tensor 压缩配方 | 需要修改底层推理引擎 KV Tensor，商业 API 不可用；CacheOpt 为零侵入客户端/网关层优化 |
| `dai2026salt` | SALT: Fail-Fast Session Admission for Prefix-Cached LLM Serving under Overload | `2612.11196` (2026-12-07) | Jie Dai et al. | 服务端高负载下的 Prefix-Cached 会话准入控制，防缓存崩溃 | 服务端集群调度，与客户端块排序及计费感知压缩互补 |

## 二、检索记录（2026-12-10）
- **原文精读核验**：通过 `arxiv` MCP `download_paper` + `search_paper_text` 精读 `2612.15434`（§4.2 Table 1 真实五家价目表 + §6.2 断点实验真相），彻底规避了“把纯追加自动缓存误当断点空间”的假前提。
- **命名查重**：`ti:"CacheOpt" OR ti:"OptiPrefix" OR ti:"PrefixOpt" OR ti:"BreakOpt"` → arXiv 返回 **0** 篇，无冲突。
