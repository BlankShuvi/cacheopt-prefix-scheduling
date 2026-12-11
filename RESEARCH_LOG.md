# Research & Decision Log

> 按时间倒序记录关键决策、实验批次、Colab 运行记录、踩坑与修复，方便跨会话秒级回溯。

## 2026-12-11 — 闭环 Codex R2 复审（R1–R6, U1–U2）与 Track C3 NVIDIA L4 96 局因子化归因实测
- **R3 确定性多随机种子评分 + R4 更新版 Claude 价格敏感性（11/11 单测通过）**：
  - 在 `src/run_real_coding_eval.py` 冻结 `PYTHONHASHSEED=0` 并加入 `{0,1,2}` 稳定性检测、逐项测试结果与 `test_suite_sha256`；离线复评 Track C2 80 份存档代码精确复现 2 份 `topo_sort_dag` 哈希敏感样本（Pass@1 完全不变）。
  - 删除 `pricing.py` / `main.tex` 中错误的 `alpha=0.10` 比例不变说明；新增 `src/run_pricing_sensitivity.py` 实跑更新版 Claude（`$2.00/$0.10, alpha=0.05, c_w=1.25, L_min=512`）敏感性（`data/pricing_update_sensitivity.json` + Table 7）：SWE-smith 上固定周期与阈值大幅恶化（`k=5 +38.23% -> +56.13%`, `Tok10K +6.74% -> +13.65%`），而 `CacheOpt` 自动降频（`0.66 -> 0.31`）反降 regret（`+5.29% -> +4.68%`），Exp 5 稳在 `+1.36%`。
- **Track C3（NVIDIA L4 BF16, vLLM 0.35.0, Python 3.13.18, 96 局 / 1,632 主请求 + 128 独立验证器调用 = 1,760 模型调用, 0 报错, 已释放 GPU）**：
  - 每局前执行 `POST /reset_prefix_cache`（`VLLM_SERVER_DEV_MODE=1`, `http_200` 核验），同题 6 条件共享字节一致 `session_tag`，零标签混杂；完整落盘 `real_coding_v3_episodes.jsonl`（239 KB）、`real_coding_v3_requests.jsonl`（1.92 MB 未截断）与 `real_coding_v3_manifest.json`（SHA-256 全量逐字节校验一致）。
  - **Pair A（纯 Module 1+2 无损隔离）**：`no_comp_cacheopt` 严格保住 Pass@1（`4/16 = 4/16`, `16/16` 种子稳定），Sonnet 折算降 **`-13.26% [-15.57%, -10.99%]`**（更新版 SonV2 **`-13.33%`**），每解题成本降 **`-13.1%`**（`$0.646 -> $0.562`），稳态 TTFT 降 `-1.88% [-3.38%, -0.46%]`；同时确立 7B 全量无损上限为 `4/16 (62.5% UT)`。
  - **Pair B（诊断性 Oracle-Retention 上界，非部署基线）**：`oracle_evict_cacheopt` 对比 `no_comp_sf` 保持 `4/16` Pass@1（UT `65.0% vs 62.5%`）并全面大幅降本提速：TTFT **`-21.78%`**、总墙钟 **`-12.04% [-18.01%, -5.90%]`**、Sonnet **`-31.48%`**（每解题 `-32.7%`）、DeepSeek **`-22.59%`**；对比固定 $B=3$ 降校验 `5->3` 次、Sonnet 再省 **`-9.58%`**。
  - **Pair C（忠实 TokenPilot v2 三态默认保留门控 `active -> completed -> evictable`, $B=3$, 100.0% 合法 JSON）**：`tp_safegate_cacheopt` 降校验频次 `5->3` 次，直接压低 7B 误剔暴露并全面优于固定 $B=3$（保留线索 **`3.44/4 vs 3.00/4`**、`9/16 vs 4/16` 满线索、Pass@1 **`2/16 vs 0/16`**、UT `47.5% vs 42.5%`、Sonnet **`-7.72%`**）；但即使 100% 合法 JSON + 二阶段保守门控，本地 7B 零样本验证器仍有 `7/16` 题误剔且增加 `1.88 s/call`（总墙钟 `+12.93%` vs NoComp），彻底厘清调度器与 7B 验证器边界。
- **R5/U1/U2/R6 单源全宏化与 29 页双产物定稿**：新建 `src/analyze_track_c.py` 统一计算全样本 ($n=16$) 与稳态 ($n=15$) 配对 bootstrap CI（10,000 resamples, seed=42）与 `s/call` 分母，导出 114 个自动宏；重绘 Figure 7（视觉零重叠）；三遍重编验证实名 arXiv 包 `dist/cacheopt-arxiv-2026-12.tar.gz`（29 页，0 errors / 0 warnings / 0 overfulls）与双盲匿名草稿 `dist/cacheopt-double-blind-anon.pdf`（0 identity leaks）。

## 2026-12-11 — 逐条闭环 Codex ICML 冷审（C1/C2/C3/C5/M1–M5/W1–W2）与 Track C2 L4 80 局真机审计
- **C1 & C3 核心数学与计费模型修复（9/9 单测通过）**：
  - 修正 Corollary 1 为精确含写入附加费形式 $\alpha_{\mathrm{eff}}(Q, m)=(1-m)+m[Q\alpha+(1-Q)c_w]$ 及 $C_{\mathrm{bust}}(Q, m)=C_{\mathrm{call}}(m)+mQ(c_w-\alpha)S$，写入确定性单测核验 `(Q=0.5, alpha=0.10, c_w=1.25, m=1) -> 0.675` 与 `bill_turn_explicit_or_auto` 9 位小数一致。
  - 修复 `src/cacheopt/pricing.py` 增长对话中移动断点的向前查表语义并新增单测；冻结 Dec-2026 价格快照（`arXiv:2612.15434` Table 1）并注明 Anthropic `$0.10/M, L_min=512` 尺度不变性；正文全文区分「vLLM 实测指标」与「商服价格模型折算费用」。
- **M2 & M3 近邻基线与全量仿真重跑**：
  - 核读 TokenPilot（`arXiv:2606.17016` §3.3）原文，重写 Related Work 准确描述；SWE-smith 补齐 `Tok10K` 基线（DeepSeek 上仍 +20.83%，`CacheOpt` 最坏 +1.87%）。
  - Exp 5 v2（200 场景）：同摘要算子下 Corollary 1 将 regret 砍 **6.3×**（`+20.49% -> +3.28%`，优于 `TokThresh` `+8.37%`、`SF+k=10` `+13.35%`）；同生命周期淘汰算子下 **`CacheOpt + Lifecycle` 胜独立 `TokenPilot-B8` 达 `-8.40%`（88.0% 胜/平率）**。
- **Track C2（NVIDIA L4 BF16 16 独立任务 × 5 交错条件 = 80 局 + 1,360 逐请求审计日志，已释放 L4 GPU）**：
  - 严格隐藏可变步长 `T in {12,16,18,22}`（彻底移除 `t < n_turns - 2` 与 `/{n_turns}`）、拉丁方交错顺序、中性随机 hex `SESSION_TAG`、完整主请求+摘要/验证器总墙钟耗时与逐请求全量回执落盘（SHA-256 校验通过：`data/real_coding_unified_v2_vllm.jsonl` + `data/real_coding_unified_v2_turns.jsonl`）。
  - 诚实呈现核心实证：`CacheOpt Q-Safe` 全面胜出 `TokThresh`（Pass@1 `5/16 vs 4/16`，每成功任务成本 `-29.8%`、总墙钟 `-17.7%`）；对比 `SF+k=10` 稳态 TTFT `-2.40%` / Sonnet 折算 `-7.50%`，但 `~12s` 7B 摘要解码抵消总墙钟收益（`53.1s vs 52.9s`），`10/16` 题持平、`1` 胜、`5` 微跌（含 `template_mustache_render` 漏 `import re`）；`CacheOpt+Lifecycle` 对 `TokenPilot-B8` 在 5 项效率指标全部严格 `< 0`（总墙钟 `-10.44%`，比 `SF+k=10` 快 `-27.75%`），但 7B 零样本生命周期验证器频繁输出 `NONE` 丢弃线索导致双生命周期策略质量崩塌，已作为核心负面教训完整披露。
- **全宏化 + 无障碍图 7 + 双产物打包**：新增 `manuscript/tables/metrics_macros.tex` 消除正文数字漂移；重绘 Okabe-Ito 色盲友好 + 纹路 + 同屏展示「成本+墙钟+质量」的 Figure 7；编出 **26 页零告警零 Overfull** 的实名 [main.pdf](file:///Users/admin/project/paper/papers/01-cacheopt-prefix-scheduling/manuscript/main.pdf)、arXiv 源码包 `dist/cacheopt-arxiv-2026-12.tar.gz` 与双盲匿名 PDF `dist/cacheopt-double-blind-anon.pdf`（0 身份泄露）。

## 2026-12-11 — 全栈通用性攻关收官（Corollary 1 + Exp 5 200 未筛选场景 + Track C L4 BF16 真机实测，24 页零警告定稿）
- **正面攻破「分模块特化、缺乏通用性」质疑**：
  - 在 200 未筛选随机全栈场景（全部 3 模块同时开启、严格不可变 append-only 历史段、均衡 4 负载形态含 25% 纯静态前缀 × 6 服务商）上，定位并实证了**跨模块耦合失效**：旧版未耦合 Theorem 3 忽略上游可变块失效概率 $Q_{\mathrm{ctx}}$（以及 Haiku `L_min=4096` 下仅对上下文块做 DP 漏掉对话历史的问题），平均 regret 高达 **+18.63%**（DeepSeek 达 +52.03%），反而输给简单 `Static-First + k=10`（+11.62%）。
  - 推导出 **Corollary 1 跨模块耦合更新律** $\alpha_{\mathrm{eff}} = Q_{\mathrm{eff}}\alpha + (1 - Q_{\mathrm{eff}})$ 并升级 `src/cacheopt/compaction.py` + `src/cacheopt/proxy.py`（7/7 单测全绿，且验证 Exp 3 / 4D / SWE 历史数据 0 漂移）：**单一零调参策略**将 200 未筛选场景平均 regret 砍 **8.6× 至 +2.17%**（p95 +8.98%、max +31.69%），4 种形态与 6 家厂商全第一。
- **Track C（NVIDIA L4 24GB 满血 BF16 `Qwen2.5-Coder-7B-Instruct` 真机三模块全栈实测，已释放 L4 GPU）**：
  - 完成 12 真实 Python 代码库单测任务 × 4 套全栈方案 × 18 轮 = **48 局（864 实测流式请求 + 65 次活体 LLM 摘要调用，0 报错）**，结果无损回收至 `data/real_coding_unified_vllm.jsonl`（SHA-256 `80592e1d...89447d7` 校验通过）并立即断开删除 L4 运行时（未触碰 Paper 03）。
  - **12/12 配对 95% Bootstrap CI 严格 < 0**：`CacheOpt Unified Coupled` 相对 `sf_k10` 降 TTFT **-9.80%**、省 Sonnet BP **-9.86%**、省 DeepSeek **-8.64%**、省 GLM **-6.55%**；相对未耦合 `CacheOpt` 降 TTFT **-25.74%**、省 DeepSeek **-23.40%**；同时在论文 §6.9 与 §7 诚实披露 7B 多次摘要导致的细分单测权衡（`61.7%` vs `78.3%`，`Pass@1` `33.3%` 持平 `sizedesc_k10`/`uncoupled`）。
- **最终 24 页零警告定稿**：新增 Figure 7（`figures/fig_unified_coupled.pdf`）、Table 11（`unified_fullstack.tex`）与 Table 12（`real_coding_unified.tex`），累计 **4,080 轮真实 GPU vLLM 实测**；重编 `manuscript/main.pdf`（**24 页，948 KB，0 警告、0 Overfull、0 禁用 AI 词、0 散文长破折号、7/7 编号公式全引、20/20 BibTeX、0 资产泄露**），逐页视觉抽检 P18–P21 无瑕疵。

## 2026-12-11 — 顶会主会加强版全部落盘（逐条正面打穿 10 项自我质疑，21 页零警告定稿）
- **合规红线坚守**：严格拒绝引入任何公司内部网关/密钥，100% 使用个人公开数据与个人 Colab GPU 开源模型完成全部主会级加强实验，全仓资产隔离扫描 `ISOLATION_LEAKS = []`。
- **理论与公式修补**：经 CrossRef / `arxiv` MCP 补引 Smith (1956)、Harris (1913/1990) EOQ、`yang2025swesmith`、`badertdinov2025swerebench`、`hui2024qwen25coder`（共 20/20 核验 BibTeX）；对齐 Theorem 2 公式与代码为 $Q^*(H)=\frac{H}{H-1}\frac{c_w-1}{c_w-\alpha}$；新增 Proposition 1 坦诚联合 $(\pi, B)$ 解耦边界；头条对比改以 `Static-First` 为主；修正 `pin_group`（`sys_prompt=0, core_tools=1`）。
- **新增 3 组硬核实证数据（全部写入 `data/`）**：
  1. `data/main_venue_ablations.jsonl`：Exp 4D（42 格无上帝视角 $T$，Horizon-Agnostic 最坏遗憾 +10.00% 胜所有固定 $k$）、Exp 4E（RadixAttention 前缀树 $C=2$ 仍省 -18.02%）、Exp 4F（100 实例联合 $(\pi, B)$ 暴力枚举，解耦均差距 +0.30%/+0.72%，较 SF+DP 降 8.6×–17×）。
  2. `data/swe_trace_results.jsonl` + `data/swe_smith_100_stats.json`：拉取 NeurIPS 2025 `SWE-bench/SWE-smith-trajectories` 100 条真实生产轨迹（median 21 轮、max 119 轮），Horizon-Agnostic 压缩全 6 服务商最坏遗憾仅 **+1.63%**，真实工作区排序省 **-9.05% Oracle / -6.15% Online**。
  3. `data/real_coding_vllm.jsonl`（SHA-256 `6c2138e1...58ef4681`，104 局 = **1,616 轮真机流式推理，0 报错**，已释放 Colab T4 GPU）：在 `Qwen2.5-Coder-7B-Instruct-AWQ` + 真实 Python 标准库源码 + 真实子进程 5 项单测判分上，完成 Track A（`W5` 实机触发 `reorders=1` 局内滞后重排并拿 `ttl_lru_cache` 100% Pass@1，`Size-Desc` 崩盘至 5.6% Hit/+21.1% TTFT，真实代码单测零掉点）与 Track B（活体 LLM 锚定压缩：`k=5` 单测掉点 -12.5 pp 且 DeepSeek 倒亏 +18.4%；`CacheOpt GLM` 砍总输入 -27.0%、降 TTFT -21.0%、保住 25.0% Pass@1；`CacheOpt DeepSeek` 0 压缩省 -16.0% vs `k=5`）。
- **新增图 5 & 图 6 + 4 张新表 + 21 页零警告 PDF**：`fig_swe_and_boundaries.pdf`、`fig_real_coding.pdf` 均经视觉检查零重叠；`manuscript/main.pdf`（21 页，883 KB，**0 警告、0 Overfull、0 禁用 AI 词、6/6 编号公式全引、20/20 BibTeX、6/6 单测全绿**）。

## 2026-12-10 — P2 全量实机完成 + P4 定稿冷审就绪（进入 Gate 3）
- **200 局（1,600 轮）真实 GPU vLLM 双尺度×双负载全量实测落盘并释放算力**：
  - 从 Colab Tesla T4（容器 `744987ff0120`）通过无损 `GZ_B64` 通道回传完整 `data/results_vllm_full.jsonl`（125,862 bytes，**200/200 局、1,600 轮、0 报错**），本地 SHA-256 与远端完全一致（`efed160dc1e68c3d21e7f1ecd3defdd79755e0ae26377287ece78d18c6b31d31`）；回传校验通过后立即断开并删除该笔记本的 Colab T4 运行时（未触碰 Paper 03 标签页）。
  - 核心实机结论（`src/analyze_and_plot.py` 直出 `manuscript/tables/main_results_vllm.tex`、`vllm_bootstrap_ci.tex`、`data/summary_vllm.json`）：
    - `Qwen2.5-3B` & `Qwen2.5-7B-AWQ` × `w1_coding` & `w5_volatile_large` 全部 4 格上，`cacheopt_oracle` 与稳态 `cacheopt_online`（$\text{ep}\ge 2$）相对 `static_first` 的配对 95% Bootstrap CI **全部严格小于 0**（W1 降 TTFT **-6.0% 至 -8.3%**、相对 `naive_order` 降 **-31.2% 至 -32.7%**；W5 上 `size_desc` 命中率雪崩至 18.9%–19.7%、TTFT 恶化 **+21.7% 至 +24.6%**，而 `CacheOpt` 仍稳定占优）。
    - 在线学习 2 局内收敛至 Oracle 误差仅 **0.3–2.1 ms**（W1）；总准确率 **90.9%**（稳态 94.1%）与 `static_first`（92.2%）无统计差异，并诚实分析了小模型在 `oracle`/`size_desc` 下的旧历史回声偏置与 `pin_group` 解法。
- **出版级图 4 + 16 页零警告定稿 + 5 维 `pre-submission-reviewer` 冷审**：
  - 新建 `figures/gen_fig_hardware_vllm.py` 生成 3 联矢量图 `figures/fig_hardware_vllm.{pdf,png}`（视觉核验零重叠，Panel (a) 采用同集匹配 $\text{ep}\ge 2$ 对比）。
  - 更新 `manuscript/main.tex`（摘要、引言、§5、§6.6、§7），清理 1 处禁用词（`reveals` → `shows`）、补齐贡献-章节一一映射、将未引用中间推导改为 `equation*`/`align*`（6/6 编号公式全部引用），并将 Table 6 调优至 `\scriptsize` 消除 30pt Overfull hbox。
  - TinyTeX 编译 `manuscript/main.pdf`（**16 页，725 KB，0 警告、0 错误、0 Overfull hbox、0 禁用 AI 词、15/15 真实核验 BibTeX、6/6 单测全绿**），`pdftoppm` 渲染 P10–P13 逐页视觉抽检无瑕疵。
  - 暂停于 **Gate 3**，等待用户审阅定稿并决定发布节奏（arXiv / Workshop / TMLR / 可选 API 验证 / Gate 4 面试演练）。

## 2026-12-10 — P2/P3 并行推进：RQ4 全套消融 + 3 张出版级矢量图 + 14 页零警告初稿 PDF 编通
- **Colab 高阶 GPU 并发阻塞定位（不碰 Paper 03 正在跑的实验）**：
  - 尝试在 Colab Pro+（余额 2493.28 CU）为 `cacheopt-prefix-scheduling` 申请 A100 / H100 / G4 / L4 均回落至 T4；只读核查发现另一标签页 `03-neuro-symbolic-pr-queue` 正在占用唯一高阶 GPU 并发槽跑 `Qwen2.5-Coder-14B-Instruct-AWQ`（未触碰），已立即释放 `cacheopt` 的 T4 运行时防空耗 CU。
- **零 GPU 高价值并行推进（已完成并验证）**：
  - `src/run_rq4_ablations.py` → `data/rq4_ablations.jsonl`（35 条记录）：完成 Exp 4A（滞后守卫消融：砍掉 89% 局内震荡）、Exp 4B（相关变异压测：$\rho_{\mathrm{corr}}\le 0.75$ 零遗憾，$\rho=1.0$ 最坏仅 +0.39%）、Exp 4C（跨 3 家服务商步长交点 $T^*$：短程 0.00% 遗憾，长程省 21.3%–68.5%）。
  - 3 张出版级矢量 PDF 图（均经 `read_file` 视觉核验零重叠）：`figures/fig_architecture.pdf`、`figures/fig_sim_overview.pdf`、`figures/fig_rq4_ablations.pdf`。
  - 5 张脚本直出零幻觉 LaTeX 表：`sim_ordering.tex`、`sim_breakpoints.tex`、`sim_compaction_grid.tex`、`rq4_correlation.tex`、`dry_run_t4_vllm.tex`。
  - 15 条 100% 经 `arxiv` MCP `export_citations` 核验的 BibTeX 写入 `manuscript/references.bib`。
  - 完成完整 14 页论文初稿 `manuscript/main.tex`（含附录 3 条定理完整数学证明），本地 TinyTeX `pdflatex + bibtex` 编出 `manuscript/main.pdf`（**0 警告、0 未定义引用、0 Overfull hbox**）。
- **下一步**：待 `03-neuro-symbolic-pr-queue` 释放 Colab 高阶 GPU 并发槽后，一键启动 `notebooks/colab_runner.ipynb`（已配好 A100/H100 全量 7B 双负载 + 14B + 自动释放 GPU），将 `main_results_vllm_a100.tex` 插入 §6.6 即可进入 P4 润色冷审。

## 2026-12-10 — Colab Tesla T4 实机 vLLM Gate 2 冒烟 0 报错通过（已释放 T4 防空耗 CU）
- **实机环境与提交**：Google Colab Tesla T4（15 GB VRAM, `sm_75`），`Qwen/Qwen2.5-3B-Instruct` + `vllm serve --enable-prefix-caching --dtype half --max-model-len 8192 --enforce-eager`，仓库 `BlankShuvi/cacheopt-prefix-scheduling` 提交 `d17873a`。
- **实机排障与修复（冒烟拦截了 4 个真硬件坑）**：
  1. T4 `sm_75` 不支持 `bfloat16` 且 7B FP16 占满 14.6 GB VRAM，改为按显存自动选 `3B-Instruct --dtype half`；
  2. vLLM v1 进程名为大写 `VLLM::EngineCore`，原 `!pkill -9 -f 'vllm'` 未能杀净残留进程，改为 Python 大小写不敏感安全清理 + `start_new_session=True`；
  3. 发现 vLLM 流式 SSE `usage` 不回填 `cached_tokens`（即使引擎内部 Prefix Cache 已命中），在 `src/run_eval.py` 增加抓取 `/metrics` 的 `vllm:prefix_cache_hits_total` 单请求精确差值，并加 `(condition, episode)` 冷启动隔离前缀杜绝跨条件 KV 串扰；
  4. 修复合成代码占位符导致 BPE 膨胀至 6,018 tokens/turn 与 3B 注意力迷失（0% Acc），改用自然结构化工程文档块（`scale_tokens=0.25`）。
- **Gate 2 实机冒烟结果（25 episodes = 150 次真实推理，0 报错，表格存 `manuscript/tables/dry_run_t4_vllm.tex`）**：
  - `naive_order`: Acc **80.0%**, Hit **7.0%**, TTFT **2194.2 ms**, Cost **$0.0388**
  - `size_desc`: Acc **86.7%**, Hit **34.2%**, TTFT **1869.3 ms**, Cost **$0.0285**
  - `static_first`: Acc **96.7%**, Hit **35.2%**, TTFT **1799.5 ms**, Cost **$0.0282**
  - `cacheopt_online`: Acc **93.3%**, Hit **38.3%**, TTFT **1747.7 ms**, Cost **$0.0271**（仅经 `ep_0000` 1 局冷启动，`ep_0001..0004` 命中率 43.8% 与 Oracle 100% 持平，TTFT 1628.1 ms）
  - `cacheopt_oracle`: Acc **90.0%**, Hit **42.3%**, TTFT **1670.8 ms**, Cost **$0.0255**（较 `naive_order` 降 TTFT **-23.9%** / 省费 **-34.3%**，较 `static_first` 降 TTFT **-7.2%** / 省费 **-9.6%**）
- **算力保护**：拿到完整实机输出后已立即断开并删除 Colab T4 运行时，等待用户 Gate 2 拍板后再切 Colab Ultra A100 跑全量。

## 2026-12-10 — P1 核心调度库、暴力单测、6 服务商压力测试与 Colab 冒烟脚手架全部落盘
- **已实现代码**：
  - `src/cacheopt/` 核心零依赖 Python 库：`pricing.py`（6 家真实价目表与精确计费）、`ordering.py`（定理 1 + 跨会话 Beta 后验 + 滞后防震荡守卫）、`breakpoints.py`（定理 2 $O(K N^2)$ 显式断点精确 DP）、`compaction.py`（定理 3 平方根更新定律在线控制器）、`proxy.py`（OpenAI/Anthropic 兼容 `CacheOptMiddleware`）。
  - `tests/test_cacheopt.py`：6 项单元测试全部通过（含 40 组 $6!$ 排序暴力对比 + 45 组断点子集暴力对比，100% 匹配全局最优）。
  - `src/run_sim_suite.py`：116 条全矩阵压力测试记录写入 `data/sim_suite_results.jsonl`，核心数字已同步 `FINDINGS.md`。
  - `src/run_eval.py` + `src/analyze_and_plot.py` + `notebooks/colab_runner.ipynb`：支持 `--backend mock|vllm|openai_compatible`、`--dry-run`、流式 TTFT 实测、断点续跑与结尾 `runtime.unassign()`；本地 mock `--dry-run` 25 条 + 二次续跑 0 重复 + LaTeX 表格直出（`manuscript/tables/dry_run_mock.tex`）全通 0 报错。
- **当前闸门（等待 Gate 2）**：
  - 用户可在免费 Colab T4/L4 运行 `notebooks/colab_runner.ipynb` Cell 1–4 跑通真实 vLLM `--dry-run`，通过 Gate 2 后再切 Colab Ultra A100 跑全量 + ≤¥250 商业 API 真账单校验。

## 2026-12-10 — 正式定案 01 号论文为 `CacheOpt`（Gate 1 确认）
- 完成 `arXiv:2612.15434` 原文精读与 2026 周边文献查重，锁定定理 1 / 定理 2 / 定理 3；Phase-0 零成本仿真写入 `data/pilot_falsification.jsonl`。
