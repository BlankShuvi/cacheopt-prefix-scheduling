# Research & Decision Log

> 按时间倒序记录关键决策、实验批次、Colab 运行记录、踩坑与修复，方便跨会话秒级回溯。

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
