# Research & Decision Log

> 按时间倒序记录关键决策、实验批次、Colab 运行记录、踩坑与修复，方便跨会话秒级回溯。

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
