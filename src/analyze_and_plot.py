#!/usr/bin/env python3
"""
单一数据真源汇总脚本：读取 data/results.jsonl（及可选 sim_suite_results.jsonl），
自动生成可直接 \\input 的 LaTeX 表格，杜绝手抄数字。
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze CacheOpt JSONL results and emit LaTeX table")
    parser.add_argument("--input", type=Path, default=Path("data/results.jsonl"))
    parser.add_argument("--table-out", type=Path, default=Path("manuscript/tables/main_results.tex"))
    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(f"找不到原始结果文件: {args.input}")

    grouped: Dict[Tuple[str, str], List[dict]] = defaultdict(list)
    with args.input.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("error") is None and rec.get("score") is not None:
                grouped[(rec["model"], rec["condition"])].append(rec)

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{llccccc}",
        r"\toprule",
        r"Model & Condition & N & Acc (\%) & Hit (\%) & Avg TTFT (ms) & Cost (\$) \\",
        r"\midrule",
    ]

    order_rank = {
        "naive_order": 0,
        "static_first": 1,
        "size_desc": 2,
        "cacheopt_online": 3,
        "cacheopt_oracle": 4,
    }

    for (model, cond), recs in sorted(grouped.items(), key=lambda kv: (kv[0][0], order_rank.get(kv[0][1], 99))):
        acc = statistics.mean(float(r["score"]) * 100.0 for r in recs)
        hit = statistics.mean(float(r.get("cache_hit_rate_pct", 0.0)) for r in recs)
        ttft = statistics.mean(float(r.get("avg_ttft_ms", r.get("latency_ms", 0.0))) for r in recs)
        cost = statistics.mean(float(r.get("cost_usd", 0.0)) for r in recs)
        safe_model = model.replace("_", r"\_")
        safe_cond = cond.replace("_", r"\_")
        lines.append(
            f"{safe_model} & {safe_cond} & {len(recs)} & {acc:.1f} & {hit:.1f} & {ttft:.1f} & {cost:.4f} \\\\"
        )

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{End-to-end accuracy, prefix-cache hit rate, streaming TTFT, and billed cost generated directly from raw JSONL logs.}",
        r"\label{tab:main_results}",
        r"\end{table}",
    ])

    args.table_out.parent.mkdir(parents=True, exist_ok=True)
    args.table_out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[OK] Wrote LaTeX table to {args.table_out} ({len(grouped)} rows)")


if __name__ == "__main__":
    main()
