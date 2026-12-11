#!/usr/bin/env python3
"""R4 Pricing-Update Sensitivity Evaluation: Frozen Snapshot (alpha=0.10, L_min=1024)
vs Updated Claude Sonnet 5.5 Schedule (alpha=0.05, c_w=1.25, L_min=512).

Evaluates BOTH:
  1. 100 real SWE-smith trajectories (compaction renewal law k* sensitivity).
  2. 200 unselected Exp-5 scenarios re-priced under both Anthropic schedules
     (joint Module 1 + Module 2 feasible-breakpoint set + Module 3 coupled renewal).

Outputs: data/pricing_update_sensitivity.json
"""

from __future__ import annotations

import json
import random
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cacheopt import PROVIDERS, SENSITIVITY_PROVIDERS, PricingAwareCompactionController
from run_swe_trace_eval import fetch_swe_smith_traces
from run_unified_fullstack_eval import sample_random_scenario, simulate_unified_session

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "data" / "pricing_update_sensitivity.json"


def run_swe_sensitivity(traces: List[Dict[str, Any]], prov_key: str, prov: Any) -> Dict[str, Any]:
    policies = [
        "no_compaction",
        "anchored_k5",
        "anchored_k10",
        "anchored_k20",
        "token_thresh_10k",
        "cacheopt_agnostic",
        "cacheopt_oracle_T",
    ]
    costs: Dict[str, List[float]] = {p: [] for p in policies}
    comps: Dict[str, List[int]] = {p: [] for p in policies}

    for tr in traces:
        anchor = int(tr["anchor_tokens"])
        u_seq = tr["turn_u"]
        out_seq = tr["turn_out"]
        T = len(u_seq)
        for pol in policies:
            ctrl = PricingAwareCompactionController(prov)
            summary_tok = 0
            tail_tok = 0
            total_usd = 0.0
            n_comp = 0
            for t in range(T):
                u_t = int(u_seq[t])
                o_t = int(out_seq[t]) if t < len(out_seq) else 250
                if t == 0:
                    in_tok = anchor + u_t
                    total_usd += (in_tok * prov.write_usd_per_m + o_t * prov.out_usd_per_m) / 1e6
                    tail_tok = u_t + o_t
                    ctrl.observe_turn_growth(u_t + o_t)
                    continue
                cached = anchor + summary_tok + tail_tok
                total_usd += (
                    cached * prov.hit_usd_per_m
                    + u_t * prov.write_usd_per_m
                    + o_t * prov.out_usd_per_m
                ) / 1e6
                tail_tok += u_t + o_t
                ctrl.observe_turn_growth(u_t + o_t)
                rem = T - 1 - t
                if rem <= 0:
                    continue
                do_comp = False
                if pol.startswith("anchored_k"):
                    do_comp = ctrl.turns_since_compaction >= int(pol.replace("anchored_k", ""))
                elif pol == "token_thresh_10k":
                    do_comp = tail_tok >= 10000
                elif pol == "cacheopt_agnostic":
                    do_comp = ctrl.decide(anchor + summary_tok + tail_tok, summary_tok, tail_tok, None).should_compact
                elif pol == "cacheopt_oracle_T":
                    do_comp = ctrl.decide(anchor + summary_tok + tail_tok, summary_tok, tail_tok, rem).should_compact
                if do_comp:
                    new_sum = min(ctrl.summary_cap_tokens, int(summary_tok + ctrl.compression_ratio * tail_tok))
                    comp_call = (
                        (anchor + summary_tok + tail_tok) * prov.hit_usd_per_m
                        + ctrl.summarizer_prompt_tokens * prov.write_usd_per_m
                        + new_sum * prov.out_usd_per_m
                    ) / 1e6
                    rewrite = new_sum * (prov.write_usd_per_m - prov.hit_usd_per_m) / 1e6
                    total_usd += comp_call + rewrite
                    summary_tok = new_sum
                    tail_tok = 0
                    ctrl.notify_compacted()
                    n_comp += 1
            costs[pol].append(total_usd)
            comps[pol].append(n_comp)

    best_mean = min(statistics.mean(costs[p]) for p in policies)
    summary = {}
    for p in policies:
        m_usd = statistics.mean(costs[p])
        summary[p] = {
            "mean_usd": round(m_usd, 6),
            "regret_vs_best_pct": round((m_usd - best_mean) / best_mean * 100.0, 2),
            "mean_compactions": round(statistics.mean(comps[p]), 2),
        }
    return {
        "provider": prov_key,
        "alpha": prov.alpha,
        "write_mult": prov.write_mult,
        "min_cache_tokens": prov.min_cache_tokens,
        "survival_cutoff_q": round(prov.survival_cutoff_q, 6),
        "policies": summary,
    }


def run_exp5_sensitivity(prov_key: str, prov: Any, n_scenarios: int = 200) -> Dict[str, Any]:
    rng = random.Random(2026)
    PROVIDERS[prov_key] = prov
    try:
        stacks = [
            "sf_auto_nocomp",
            "sf_auto_k5",
            "sf_auto_k10",
            "sf_token_thresh",
            "cacheopt_uncoupled",
            "cacheopt_coupled_k5",
            "cacheopt_coupled_qsafe",
            "cacheopt_oracle_coupled",
        ]
        regrets: Dict[str, List[float]] = {s: [] for s in stacks}
        costs: Dict[str, List[float]] = {s: [] for s in stacks}
        comps: Dict[str, List[float]] = {s: [] for s in stacks}
        for i in range(n_scenarios):
            sc = sample_random_scenario(i, rng)
            sc["provider"] = prov_key
            T = sc["T"]
            u_bar = sc["u_bar"]
            traces_vers = []
            traces_u = []
            for _ in range(3):
                v = {"sys": 0, "tools": 0}
                for bid, _, _ in sc["mut_blocks"]:
                    v[bid] = 0
                v_seq = [dict(v)]
                u_seq = [max(80, int(rng.gauss(u_bar, 0.25 * u_bar)))]
                for _t in range(1, T):
                    for bid, _, p in sc["mut_blocks"]:
                        if rng.random() < p:
                            v[bid] += 1
                    v_seq.append(dict(v))
                    u_seq.append(max(80, int(rng.gauss(u_bar, 0.25 * u_bar))))
                traces_vers.append(v_seq)
                traces_u.append(u_seq)

            res_s3 = {}
            res_c = {}
            for st in stacks:
                _, s3_usd, s3_comp = simulate_unified_session(sc, st, traces_vers, traces_u)
                res_s3[st] = s3_usd
                res_c[st] = s3_comp
            oracle_usd = res_s3["cacheopt_oracle_coupled"]
            for st in stacks:
                costs[st].append(res_s3[st])
                comps[st].append(res_c[st])
                regrets[st].append((res_s3[st] - oracle_usd) / max(1e-12, oracle_usd) * 100.0)
        out = {}
        for st in stacks:
            out[st] = {
                "mean_usd": round(statistics.mean(costs[st]), 6),
                "mean_regret_pct": round(statistics.mean(regrets[st]), 2),
                "mean_compactions": round(statistics.mean(comps[st]), 2),
            }
        return out
    finally:
        if prov_key in SENSITIVITY_PROVIDERS:
            PROVIDERS.pop(prov_key, None)


def main() -> None:
    traces = fetch_swe_smith_traces(100)
    p_old = PROVIDERS["anthropic_sonnet55"]
    p_new = SENSITIVITY_PROVIDERS["anthropic_sonnet55_alpha005_l512"]
    report = {
        "swe_smith_100": {
            "frozen_alpha010_l1024": run_swe_sensitivity(traces, "anthropic_sonnet55", p_old),
            "updated_alpha005_l512": run_swe_sensitivity(traces, "anthropic_sonnet55_alpha005_l512", p_new),
        },
        "exp5_200_scenarios": {
            "frozen_alpha010_l1024": run_exp5_sensitivity("anthropic_sonnet55", p_old, 200),
            "updated_alpha005_l512": run_exp5_sensitivity("anthropic_sonnet55_alpha005_l512", p_new, 200),
        },
    }
    OUT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"[OK] Saved {OUT_PATH}")


if __name__ == "__main__":
    main()
