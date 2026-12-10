#!/usr/bin/env python3
"""
RQ4 Boundary-Condition & Ablation Suite for CacheOpt.

Generates data/rq4_ablations.jsonl covering:
- Exp 4A: Reordering Hysteresis Guard ablation (mid-session thrashing vs protected online updates)
- Exp 4B: Correlated block mutations (breaking Theorem 1 independence from rho_corr=0.0 to 1.0)
- Exp 4C: Finite trajectory horizon crossover T* across heterogeneous provider discounts
"""

from __future__ import annotations

import itertools
import json
import random
import statistics
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cacheopt import (
    PROVIDERS,
    ContextBlockSpec,
    OnlineBlockOrderScheduler,
    PricingAwareCompactionController,
    bill_turn_explicit_or_auto,
    optimal_block_order,
)

OUT_PATH = Path(__file__).resolve().parents[1] / "data" / "rq4_ablations.jsonl"


def run_exp4a_hysteresis_ablation(n_runs: int = 80, n_turns: int = 25, seed: int = 42) -> List[dict]:
    """Quantify self-inflicted cache busting without hysteresis guard vs guarded CacheOpt."""
    prov = PROVIDERS["anthropic_sonnet55"]
    blocks = [
        ContextBlockSpec("sys", 1500, 0.00),
        ContextBlockSpec("tools", 2500, 0.00),
        ContextBlockSpec("session_meta", 150, 0.12),
        ContextBlockSpec("repo_map", 5500, 0.18),
        ContextBlockSpec("rag_docs", 2200, 0.28),
        ContextBlockSpec("live_logs", 3500, 0.85),
    ]
    bmap = {b.block_id: b for b in blocks}

    # Test single-session cold start (where online estimator estimates p_i live within one trajectory!)
    # Compare naive mid-session reorder (margin=0.0, warmup=1) vs guarded margins
    configs = [
        ("static_first", None, None),
        ("cacheopt_oracle", None, None),
        ("online_no_guard_h0.0", 0.0, 1),
        ("online_guard_h0.5", 0.5, 2),
        ("online_guard_h1.0", 1.0, 3),
        ("online_guard_h1.6", 1.6, 3),
        ("online_guard_h3.0", 3.0, 3),
        ("online_inter_sess_only", 1e9, 3),
    ]

    # Pre-generate trajectories (2 sessions per run to show both cold-start S0 and warm S1)
    rng = random.Random(seed)
    all_runs: List[List[List[Dict[str, int]]]] = []
    for _ in range(n_runs):
        run_sessions = []
        for _s in range(2):
            vers = {b.block_id: 0 for b in blocks}
            trace = [dict(vers)]
            for _t in range(1, n_turns):
                for b in blocks:
                    if rng.random() < b.p_mut:
                        vers[b.block_id] += 1
                trace.append(dict(vers))
            run_sessions.append(trace)
        all_runs.append(run_sessions)

    rows: List[dict] = []
    for cfg_name, h_mult, min_warm in configs:
        s0_costs, s1_costs, total_reorders, bust_tokens_list = [], [], [], []
        for run_sessions in all_runs:
            sched = (
                OnlineBlockOrderScheduler(hysteresis_mult=h_mult, min_warmup_turns=min_warm)
                if h_mult is not None
                else None
            )
            reorders_in_run = 0
            self_bust_tokens = 0
            for s_idx, trace in enumerate(run_sessions):
                if sched is not None:
                    sched.start_new_session(blocks)
                prev_seq: List[Tuple[str, int, int]] = []
                prev_order: List[str] = []
                ep_cost = 0.0
                for t, vers in enumerate(trace):
                    if cfg_name == "static_first":
                        order_ids = [b.block_id for b in sorted(blocks, key=lambda x: (x.p_mut, x.block_id))]
                    elif cfg_name == "cacheopt_oracle":
                        order_ids = [b.block_id for b in optimal_block_order(blocks)]
                    else:
                        assert sched is not None
                        ordered_b, did_reorder = sched.step(blocks, vers, remaining_turns=n_turns - t)
                        order_ids = [b.block_id for b in ordered_b]
                        if did_reorder and t > 0:
                            reorders_in_run += 1
                            kept_lcp = 0
                            for bid in prev_order:
                                if vers[bid] == trace[t - 1][bid]:
                                    kept_lcp += bmap[bid].size
                                else:
                                    break
                            new_lcp = 0
                            for a, b_id in zip(prev_order, order_ids):
                                if a == b_id and vers[b_id] == trace[t - 1][b_id]:
                                    new_lcp += bmap[b_id].size
                                else:
                                    break
                            self_bust_tokens += max(0, kept_lcp - new_lcp)
                    curr_seq = [(bid, vers[bid], bmap[bid].size) for bid in order_ids]
                    for ht in range(t):
                        curr_seq.append((f"h_{ht}", 0, 200))
                    tb = bill_turn_explicit_or_auto(prev_seq, curr_seq, 180, prov)
                    ep_cost += tb.cost_usd
                    prev_seq = curr_seq
                    prev_order = order_ids
                if s_idx == 0:
                    s0_costs.append(ep_cost)
                else:
                    s1_costs.append(ep_cost)
            total_reorders.append(reorders_in_run)
            bust_tokens_list.append(self_bust_tokens)
        rows.append({
            "experiment": "exp4a_hysteresis",
            "config": cfg_name,
            "hysteresis_mult": h_mult,
            "s0_mean_usd": round(statistics.mean(s0_costs), 5),
            "s1_mean_usd": round(statistics.mean(s1_costs), 5),
            "avg_reorders_per_run": round(statistics.mean(total_reorders), 3),
            "avg_self_bust_tokens": round(statistics.mean(bust_tokens_list), 1),
        })
    return rows


def run_exp4b_correlated_mutations(n_runs: int = 80, n_turns: int = 30, seed: int = 123) -> List[dict]:
    """Sweep mutation correlation between small low-p session_meta and large repo_map."""
    prov = PROVIDERS["anthropic_sonnet55"]
    # Marginal mutation rates held FIXED across all correlation levels:
    # p_meta = 0.12 (size 150), p_repo = 0.18 (size 5500)
    # When corr=0: independent. When corr=1: whenever session_meta mutates, repo_map ALSO mutates!
    p_meta = 0.12
    p_repo = 0.18
    blocks = [
        ContextBlockSpec("sys", 1500, 0.00),
        ContextBlockSpec("tools", 2500, 0.00),
        ContextBlockSpec("session_meta", 150, p_meta),
        ContextBlockSpec("repo_map", 5500, p_repo),
        ContextBlockSpec("rag_docs", 2200, 0.28),
        ContextBlockSpec("live_logs", 3500, 0.85),
    ]
    bmap = {b.block_id: b for b in blocks}
    mutable_ids = ["session_meta", "repo_map", "rag_docs", "live_logs"]

    rows: List[dict] = []
    for corr in (0.0, 0.25, 0.50, 0.75, 0.90, 1.00):
        # Construct exact bivariate Bernoulli preserving exact marginals p_meta=0.12, p_repo=0.18
        # P(repo=1 | meta=1) = p_repo + corr * (1 - p_repo)  (valid because p_meta <= p_repo!)
        # Actually max joint P(meta=1, repo=1) is p_meta, so P(repo=1 | meta=1) can reach 1.0!
        p_repo_given_meta1 = p_repo + corr * (1.0 - p_repo)
        p_repo_given_meta0 = (p_repo - p_meta * p_repo_given_meta1) / (1.0 - p_meta)
        assert 0.0 <= p_repo_given_meta0 <= 1.0

        rng = random.Random(seed + int(corr * 1000))
        traces: List[List[Dict[str, int]]] = []
        for _ in range(n_runs):
            vers = {b.block_id: 0 for b in blocks}
            tr = [dict(vers)]
            for _t in range(1, n_turns):
                m_mut = rng.random() < p_meta
                r_mut = rng.random() < (p_repo_given_meta1 if m_mut else p_repo_given_meta0)
                if m_mut:
                    vers["session_meta"] += 1
                if r_mut:
                    vers["repo_map"] += 1
                if rng.random() < 0.28:
                    vers["rag_docs"] += 1
                if rng.random() < 0.85:
                    vers["live_logs"] += 1
                tr.append(dict(vers))
            traces.append(tr)

        def eval_order(order_ids: Sequence[str]) -> float:
            costs = []
            for tr in traces:
                prev_seq: List[Tuple[str, int, int]] = []
                tot = 0.0
                for t, vers in enumerate(tr):
                    curr_seq = [(bid, vers[bid], bmap[bid].size) for bid in order_ids]
                    for ht in range(t):
                        curr_seq.append((f"h_{ht}", 0, 200))
                    tb = bill_turn_explicit_or_auto(prev_seq, curr_seq, 180, prov)
                    tot += tb.cost_usd
                    prev_seq = curr_seq
                costs.append(tot)
            return statistics.mean(costs)

        sf_order = [b.block_id for b in sorted(blocks, key=lambda x: (x.p_mut, x.block_id))]
        co_order = [b.block_id for b in optimal_block_order(blocks)]
        sd_order = [b.block_id for b in sorted(blocks, key=lambda x: (0 if x.p_mut == 0 else 1, -x.size, x.block_id))]

        # Brute force best static order over all 4! = 24 permutations of mutable blocks
        best_bf_cost = float("inf")
        best_bf_order: Tuple[str, ...] = ()
        for perm in itertools.permutations(mutable_ids):
            cand = ["sys", "tools"] + list(perm)
            c = eval_order(cand)
            if c < best_bf_cost:
                best_bf_cost = c
                best_bf_order = tuple(perm)

        sf_cost = eval_order(sf_order)
        co_cost = eval_order(co_order)
        sd_cost = eval_order(sd_order)
        rows.append({
            "experiment": "exp4b_correlation",
            "corr_meta_repo": corr,
            "static_first_usd": round(sf_cost, 5),
            "size_desc_usd": round(sd_cost, 5),
            "cacheopt_thm1_usd": round(co_cost, 5),
            "exact_corr_opt_usd": round(best_bf_cost, 5),
            "thm1_vs_sf_pct": round(100.0 * (co_cost - sf_cost) / sf_cost, 2),
            "thm1_regret_vs_corr_opt_pct": round(100.0 * (co_cost - best_bf_cost) / best_bf_cost, 2),
            "exact_corr_opt_mutable_order": list(best_bf_order),
        })
    return rows


def _sim_compaction_cost(prov, pol: str, T: int, u_trace: List[int]) -> float:
    p0, out_per_turn, gamma, s_max = 8000, 350, 0.15, 2500
    ctrl = PricingAwareCompactionController(prov, compression_ratio=gamma, summary_cap_tokens=s_max)
    total_cost, summary_ver, summary_tok, turns_since = 0.0, 0, 0, 0
    tail_turns: List[Tuple[int, int]] = []
    prev_seq: List[Tuple[str, int, int]] = []
    for t in range(T):
        u_t = u_trace[t]
        curr_seq: List[Tuple[str, int, int]] = [("p0", 0, p0)]
        if summary_tok > 0:
            curr_seq.append(("sum", summary_ver, summary_tok))
        for tid, tok in tail_turns:
            curr_seq.append((f"t_{tid}", 0, tok))
        curr_seq.append((f"t_{t}", 0, u_t))
        tb = bill_turn_explicit_or_auto(prev_seq, curr_seq, out_per_turn, prov)
        total_cost += tb.cost_usd
        prev_seq = curr_seq
        tail_turns.append((t, u_t))
        turns_since += 1
        ctrl.observe_turn_growth(u_t)
        rem = T - 1 - t
        if rem <= 0:
            continue
        trigger = False
        if pol == "anchored_k10" and turns_since >= 10:
            trigger = True
        elif pol == "cacheopt_pricing_dp":
            dec = ctrl.decide(
                current_total_input_tokens=tb.total_input_tokens,
                current_summary_tokens=summary_tok,
                current_tail_tokens=sum(x[1] for x in tail_turns),
                remaining_turns_estimate=rem,
            )
            trigger = dec.should_compact
        if trigger:
            tail_tok = sum(x[1] for x in tail_turns)
            new_sum = min(s_max, int(summary_tok + gamma * tail_tok))
            sum_seq = curr_seq + [("comp_prompt", t, 200)]
            sum_tb = bill_turn_explicit_or_auto(prev_seq, sum_seq, new_sum, prov)
            total_cost += sum_tb.cost_usd
            summary_ver += 1
            summary_tok = new_sum
            tail_turns = []
            turns_since = 0
            ctrl.notify_compacted()
    return total_cost


def run_exp4c_horizon_crossover(n_runs: int = 50, seed: int = 777) -> List[dict]:
    """Sweep trajectory horizon T across 3 provider discount regimes at u=2500 tok/turn."""
    horizons = [4, 8, 15, 25, 40, 60, 100]
    providers = ["deepseek_v41_flash", "anthropic_sonnet55", "zai_glm53_flash"]
    rows: List[dict] = []
    for pkey in providers:
        prov = PROVIDERS[pkey]
        for T in horizons:
            rng = random.Random(seed + T * 17)
            traces = [[max(150, int(rng.gauss(2500, 0.22 * 2500))) for _ in range(T)] for _ in range(n_runs)]
            res_map: Dict[str, float] = {}
            for pol in ("no_compaction", "anchored_k10", "cacheopt_pricing_dp"):
                res_map[pol] = statistics.mean(_sim_compaction_cost(prov, pol, T, tr) for tr in traces)
            rows.append({
                "experiment": "exp4c_horizon",
                "provider": pkey,
                "alpha": round(prov.alpha, 4),
                "horizon_T": T,
                "no_compaction_usd": round(res_map["no_compaction"], 5),
                "anchored_k10_usd": round(res_map["anchored_k10"], 5),
                "cacheopt_dp_usd": round(res_map["cacheopt_pricing_dp"], 5),
                "cacheopt_vs_nocomp_pct": round(
                    100.0 * (res_map["cacheopt_pricing_dp"] - res_map["no_compaction"]) / res_map["no_compaction"], 2
                ),
                "k10_vs_nocomp_pct": round(
                    100.0 * (res_map["anchored_k10"] - res_map["no_compaction"]) / res_map["no_compaction"], 2
                ),
            })
    return rows


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    r4a = run_exp4a_hysteresis_ablation()
    r4b = run_exp4b_correlated_mutations()
    r4c = run_exp4c_horizon_crossover()

    all_rows = r4a + r4b + r4c
    with OUT_PATH.open("w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r) + "\n")

    print("=== Exp 4A: Hysteresis Guard Ablation ===")
    for r in r4a:
        print(
            f"  {r['config']:20s} | S0=${r['s0_mean_usd']:.4f} | S1=${r['s1_mean_usd']:.4f} "
            f"| reorders={r['avg_reorders_per_run']:.2f} | self_bust_tok={r['avg_self_bust_tokens']:.0f}"
        )

    print("\n=== Exp 4B: Correlated Block Mutations (Breaking Independence) ===")
    for r in r4b:
        print(
            f"  corr={r['corr_meta_repo']:.2f} | SF=${r['static_first_usd']:.4f} | Thm1=${r['cacheopt_thm1_usd']:.4f} "
            f"| CorrOpt=${r['exact_corr_opt_usd']:.4f} | Thm1 vs SF={r['thm1_vs_sf_pct']:+.2f}% "
            f"| Thm1 regret={r['thm1_regret_vs_corr_opt_pct']:+.2f}% | opt={r['exact_corr_opt_mutable_order']}"
        )

    print("\n=== Exp 4C: Horizon Crossover T* (u=2500 tok/turn) ===")
    for r in r4c:
        print(
            f"  {r['provider']:20s} T={r['horizon_T']:3d} | NoComp=${r['no_compaction_usd']:.4f} "
            f"| k10={r['k10_vs_nocomp_pct']:+6.2f}% | CacheOpt={r['cacheopt_vs_nocomp_pct']:+6.2f}%"
        )
    print(f"\n[OK] Wrote {len(all_rows)} records to {OUT_PATH}")


if __name__ == "__main__":
    main()
