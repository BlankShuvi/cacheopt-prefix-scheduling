#!/usr/bin/env python3
"""Main-Venue Boundary & Self-Critique Stress Tests (Exp 4D, 4E, 4F).

Directly addresses three major theoretical critiques:
- Exp 4D: Horizon-Agnostic Compaction (removing oracle knowledge of remaining turns R = T - t,
          plus +/-50%/+100% misestimation stress tests across all 6 providers x T in [6, 100]).
- Exp 4E: Radix-Tree Multi-Branch Caching (finite state cardinality C in {2, 4, 8, 16, 64, inf}
          under an exact prefix-tree KV cache like vLLM/SGLang RadixAttention).
- Exp 4F: Joint (permutation pi, breakpoints B) Brute-Force Optimum vs. Two-Stage Decoupled
          (Theorem 1 -> Theorem 2) gap across 100 randomized instances on Anthropic Haiku & Sonnet.

Outputs: data/main_venue_ablations.jsonl
"""

from __future__ import annotations

import itertools
import json
import random
import statistics
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cacheopt import (
    PROVIDERS,
    ContextBlockSpec,
    PricingAwareCompactionController,
    optimal_block_order,
    optimal_breakpoints_dp,
)

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "data" / "main_venue_ablations.jsonl"


# ==============================================================================
# EXP 4D: Horizon-Agnostic & Misestimated Remaining-Turns Stress Test
# ==============================================================================

def simulate_compaction_custom_r(
    prov_key: str,
    turns: int,
    mean_u: int,
    mode: str,
    rng: random.Random,
) -> float:
    """Simulate anchored compaction with different remaining-turns estimators (no peeking in agnostic)."""
    prov = PROVIDERS[prov_key]
    ctrl = PricingAwareCompactionController(prov)
    anchor_tok = 6000
    summary_tok = 0
    tail_tok = 0
    total_usd = 0.0
    out_tok = 350

    for t in range(turns):
        u_t = max(100, int(rng.gauss(mean_u, 0.20 * mean_u)))
        if t == 0:
            in_tok = anchor_tok + u_t
            total_usd += (in_tok * prov.write_usd_per_m + out_tok * prov.out_usd_per_m) / 1e6
            tail_tok = u_t + out_tok
            ctrl.observe_turn_growth(u_t + out_tok)
            continue

        cached_tok = anchor_tok + summary_tok + tail_tok
        total_usd += (
            cached_tok * prov.hit_usd_per_m
            + u_t * prov.write_usd_per_m
            + out_tok * prov.out_usd_per_m
        ) / 1e6
        tail_tok += u_t + out_tok
        ctrl.observe_turn_growth(u_t + out_tok)

        true_rem = turns - 1 - t
        if true_rem <= 0:
            continue

        should_compact = False
        if mode == "no_compaction":
            should_compact = False
        elif mode.startswith("anchored_k"):
            k_fix = int(mode.replace("anchored_k", ""))
            should_compact = (ctrl.turns_since_compaction >= k_fix)
        else:
            if mode == "oracle_R":
                rem_est: int | None = true_rem
            elif mode == "agnostic":
                rem_est = None
            elif mode == "under_50pct":
                rem_est = max(1, int(round(0.5 * true_rem)))
            elif mode == "over_100pct":
                rem_est = int(round(2.0 * true_rem))
            elif mode == "blind_R15":
                rem_est = 15
            else:
                raise ValueError(mode)

            dec = ctrl.decide(
                current_total_input_tokens=anchor_tok + summary_tok + tail_tok,
                current_summary_tokens=summary_tok,
                current_tail_tokens=tail_tok,
                remaining_turns_estimate=rem_est,
            )
            should_compact = dec.should_compact

        if should_compact:
            new_sum = min(ctrl.summary_cap_tokens, int(summary_tok + ctrl.compression_ratio * tail_tok))
            comp_call = (
                (anchor_tok + summary_tok + tail_tok) * prov.hit_usd_per_m
                + ctrl.summarizer_prompt_tokens * prov.write_usd_per_m
                + new_sum * prov.out_usd_per_m
            ) / 1e6
            rewrite = new_sum * (prov.write_usd_per_m - prov.hit_usd_per_m) / 1e6
            total_usd += comp_call + rewrite
            summary_tok = new_sum
            tail_tok = 0
            ctrl.notify_compacted()

    return total_usd


def run_exp4d_horizon_agnostic() -> List[dict]:
    """Compare Horizon-Agnostic CacheOpt vs Oracle-T CacheOpt vs Fixed k across 6 providers x 7 horizons."""
    horizons = [6, 10, 15, 25, 40, 60, 100]
    u_bar = 2500
    n_runs = 40
    policies = [
        "no_compaction",
        "anchored_k5",
        "anchored_k10",
        "anchored_k20",
        "oracle_R",
        "agnostic",
        "under_50pct",
        "over_100pct",
    ]
    # Collect per-(provider, T, policy) mean cost
    grid: Dict[Tuple[str, int, str], float] = {}
    for pkey in sorted(PROVIDERS):
        for T in horizons:
            for pol in policies:
                rng = random.Random(2026 + T * 31 + sum(ord(c) for c in pkey))
                costs = [simulate_compaction_custom_r(pkey, T, u_bar, pol, rng) for _ in range(n_runs)]
                grid[(pkey, T, pol)] = statistics.mean(costs)

    # Aggregate regret vs per-(provider, T) best fixed policy across all 42 cells (6 providers x 7 horizons)
    records: List[dict] = []
    for pol in policies:
        regrets = []
        regrets_short = []  # T <= 15
        regrets_long = []   # T >= 40
        for pkey in sorted(PROVIDERS):
            for T in horizons:
                best_fixed = min(grid[(pkey, T, fp)] for fp in ("no_compaction", "anchored_k5", "anchored_k10", "anchored_k20"))
                reg = 100.0 * (grid[(pkey, T, pol)] - best_fixed) / best_fixed
                regrets.append(reg)
                if T <= 15:
                    regrets_short.append(reg)
                if T >= 40:
                    regrets_long.append(reg)
        rec = {
            "experiment": "exp4d_horizon_agnostic",
            "policy": pol,
            "cells": len(regrets),
            "mean_regret_pct": round(statistics.mean(regrets), 2),
            "max_regret_pct": round(max(regrets), 2),
            "short_T_mean_regret_pct": round(statistics.mean(regrets_short), 2),
            "long_T_mean_regret_pct": round(statistics.mean(regrets_long), 2),
        }
        records.append(rec)
        print(
            f"[Exp4D] {pol:15s} | all-42 mean={rec['mean_regret_pct']:+6.2f}% max={rec['max_regret_pct']:+6.2f}% "
            f"| short(T<=15)={rec['short_T_mean_regret_pct']:+5.2f}% | long(T>=40)={rec['long_T_mean_regret_pct']:+6.2f}%"
        )
    return records


# ==============================================================================
# EXP 4E: Radix-Tree Multi-Branch KV Cache (Finite State Cardinality C)
# ==============================================================================

def simulate_radix_ordering(
    blocks: Sequence[ContextBlockSpec],
    order_ids: Sequence[str],
    cardinality_map: Dict[str, int | None],
    turns: int,
    n_runs: int,
    max_tree_prefixes: int = 256,
    seed: int = 77,
) -> Tuple[float, float]:
    """Simulate an exact Radix-Tree KV prefix cache (vLLM/SGLang RadixAttention) with LRU prefix retention.

    Returns (mean_hit_rate_pct, mean_cost_usd_sonnet).
    """
    bmap = {b.block_id: b for b in blocks}
    prov = PROVIDERS["anthropic_sonnet55"]
    rng = random.Random(seed)
    hit_rates = []
    costs = []

    for _ in range(n_runs):
        # LRU set of cached exact prefix tuples: ((bid, val), ...)
        radix: OrderedDict[Tuple[Tuple[str, int], ...], bool] = OrderedDict()
        state = {b.block_id: 0 for b in blocks}
        next_unique = {b.block_id: 1 for b in blocks}
        tot_tok = 0
        tot_hit = 0
        ep_usd = 0.0

        for t in range(turns):
            if t > 0:
                for b in blocks:
                    if rng.random() < b.p_mut:
                        cap = cardinality_map.get(b.block_id)
                        if cap is None:
                            state[b.block_id] = next_unique[b.block_id]
                            next_unique[b.block_id] += 1
                        else:
                            # Switch to a different state in {0, ..., cap-1}
                            choices = [v for v in range(cap) if v != state[b.block_id]]
                            state[b.block_id] = rng.choice(choices) if choices else 0

            # Walk prefix in radix tree
            prefix: List[Tuple[str, int]] = []
            hit_tok = 0
            miss_tok = 0
            prefix_alive = True
            for bid in order_ids:
                sz = bmap[bid].size
                prefix.append((bid, state[bid]))
                key = tuple(prefix)
                if prefix_alive and key in radix:
                    radix.move_to_end(key)
                    hit_tok += sz
                else:
                    prefix_alive = False
                    miss_tok += sz
                    radix[key] = True
                    radix.move_to_end(key)
                    while len(radix) > max_tree_prefixes:
                        radix.popitem(last=False)

            tot_tok += hit_tok + miss_tok
            tot_hit += hit_tok
            ep_usd += (hit_tok * prov.hit_usd_per_m + miss_tok * prov.miss_usd_per_m) / 1e6

        hit_rates.append(100.0 * tot_hit / tot_tok)
        costs.append(ep_usd)

    return statistics.mean(hit_rates), statistics.mean(costs)


def run_exp4e_radix_cardinality() -> List[dict]:
    """Sweep state-space cardinality C of small low-churn blocks under RadixAttention prefix trees."""
    # Realistic W1-like block set where session_meta & active_skills may toggle among C discrete states
    blocks = [
        ContextBlockSpec("sys_prompt", 2500, 0.00, pin_group=0),
        ContextBlockSpec("core_tools", 3500, 0.00, pin_group=1),
        ContextBlockSpec("session_meta", 250, 0.10, pin_group=2),
        ContextBlockSpec("active_skills", 600, 0.14, pin_group=2),
        ContextBlockSpec("repo_map", 18000, 0.18, pin_group=2),
        ContextBlockSpec("rag_docs", 10000, 0.25, pin_group=2),
        ContextBlockSpec("live_logs", 3000, 0.85, pin_group=2),
    ]
    sf_ids = [b.block_id for b in sorted(blocks, key=lambda b: (b.pin_group, b.p_mut, b.block_id))]
    opt_ids = [b.block_id for b in optimal_block_order(blocks)]

    records: List[dict] = []
    for C in [2, 4, 8, 16, 64, None]:
        cmap = {
            "sys_prompt": 1,
            "core_tools": 1,
            "session_meta": C,
            "active_skills": C,
            "repo_map": None,   # Real repo diffs / file edits generate unbounded unique states
            "rag_docs": None,   # Real retrieved snippets generate unbounded unique states
            "live_logs": None,  # Live logs always contain unique timestamps/traces
        }
        sf_hit, sf_usd = simulate_radix_ordering(blocks, sf_ids, cmap, turns=35, n_runs=80)
        opt_hit, opt_usd = simulate_radix_ordering(blocks, opt_ids, cmap, turns=35, n_runs=80)
        delta_pct = 100.0 * (opt_usd - sf_usd) / sf_usd
        rec = {
            "experiment": "exp4e_radix_cardinality",
            "small_block_cardinality": "inf" if C is None else str(C),
            "static_first_hit_pct": round(sf_hit, 2),
            "static_first_usd": round(sf_usd, 4),
            "cacheopt_hit_pct": round(opt_hit, 2),
            "cacheopt_usd": round(opt_usd, 4),
            "cacheopt_vs_sf_pct": round(delta_pct, 2),
        }
        records.append(rec)
        print(
            f"[Exp4E] Radix C={rec['small_block_cardinality']:>3s} | SF hit={sf_hit:5.2f}% (${sf_usd:.4f}) "
            f"| CacheOpt hit={opt_hit:5.2f}% (${opt_usd:.4f}) | delta={delta_pct:+.2f}%"
        )
    return records


# ==============================================================================
# EXP 4F: Joint (Permutation pi, Breakpoints B) Brute-Force vs Decoupled Thm1->Thm2
# ==============================================================================

def run_exp4f_joint_optimality_gap() -> List[dict]:
    """Exhaustively compare Joint min_{pi,B} Cost(pi,B) against Decoupled (Thm 1 -> Thm 2) over 100 instances."""
    records: List[dict] = []
    for pkey in ("anthropic_haiku45", "anthropic_sonnet55"):
        prov = PROVIDERS[pkey]
        rng = random.Random(1337 if pkey == "anthropic_haiku45" else 2026)
        n_inst = 100
        H = 20
        gaps_decoupled = []
        gaps_sf = []
        exact_matches = 0
        worst_case_detail = None
        worst_gap = -1.0

        for idx in range(n_inst):
            # 1 pinned static system block (800-1800 tok) + 5 mutable heterogeneous blocks (total 6 blocks, 5! = 120 perms)
            sys_sz = rng.randint(800, 1800)
            sys_blk = ContextBlockSpec("sys", sys_sz, 0.0, pin_group=0)
            mut_blks = [
                ContextBlockSpec(
                    f"b{i}",
                    rng.choice([200, 500, 1200, 2200, 3200, 5000, 8000]),
                    round(rng.uniform(0.03, 0.85), 3),
                    pin_group=1,
                )
                for i in range(5)
            ]
            all_blks = [sys_blk] + mut_blks

            # 1) Decoupled CacheOpt (Thm 1 order -> Thm 2 DP)
            dec_ord = optimal_block_order(all_blks)
            dec_plan = optimal_breakpoints_dp([(b.block_id, b.size, b.p_mut) for b in dec_ord], prov, horizon_turns=H)
            dec_cost = dec_plan.expected_cost_per_turn_usd

            # 2) Static-First order -> Thm 2 DP (strong baseline!)
            sf_ord = [sys_blk] + sorted(mut_blks, key=lambda b: (b.p_mut, b.block_id))
            sf_plan = optimal_breakpoints_dp([(b.block_id, b.size, b.p_mut) for b in sf_ord], prov, horizon_turns=H)
            sf_cost = sf_plan.expected_cost_per_turn_usd

            # 3) Exhaustive Joint Optimum over ALL 5! = 120 permutations x exact Thm 2 DP
            best_joint_cost = float("inf")
            for perm in itertools.permutations(mut_blks):
                cand_ord = [sys_blk] + list(perm)
                plan = optimal_breakpoints_dp([(b.block_id, b.size, b.p_mut) for b in cand_ord], prov, horizon_turns=H)
                if plan.expected_cost_per_turn_usd < best_joint_cost:
                    best_joint_cost = plan.expected_cost_per_turn_usd

            gap_dec = 100.0 * (dec_cost - best_joint_cost) / max(1e-12, best_joint_cost)
            gap_sf = 100.0 * (sf_cost - best_joint_cost) / max(1e-12, best_joint_cost)
            gaps_decoupled.append(gap_dec)
            gaps_sf.append(gap_sf)
            if gap_dec <= 1e-6:
                exact_matches += 1
            if gap_dec > worst_gap:
                worst_gap = gap_dec
                worst_case_detail = {
                    "instance": idx,
                    "sys_size": sys_sz,
                    "blocks": [(b.block_id, b.size, b.p_mut) for b in mut_blks],
                    "decoupled_usd": round(dec_cost, 6),
                    "joint_opt_usd": round(best_joint_cost, 6),
                    "gap_pct": round(gap_dec, 3),
                }

        rec = {
            "experiment": "exp4f_joint_gap",
            "provider": pkey,
            "L_min": prov.min_cache_tokens,
            "instances": n_inst,
            "decoupled_exact_match_pct": round(100.0 * exact_matches / n_inst, 1),
            "decoupled_mean_gap_pct": round(statistics.mean(gaps_decoupled), 3),
            "decoupled_p95_gap_pct": round(sorted(gaps_decoupled)[int(0.95 * n_inst)], 3),
            "decoupled_max_gap_pct": round(max(gaps_decoupled), 3),
            "static_first_mean_gap_pct": round(statistics.mean(gaps_sf), 3),
            "static_first_max_gap_pct": round(max(gaps_sf), 3),
            "worst_case_counterexample": worst_case_detail,
        }
        records.append(rec)
        print(
            f"[Exp4F] {pkey:18s} (L_min={prov.min_cache_tokens}) | Decoupled exact={rec['decoupled_exact_match_pct']:4.1f}% "
            f"mean_gap=+{rec['decoupled_mean_gap_pct']:.3f}% p95=+{rec['decoupled_p95_gap_pct']:.3f}% max=+{rec['decoupled_max_gap_pct']:.3f}% "
            f"| SF+DP mean_gap=+{rec['static_first_mean_gap_pct']:.3f}% max=+{rec['static_first_max_gap_pct']:.3f}%"
        )
    return records


def main() -> None:
    all_recs = []
    all_recs.extend(run_exp4d_horizon_agnostic())
    all_recs.extend(run_exp4e_radix_cardinality())
    all_recs.extend(run_exp4f_joint_optimality_gap())
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as f:
        for r in all_recs:
            f.write(json.dumps(r) + "\n")
    print(f"\n[OK] Wrote {len(all_recs)} records to {OUT_PATH}")


if __name__ == "__main__":
    main()
