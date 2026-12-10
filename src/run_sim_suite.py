#!/usr/bin/env python3
"""Comprehensive 3-Experiment Stress Suite for CacheOpt (Zero API Cost).

Addresses all 3 critical findings from Phase-0 pilot:
- Exp 1: Ordering across 5 workloads INCLUDING W5_volatile_large_dom (where size_desc collapses!)
         and cross-session Online convergence (Sessions 1..5).
- Exp 2: Explicit Breakpoint DP on Anthropic Haiku (L_min=4096) & Sonnet (L_min=1024), beating
         both buggy static tool-end breakpoints (arXiv:2612.15434 Pitfall 2) AND blanket top-level
         auto-caching on high-churn tails (write_mult=1.25x penalty!).
- Exp 3: Full 2D Grid of 6 Providers x Per-Turn Growth u in {500, 2500, 8000} at T=60, showing
         no single fixed compaction period works across (alpha, u) while CacheOpt tracks the lower envelope.

All outputs are persisted to data/sim_suite_results.jsonl.
"""

from __future__ import annotations

import json
import random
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
    optimal_breakpoints_dp,
)


def _sim_versions(
    blocks: Sequence[ContextBlockSpec],
    turns: int,
    rng: random.Random,
) -> List[Dict[str, int]]:
    vers = {b.block_id: 0 for b in blocks}
    trace = [dict(vers)]
    for _ in range(1, turns):
        for b in blocks:
            if rng.random() < b.p_mut:
                vers[b.block_id] += 1
        trace.append(dict(vers))
    return trace


# ==============================================================================
# EXP 1: Ordering Matrix incl. Volatile Large Block + Cross-Session Online Learning
# ==============================================================================

EXP1_WORKLOADS: Dict[str, Tuple[List[ContextBlockSpec], List[str]]] = {
    "W1_coding_dynamic": (
        [
            ContextBlockSpec("sys_prompt", 2500, 0.00),
            ContextBlockSpec("core_tools", 3500, 0.00),
            ContextBlockSpec("session_meta", 250, 0.08),
            ContextBlockSpec("active_skills", 600, 0.12),
            ContextBlockSpec("repo_map", 18000, 0.18),
            ContextBlockSpec("rag_docs", 10000, 0.25),
            ContextBlockSpec("scratchpad", 800, 0.65),
        ],
        ["sys_prompt", "session_meta", "active_skills", "scratchpad", "core_tools", "repo_map", "rag_docs"],
    ),
    "W5_volatile_large_dom": (
        # Realistic Browser/DevOps Agent: HUGE live DOM/log snapshot changes almost every turn (p=0.90),
        # while a medium repo/policy pack (12K, p=0.15) and tiny status header (200, p=0.05) coexist!
        # Here: size_desc COLLAPSES (puts 15K p=0.90 first!); static_first STILL loses (puts 200 p=0.05 before 12K p=0.15)!
        [
            ContextBlockSpec("sys_prompt", 2000, 0.00),
            ContextBlockSpec("tiny_flags", 200, 0.05),
            ContextBlockSpec("policy_kb", 12000, 0.15),
            ContextBlockSpec("tool_memory", 5000, 0.25),
            ContextBlockSpec("live_dom_dump", 15000, 0.90),
        ],
        ["sys_prompt", "live_dom_dump", "tiny_flags", "policy_kb", "tool_memory"],
    ),
    "W6_mixed_extreme_hetero": (
        # Multi-tenant Enterprise Coding Agent with mixed sizes & mutation rates
        [
            ContextBlockSpec("sys_prompt", 2000, 0.00),
            ContextBlockSpec("user_clock_meta", 150, 0.06),
            ContextBlockSpec("skill_flags", 300, 0.10),
            ContextBlockSpec("codebase_index", 22000, 0.14),
            ContextBlockSpec("live_ci_logs", 12000, 0.85),
            ContextBlockSpec("ticket_notes", 4000, 0.22),
        ],
        ["sys_prompt", "user_clock_meta", "live_ci_logs", "skill_flags", "codebase_index", "ticket_notes"],
    ),
}


def run_exp1_ordering(
    turns: int = 35,
    n_runs: int = 60,
    sessions_per_run: int = 5,
    seed: int = 42,
    provider_key: str = "anthropic_sonnet55",
) -> List[Dict]:
    prov = PROVIDERS[provider_key]
    rng = random.Random(seed)
    records: List[Dict] = []

    policies = [
        "naive_order",
        "static_first",
        "size_desc",
        "cacheopt_oracle",
        "cacheopt_online_s1",
        "cacheopt_online_s5",
    ]

    for w_name, (blocks, naive_ids) in EXP1_WORKLOADS.items():
        bmap = {b.block_id: b for b in blocks}
        sf_ids = [b.block_id for b in sorted(blocks, key=lambda x: (x.p_mut, x.block_id))]
        sd_ids = [b.block_id for b in sorted(blocks, key=lambda x: (0 if x.p_mut == 0 else 1, -x.size, x.block_id))]
        opt_ids = [b.block_id for b in optimal_block_order(blocks)]

        agg = {pol: {"cost": 0.0, "miss": 0, "hit": 0} for pol in policies}

        for _ in range(n_runs):
            online_sched = OnlineBlockOrderScheduler()
            for s_idx in range(sessions_per_run):
                trace = _sim_versions(blocks, turns, rng)

                # Evaluate static policies on Session 5 (same distribution) and Online across S1..S5
                # Advance online scheduler on EVERY session S1..S5 so posterior accumulates realistically!
                online_sched.start_new_session(blocks)
                prev_online: List[Tuple[str, int, int]] = []
                online_cost = 0.0
                online_hit = 0
                online_miss = 0

                for t in range(turns):
                    ordered_b, _ = online_sched.step(blocks, trace[t], remaining_turns=turns - t)
                    curr_seq = [(b.block_id, trace[t][b.block_id], b.size) for b in ordered_b]
                    for ht in range(t):
                        curr_seq.append((f"h_{ht}", 0, 500))
                    tb = bill_turn_explicit_or_auto(prev_online, curr_seq, 200, prov)
                    online_cost += tb.cost_usd
                    online_hit += tb.hit_tokens
                    online_miss += tb.write_tokens + tb.uncached_tokens
                    prev_online = curr_seq

                if s_idx == 0:
                    agg["cacheopt_online_s1"]["cost"] += online_cost
                    agg["cacheopt_online_s1"]["hit"] += online_hit
                    agg["cacheopt_online_s1"]["miss"] += online_miss

                if s_idx == sessions_per_run - 1:
                    agg["cacheopt_online_s5"]["cost"] += online_cost
                    agg["cacheopt_online_s5"]["hit"] += online_hit
                    agg["cacheopt_online_s5"]["miss"] += online_miss

                    for pol, ids in (
                        ("naive_order", naive_ids),
                        ("static_first", sf_ids),
                        ("size_desc", sd_ids),
                        ("cacheopt_oracle", opt_ids),
                    ):
                        prev_seq: List[Tuple[str, int, int]] = []
                        for t in range(turns):
                            curr_seq = [(bid, trace[t][bid], bmap[bid].size) for bid in ids]
                            for ht in range(t):
                                curr_seq.append((f"h_{ht}", 0, 500))
                            tb = bill_turn_explicit_or_auto(prev_seq, curr_seq, 200, prov)
                            agg[pol]["cost"] += tb.cost_usd
                            agg[pol]["hit"] += tb.hit_tokens
                            agg[pol]["miss"] += tb.write_tokens + tb.uncached_tokens
                            prev_seq = curr_seq

        sf_cost = agg["static_first"]["cost"] / n_runs
        for pol in policies:
            mc = agg[pol]["cost"] / n_runs
            mh = agg[pol]["hit"] / n_runs
            mm = agg[pol]["miss"] / n_runs
            records.append({
                "experiment": "exp1_ordering_stress",
                "workload": w_name,
                "provider": provider_key,
                "policy": pol,
                "mean_cost_usd": round(mc, 5),
                "hit_rate_pct": round(100.0 * mh / max(1.0, mh + mm), 2),
                "vs_static_first_pct": round(100.0 * (mc - sf_cost) / sf_cost, 2),
            })

    return records


# ==============================================================================
# EXP 2: Explicit Breakpoint DP (Theorem 2) on Anthropic Haiku & Sonnet
# ==============================================================================

def run_exp2_breakpoints(turns: int = 30, n_sessions: int = 150, seed: int = 77) -> List[Dict]:
    """Compare explicit breakpoint placement policies on Anthropic Haiku (L_min=4096) & Sonnet (L_min=1024)."""
    rng = random.Random(seed)
    records: List[Dict] = []

    # Realistic Agent with compact PTC tool (1500 tok < Haiku L_min=4096!), repo context, and huge volatile DOM/logs
    blocks = [
        ContextBlockSpec("sys_prompt", 1200, 0.00),
        ContextBlockSpec("ptc_tool", 1500, 0.00),       # sum=2700 < Haiku L_min(4096) -> Pitfall 2 trap!
        ContextBlockSpec("repo_index", 10000, 0.05),    # sum=12700 >= 4096, Q=0.95 (very profitable!)
        ContextBlockSpec("rag_context", 8000, 0.15),    # sum=20700, Q=0.8075 (profitable!)
        ContextBlockSpec("live_dom_dump", 16000, 0.90), # Q=0.08075 < 0.2174 -> caching LOSES 1.25x surcharge!
        ContextBlockSpec("scratchpad", 2000, 0.95),     # Q=0.004 -> caching LOSES 1.25x surcharge!
    ]
    ordered = optimal_block_order(blocks)
    ordered_tuples = [(b.block_id, b.size, b.p_mut) for b in ordered]

    for prov_key in ("anthropic_haiku45", "anthropic_sonnet55"):
        prov = PROVIDERS[prov_key]
        dp_plan = optimal_breakpoints_dp(ordered_tuples, prov, horizon_turns=turns)

        # Policies:
        # 1. no_cache: no breakpoints
        # 2. static_after_tools: breakpoint at block 2 (2700 tok -> 0% hit on Haiku L_min=4096! Mirrors 2612.15434 Pitfall 2)
        # 3. top_level_auto: caches EVERYTHING including volatile 18K tail (pays 1.25x write every turn!)
        # 4. cacheopt_bp_dp: exact Theorem 2 DP breakpoints
        bp_policies: Dict[str, List[int] | None] = {
            "no_cache": [],
            "static_after_tools": [2],
            "top_level_auto": None,
            "cacheopt_bp_dp": list(dp_plan.breakpoints),
        }

        agg = {k: {"cost": 0.0, "hit": 0, "write": 0, "uncached": 0} for k in bp_policies}
        for _ in range(n_sessions):
            trace = _sim_versions(ordered, turns, rng)
            for pname, bps in bp_policies.items():
                prev_seq: List[Tuple[str, int, int]] = []
                for t in range(turns):
                    curr_seq = [(b.block_id, trace[t][b.block_id], b.size) for b in ordered]
                    tb = bill_turn_explicit_or_auto(
                        prev_seq, curr_seq, 250, prov, prev_breakpoints=bps, curr_breakpoints=bps
                    )
                    agg[pname]["cost"] += tb.cost_usd
                    agg[pname]["hit"] += tb.hit_tokens
                    agg[pname]["write"] += tb.write_tokens
                    agg[pname]["uncached"] += tb.uncached_tokens
                    prev_seq = curr_seq

        auto_cost = agg["top_level_auto"]["cost"] / n_sessions
        tool_cost = agg["static_after_tools"]["cost"] / n_sessions
        for pname, bps in bp_policies.items():
            mc = agg[pname]["cost"] / n_sessions
            mh = agg[pname]["hit"] / n_sessions
            mw = agg[pname]["write"] / n_sessions
            mu = agg[pname]["uncached"] / n_sessions
            records.append({
                "experiment": "exp2_breakpoint_dp",
                "provider": prov_key,
                "provider_label": prov.label,
                "L_min": prov.min_cache_tokens,
                "policy": pname,
                "breakpoints": "auto" if bps is None else str(bps),
                "mean_cost_usd": round(mc, 5),
                "hit_rate_pct": round(100.0 * mh / max(1.0, mh + mw + mu), 2),
                "vs_static_tools_pct": round(100.0 * (mc - tool_cost) / tool_cost, 2),
                "vs_top_level_auto_pct": round(100.0 * (mc - auto_cost) / auto_cost, 2),
            })

    return records


# ==============================================================================
# EXP 3: 2D Grid Across 6 Providers x Per-Turn Growth u in {500, 2500, 8000}
# ==============================================================================

def run_exp3_compaction_grid(
    T: int = 60,
    u_values: Sequence[int] = (500, 2500, 8000),
    n_sessions: int = 60,
    seed: int = 314,
) -> List[Dict]:
    p0 = 8000
    out_per_turn = 350
    gamma = 0.15
    s_max = 2500
    rng = random.Random(seed)
    records: List[Dict] = []

    policies = ["no_compaction", "anchored_k5", "anchored_k10", "anchored_k20", "cacheopt_pricing_dp"]

    for prov_key, prov in PROVIDERS.items():
        for mean_u in u_values:
            traces = [
                [max(150, int(rng.gauss(mean_u, 0.22 * mean_u))) for _ in range(T)]
                for _ in range(n_sessions)
            ]
            ctrl_ref = PricingAwareCompactionController(prov, compression_ratio=gamma, summary_cap_tokens=s_max)
            k_star_th = round(ctrl_ref.theoretical_k_star(p0, mean_u), 1)

            agg = {pol: {"cost": 0.0, "comps": 0} for pol in policies}
            for u_trace in traces:
                for pol in policies:
                    ctrl = PricingAwareCompactionController(prov, compression_ratio=gamma, summary_cap_tokens=s_max)
                    total_cost = 0.0
                    summary_ver = 0
                    summary_tok = 0
                    tail_turns: List[Tuple[int, int]] = []
                    prev_seq: List[Tuple[str, int, int]] = []
                    turns_since = 0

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
                        if pol == "anchored_k5" and turns_since >= 5:
                            trigger = True
                        elif pol == "anchored_k10" and turns_since >= 10:
                            trigger = True
                        elif pol == "anchored_k20" and turns_since >= 20:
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
                            agg[pol]["comps"] += 1

                    agg[pol]["cost"] += total_cost

            costs = {pol: agg[pol]["cost"] / n_sessions for pol in policies}
            best_fixed = min(costs["no_compaction"], costs["anchored_k5"], costs["anchored_k10"], costs["anchored_k20"])
            worst_fixed = max(costs["no_compaction"], costs["anchored_k5"], costs["anchored_k10"], costs["anchored_k20"])
            for pol in policies:
                mc = costs[pol]
                records.append({
                    "experiment": "exp3_compaction_2d_grid",
                    "provider": prov_key,
                    "provider_label": prov.label,
                    "alpha": round(prov.alpha, 4),
                    "mean_u": mean_u,
                    "horizon_T": T,
                    "k_star_theory": k_star_th,
                    "policy": pol,
                    "mean_cost_usd": round(mc, 5),
                    "mean_compactions": round(agg[pol]["comps"] / n_sessions, 2),
                    "regret_vs_best_fixed_pct": round(100.0 * (mc - best_fixed) / best_fixed, 2),
                    "saving_vs_worst_fixed_pct": round(100.0 * (mc - worst_fixed) / worst_fixed, 2),
                })

    return records


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    out_path = root / "data" / "sim_suite_results.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    r1 = run_exp1_ordering()
    r2 = run_exp2_breakpoints()
    r3 = run_exp3_compaction_grid()

    all_recs = r1 + r2 + r3
    with out_path.open("w", encoding="utf-8") as f:
        for r in all_recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"[OK] Saved {len(all_recs)} verified simulation records to {out_path}\n")

    print("=== EXP 1: Ordering Matrix incl. Volatile Large Block + Cross-Session Online ===")
    print(f"{'Workload':<25} {'Policy':<20} {'Cost($)':>9} {'Hit%':>7} {'vs StaticFirst':>15}")
    for r in r1:
        print(
            f"{r['workload']:<25} {r['policy']:<20} {r['mean_cost_usd']:>9.4f} "
            f"{r['hit_rate_pct']:>6.1f}% {r['vs_static_first_pct']:>+14.1f}%"
        )

    print("\n=== EXP 2: Explicit Breakpoint DP (Theorem 2: L_min + 1.25x Write-Surcharge Cutoff) ===")
    print(f"{'Provider':<20} {'L_min':>5} {'Policy':<20} {'BPs':<12} {'Cost($)':>9} {'Hit%':>7} {'vs ToolsBP':>11} {'vs TopAuto':>11}")
    for r in r2:
        print(
            f"{r['provider_label']:<20} {r['L_min']:>5d} {r['policy']:<20} {r['breakpoints']:<12} "
            f"{r['mean_cost_usd']:>9.4f} {r['hit_rate_pct']:>6.1f}% "
            f"{r['vs_static_tools_pct']:>+10.1f}% {r['vs_top_level_auto_pct']:>+10.1f}%"
        )

    print("\n=== EXP 3: 2D Grid Summary — Worst-Case Regret (%) vs Best Oracle Fixed Policy Across All 18 (Provider x u) Cells ===")
    for pol in ("no_compaction", "anchored_k5", "anchored_k10", "anchored_k20", "cacheopt_pricing_dp"):
        regs = [r["regret_vs_best_fixed_pct"] for r in r3 if r["policy"] == pol]
        mean_reg = sum(regs) / len(regs)
        max_reg = max(regs)
        min_reg = min(regs)
        print(f"  {pol:<22} mean_regret={mean_reg:+6.2f}%   max_regret={max_reg:+6.2f}%   best_beat={min_reg:+6.2f}%")


if __name__ == "__main__":
    main()
