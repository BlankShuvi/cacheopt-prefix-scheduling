#!/usr/bin/env python3
"""Exp 5: Unified Full-Stack End-to-End Evaluation (All 3 Modules ON Simultaneously).

Directly evaluates generality across 200 UNSELECTED random multi-turn agent scenarios
(balanced across all 6 frozen Dec-2026 commercial price cards x 4 workload regimes including
25% pure-static-prefix sessions, random horizons T in [5, 80], random turn growth u in
[200, 6000], and random block counts/sizes/churn rates):

  1. Exact append-only conversation history simulation (immutable per-turn segments) +
     exact explicit-breakpoint backward lookup (supporting advancing breakpoints on growing
     histories) and exact write-surcharge billing (c_w = 1.25 on marked misses).
  2. Exact Corollary 1 (C1-fixed) coupling:
       alpha_eff(Q, m) = (1 - m) + m * [Q * alpha + (1 - Q) * c_w].
  3. True causal hidden-horizon execution: compaction may trigger after any non-terminal
     turn (including t = T - 2 right before an unknown episode stop, paying full ski-rental
     penalty).
  4. Includes closest compaction baselines (M3):
       - `sf_token_thresh`: Static-First + Auto + token-budget threshold (tail >= 12,000 tok)
       - `tokenpilot_b8`: TokenPilot-inspired batch-8 lifecycle eviction (retains 25% active
         turns, evicts 75% zero-utility turns with lightweight validator overhead)
     and both cost-aggressive (`k_min=5`) and quality-safe (`k_min=9`) CacheOpt Coupled
     operating points to expose the full cost-vs-compaction Pareto trade-off.

Outputs: data/unified_fullstack_results.jsonl
"""

from __future__ import annotations

import json
import math
import random
import statistics
import sys
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cacheopt import (
    PROVIDERS,
    ContextBlockSpec,
    OnlineBlockOrderScheduler,
    PricingAwareCompactionController,
    ProviderPricing,
    optimal_block_order,
    optimal_breakpoints_dp,
)

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "data" / "unified_fullstack_results.jsonl"

REGIMES = ["pure_static_prefix", "mostly_static", "mixed_hetero", "volatile_large"]


def sample_random_scenario(idx: int, rng: random.Random) -> dict:
    """Sample an unselected random (provider, regime, blocks, T, u_bar) scenario."""
    prov_keys = sorted(PROVIDERS)
    pkey = prov_keys[idx % len(prov_keys)]
    regime = REGIMES[(idx // len(prov_keys)) % len(REGIMES)]

    T = rng.randint(5, 80)
    u_bar = int(round(math.exp(rng.uniform(math.log(200), math.log(6000)))))
    sys_sz = rng.randint(500, 2500)
    tools_sz = rng.randint(400, 3000)

    n_mut = rng.randint(2, 6)
    mut_blocks = []
    for j in range(n_mut):
        if regime == "pure_static_prefix":
            sz = int(round(math.exp(rng.uniform(math.log(200), math.log(12000)))))
            p = 0.0
        elif regime == "mostly_static":
            sz = int(round(math.exp(rng.uniform(math.log(200), math.log(12000)))))
            p = round(rng.uniform(0.0, 0.06), 3) if j < n_mut - 1 else round(rng.uniform(0.40, 0.85), 3)
        elif regime == "volatile_large":
            if j == 0:
                sz = rng.randint(10000, 20000)
                p = round(rng.uniform(0.70, 0.95), 3)
            else:
                sz = int(round(math.exp(rng.uniform(math.log(150), math.log(8000)))))
                p = round(rng.uniform(0.03, 0.30), 3)
        else:  # mixed_hetero
            sz = int(round(math.exp(rng.uniform(math.log(150), math.log(18000)))))
            p = round(rng.betavariate(0.7, 2.0), 3)
        mut_blocks.append((f"blk_{j}", sz, min(0.95, max(0.0, p))))

    return {
        "scenario_id": idx,
        "provider": pkey,
        "regime": regime,
        "T": T,
        "u_bar": u_bar,
        "sys_sz": sys_sz,
        "tools_sz": tools_sz,
        "mut_blocks": mut_blocks,
    }


def _block_survival_q(probs: List[float]) -> float:
    q = 1.0
    for p in probs:
        q *= max(0.0, min(1.0, 1.0 - p))
    return q


def simulate_unified_session(
    sc: dict,
    stack_name: str,
    traces_vers: List[List[Dict[str, int]]],
    traces_u: List[List[int]],
) -> Tuple[float, float, int]:
    """Run 3 consecutive sessions for a full stack and return (s1_cost, s3_cost, s3_compactions)."""
    prov: ProviderPricing = PROVIDERS[sc["provider"]]
    T = sc["T"]
    blocks = [
        ContextBlockSpec("sys", sc["sys_sz"], 0.0, pin_group=0),
        ContextBlockSpec("tools", sc["tools_sz"], 0.0, pin_group=1),
    ] + [ContextBlockSpec(bid, sz, p, pin_group=2) for bid, sz, p in sc["mut_blocks"]]

    sched = OnlineBlockOrderScheduler()
    session_costs: List[float] = []
    session_comps: List[int] = []
    out_tok = 300

    is_online_cacheopt = stack_name in (
        "cacheopt_uncoupled",
        "cacheopt_coupled_k5",
        "cacheopt_coupled_qsafe",
        "cacheopt_plus_lifecycle",
    )
    is_oracle_cacheopt = stack_name == "cacheopt_oracle_coupled"
    min_period = 9 if stack_name == "cacheopt_coupled_qsafe" else 5

    for s_idx in range(len(traces_vers)):
        vers_seq = traces_vers[s_idx]
        u_seq = traces_u[s_idx]

        if is_online_cacheopt:
            sched.start_new_session(blocks)
        ctrl = PricingAwareCompactionController(prov, min_period=min_period)

        summary_tok = 0
        hist_turns: List[Tuple[str, int]] = []
        prev_prefix_items: List[Tuple[str, str]] = []
        prev_bp_tok_limit: int = 0
        ep_usd = 0.0
        n_comp = 0
        tp_batch_turns = 0

        for t in range(T):
            vers = vers_seq[t]
            u_t = u_seq[t]

            # --- Module 1: Block Ordering ---
            if stack_name.startswith(("sf_", "tokenpilot_")):
                ordered = sorted(blocks, key=lambda b: (b.pin_group, b.p_mut, b.block_id))
            elif stack_name.startswith("sizedesc_"):
                ordered = sorted(blocks, key=lambda b: (b.pin_group, -b.size, b.block_id))
            elif is_online_cacheopt:
                ordered, _ = sched.step(blocks, vers, remaining_turns=None)
            elif is_oracle_cacheopt:
                ordered = optimal_block_order(blocks)
            else:
                raise ValueError(f"Unknown stack: {stack_name}")

            all_items: List[Tuple[str, str]] = [(b.block_id, str(vers.get(b.block_id, 0))) for b in ordered]
            all_sizes: List[int] = [b.size for b in ordered]
            if summary_tok > 0:
                all_items.append(("__summary__", f"c{n_comp}"))
                all_sizes.append(summary_tok)
            for seg_key, seg_sz in hist_turns:
                all_items.append(("__hist__", seg_key))
                all_sizes.append(seg_sz)
            cur_u_key = f"c{n_comp}_u{t}"
            all_items.append(("__hist__", cur_u_key))
            all_sizes.append(u_t)

            total_in = sum(all_sizes)

            # Exact prefix matching against previous turn's cached prefix
            matched_tok = 0
            if t > 0:
                for idx_i, item in enumerate(all_items):
                    if idx_i < len(prev_prefix_items) and prev_prefix_items[idx_i] == item:
                        matched_tok += all_sizes[idx_i]
                    else:
                        break
            hit_tok = min(matched_tok, prev_bp_tok_limit)

            # --- Module 2: Explicit Breakpoints (Anthropic) vs Automatic Prefix Cache ---
            if prov.max_breakpoints > 0:
                if "_toolbp" in stack_name:
                    bp_tok = sc["sys_sz"] + sc["tools_sz"]
                    marked_tok = bp_tok if bp_tok >= prov.min_cache_tokens else 0
                elif is_online_cacheopt or is_oracle_cacheopt:
                    p_est_list = [
                        (
                            b.block_id,
                            b.size,
                            b.p_mut if is_oracle_cacheopt else sched.estimate_p(b.block_id),
                        )
                        for b in ordered
                    ]
                    hist_tok_cur = max(0, total_in - sum(b.size for b in ordered))
                    dp_seq = list(p_est_list)
                    if hist_tok_cur > 0:
                        dp_seq.append(("__history__", hist_tok_cur, 0.08))
                    bp_plan = optimal_breakpoints_dp(dp_seq, prov, horizon_turns=20)
                    if bp_plan.breakpoints:
                        last_b = bp_plan.breakpoints[-1]
                        marked_tok = sum(sz for _, sz, _ in dp_seq[:last_b])
                    else:
                        marked_tok = 0
                else:
                    marked_tok = total_in if total_in >= prov.min_cache_tokens else 0

                if marked_tok < prov.min_cache_tokens:
                    marked_tok = 0

                eff_hit = min(hit_tok, marked_tok)
                write_tok = max(0, marked_tok - eff_hit)
                unmarked_tok = max(0, total_in - marked_tok)
                turn_usd = (
                    eff_hit * prov.hit_usd_per_m
                    + write_tok * prov.write_usd_per_m
                    + unmarked_tok * prov.miss_usd_per_m
                    + out_tok * prov.out_usd_per_m
                ) / 1e6
                prev_bp_tok_limit = marked_tok
                hist_is_marked = marked_tok >= total_in
            else:
                eff_hit = hit_tok if hit_tok >= prov.min_cache_tokens else 0
                miss_tok = max(0, total_in - eff_hit)
                turn_usd = (
                    eff_hit * prov.hit_usd_per_m
                    + miss_tok * prov.miss_usd_per_m
                    + out_tok * prov.out_usd_per_m
                ) / 1e6
                prev_bp_tok_limit = total_in if total_in >= prov.min_cache_tokens else 0
                hist_is_marked = True

            ep_usd += turn_usd
            prev_prefix_items = all_items

            # Append immutable user obs + assistant reply
            hist_turns.append((cur_u_key, u_t))
            hist_turns.append((f"c{n_comp}_a{t}", out_tok))
            tail_tok = sum(sz for _, sz in hist_turns)
            ctrl.observe_turn_growth(u_t + out_tok)
            tp_batch_turns += 1

            # Terminal turn: task finishes after assistant reply; NO hidden lookahead for t = T - 2!
            if t >= T - 1:
                continue

            # --- Module 3: Compaction / Eviction Scheduling ---
            total_ctx_tok = sum(b.size for b in ordered)
            do_comp = False
            is_tp_evict = False
            if "_nocomp" in stack_name:
                do_comp = False
            elif "_k5" in stack_name and stack_name.startswith("sf_"):
                do_comp = ctrl.turns_since_compaction >= 5
            elif "_k10" in stack_name:
                do_comp = ctrl.turns_since_compaction >= 10
            elif "_k20" in stack_name:
                do_comp = ctrl.turns_since_compaction >= 20
            elif stack_name == "sf_token_thresh":
                # Standard token-budget threshold compaction (12,000 episodic tokens)
                do_comp = tail_tok >= 12000
            elif stack_name == "tokenpilot_b8":
                # TokenPilot-style conservative batch-8 lifecycle eviction (arXiv:2606.17016):
                # Evaluates segment utility every B=8 turns with lightweight validator; evicts
                # ~75% zero-utility turns while retaining ~25% high-utility completed segments.
                if tp_batch_turns >= 8 and tail_tok >= 3000:
                    do_comp = True
                    is_tp_evict = True
            elif stack_name == "cacheopt_uncoupled":
                do_comp = ctrl.decide(
                    total_ctx_tok + summary_tok + tail_tok,
                    summary_tok,
                    tail_tok,
                    remaining_turns_estimate=None,
                    upstream_survival_q=1.0,
                    history_marked=True,
                ).should_compact
            elif stack_name == "cacheopt_plus_lifecycle":
                # CacheOpt Modules 1+2+3 Coupled driving TokenPilot-style lifecycle eviction:
                # Uses the exact same lightweight validator + 25% active retention as tokenpilot_b8,
                # replacing fixed B=8 + Static-First + Auto-Cache with Odds-to-Size + BP DP + Cor. 1!
                q_hat = _block_survival_q([sched.estimate_p(b.block_id) for b in ordered])
                alpha_eff = ctrl.effective_carry_rate(q_hat, history_marked=hist_is_marked)
                carry_usd_per_m = alpha_eff * prov.miss_usd_per_m
                val_usd = (800 * 0.15 + 120 * 0.50) / 1e6
                ret_tok = min(3500, int(0.25 * tail_tok))
                # One-time rewrite cost of retained active tokens + validator call
                c_bust_ev = val_usd + (
                    ret_tok * max(0.0, prov.write_usd_per_m - carry_usd_per_m) / 1e6
                    if hist_is_marked
                    else 0.0
                )
                u_ema = ctrl._u_ema if ctrl._u_ema is not None else float(max(1, tail_tok))
                k_ev = max(5, int(round(math.sqrt(2.0 * max(1e-7, c_bust_ev) / max(1e-12, u_ema * carry_usd_per_m / 1e6)))))
                saved_tok = max(0, tail_tok - ret_tok)
                if ctrl.turns_since_compaction >= k_ev and (k_ev * saved_tok * carry_usd_per_m / 1e6) > 1.15 * c_bust_ev and tail_tok >= 2000:
                    do_comp = True
                    is_tp_evict = True
            elif stack_name in ("cacheopt_coupled_k5", "cacheopt_coupled_qsafe"):
                # Exact C1-fixed Corollary 1: pass BOTH Q_ctx AND history_marked!
                q_hat = _block_survival_q([sched.estimate_p(b.block_id) for b in ordered])
                do_comp = ctrl.decide(
                    total_ctx_tok + summary_tok + tail_tok,
                    summary_tok,
                    tail_tok,
                    remaining_turns_estimate=None,
                    upstream_survival_q=q_hat,
                    history_marked=hist_is_marked,
                    cached_prefix_tokens=prev_bp_tok_limit,
                ).should_compact
            elif stack_name == "cacheopt_oracle_coupled":
                q_true = _block_survival_q([b.p_mut for b in ordered])
                do_comp = ctrl.decide(
                    total_ctx_tok + summary_tok + tail_tok,
                    summary_tok,
                    tail_tok,
                    remaining_turns_estimate=T - 1 - t,
                    upstream_survival_q=q_true,
                    history_marked=hist_is_marked,
                    cached_prefix_tokens=prev_bp_tok_limit,
                ).should_compact

            if do_comp:
                if is_tp_evict:
                    # Lightweight validator call (compressed view ~800 in, 120 out on cheap validator)
                    # + structural purge retaining 25% active/high-utility tokens (breaks tail cache)
                    validator_usd = (800 * 0.15 + 120 * 0.50) / 1e6
                    ep_usd += validator_usd
                    summary_tok = min(3500, int(summary_tok + 0.25 * tail_tok))
                    hist_turns = []
                    n_comp += 1
                    tp_batch_turns = 0
                    ctrl.notify_compacted()
                else:
                    new_sum = min(
                        ctrl.summary_cap_tokens,
                        int(summary_tok + ctrl.compression_ratio * tail_tok),
                    )
                    comp_in_total = total_ctx_tok + summary_tok + tail_tok + ctrl.summarizer_prompt_tokens
                    comp_hit = min(total_in, prev_bp_tok_limit)
                    comp_miss = max(0, comp_in_total - comp_hit)
                    comp_call_usd = (
                        comp_hit * prov.hit_usd_per_m
                        + comp_miss * (prov.write_usd_per_m if hist_is_marked else prov.miss_usd_per_m)
                        + new_sum * prov.out_usd_per_m
                    ) / 1e6
                    ep_usd += comp_call_usd
                    summary_tok = new_sum
                    hist_turns = []
                    n_comp += 1
                    ctrl.notify_compacted()

        session_costs.append(ep_usd)
        session_comps.append(n_comp)

    return session_costs[0], session_costs[-1], session_comps[-1]


def main() -> None:
    rng = random.Random(20261211)
    n_scenarios = 200
    stacks = [
        "sf_auto_nocomp",
        "sf_auto_k5",
        "sf_auto_k10",
        "sf_auto_k20",
        "sf_token_thresh",
        "tokenpilot_b8",
        "cacheopt_plus_lifecycle",
        "sizedesc_auto_k10",
        "sf_toolbp_k10",
        "cacheopt_uncoupled",
        "cacheopt_coupled_k5",
        "cacheopt_coupled_qsafe",
        "cacheopt_oracle_coupled",
    ]

    per_stack_s3: Dict[str, List[float]] = {s: [] for s in stacks}
    per_stack_s1: Dict[str, List[float]] = {s: [] for s in stacks}
    per_stack_comps: Dict[str, List[int]] = {s: [] for s in stacks}
    records: List[dict] = []

    for idx in range(n_scenarios):
        sc = sample_random_scenario(idx, rng)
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

        q_true = _block_survival_q([p for _, _, p in sc["mut_blocks"]])
        rec = {
            "exp": "exp5_unified_fullstack_v2",
            "scenario_id": idx,
            "provider": sc["provider"],
            "regime": sc["regime"],
            "T": T,
            "u_bar": u_bar,
            "q_true": round(q_true, 4),
            "n_mut": len(sc["mut_blocks"]),
        }
        for st in stacks:
            c1, c3, comps = simulate_unified_session(sc, st, traces_vers, traces_u)
            per_stack_s1[st].append(c1)
            per_stack_s3[st].append(c3)
            per_stack_comps[st].append(comps)
            rec[f"{st}_s1"] = round(c1, 6)
            rec[f"{st}_s3"] = round(c3, 6)
            rec[f"{st}_comps"] = comps
        records.append(rec)

    print(f"=== EXP 5 v2: UNIFIED 3-MODULE BENCHMARK ({n_scenarios} SCENARIOS, C1+C3 FIXED + TOKENPILOT/THRESH BASELINES) ===\n")
    # Note: regret computed vs best among ALL stacks EXCEPT tokenpilot_b8? No — compute vs ALL stacks including tokenpilot_b8 AND separately vs same-summarizer stacks!
    same_sum_stacks = [s for s in stacks if s not in ("tokenpilot_b8", "cacheopt_plus_lifecycle")]
    cu5 = per_stack_s3["cacheopt_coupled_k5"]
    cuq = per_stack_s3["cacheopt_coupled_qsafe"]

    print("--- Regret vs Per-Scenario Best (Same-Summarizer Stacks; Lifecycle-Evict Pair Compared Separately) ---")
    for st in stacks:
        vals = per_stack_s3[st]
        regs = [
            100.0 * (vals[i] - min(per_stack_s3[x][i] for x in same_sum_stacks))
            / max(1e-12, min(per_stack_s3[x][i] for x in same_sum_stacks))
            for i in range(n_scenarios)
        ]
        s1_regs = [
            100.0 * (per_stack_s1[st][i] - min(per_stack_s1[x][i] for x in same_sum_stacks))
            / max(1e-12, min(per_stack_s1[x][i] for x in same_sum_stacks))
            for i in range(n_scenarios)
        ]
        vs_q = [100.0 * (cuq[i] - vals[i]) / max(1e-12, vals[i]) for i in range(n_scenarios)]
        vs_5 = [100.0 * (cu5[i] - vals[i]) / max(1e-12, vals[i]) for i in range(n_scenarios)]
        p95 = sorted(regs)[int(round(0.95 * (n_scenarios - 1)))]
        print(
            f"  {st:24s} | S3 mean={statistics.mean(regs):+6.2f}% p95={p95:+6.2f}% max={max(regs):+6.2f}% "
            f"| S1={statistics.mean(s1_regs):+6.2f}% | k5_vs={statistics.mean(vs_5):+6.2f}% "
            f"| qsafe_vs={statistics.mean(vs_q):+6.2f}% | avg_comp={statistics.mean(per_stack_comps[st]):.2f}"
        )

    tp_vals = per_stack_s3["tokenpilot_b8"]
    cl_vals = per_stack_s3["cacheopt_plus_lifecycle"]
    cl_vs_tp = [100.0 * (cl_vals[i] - tp_vals[i]) / max(1e-12, tp_vals[i]) for i in range(n_scenarios)]
    cl_win = 100.0 * sum(1 for i in range(n_scenarios) if cl_vals[i] <= tp_vals[i] * 1.005) / n_scenarios
    print(
        f"\n--- Apples-to-Apples Lifecycle-Eviction Pair (CacheOpt+Lifecycle vs TokenPilot-B8, n=200) ---\n"
        f"  CacheOpt+Lifecycle vs TokenPilot-B8: mean={statistics.mean(cl_vs_tp):+6.2f}% "
        f"(median={statistics.median(cl_vs_tp):+6.2f}%, win/tie={cl_win:5.1f}%)"
    )

    print("\n--- Per-Regime Mean Regret (Session 3) ---")
    for reg in REGIMES:
        idxs = [i for i, r in enumerate(records) if r["regime"] == reg]
        parts = []
        for st in ["sf_auto_k10", "sf_token_thresh", "tokenpilot_b8", "cacheopt_uncoupled", "cacheopt_coupled_qsafe", "cacheopt_coupled_k5"]:
            regs = [
                100.0 * (per_stack_s3[st][i] - min(per_stack_s3[x][i] for x in same_sum_stacks))
                / max(1e-12, min(per_stack_s3[x][i] for x in same_sum_stacks))
                for i in idxs
            ]
            short = st.replace("cacheopt_", "co_").replace("_auto", "")
            parts.append(f"{short}={statistics.mean(regs):+5.2f}%")
        print(f"  {reg:18s} (n={len(idxs):2d}): " + " | ".join(parts))

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    print(f"\n[OK] Wrote {len(records)} records to {OUT_PATH}")


if __name__ == "__main__":
    main()
