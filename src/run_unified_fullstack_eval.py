#!/usr/bin/env python3
"""Exp 5: Unified Full-Stack End-to-End Evaluation (All 3 Modules ON Simultaneously).

Directly evaluates generality across 200 UNSELECTED random multi-turn agent scenarios
(balanced across all 6 commercial 2026 providers x 4 workload regimes including 25%
pure-static-prefix sessions, random horizons T in [5, 80], random turn growth u in
[200, 6000], and random block counts/sizes/churn rates):

  1. Exact append-only conversation history simulation (immutable per-turn segments;
     zero synthetic tail busting) + exact byte-level prefix matching across context
     blocks, anchored running summary, and episodic turns.
  2. Exact provider billing (L_min threshold, 1.25x cache write surcharge & unmarked
     1.0x tail for explicit-breakpoint providers; automatic prefix caching for others).
  3. Exact compaction summarizer API call billing (prefix hit on current prompt +
     new output/prompt tokens + summary output tokens; rewrite cost on next turn is
     naturally charged by the exact prefix matcher without double counting).

Compares ONE unmodified, strictly causal, zero-prior-p, horizon-agnostic
`cacheopt_unified_coupled` (Modules 1+2+3 coupled via Corollary 1 alpha_eff) against:
  - `cacheopt_uncoupled` (Modules 1+2+3 WITHOUT cross-module Q_ctx coupling)
  - `sf_auto_nocomp`, `sf_auto_k5`, `sf_auto_k10`, `sf_auto_k20`
  - `sizedesc_auto_k10`, `sf_toolbp_k10`
  - `cacheopt_oracle_coupled` (oracle p_i, oracle T, coupled Q_ctx)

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
    min_period: int = 5,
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

    is_online_cacheopt = stack_name in ("cacheopt_uncoupled", "cacheopt_unified_coupled")
    is_oracle_cacheopt = stack_name == "cacheopt_oracle_coupled"

    for s_idx in range(len(traces_vers)):
        vers_seq = traces_vers[s_idx]
        u_seq = traces_u[s_idx]

        if is_online_cacheopt:
            sched.start_new_session(blocks)
        ctrl = PricingAwareCompactionController(prov, min_period=min_period)

        summary_tok = 0
        # Immutable append-only list of prior (segment_key, token_size) entries
        hist_turns: List[Tuple[str, int]] = []
        prev_prefix_items: List[Tuple[str, str]] = []
        prev_bp_tok_limit: int = 0
        ep_usd = 0.0
        n_comp = 0

        for t in range(T):
            vers = vers_seq[t]
            u_t = u_seq[t]

            # --- Module 1: Block Ordering ---
            if stack_name.startswith("sf_"):
                ordered = sorted(blocks, key=lambda b: (b.pin_group, b.p_mut, b.block_id))
            elif stack_name.startswith("sizedesc_"):
                ordered = sorted(blocks, key=lambda b: (b.pin_group, -b.size, b.block_id))
            elif is_online_cacheopt:
                ordered, _ = sched.step(blocks, vers, remaining_turns=None)
            elif is_oracle_cacheopt:
                ordered = optimal_block_order(blocks)
            else:
                raise ValueError(f"Unknown stack: {stack_name}")

            # Build exact byte-level prefix segment sequence:
            # [ordered context blocks] + [optional anchored summary] + [immutable past turns] + [new user obs u_t]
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

            # Exact prefix matching against previous turn's cached tokens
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
                        # History survives intact between compactions (approx hazard 1/12)
                        dp_seq.append(("__history__", hist_tok_cur, 0.08))
                    bp_plan = optimal_breakpoints_dp(dp_seq, prov, horizon_turns=20)
                    if bp_plan.breakpoints:
                        last_b = bp_plan.breakpoints[-1]
                        marked_tok = sum(sz for _, sz, _ in dp_seq[:last_b])
                    else:
                        marked_tok = 0
                else:
                    # Blanket auto-cache: marks entire prompt up to total_in if >= L_min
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
            else:
                eff_hit = hit_tok if hit_tok >= prov.min_cache_tokens else 0
                miss_tok = max(0, total_in - eff_hit)
                turn_usd = (
                    eff_hit * prov.hit_usd_per_m
                    + miss_tok * prov.miss_usd_per_m
                    + out_tok * prov.out_usd_per_m
                ) / 1e6
                prev_bp_tok_limit = total_in if total_in >= prov.min_cache_tokens else 0

            ep_usd += turn_usd
            prev_prefix_items = all_items

            # Append this turn's immutable user observation + assistant output to conversation history
            hist_turns.append((cur_u_key, u_t))
            hist_turns.append((f"c{n_comp}_a{t}", out_tok))
            tail_tok = sum(sz for _, sz in hist_turns)
            ctrl.observe_turn_growth(u_t + out_tok)

            if t >= T - 1:
                continue

            # --- Module 3: Pricing-Aware Coupled Compaction Scheduling ---
            total_ctx_tok = sum(b.size for b in ordered)
            do_comp = False
            if "_nocomp" in stack_name:
                do_comp = False
            elif "_k5" in stack_name:
                do_comp = ctrl.turns_since_compaction >= 5
            elif "_k10" in stack_name:
                do_comp = ctrl.turns_since_compaction >= 10
            elif "_k20" in stack_name:
                do_comp = ctrl.turns_since_compaction >= 20
            elif stack_name == "cacheopt_uncoupled":
                # Old uncoupled Theorem 3 (ignores upstream mutable block churn: q=1.0)
                do_comp = ctrl.decide(
                    total_ctx_tok + summary_tok + tail_tok,
                    summary_tok,
                    tail_tok,
                    remaining_turns_estimate=None,
                    upstream_survival_q=1.0,
                ).should_compact
            elif stack_name == "cacheopt_unified_coupled":
                # Corollary 1: Couple Modules 1 & 2's effective survival Q_eff into Module 3's alpha_eff
                hist_is_cached = (prov.max_breakpoints == 0) or (prev_bp_tok_limit >= total_in)
                q_hat = (
                    _block_survival_q([sched.estimate_p(b.block_id) for b in ordered])
                    if hist_is_cached
                    else 0.0
                )
                do_comp = ctrl.decide(
                    total_ctx_tok + summary_tok + tail_tok,
                    summary_tok,
                    tail_tok,
                    remaining_turns_estimate=None,
                    upstream_survival_q=q_hat,
                ).should_compact
            elif stack_name == "cacheopt_oracle_coupled":
                hist_is_cached = (prov.max_breakpoints == 0) or (prev_bp_tok_limit >= total_in)
                q_true = _block_survival_q([b.p_mut for b in ordered]) if hist_is_cached else 0.0
                do_comp = ctrl.decide(
                    total_ctx_tok + summary_tok + tail_tok,
                    summary_tok,
                    tail_tok,
                    remaining_turns_estimate=T - 1 - t,
                    upstream_survival_q=q_true,
                ).should_compact

            if do_comp:
                new_sum = min(
                    ctrl.summary_cap_tokens,
                    int(summary_tok + ctrl.compression_ratio * tail_tok),
                )
                # Summarizer API call immediately after turn t: hits cached prefix of turn t
                comp_in_total = total_ctx_tok + summary_tok + tail_tok + ctrl.summarizer_prompt_tokens
                comp_hit = min(total_in, prev_bp_tok_limit)
                comp_miss = max(0, comp_in_total - comp_hit)
                comp_call_usd = (
                    comp_hit * prov.hit_usd_per_m
                    + comp_miss * prov.miss_usd_per_m
                    + new_sum * prov.out_usd_per_m
                ) / 1e6
                # Next turn's prefix matcher naturally bills new_sum as a cache write/miss (no double count!)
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
        "sizedesc_auto_k10",
        "sf_toolbp_k10",
        "cacheopt_uncoupled",
        "cacheopt_unified_coupled",
        "cacheopt_oracle_coupled",
    ]
    eval_stacks = [s for s in stacks if s != "cacheopt_oracle_coupled"]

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
            "exp": "exp5_unified_fullstack",
            "scenario_id": idx,
            "provider": sc["provider"],
            "regime": sc["regime"],
            "T": T,
            "u_bar": u_bar,
            "q_true": round(q_true, 4),
            "n_mut": len(sc["mut_blocks"]),
        }
        for st in stacks:
            c1, c3, comps = simulate_unified_session(sc, st, traces_vers, traces_u, min_period=5)
            per_stack_s1[st].append(c1)
            per_stack_s3[st].append(c3)
            per_stack_comps[st].append(comps)
            rec[f"{st}_s1"] = round(c1, 6)
            rec[f"{st}_s3"] = round(c3, 6)
            rec[f"{st}_comps"] = comps
        records.append(rec)

    print(f"=== EXP 5: UNIFIED 3-MODULE FULL-STACK BENCHMARK ({n_scenarios} UNSELECTED RANDOM SCENARIOS) ===")
    print("True immutable append-only history, zero fake tail bust, balanced 4 regimes x 6 providers.\n")

    cu = per_stack_s3["cacheopt_unified_coupled"]
    for st in stacks:
        vals = per_stack_s3[st]
        regs = [
            100.0 * (vals[i] - min(per_stack_s3[x][i] for x in stacks))
            / max(1e-12, min(per_stack_s3[x][i] for x in stacks))
            for i in range(n_scenarios)
        ]
        s1_regs = [
            100.0 * (per_stack_s1[st][i] - min(per_stack_s1[x][i] for x in stacks))
            / max(1e-12, min(per_stack_s1[x][i] for x in stacks))
            for i in range(n_scenarios)
        ]
        vs_u = [100.0 * (cu[i] - vals[i]) / max(1e-12, vals[i]) for i in range(n_scenarios)]
        win_tie = 100.0 * sum(1 for i in range(n_scenarios) if cu[i] <= vals[i] * 1.005) / n_scenarios
        strict_win = 100.0 * sum(1 for i in range(n_scenarios) if cu[i] < vals[i] * 0.99) / n_scenarios
        print(
            f"  {st:25s} | S3 mean_reg={statistics.mean(regs):+6.2f}% p95={sorted(regs)[190]:+6.2f}% "
            f"max={max(regs):+6.2f}% | S1 mean_reg={statistics.mean(s1_regs):+6.2f}% "
            f"| Coupled_vs_this={statistics.mean(vs_u):+6.2f}% (win/tie={win_tie:5.1f}%, >1%win={strict_win:5.1f}%) "
            f"| avg_comp={statistics.mean(per_stack_comps[st]):.2f}"
        )

    print("\n--- Per-Regime Mean Regret vs Per-Scenario Best (Session 3) ---")
    for reg in REGIMES:
        idxs = [i for i, r in enumerate(records) if r["regime"] == reg]
        parts = []
        for st in ["sf_auto_nocomp", "sf_auto_k5", "sf_auto_k10", "sizedesc_auto_k10", "cacheopt_uncoupled", "cacheopt_unified_coupled"]:
            regs = [
                100.0 * (per_stack_s3[st][i] - min(per_stack_s3[x][i] for x in stacks))
                / max(1e-12, min(per_stack_s3[x][i] for x in stacks))
                for i in idxs
            ]
            parts.append(f"{st.replace('cacheopt_', 'co_').replace('_auto', '')}={statistics.mean(regs):+5.2f}%")
        print(f"  {reg:20s} (n={len(idxs):2d}): " + " | ".join(parts))

    print("\n--- Per-Provider Mean Regret vs Per-Scenario Best (Session 3) ---")
    for pk in sorted(PROVIDERS):
        idxs = [i for i, r in enumerate(records) if r["provider"] == pk]
        parts = []
        for st in ["sf_auto_k10", "sf_auto_k5", "cacheopt_uncoupled", "cacheopt_unified_coupled"]:
            regs = [
                100.0 * (per_stack_s3[st][i] - min(per_stack_s3[x][i] for x in stacks))
                / max(1e-12, min(per_stack_s3[x][i] for x in stacks))
                for i in idxs
            ]
            parts.append(f"{st.replace('cacheopt_', 'co_').replace('_auto', '')}={statistics.mean(regs):+5.2f}%")
        print(f"  {pk:22s} (n={len(idxs):2d}): " + " | ".join(parts))

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    print(f"\n[OK] Wrote {len(records)} records to {OUT_PATH}")


if __name__ == "__main__":
    main()
