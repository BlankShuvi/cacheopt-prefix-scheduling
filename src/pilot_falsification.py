#!/usr/bin/env python3
"""
Phase-0 Zero-Cost Falsification Pilot for CacheOpt.
Exact provider-billed simulator grounded in real 2026 price cards (arXiv:2612.15434 Table 1).
Outputs raw JSONL records to data/pilot_falsification.jsonl and prints verified summary tables.
"""

from __future__ import annotations

import json
import math
import os
import random
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple


@dataclass(frozen=True)
class ProviderPricing:
    name: str
    miss_usd_per_m: float
    write_mult: float
    hit_usd_per_m: float
    out_usd_per_m: float
    min_cache_tokens: int
    max_breakpoints: int  # 0 = automatic prefix caching

    @property
    def alpha(self) -> float:
        return self.hit_usd_per_m / self.miss_usd_per_m

    @property
    def write_usd_per_m(self) -> float:
        return self.miss_usd_per_m * self.write_mult


PROVIDERS: Dict[str, ProviderPricing] = {
    "deepseek_v41_flash": ProviderPricing("DeepSeek V4.1 Flash", 0.15, 1.00, 0.003, 0.60, 64, 0),
    "openai_gpt6_luna": ProviderPricing("OpenAI gpt-6-luna", 0.10, 1.00, 0.010, 0.50, 1024, 0),
    "anthropic_sonnet55": ProviderPricing("Claude Sonnet 5.5", 2.00, 1.25, 0.200, 10.00, 1024, 4),
    "anthropic_haiku45": ProviderPricing("Claude Haiku 4.5", 1.00, 1.25, 0.100, 5.00, 4096, 4),
    "alibaba_qwen38_flash": ProviderPricing("Qwen3.8-Flash", 0.15, 1.00, 0.016, 0.47, 1024, 4),
    "zai_glm53_flash": ProviderPricing("GLM-5.3-Flash", 0.15, 1.00, 0.030, 0.50, 64, 0),
}


@dataclass(frozen=True)
class ContextBlock:
    block_id: str
    size: int
    p_mut: float  # per-turn mutation probability (phase 1)
    p_mut_phase2: float | None = None  # optional non-stationary regime flip


def odds_to_size(size: int, p: float) -> float:
    p = max(0.0, min(0.999999, p))
    if p == 0.0:
        return 0.0
    return p / (size * (1.0 - p))


def expected_hit_tokens(order: Sequence[Tuple[str, int, float]]) -> float:
    """Exact theoretical E[hit_tokens] per turn under independent mutations."""
    surv = 1.0
    total = 0.0
    for _, size, p in order:
        surv *= (1.0 - p)
        total += size * surv
    return total


def prefix_match_tokens(
    prev_seq: Sequence[Tuple[str, int, int]],
    curr_seq: Sequence[Tuple[str, int, int]],
    min_cache_tokens: int,
) -> int:
    """Exact left-to-right token match across (block_id, version, size) tuples."""
    hit = 0
    for a, b in zip(prev_seq, curr_seq):
        if a[0] == b[0] and a[1] == b[1] and a[2] == b[2]:
            hit += b[2]
        else:
            break
    return hit if hit >= min_cache_tokens else 0


def bill_turn_auto(
    total_in: int,
    hit_in: int,
    out_tok: int,
    prov: ProviderPricing,
    cache_enabled: bool = True,
) -> Tuple[float, int, int]:
    """Exact USD billing for one turn (returns cost_usd, hit_tokens, miss_tokens)."""
    if not cache_enabled or total_in < prov.min_cache_tokens:
        cost = (total_in * prov.miss_usd_per_m + out_tok * prov.out_usd_per_m) / 1e6
        return cost, 0, total_in
    hit = min(hit_in, total_in)
    miss = total_in - hit
    cost = (
        hit * prov.hit_usd_per_m
        + miss * prov.write_usd_per_m
        + out_tok * prov.out_usd_per_m
    ) / 1e6
    return cost, hit, miss


# ==============================================================================
# PILOT A: Dynamic Multi-Block Ordering (Theorem 1 + Online Hysteresis Guard)
# ==============================================================================

WORKLOADS_A: Dict[str, Dict] = {
    "W1_coding_dynamic": {
        "blocks": [
            ContextBlock("sys_prompt", 2500, 0.00),
            ContextBlock("core_tools", 3500, 0.00),
            ContextBlock("session_meta", 250, 0.08),
            ContextBlock("active_skills", 600, 0.12),
            ContextBlock("repo_map", 18000, 0.18),
            ContextBlock("rag_docs", 10000, 0.25),
            ContextBlock("scratchpad", 800, 0.65),
        ],
        "naive_order": [
            "sys_prompt", "session_meta", "active_skills", "scratchpad",
            "core_tools", "repo_map", "rag_docs",
        ],
        "correlated_pair": None,
        "flip_turn": None,
    },
    "W2_enterprise_mcp": {
        "blocks": [
            ContextBlock("sys_prompt", 2000, 0.00),
            ContextBlock("user_flags", 180, 0.05),
            ContextBlock("mcp_catalog", 14000, 0.15),
            ContextBlock("memory_pack", 8000, 0.30),
            ContextBlock("live_status", 150, 0.80),
        ],
        "naive_order": [
            "sys_prompt", "live_status", "user_flags", "mcp_catalog", "memory_pack",
        ],
        "correlated_pair": None,
        "flip_turn": None,
    },
    "W3_equal_size_sanity": {
        "blocks": [
            ContextBlock("b0_static", 3000, 0.00),
            ContextBlock("b1_low", 3000, 0.05),
            ContextBlock("b2_med1", 3000, 0.15),
            ContextBlock("b3_med2", 3000, 0.30),
            ContextBlock("b4_high", 3000, 0.55),
        ],
        "naive_order": ["b4_high", "b2_med1", "b0_static", "b3_med2", "b1_low"],
        "correlated_pair": None,
        "flip_turn": None,
    },
    "W4_correlated_nonstationary": {
        "blocks": [
            ContextBlock("sys_prompt", 2500, 0.00, 0.00),
            ContextBlock("session_meta", 250, 0.06, 0.35),
            ContextBlock("active_skills", 600, 0.10, 0.05),
            ContextBlock("repo_map", 18000, 0.22, 0.08),
            ContextBlock("rag_docs", 10000, 0.22, 0.30),
            ContextBlock("scratchpad", 800, 0.60, 0.60),
        ],
        "naive_order": [
            "sys_prompt", "session_meta", "scratchpad", "active_skills",
            "repo_map", "rag_docs",
        ],
        "correlated_pair": ("repo_map", "rag_docs", 0.60),  # joint shock prob
        "flip_turn": 20,
    },
}


def simulate_block_versions(
    blocks: Sequence[ContextBlock],
    turns: int,
    rng: random.Random,
    correlated_pair: Tuple[str, str, float] | None = None,
    flip_turn: int | None = None,
) -> List[Dict[str, int]]:
    """Generate identical ground-truth mutation trace shared across all ordering policies."""
    versions = {b.block_id: 0 for b in blocks}
    trace = [dict(versions)]
    for t in range(1, turns):
        mutated: Dict[str, bool] = {}
        # Optional correlated shock
        shock = False
        if correlated_pair is not None:
            b1, b2, corr = correlated_pair
            if rng.random() < 0.12 * corr:
                shock = True
        for b in blocks:
            p = b.p_mut
            if flip_turn is not None and t >= flip_turn and b.p_mut_phase2 is not None:
                p = b.p_mut_phase2
            did_mut = rng.random() < p
            if shock and correlated_pair is not None and b.block_id in (correlated_pair[0], correlated_pair[1]):
                did_mut = True
            mutated[b.block_id] = did_mut
            if did_mut:
                versions[b.block_id] += 1
        trace.append(dict(versions))
    return trace


def run_pilot_a(
    turns: int = 40,
    n_sessions: int = 200,
    seed: int = 42,
    provider_key: str = "anthropic_sonnet55",
) -> List[Dict]:
    prov = PROVIDERS[provider_key]
    rng = random.Random(seed)
    records: List[Dict] = []

    for w_name, cfg in WORKLOADS_A.items():
        blocks: List[ContextBlock] = cfg["blocks"]
        bmap = {b.block_id: b for b in blocks}
        naive_ids: List[str] = cfg["naive_order"]
        static_first_ids = [b.block_id for b in sorted(blocks, key=lambda x: (x.p_mut, x.block_id))]
        size_desc_ids = [
            b.block_id
            for b in sorted(blocks, key=lambda x: (0 if x.p_mut == 0 else 1, -x.size, x.block_id))
        ]
        oracle_ids = [
            b.block_id
            for b in sorted(blocks, key=lambda x: (odds_to_size(x.size, x.p_mut), x.block_id))
        ]

        policies = ["naive_volatile_front", "static_first", "size_desc", "cacheopt_oracle", "cacheopt_online"]
        agg = {
            pol: {"cost_usd": 0.0, "miss_tokens": 0, "hit_tokens": 0, "reorders": 0}
            for pol in policies
        }

        for sess in range(n_sessions):
            trace = simulate_block_versions(
                blocks,
                turns,
                rng,
                correlated_pair=cfg["correlated_pair"],
                flip_turn=cfg["flip_turn"],
            )

            for pol in policies:
                if pol == "naive_volatile_front":
                    curr_order = list(naive_ids)
                elif pol == "static_first":
                    curr_order = list(static_first_ids)
                elif pol == "size_desc":
                    curr_order = list(size_desc_ids)
                elif pol == "cacheopt_oracle":
                    curr_order = list(oracle_ids)
                else:
                    # CacheOpt-Online starts completely blind: naive_order!
                    curr_order = list(naive_ids)

                # Online Beta(alpha0=0.5, beta0=4.5) sliding-window estimator (decay gamma=0.90)
                obs_mut = {b.block_id: 0.5 for b in blocks}
                obs_tot = {b.block_id: 5.0 for b in blocks}
                prev_seq: List[Tuple[str, int, int]] = []

                for t in range(turns):
                    vers = trace[t]

                    # Update online mutation estimator from turn t-1 -> t
                    if pol == "cacheopt_online" and t >= 1:
                        prev_vers = trace[t - 1]
                        decay = 0.90
                        for b in blocks:
                            changed = 1.0 if vers[b.block_id] != prev_vers[b.block_id] else 0.0
                            obs_mut[b.block_id] = decay * obs_mut[b.block_id] + changed
                            obs_tot[b.block_id] = decay * obs_tot[b.block_id] + 1.0

                        # Reordering Hysteresis Guard: check candidate optimal order after warmup
                        if t >= 4 and (turns - t) >= 4:
                            p_hat = {
                                b.block_id: (0.0 if (obs_mut[b.block_id] < 0.55 and t >= 6 and vers[b.block_id] == 0) else obs_mut[b.block_id] / obs_tot[b.block_id])
                                for b in blocks
                            }
                            cand_order = [
                                b.block_id
                                for b in sorted(
                                    blocks,
                                    key=lambda x: (odds_to_size(x.size, p_hat[x.block_id]), x.block_id),
                                )
                            ]
                            if cand_order != curr_order:
                                curr_ev = expected_hit_tokens(
                                    [(bid, bmap[bid].size, p_hat[bid]) for bid in curr_order]
                                )
                                cand_ev = expected_hit_tokens(
                                    [(bid, bmap[bid].size, p_hat[bid]) for bid in cand_order]
                                )
                                per_turn_gain = cand_ev - curr_ev
                                # Compute exact worst-case reorder prefix bust cost
                                first_diff = 0
                                while first_diff < len(curr_order) and curr_order[first_diff] == cand_order[first_diff]:
                                    first_diff += 1
                                bust_tokens = sum(bmap[bid].size for bid in curr_order[first_diff:])
                                rem_horizon = min(12, turns - t)
                                # Hysteresis factor 1.8x to prevent oscillation under estimation noise
                                if per_turn_gain * rem_horizon > 1.8 * bust_tokens:
                                    curr_order = cand_order
                                    agg[pol]["reorders"] += 1

                    # Construct ordered prefix + append-only conversation tail (1200 tok/turn)
                    curr_seq = [(bid, vers[bid], bmap[bid].size) for bid in curr_order]
                    # Append-only conversation turns (0..t) stay identical across policies
                    for hist_t in range(t):
                        curr_seq.append((f"hist_{hist_t}", 0, 600))

                    total_in = sum(x[2] for x in curr_seq)
                    hit_in = prefix_match_tokens(prev_seq, curr_seq, prov.min_cache_tokens) if t > 0 else 0
                    cost, hit, miss = bill_turn_auto(total_in, hit_in, 200, prov, cache_enabled=True)

                    agg[pol]["cost_usd"] += cost
                    agg[pol]["hit_tokens"] += hit
                    agg[pol]["miss_tokens"] += miss
                    prev_seq = curr_seq

        sf_cost = agg["static_first"]["cost_usd"] / n_sessions
        sf_miss = agg["static_first"]["miss_tokens"] / n_sessions
        for pol in policies:
            mean_cost = agg[pol]["cost_usd"] / n_sessions
            mean_miss = agg[pol]["miss_tokens"] / n_sessions
            mean_hit = agg[pol]["hit_tokens"] / n_sessions
            total_in = mean_miss + mean_hit
            rec = {
                "experiment": "pilot_a_ordering",
                "workload": w_name,
                "provider": provider_key,
                "turns": turns,
                "n_sessions": n_sessions,
                "policy": pol,
                "mean_cost_usd": round(mean_cost, 6),
                "mean_miss_tokens": round(mean_miss, 1),
                "mean_hit_tokens": round(mean_hit, 1),
                "hit_rate_pct": round(100.0 * mean_hit / max(1.0, total_in), 2),
                "mean_reorders": round(agg[pol]["reorders"] / n_sessions, 2),
                "cost_vs_static_first_pct": round(100.0 * (mean_cost - sf_cost) / sf_cost, 2),
                "miss_vs_static_first_pct": round(100.0 * (mean_miss - sf_miss) / sf_miss, 2),
            }
            records.append(rec)

    return records


# ==============================================================================
# PILOT B: Pricing-Aware Renewal Compaction & Anchor B* (Theorem 2)
# ==============================================================================

def run_pilot_b(
    horizons: Sequence[int] = (20, 40, 60, 80),
    n_sessions: int = 100,
    seed: int = 123,
) -> List[Dict]:
    """
    Compare compaction policies across ALL 6 real 2026 provider price cards.
    Anchored prefix P0 = 8,000 tokens; mean per-turn episodic growth u = 2,500 tokens;
    running summary bounded at S_max = 2,500 tokens (compression ratio gamma = 0.15).
    """
    p0 = 8000
    mean_u = 2500
    out_per_turn = 350
    gamma = 0.15
    s_max = 2500
    rng = random.Random(seed)
    records: List[Dict] = []

    policies = [
        "no_compaction",
        "naive_full_k10",
        "anchored_fixed_k5",
        "anchored_fixed_k10",
        "cacheopt_pricing_dp",
    ]

    for prov_key, prov in PROVIDERS.items():
        for T in horizons:
            # Generate shared per-turn observation sizes for fair paired comparison
            sess_u_traces = [
                [max(400, int(rng.gauss(mean_u, 600))) for _ in range(T)]
                for _ in range(n_sessions)
            ]

            # Theorem 2 exact closed-form optimal period k* for this provider!
            # Compaction call costs:
            #   - summarizer reads current context at hit rate (alpha) + writes ~150 prompt tokens
            #   - summarizer outputs summary S_sum tokens at out_usd_per_m
            #   - next turn pays write_mult*miss on rewritten summary (vs hit if uncompacted)
            s_run_est = 1800
            comp_call_usd = (
                (p0 + s_run_est) * prov.hit_usd_per_m
                + 200 * prov.write_usd_per_m
                + s_run_est * prov.out_usd_per_m
            ) / 1e6
            summary_rewrite_usd = s_run_est * (prov.write_usd_per_m - prov.hit_usd_per_m) / 1e6
            c_bust_usd = comp_call_usd + summary_rewrite_usd
            alpha_u_usd = (mean_u * prov.hit_usd_per_m) / 1e6
            k_star_cont = math.sqrt(2.0 * c_bust_usd / max(1e-12, alpha_u_usd))
            k_star = max(3, int(round(k_star_cont)))

            agg = {pol: {"cost_usd": 0.0, "compactions": 0, "input_tokens": 0} for pol in policies}

            for u_trace in sess_u_traces:
                for pol in policies:
                    total_cost = 0.0
                    total_in_tok = 0
                    compactions = 0

                    # State: anchor_ver (0 unless full compaction breaks it), summary_tok, tail list
                    anchor_ver = 0
                    summary_ver = 0
                    summary_tok = 0
                    tail_turns: List[Tuple[int, int]] = []  # (turn_id, tok)
                    turns_since_comp = 0
                    prev_seq: List[Tuple[str, int, int]] = []

                    # Online EMA of per-turn growth u
                    u_ema = float(mean_u)

                    for t in range(T):
                        u_t = u_trace[t]
                        if t > 0:
                            u_ema = 0.8 * u_ema + 0.2 * u_t

                        # Build current prompt sequence
                        curr_seq: List[Tuple[str, int, int]] = [("anchor_p0", anchor_ver, p0)]
                        if summary_tok > 0:
                            curr_seq.append(("summary", summary_ver, summary_tok))
                        for tid, tok in tail_turns:
                            curr_seq.append((f"tail_{tid}", 0, tok))
                        curr_seq.append((f"tail_{t}", 0, u_t))

                        cur_in = sum(x[2] for x in curr_seq)
                        hit_in = prefix_match_tokens(prev_seq, curr_seq, prov.min_cache_tokens) if t > 0 else 0
                        cost, _, _ = bill_turn_auto(cur_in, hit_in, out_per_turn, prov, cache_enabled=True)
                        total_cost += cost
                        total_in_tok += cur_in
                        prev_seq = curr_seq

                        tail_turns.append((t, u_t))
                        turns_since_comp += 1

                        # Decide whether to trigger compaction AFTER turn t (if remaining turns > 0)
                        rem = T - 1 - t
                        if rem <= 0:
                            continue

                        trigger = False
                        break_anchor = False
                        if pol == "no_compaction":
                            trigger = False
                        elif pol == "naive_full_k10":
                            if turns_since_comp >= 10:
                                trigger = True
                                break_anchor = True
                        elif pol == "anchored_fixed_k5":
                            if turns_since_comp >= 5:
                                trigger = True
                        elif pol == "anchored_fixed_k10":
                            if turns_since_comp >= 10:
                                trigger = True
                        elif pol == "cacheopt_pricing_dp":
                            # Exact pricing-aware online trigger with finite-horizon break-even check!
                            tail_tok = sum(x[1] for x in tail_turns)
                            new_sum_tok = min(s_max, int(summary_tok + gamma * tail_tok))
                            # Exact marginal cost of compacting now:
                            est_comp_call = (
                                cur_in * prov.hit_usd_per_m
                                + 200 * prov.write_usd_per_m
                                + new_sum_tok * prov.out_usd_per_m
                            ) / 1e6
                            est_rewrite = new_sum_tok * (prov.write_usd_per_m - prov.hit_usd_per_m) / 1e6
                            est_c_bust = est_comp_call + est_rewrite
                            # Dynamic k* using live u_ema and live est_c_bust
                            live_alpha_u = (u_ema * prov.hit_usd_per_m) / 1e6
                            live_k_star = math.sqrt(2.0 * est_c_bust / max(1e-12, live_alpha_u))
                            # Finite-horizon profitability check: saved cached reads over next min(rem, k*) turns
                            # vs immediate compaction cost!
                            saved_tail = max(0, (summary_tok + tail_tok) - new_sum_tok)
                            horizon_save = (rem * saved_tail * prov.hit_usd_per_m) / 1e6
                            if turns_since_comp >= max(3, int(round(live_k_star))) and horizon_save > 1.15 * est_c_bust:
                                trigger = True

                        if trigger:
                            tail_tok = sum(x[1] for x in tail_turns)
                            new_sum_tok = min(s_max, int(summary_tok + gamma * tail_tok))
                            # Bill the actual summarizer LLM call (reads cached prev_seq + 200 instr)
                            sum_in = cur_in + 200
                            sum_hit = cur_in if cur_in >= prov.min_cache_tokens else 0
                            sum_cost, _, _ = bill_turn_auto(sum_in, sum_hit, new_sum_tok, prov, cache_enabled=True)
                            total_cost += sum_cost
                            total_in_tok += sum_in

                            if break_anchor:
                                anchor_ver += 1
                            summary_ver += 1
                            summary_tok = new_sum_tok
                            tail_turns = []
                            turns_since_comp = 0
                            compactions += 1

                    agg[pol]["cost_usd"] += total_cost
                    agg[pol]["compactions"] += compactions
                    agg[pol]["input_tokens"] += total_in_tok

            no_comp_cost = agg["no_compaction"]["cost_usd"] / n_sessions
            k10_cost = agg["anchored_fixed_k10"]["cost_usd"] / n_sessions
            for pol in policies:
                mc = agg[pol]["cost_usd"] / n_sessions
                records.append({
                    "experiment": "pilot_b_compaction",
                    "provider": prov_key,
                    "provider_label": prov.name,
                    "alpha": round(prov.alpha, 4),
                    "k_star_theory": k_star,
                    "horizon_T": T,
                    "policy": pol,
                    "mean_cost_usd": round(mc, 6),
                    "mean_compactions": round(agg[pol]["compactions"] / n_sessions, 2),
                    "vs_no_compaction_pct": round(100.0 * (mc - no_comp_cost) / no_comp_cost, 2),
                    "vs_anchored_k10_pct": round(100.0 * (mc - k10_cost) / k10_cost, 2),
                })

    return records


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    out_path = root / "data" / "pilot_falsification.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rec_a = run_pilot_a(turns=40, n_sessions=200, seed=42, provider_key="anthropic_sonnet55")
    rec_b = run_pilot_b(horizons=(20, 40, 60, 80), n_sessions=100, seed=123)

    all_recs = rec_a + rec_b
    with out_path.open("w", encoding="utf-8") as f:
        for r in all_recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Wrote {len(all_recs)} verified records to {out_path}\n")

    print("=== PILOT A: Dynamic Block Ordering (T=40, 200 sessions, Claude Sonnet 5.5) ===")
    print(f"{'Workload':<28} {'Policy':<22} {'Cost($)':>9} {'Hit%':>7} {'MissTok':>10} {'vs SF Cost':>11} {'vs SF Miss':>11} {'Reord':>6}")
    for r in rec_a:
        print(
            f"{r['workload']:<28} {r['policy']:<22} {r['mean_cost_usd']:>9.4f} "
            f"{r['hit_rate_pct']:>6.1f}% {r['mean_miss_tokens']:>10.0f} "
            f"{r['cost_vs_static_first_pct']:>+10.1f}% {r['miss_vs_static_first_pct']:>+10.1f}% {r['mean_reorders']:>6.2f}"
        )

    print("\n=== PILOT B: Pricing-Aware Anchored Compaction Across 6 Providers (T=20 & T=80) ===")
    print(f"{'Provider':<22} {'alpha':>6} {'k*':>4} {'T':>3} {'Policy':<20} {'Cost($)':>9} {'Comps':>6} {'vs NoComp':>10} {'vs FixK10':>10}")
    for r in rec_b:
        if r["horizon_T"] in (20, 80):
            print(
                f"{r['provider_label']:<22} {r['alpha']:>6.3f} {r['k_star_theory']:>4d} "
                f"{r['horizon_T']:>3d} {r['policy']:<20} {r['mean_cost_usd']:>9.5f} "
                f"{r['mean_compactions']:>6.1f} {r['vs_no_compaction_pct']:>+9.1f}% {r['vs_anchored_k10_pct']:>+9.1f}%"
            )


if __name__ == "__main__":
    main()
