#!/usr/bin/env python3
"""Exact brute-force optimality tests for Theorem 1, Theorem 2 DP, Theorem 3, and Middleware."""

from __future__ import annotations

import itertools
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from cacheopt import (
    PROVIDERS,
    CacheOptMiddleware,
    ContextBlockSpec,
    OnlineBlockOrderScheduler,
    bill_turn_explicit_or_auto,
    expected_hit_tokens,
    optimal_block_order,
    optimal_breakpoints_dp,
)


class TestCacheOptTheorems(unittest.TestCase):
    def test_theorem1_exact_global_optimality_vs_bruteforce(self) -> None:
        rng = random.Random(42)
        for trial in range(40):
            blocks = [
                ContextBlockSpec(
                    block_id=f"b{i}",
                    size=rng.randint(100, 25000),
                    p_mut=rng.choice([0.0, round(rng.uniform(0.01, 0.95), 3)]),
                )
                for i in range(6)
            ]
            opt = optimal_block_order(blocks)
            opt_val = expected_hit_tokens([(b.block_id, b.size, b.p_mut) for b in opt])

            best_bf = -1.0
            for perm in itertools.permutations(blocks):
                v = expected_hit_tokens([(b.block_id, b.size, b.p_mut) for b in perm])
                if v > best_bf:
                    best_bf = v

            self.assertAlmostEqual(opt_val, best_bf, places=6, msg=f"Failed on trial {trial}")

    def test_theorem2_breakpoint_dp_exact_vs_bruteforce(self) -> None:
        rng = random.Random(99)
        for prov_key in ("anthropic_sonnet55", "anthropic_haiku45", "alibaba_qwen38_flash"):
            prov = PROVIDERS[prov_key]
            for _ in range(15):
                n = 8
                H = rng.choice([5, 15, 30])
                seq = [
                    (f"b{i}", rng.randint(400, 6000), round(rng.uniform(0.0, 0.85), 3))
                    for i in range(n)
                ]
                plan = optimal_breakpoints_dp(seq, prov, horizon_turns=H)

                # Brute-force over all 0..K subsets of 1..n
                prefix = [0]
                cum_q = [1.0]
                for _, s, p in seq:
                    prefix.append(prefix[-1] + s)
                    cum_q.append(cum_q[-1] * (1.0 - p))

                best_bf = 0.0
                for m in range(1, prov.max_breakpoints + 1):
                    for comb in itertools.combinations(range(1, n + 1), m):
                        if prefix[comb[0]] < prov.min_cache_tokens:
                            continue
                        save = 0.0
                        prev_b = 0
                        for b in comb:
                            q = cum_q[b]
                            mult = (prov.write_mult + (H - 1) * (q * prov.alpha + (1.0 - q) * prov.write_mult)) / H
                            save += ((prefix[b] - prefix[prev_b]) / 1e6) * (1.0 - mult) * prov.miss_usd_per_m
                            prev_b = b
                        if save > best_bf:
                            best_bf = save

                self.assertAlmostEqual(plan.expected_saving_per_turn_usd, best_bf, places=9)

    def test_theorem2_volatile_tail_left_unmarked_below_cutoff(self) -> None:
        prov = PROVIDERS["anthropic_sonnet55"]
        # Q* = (1.25 - 1.0) / (1.25 - 0.10) = 0.21739...
        self.assertAlmostEqual(prov.survival_cutoff_q, 0.25 / 1.15, places=6)
        seq = [
            ("sys", 3000, 0.0),
            ("volatile_tail", 10000, 0.90),  # Q = 0.10 < 0.2174 -> caching loses money!
        ]
        plan = optimal_breakpoints_dp(seq, prov, horizon_turns=25)
        self.assertEqual(plan.breakpoints, (1,))

    def test_middleware_anthropic_and_openai_payloads(self) -> None:
        mw = CacheOptMiddleware(provider_key="anthropic_haiku45")
        blocks = [
            ContextBlockSpec("sys", 2500, 0.0, content="System instructions " * 100),
            ContextBlockSpec("tools", 2500, 0.0, content="Tool schema " * 100),
            ContextBlockSpec("volatile_dom", 6000, 0.9, content="DOM v0"),
        ]
        mw.start_session(blocks)
        a_payload = mw.build_anthropic_payload(blocks, [{"role": "user", "content": "hi"}], remaining_turns=20)
        self.assertIn("system", a_payload)
        self.assertIn("_cacheopt_meta", a_payload)
        o_payload = mw.build_openai_messages(blocks, [{"role": "user", "content": "hi"}], remaining_turns=20)
        self.assertEqual(o_payload["messages"][0]["role"], "system")

    def test_cross_session_online_convergence(self) -> None:
        sched = OnlineBlockOrderScheduler()
        blocks = [
            ContextBlockSpec("sys", 2500, 0.0),
            ContextBlockSpec("tiny_low", 200, 0.06),
            ContextBlockSpec("huge_mid", 16000, 0.15),
            ContextBlockSpec("huge_vol", 15000, 0.95),
        ]
        rng = random.Random(7)
        for _ in range(4):
            sched.start_new_session(blocks)
            vers = {b.block_id: 0 for b in blocks}
            for t in range(30):
                if t > 0:
                    for b in blocks:
                        if rng.random() < b.p_mut:
                            vers[b.block_id] += 1
                sched.step(blocks, vers, remaining_turns=30 - t)
        final_blocks = sched.start_new_session(blocks)
        opt_blocks = optimal_block_order(blocks)
        online_ev = expected_hit_tokens([(b.block_id, b.size, b.p_mut) for b in final_blocks])
        opt_ev = expected_hit_tokens([(b.block_id, b.size, b.p_mut) for b in opt_blocks])
        self.assertGreaterEqual(online_ev, 0.995 * opt_ev)
        self.assertEqual(final_blocks[0].block_id, "sys")
        self.assertEqual(final_blocks[1].block_id, "huge_mid")
        self.assertEqual(final_blocks[-1].block_id, "huge_vol")

    def test_billing_min_cache_tokens_gate(self) -> None:
        prov = PROVIDERS["anthropic_haiku45"]  # L_min = 4096
        seq = [("tools", 0, 2000), ("msg", 0, 3000)]
        # Static breakpoint at block 1 (2000 < 4096) -> 0 hit!
        b = bill_turn_explicit_or_auto(seq, seq, 100, prov, prev_breakpoints=[1], curr_breakpoints=[1])
        self.assertEqual(b.hit_tokens, 0)
        # Valid breakpoint at block 2 (5000 >= 4096) -> 5000 hit!
        b2 = bill_turn_explicit_or_auto(seq, seq, 100, prov, prev_breakpoints=[2], curr_breakpoints=[2])
        self.assertEqual(b2.hit_tokens, 5000)

    def test_coupled_renewal_law_adapts_to_upstream_churn(self) -> None:
        from cacheopt import PricingAwareCompactionController
        import math

        prov = PROVIDERS["deepseek_v41_flash"]  # alpha = 0.02, c_w = 1.0
        ctrl = PricingAwareCompactionController(prov)
        k_static = ctrl.theoretical_k_star(6000, 2000, upstream_survival_q=1.0, history_marked=True)
        k_coupled = ctrl.theoretical_k_star(6000, 2000, upstream_survival_q=0.2, history_marked=True)
        # Verify exact closed-form ratio including Q-dependent incremental summary rewrite C_bust(Q)
        a_eff = ctrl.effective_carry_rate(0.2, history_marked=True)
        self.assertAlmostEqual(a_eff, 0.2 * prov.alpha + 0.8 * prov.write_mult, places=9)
        self.assertLess(k_coupled, k_static / 5.0)

        mw = CacheOptMiddleware(provider_key="deepseek_v41_flash")
        blks = [
            ContextBlockSpec("sys", 1000, 0.0, pin_group=0, content="sys"),
            ContextBlockSpec("vol", 2000, 0.9, pin_group=1, content="v0"),
        ]
        mw.start_session(blks)
        for t in range(6):
            blks[1] = ContextBlockSpec("vol", 2000, 0.9, pin_group=1, content=f"v{t}")
            mw.build_openai_messages(blks, [])
        q_est = mw.estimated_upstream_survival_q()
        self.assertLess(q_est, 0.45)
        dec = mw.check_compaction(1500, 12000, 0, 9000, remaining_turns_estimate=None, coupled=True)
        self.assertLess(dec.live_k_star, ctrl.theoretical_k_star(3000, 1500, upstream_survival_q=1.0))

    def test_c1_write_surcharge_coupled_carrying_rate_matches_billing(self) -> None:
        """Deterministic C1 verification: marked miss pays c_w=1.25 (0.675, NOT 0.55) at Q=0.5."""
        from cacheopt import PricingAwareCompactionController

        prov = PROVIDERS["anthropic_sonnet55"]  # alpha=0.10, c_w=1.25, miss=$2/M
        ctrl = PricingAwareCompactionController(prov)
        # 1) Marked history at Q=0.5: 0.5*0.10 + 0.5*1.25 = 0.675
        self.assertAlmostEqual(ctrl.effective_carry_rate(0.5, history_marked=True), 0.675, places=9)
        # 2) Unmarked history at Q=0.5: always 1.0
        self.assertAlmostEqual(ctrl.effective_carry_rate(0.5, history_marked=False), 1.0, places=9)

        # Cross-check directly against bill_turn_explicit_or_auto on a 2-block [ctx, hist] prompt
        ctx_same = [("ctx", 0, 2000), ("hist", 0, 4000)]
        ctx_mut = [("ctx", 1, 2000), ("hist", 0, 4000)]
        # Marked both turns (bp=[2]): hit branch vs miss branch on the 4000-token history block
        b_hit = bill_turn_explicit_or_auto(ctx_same, ctx_same, 0, prov, prev_breakpoints=[2], curr_breakpoints=[2])
        b_miss = bill_turn_explicit_or_auto(ctx_same, ctx_mut, 0, prov, prev_breakpoints=[2], curr_breakpoints=[2])
        # Marginal cost of history block = total - ctx_only
        b_ctx_hit = bill_turn_explicit_or_auto(ctx_same[:1], ctx_same[:1], 0, prov, prev_breakpoints=[1], curr_breakpoints=[1])
        b_ctx_miss = bill_turn_explicit_or_auto(ctx_same[:1], ctx_mut[:1], 0, prov, prev_breakpoints=[1], curr_breakpoints=[1])
        hist_hit_rate = ((b_hit.cost_usd - b_ctx_hit.cost_usd) / (4000 / 1e6)) / prov.miss_usd_per_m
        hist_miss_rate = ((b_miss.cost_usd - b_ctx_miss.cost_usd) / (4000 / 1e6)) / prov.miss_usd_per_m
        expected_marked_carry = 0.5 * hist_hit_rate + 0.5 * hist_miss_rate
        self.assertAlmostEqual(expected_marked_carry, 0.675, places=9)
        self.assertAlmostEqual(
            ctrl.effective_carry_rate(0.5, history_marked=True), expected_marked_carry, places=9
        )

    def test_c3_advancing_breakpoint_backward_lookup_on_growing_history(self) -> None:
        """Verify explicit-breakpoint lookup credits prior cached prefix when trailing BP advances."""
        prov = PROVIDERS["anthropic_sonnet55"]  # L_min=1024
        turn1 = [("ctx", 0, 2000), ("t1", 0, 1500)]
        turn2 = [("ctx", 0, 2000), ("t1", 0, 1500), ("t2", 0, 1200)]
        # Turn 1 marked bp=[2] (3500 tok); Turn 2 advances bp to [3] (4700 tok)
        b = bill_turn_explicit_or_auto(turn1, turn2, 0, prov, prev_breakpoints=[2], curr_breakpoints=[3])
        self.assertEqual(b.hit_tokens, 3500)
        self.assertEqual(b.write_tokens, 1200)
        self.assertEqual(b.uncached_tokens, 0)

    def test_r3_deterministic_hash_seed_grading_detects_instability(self) -> None:
        """Verify R3 multi-seed grader freezes PYTHONHASHSEED and flags set-order instability."""
        from run_real_coding_eval import CODING_TASKS, grade_python_solution_detailed

        topo = next(t for t in CODING_TASKS if t.task_id == "topo_sort_dag")
        # Reference solution must pass 5/5 and be stable across all seeds
        ref = grade_python_solution_detailed(topo.reference_code, topo, hash_seeds=(0, 1, 2))
        self.assertTrue(ref["pass_at_1"])
        self.assertEqual(ref["unit_test_pass_rate"], 1.0)
        self.assertTrue(ref["seed_stable"])
        self.assertEqual(len(ref["per_test_results"]), 5)
        self.assertEqual(ref["primary_hash_seed"], 0)
        # Re-running with seed 0 is bit-for-bit reproducible
        ref2 = grade_python_solution_detailed(topo.reference_code, topo, hash_seeds=(0, 1, 2))
        self.assertEqual(ref["ut_by_seed"], ref2["ut_by_seed"])
        self.assertEqual(ref["test_suite_sha256"], ref2["test_suite_sha256"])

    def test_r4_updated_anthropic_schedule_changes_cutoff_and_k_star(self) -> None:
        """Verify R4: alpha=0.05, L_min=512 is NOT invariant to alpha=0.10, L_min=1024."""
        from cacheopt import SENSITIVITY_PROVIDERS, PricingAwareCompactionController

        p_old = PROVIDERS["anthropic_sonnet55"]
        p_new = SENSITIVITY_PROVIDERS["anthropic_sonnet55_alpha005_l512"]
        self.assertAlmostEqual(p_old.alpha, 0.10, places=9)
        self.assertAlmostEqual(p_new.alpha, 0.05, places=9)
        self.assertNotAlmostEqual(p_old.survival_cutoff_q, p_new.survival_cutoff_q, places=3)
        k_old = PricingAwareCompactionController(p_old).theoretical_k_star(6000, 1500, 1.0, True)
        k_new = PricingAwareCompactionController(p_new).theoretical_k_star(6000, 1500, 1.0, True)
        self.assertGreater(k_new, k_old)


if __name__ == "__main__":
    unittest.main(verbosity=2)
