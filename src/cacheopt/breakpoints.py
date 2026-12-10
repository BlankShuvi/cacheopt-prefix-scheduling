"""Theorem 2: Exact O(K * N^2) Explicit Breakpoint Placement Dynamic Programming.

Given an ordered sequence of N context blocks (s_1, p_1)...(s_N, p_N), provider constraints
(max_breakpoints K, min_cache_tokens L_min, write_mult c_w, read_ratio alpha), and expected
remaining turns H >= 1, computes the globally optimal subset of 0 <= m <= K breakpoints
maximizing expected dollar savings relative to uncached execution.

Key theoretical consequence: any suffix with cumulative survival Q_j < (c_w - 1) / (c_w - alpha)
(e.g., 21.74% on Anthropic) is provably left UNMARKED, beating blanket top-level caching on
high-churn tails while never wasting a breakpoint below L_min.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

from .pricing import ProviderPricing


@dataclass(frozen=True)
class BreakpointPlan:
    breakpoints: Tuple[int, ...]  # 1-indexed inclusive block counts
    expected_saving_per_turn_usd: float
    expected_cost_per_turn_usd: float
    uncached_cost_per_turn_usd: float


def _segment_saving_rate(
    q_end: float,
    prov: ProviderPricing,
    horizon_turns: int,
) -> float:
    """Expected net USD saving per 1M tokens of a segment ending at cumulative survival q_end."""
    H = max(1, horizon_turns)
    # Turn 1 pays c_w instead of 1.0 (penalty = -(c_w - 1));
    # Turns 2..H pay q_end*alpha + (1-q_end)*c_w instead of 1.0.
    expected_cached_mult = (
        prov.write_mult + (H - 1) * (q_end * prov.alpha + (1.0 - q_end) * prov.write_mult)
    ) / H
    return (1.0 - expected_cached_mult) * prov.miss_usd_per_m


def optimal_breakpoints_dp(
    ordered_blocks: Sequence[Tuple[str, int, float]],
    prov: ProviderPricing,
    horizon_turns: int = 20,
    max_breakpoints_override: int | None = None,
) -> BreakpointPlan:
    """Exact O(K * N^2) DP for optimal explicit cache breakpoint placement.

    Args:
        ordered_blocks: Sequence of (block_id, size_tokens, mutation_prob).
        prov: ProviderPricing with min_cache_tokens, max_breakpoints, write_mult, alpha.
        horizon_turns: Expected turns over which this layout persists (H >= 1).
        max_breakpoints_override: Optional cap K if provider uses automatic mode (max_breakpoints=0).
    """
    n = len(ordered_blocks)
    k_max = max_breakpoints_override if max_breakpoints_override is not None else prov.max_breakpoints
    if k_max <= 0:
        k_max = 4  # default cap if explicitly requested on an automatic provider

    prefix_tok: List[int] = [0] * (n + 1)
    cum_q: List[float] = [1.0] * (n + 1)
    for i, (_, size, p) in enumerate(ordered_blocks, start=1):
        prefix_tok[i] = prefix_tok[i - 1] + size
        cum_q[i] = cum_q[i - 1] * max(0.0, min(1.0, 1.0 - p))

    uncached_usd = prefix_tok[n] * prov.miss_usd_per_m / 1e6
    if n == 0 or horizon_turns <= 1 or prefix_tok[n] < prov.min_cache_tokens:
        return BreakpointPlan((), 0.0, uncached_usd, uncached_usd)

    neg_inf = -1e18
    # dp[m][j] = max expected saving (USD/turn) using exactly m breakpoints with last at j (1..n)
    dp: List[List[float]] = [[neg_inf] * (n + 1) for _ in range(k_max + 1)]
    parent: List[List[int]] = [[-1] * (n + 1) for _ in range(k_max + 1)]

    # Base case m = 1: first breakpoint j MUST satisfy prefix_tok[j] >= prov.min_cache_tokens
    for j in range(1, n + 1):
        if prefix_tok[j] >= prov.min_cache_tokens:
            seg_save = (prefix_tok[j] / 1e6) * _segment_saving_rate(cum_q[j], prov, horizon_turns)
            dp[1][j] = seg_save
            parent[1][j] = 0

    # Transitions m = 2..k_max
    for m in range(2, k_max + 1):
        for j in range(m, n + 1):
            if prefix_tok[j] < prov.min_cache_tokens:
                continue
            rate_j = _segment_saving_rate(cum_q[j], prov, horizon_turns)
            best_val = neg_inf
            best_prev = -1
            for i in range(m - 1, j):
                if dp[m - 1][i] <= neg_inf / 2:
                    continue
                val = dp[m - 1][i] + ((prefix_tok[j] - prefix_tok[i]) / 1e6) * rate_j
                if val > best_val:
                    best_val = val
                    best_prev = i
            dp[m][j] = best_val
            parent[m][j] = best_prev

    # Pick globally best (m, j) including m = 0 (no breakpoints = 0.0 saving)
    best_save = 0.0
    best_m = 0
    best_j = 0
    for m in range(1, k_max + 1):
        for j in range(1, n + 1):
            if dp[m][j] > best_save + 1e-12:
                best_save = dp[m][j]
                best_m = m
                best_j = j

    if best_m == 0:
        return BreakpointPlan((), 0.0, uncached_usd, uncached_usd)

    bps: List[int] = []
    cur_m, cur_j = best_m, best_j
    while cur_m > 0:
        bps.append(cur_j)
        cur_j = parent[cur_m][cur_j]
        cur_m -= 1
    bps.reverse()

    return BreakpointPlan(
        breakpoints=tuple(bps),
        expected_saving_per_turn_usd=best_save,
        expected_cost_per_turn_usd=max(0.0, uncached_usd - best_save),
        uncached_cost_per_turn_usd=uncached_usd,
    )
