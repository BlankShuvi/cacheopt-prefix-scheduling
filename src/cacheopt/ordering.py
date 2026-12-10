"""Theorem 1: Optimal Dynamic Context Block Ordering (Odds-to-Size Rule) + Online Scheduler.

Proves via adjacent exchange that for blocks with sizes s_i > 0 and mutation probabilities p_i in [0, 1),
expected prefix-cache hit tokens V(pi) = sum_k s_{pi_k} prod_{j<=k} (1 - p_{pi_j}) is globally
maximized by sorting blocks ascending in rho_i = p_i / (s_i * (1 - p_i)).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple


@dataclass(frozen=True)
class ContextBlockSpec:
    block_id: str
    size: int
    p_mut: float = 0.0
    pin_group: int = 0  # Precedence tier (e.g., 0=system, 1=mutable_context, 2=append_tail)
    content: str = ""


def odds_to_size(size: int, p: float) -> float:
    """Compute exact Odds-to-Size index rho = p / (s * (1 - p))."""
    if size <= 0:
        return float("inf")
    p_clamped = max(0.0, min(1.0, p))
    if p_clamped <= 0.0:
        return 0.0
    if p_clamped >= 1.0:
        return float("inf")
    return p_clamped / (size * (1.0 - p_clamped))


def expected_hit_tokens(order: Sequence[Tuple[str, int, float]]) -> float:
    """Exact theoretical E[hit_tokens] per turn for (block_id, size, p_mut) sequence."""
    surv = 1.0
    total = 0.0
    for _, size, p in order:
        surv *= max(0.0, min(1.0, 1.0 - p))
        total += size * surv
    return total


def optimal_block_order(blocks: Sequence[ContextBlockSpec]) -> List[ContextBlockSpec]:
    """Return globally optimal permutation respecting precedence pin_group tiers."""
    return sorted(
        blocks,
        key=lambda b: (b.pin_group, odds_to_size(b.size, b.p_mut), -b.size, b.block_id),
    )


class OnlineBlockOrderScheduler:
    """Zero-prior cross-session Empirical-Bayes block order scheduler with Hysteresis Guard.

    Key properties:
    1. Smart Turn-0 initialization: sorts unknown blocks by (pin_group, -size) when no history
       exists yet, avoiding catastrophic small-volatile-in-front layouts during Session-1 warmup.
    2. Exponentially-weighted Beta posterior hat_p_i(t) that persists ACROSS sessions of the
       same agent harness, converging rapidly to near-oracle optimality while adapting to
       non-stationary regime shifts.
    3. Reordering Hysteresis Guard: never reorders unless amortized multi-turn expected hit gain
       strictly exceeds `hysteresis_mult * bust_tokens`, preventing costly thrashing.
    """

    def __init__(
        self,
        alpha0: float = 0.3,
        beta0: float = 2.7,
        decay: float = 0.92,
        hysteresis_mult: float = 1.6,
        min_warmup_turns: int = 3,
        lookahead_turns: int = 12,
    ) -> None:
        self.alpha0 = alpha0
        self.beta0 = beta0
        self.decay = decay
        self.hysteresis_mult = hysteresis_mult
        self.min_warmup_turns = min_warmup_turns
        self.lookahead_turns = lookahead_turns

        self._mut_weight: Dict[str, float] = {}
        self._tot_weight: Dict[str, float] = {}
        self._ever_mutated: Dict[str, bool] = {}
        self._obs_count: Dict[str, int] = {}
        self._current_order: List[str] | None = None
        self._prev_hashes: Dict[str, str] = {}
        self.total_reorders: int = 0

    def start_new_session(self, blocks: Sequence[ContextBlockSpec]) -> List[ContextBlockSpec]:
        """Reset per-session version tracking while PRESERVING learned cross-session posteriors."""
        self._prev_hashes = {}
        for b in blocks:
            self._ensure_block(b.block_id)
        # At Turn 0 of a new session there is NO active prefix cache yet, so adopt best order for free!
        ordered = self._rank_blocks(blocks)
        self._current_order = [b.block_id for b in ordered]
        return ordered

    def _ensure_block(self, block_id: str) -> None:
        if block_id not in self._mut_weight:
            self._mut_weight[block_id] = self.alpha0
            self._tot_weight[block_id] = self.alpha0 + self.beta0
            self._ever_mutated[block_id] = False
            self._obs_count[block_id] = 0

    def estimate_p(self, block_id: str) -> float:
        self._ensure_block(block_id)
        # If observed >= 5 transitions with ZERO mutations, treat as effectively static
        if not self._ever_mutated[block_id] and self._obs_count[block_id] >= 5:
            return 0.0
        return self._mut_weight[block_id] / max(1e-9, self._tot_weight[block_id])

    def _rank_blocks(self, blocks: Sequence[ContextBlockSpec]) -> List[ContextBlockSpec]:
        return sorted(
            blocks,
            key=lambda b: (
                b.pin_group,
                odds_to_size(b.size, self.estimate_p(b.block_id)),
                -b.size,
                b.block_id,
            ),
        )

    def step(
        self,
        blocks: Sequence[ContextBlockSpec],
        versions: Dict[str, str | int],
        remaining_turns: int | None = None,
    ) -> Tuple[List[ContextBlockSpec], bool]:
        """Observe current block versions, update posterior, and return (ordered_blocks, did_reorder)."""
        bmap = {b.block_id: b for b in blocks}
        for b in blocks:
            self._ensure_block(b.block_id)

        str_vers = {bid: str(versions[bid]) for bid in bmap}

        # Turn 0 of session
        if not self._prev_hashes or self._current_order is None:
            self._prev_hashes = str_vers
            ordered = self._rank_blocks(blocks)
            self._current_order = [b.block_id for b in ordered]
            return ordered, False

        # Update exponentially decayed Beta posteriors from transition t-1 -> t
        for bid in bmap:
            changed = 1.0 if str_vers[bid] != self._prev_hashes.get(bid) else 0.0
            if changed > 0.0:
                self._ever_mutated[bid] = True
            self._mut_weight[bid] = self.decay * self._mut_weight[bid] + changed
            self._tot_weight[bid] = self.decay * self._tot_weight[bid] + 1.0
            self._obs_count[bid] += 1
        self._prev_hashes = str_vers

        # Keep current order aligned with active block set (if dynamic blocks added/removed)
        curr_ids = [bid for bid in self._current_order if bid in bmap]
        for b in blocks:
            if b.block_id not in curr_ids:
                curr_ids.append(b.block_id)

        min_obs = min(self._obs_count[bid] for bid in bmap)
        horizon = self.lookahead_turns if remaining_turns is None else min(self.lookahead_turns, remaining_turns)
        if min_obs < self.min_warmup_turns or horizon < 3:
            self._current_order = curr_ids
            return [bmap[bid] for bid in curr_ids], False

        cand_blocks = self._rank_blocks(blocks)
        cand_ids = [b.block_id for b in cand_blocks]
        if cand_ids == curr_ids:
            self._current_order = curr_ids
            return [bmap[bid] for bid in curr_ids], False

        # Hysteresis guard: compare multi-turn expected gain vs one-time reorder cache bust
        curr_ev = expected_hit_tokens([(bid, bmap[bid].size, self.estimate_p(bid)) for bid in curr_ids])
        cand_ev = expected_hit_tokens([(bid, bmap[bid].size, self.estimate_p(bid)) for bid in cand_ids])
        per_turn_gain = cand_ev - curr_ev

        first_diff = 0
        while first_diff < len(curr_ids) and curr_ids[first_diff] == cand_ids[first_diff]:
            first_diff += 1
        bust_tokens = sum(bmap[bid].size for bid in curr_ids[first_diff:])

        if per_turn_gain * horizon > self.hysteresis_mult * bust_tokens:
            self._current_order = cand_ids
            self.total_reorders += 1
            return cand_blocks, True

        self._current_order = curr_ids
        return [bmap[bid] for bid in curr_ids], False

    def posterior_summary(self, block_ids: Iterable[str]) -> Dict[str, float]:
        return {bid: round(self.estimate_p(bid), 4) for bid in block_ids}
