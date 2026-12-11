"""Exact multi-provider prefix-cache price cards and turn-level billing engine.

Frozen price-card snapshot grounded in Reischl et al. (arXiv:2612.15434, Table 1, Dec 2026).
Note on Anthropic price-card updates: alternative Anthropic tiers with lower base/read prices
(e.g., $1.00/$0.10 per 1M tokens) or smaller L_min (e.g., 512 tokens) retain the exact same
dimensionless ratios alpha = 0.10 and c_w = 1.25, leaving Theorem 1 (rho_i), Theorem 2's
cutoff Q*(H), and Corollary 1's normalized carrying rate alpha_eff(Q, m) invariant.

Scope of the abstract cache model implemented here:
- Deterministic prefix matching across consecutive turns within TTL (no idle TTL expiration).
- Explicit-breakpoint lookup matches the longest previously cached breakpoint b_prev within
  both the current matching prefix (lcp_blocks) and the current marked prefix (max_bp),
  supporting advancing trailing breakpoints across growing multi-turn histories.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


@dataclass(frozen=True)
class ProviderPricing:
    key: str
    label: str
    miss_usd_per_m: float
    write_mult: float
    hit_usd_per_m: float
    out_usd_per_m: float
    min_cache_tokens: int
    max_breakpoints: int  # 0 = automatic prefix caching; >0 = explicit breakpoint slots

    @property
    def alpha(self) -> float:
        return self.hit_usd_per_m / self.miss_usd_per_m

    @property
    def write_usd_per_m(self) -> float:
        return self.miss_usd_per_m * self.write_mult

    @property
    def survival_cutoff_q(self) -> float:
        """Theorem 2 break-even cumulative prefix survival Q* below which caching loses money."""
        if self.write_mult <= 1.0:
            return 0.0
        denom = self.write_mult - self.alpha
        if denom <= 0:
            return 1.0
        return (self.write_mult - 1.0) / denom


PROVIDERS: Dict[str, ProviderPricing] = {
    "deepseek_v41_flash": ProviderPricing(
        "deepseek_v41_flash", "DeepSeek V4.1 Flash", 0.15, 1.00, 0.003, 0.60, 64, 0
    ),
    "openai_gpt6_luna": ProviderPricing(
        "openai_gpt6_luna", "OpenAI gpt-6-luna", 0.10, 1.00, 0.010, 0.50, 1024, 0
    ),
    "anthropic_sonnet55": ProviderPricing(
        "anthropic_sonnet55", "Claude Sonnet 5.5", 2.00, 1.25, 0.200, 10.00, 1024, 4
    ),
    "anthropic_haiku45": ProviderPricing(
        "anthropic_haiku45", "Claude Haiku 4.5", 1.00, 1.25, 0.100, 5.00, 4096, 4
    ),
    "alibaba_qwen38_flash": ProviderPricing(
        "alibaba_qwen38_flash", "Qwen3.8-Flash", 0.15, 1.00, 0.016, 0.47, 1024, 4
    ),
    "zai_glm53_flash": ProviderPricing(
        "zai_glm53_flash", "GLM-5.3-Flash", 0.15, 1.00, 0.030, 0.50, 64, 0
    ),
}


@dataclass(frozen=True)
class TurnBilling:
    total_input_tokens: int
    hit_tokens: int
    write_tokens: int
    uncached_tokens: int
    output_tokens: int
    cost_usd: float


def _longest_common_prefix_blocks(
    prev_seq: Sequence[Tuple[str, int, int]],
    curr_seq: Sequence[Tuple[str, int, int]],
) -> int:
    """Return count of matching leading blocks (matching id, version, size)."""
    k = 0
    for a, b in zip(prev_seq, curr_seq):
        if a[0] == b[0] and a[1] == b[1] and a[2] == b[2]:
            k += 1
        else:
            break
    return k


def bill_turn_explicit_or_auto(
    prev_seq: Sequence[Tuple[str, int, int]],
    curr_seq: Sequence[Tuple[str, int, int]],
    output_tokens: int,
    prov: ProviderPricing,
    prev_breakpoints: Sequence[int] | None = None,
    curr_breakpoints: Sequence[int] | None = None,
) -> TurnBilling:
    """Exact USD billing for one turn under automatic or explicit-breakpoint caching.

    Breakpoints are 1-indexed inclusive block counts (e.g., b=3 marks blocks 0,1,2).
    - If curr_breakpoints is None: automatic / top-level caching across full prompt.
    - If curr_breakpoints is provided (even empty []): only prefixes marked at valid
      breakpoints >= prov.min_cache_tokens are cached & charged write_mult; unmarked
      suffix tokens pay base miss_usd_per_m (1.0x), avoiding write surcharge.
    """
    total_in = sum(b[2] for b in curr_seq)
    lcp_blocks = _longest_common_prefix_blocks(prev_seq, curr_seq)

    # Automatic / top-level cache mode
    if curr_breakpoints is None:
        if total_in < prov.min_cache_tokens:
            cost = (total_in * prov.miss_usd_per_m + output_tokens * prov.out_usd_per_m) / 1e6
            return TurnBilling(total_in, 0, 0, total_in, output_tokens, cost)
        lcp_tok = sum(curr_seq[i][2] for i in range(lcp_blocks))
        hit = lcp_tok if (prev_seq and lcp_tok >= prov.min_cache_tokens) else 0
        write = total_in - hit
        cost = (
            hit * prov.hit_usd_per_m
            + write * prov.write_usd_per_m
            + output_tokens * prov.out_usd_per_m
        ) / 1e6
        return TurnBilling(total_in, hit, write, 0, output_tokens, cost)

    # Explicit breakpoint mode (e.g., Anthropic cache_control / Alibaba breakpoint)
    prefix_sums: List[int] = [0]
    for b in curr_seq:
        prefix_sums.append(prefix_sums[-1] + b[2])

    valid_curr_bps = sorted(
        b for b in set(curr_breakpoints) if 1 <= b <= len(curr_seq) and prefix_sums[b] >= prov.min_cache_tokens
    )
    if not valid_curr_bps:
        cost = (total_in * prov.miss_usd_per_m + output_tokens * prov.out_usd_per_m) / 1e6
        return TurnBilling(total_in, 0, 0, total_in, output_tokens, cost)

    max_bp = valid_curr_bps[-1]
    marked_tokens = prefix_sums[max_bp]
    uncached_tokens = total_in - marked_tokens

    # Explicit-breakpoint lookup: hits the longest previously cached breakpoint b_prev
    # within the matching leading prefix (lcp_blocks) and current marked span (max_bp),
    # supporting advancing trailing breakpoints on growing multi-turn conversations.
    prev_bp_set = set(prev_breakpoints or ())
    hit_tokens = 0
    if prev_seq and prev_bp_set:
        for b in sorted(prev_bp_set, reverse=True):
            if 1 <= b <= lcp_blocks and b <= max_bp and prefix_sums[b] >= prov.min_cache_tokens:
                hit_tokens = prefix_sums[b]
                break

    write_tokens = marked_tokens - hit_tokens
    cost = (
        hit_tokens * prov.hit_usd_per_m
        + write_tokens * prov.write_usd_per_m
        + uncached_tokens * prov.miss_usd_per_m
        + output_tokens * prov.out_usd_per_m
    ) / 1e6
    return TurnBilling(total_in, hit_tokens, write_tokens, uncached_tokens, output_tokens, cost)
