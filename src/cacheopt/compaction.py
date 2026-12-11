"""Theorem 3: Pricing-Aware Anchored Compaction & Square-Root Cache-Renewal Controller.

Derives optimal compaction renewal interval k* = sqrt(2 * C_bust / (alpha * u)) explicitly
parameterized by provider pricing (alpha, c_w, out_usd_per_m) and live episodic growth u_ema,
coupled with a finite-horizon profitability guard so late-turn compactions never lose money.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .pricing import ProviderPricing


@dataclass(frozen=True)
class CompactionDecision:
    should_compact: bool
    live_k_star: float
    turns_since_compaction: int
    estimated_bust_cost_usd: float
    estimated_horizon_saving_usd: float
    reason: str


class PricingAwareCompactionController:
    """Online renewal controller for anchored multi-turn agent context compaction."""

    def __init__(
        self,
        prov: ProviderPricing,
        compression_ratio: float = 0.15,
        summary_cap_tokens: int = 2500,
        summarizer_prompt_tokens: int = 200,
        ema_decay: float = 0.80,
        safety_margin: float = 1.15,
        min_period: int = 3,
    ) -> None:
        self.prov = prov
        self.compression_ratio = compression_ratio
        self.summary_cap_tokens = summary_cap_tokens
        self.summarizer_prompt_tokens = summarizer_prompt_tokens
        self.ema_decay = ema_decay
        self.safety_margin = safety_margin
        self.min_period = min_period

        self._u_ema: float | None = None
        self.turns_since_compaction: int = 0

    def reset(self) -> None:
        self._u_ema = None
        self.turns_since_compaction = 0

    def observe_turn_growth(self, new_episodic_tokens: int) -> float:
        self.turns_since_compaction += 1
        if self._u_ema is None:
            self._u_ema = float(max(1, new_episodic_tokens))
        else:
            self._u_ema = self.ema_decay * self._u_ema + (1.0 - self.ema_decay) * max(1, new_episodic_tokens)
        return self._u_ema

    def effective_carry_rate(
        self,
        upstream_survival_q: float = 1.0,
        history_marked: bool = True,
    ) -> float:
        """Exact Corollary 1 normalized per-turn carrying rate alpha_eff(Q, m).

        Under fixed marking state m in {0, 1} and upstream prefix survival Q:
          - Unmarked history (m = 0): pays base rate 1.0 unconditionally.
          - Marked history (m = 1): hits with probability Q (paying alpha) and misses
            with probability (1 - Q) (paying cache-write multiplier c_w):
                alpha_eff(Q, m) = (1 - m) + m * [Q * alpha + (1 - Q) * c_w].
        Reduces to Q * alpha + (1 - Q) when c_w = 1 (automatic caching) and to alpha
        when Q = 1, m = 1 (static prefix).
        """
        if not history_marked:
            return 1.0
        q = max(0.0, min(1.0, upstream_survival_q))
        return q * self.prov.alpha + (1.0 - q) * self.prov.write_mult

    def theoretical_k_star(
        self,
        anchor_tokens: int,
        mean_u: float,
        running_summary_tokens: int = 1800,
        upstream_survival_q: float = 1.0,
        history_marked: bool = True,
    ) -> float:
        """Closed-form Coupled Square-Root Renewal Law k* = sqrt(2 * C_bust / (alpha_eff * u))."""
        p = self.prov
        alpha_eff = self.effective_carry_rate(upstream_survival_q, history_marked=history_marked)
        carry_usd_per_m = alpha_eff * p.miss_usd_per_m
        if history_marked:
            comp_in_usd = (anchor_tokens + running_summary_tokens) * p.hit_usd_per_m
            rewrite_usd = running_summary_tokens * max(0.0, p.write_usd_per_m - carry_usd_per_m) / 1e6
        else:
            comp_in_usd = anchor_tokens * p.hit_usd_per_m + running_summary_tokens * p.miss_usd_per_m
            rewrite_usd = 0.0
        comp_call_usd = (
            comp_in_usd
            + self.summarizer_prompt_tokens * (p.write_usd_per_m if history_marked else p.miss_usd_per_m)
            + running_summary_tokens * p.out_usd_per_m
        ) / 1e6
        c_bust = comp_call_usd + rewrite_usd
        alpha_eff_u = (max(1.0, mean_u) * carry_usd_per_m) / 1e6
        return math.sqrt(2.0 * c_bust / max(1e-12, alpha_eff_u))

    def decide(
        self,
        current_total_input_tokens: int,
        current_summary_tokens: int,
        current_tail_tokens: int,
        remaining_turns_estimate: int | None = None,
        upstream_survival_q: float = 1.0,
        history_marked: bool = True,
        cached_prefix_tokens: int | None = None,
    ) -> CompactionDecision:
        """Return online decision whether to trigger anchored compaction AFTER the current turn.

        Supports both horizon-aware (explicit ``remaining_turns_estimate``) and strictly causal
        horizon-agnostic (``remaining_turns_estimate=None``) deployment, coupled with Modules 1 & 2
        via ``upstream_survival_q`` and ``history_marked`` (Corollary 1).
        """
        if current_tail_tokens <= 0:
            return CompactionDecision(False, float("inf"), self.turns_since_compaction, 0.0, 0.0, "empty_tail")
        if remaining_turns_estimate is not None and remaining_turns_estimate <= 0:
            return CompactionDecision(False, float("inf"), self.turns_since_compaction, 0.0, 0.0, "end_of_session")

        p = self.prov
        q = max(0.0, min(1.0, upstream_survival_q))
        alpha_eff = self.effective_carry_rate(q, history_marked=history_marked)
        carry_usd_per_m = alpha_eff * p.miss_usd_per_m
        u_ema = self._u_ema if self._u_ema is not None else float(max(1, current_tail_tokens))
        new_sum_tok = min(
            self.summary_cap_tokens,
            int(current_summary_tokens + self.compression_ratio * current_tail_tokens),
        )
        if history_marked:
            comp_hit_tok = current_total_input_tokens
            comp_miss_tok = 0
            est_rewrite = new_sum_tok * max(0.0, p.write_usd_per_m - carry_usd_per_m) / 1e6
        else:
            if cached_prefix_tokens is None:
                comp_hit_tok = max(0, current_total_input_tokens - current_summary_tokens - current_tail_tokens)
            else:
                comp_hit_tok = max(0, min(current_total_input_tokens, cached_prefix_tokens))
            comp_miss_tok = max(0, current_total_input_tokens - comp_hit_tok)
            est_rewrite = 0.0
        est_comp_call = (
            comp_hit_tok * p.hit_usd_per_m
            + comp_miss_tok * p.miss_usd_per_m
            + self.summarizer_prompt_tokens * (p.write_usd_per_m if history_marked else p.miss_usd_per_m)
            + new_sum_tok * p.out_usd_per_m
        ) / 1e6
        est_c_bust = est_comp_call + est_rewrite

        live_alpha_u = (u_ema * carry_usd_per_m) / 1e6
        live_k_star = math.sqrt(2.0 * est_c_bust / max(1e-12, live_alpha_u))
        k_thresh = max(self.min_period, int(round(live_k_star)))

        eff_remaining = k_thresh if remaining_turns_estimate is None else remaining_turns_estimate
        saved_tokens = max(0, (current_summary_tokens + current_tail_tokens) - new_sum_tok)
        horizon_saving = (eff_remaining * saved_tokens * carry_usd_per_m) / 1e6

        if self.turns_since_compaction >= k_thresh and horizon_saving > self.safety_margin * est_c_bust:
            return CompactionDecision(
                True,
                live_k_star,
                self.turns_since_compaction,
                est_c_bust,
                horizon_saving,
                f"k_star_met(k*={live_k_star:.1f},q={q:.2f},m={int(history_marked)},aeff={alpha_eff:.3f})",
            )

        reason = "below_k_star" if self.turns_since_compaction < k_thresh else "insufficient_remaining_horizon"
        return CompactionDecision(
            False, live_k_star, self.turns_since_compaction, est_c_bust, horizon_saving, reason
        )

    def notify_compacted(self) -> None:
        self.turns_since_compaction = 0
