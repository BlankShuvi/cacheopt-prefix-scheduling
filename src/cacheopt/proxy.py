"""Zero-intrusion OpenAI/Anthropic-compatible CacheOpt middleware.

Wraps structured agent context blocks + append-only conversation history and emits:
1. Optimally ordered OpenAI or Anthropic message payloads (Theorem 1 + online hysteresis);
2. Optimal explicit `cache_control` breakpoint annotations (Theorem 2 DP);
3. Pricing-aware anchored compaction triggers (Theorem 3).
"""

from __future__ import annotations

import hashlib
from typing import Any, Dict, List, Sequence

from .breakpoints import BreakpointPlan, optimal_breakpoints_dp
from .compaction import CompactionDecision, PricingAwareCompactionController
from .ordering import ContextBlockSpec, OnlineBlockOrderScheduler
from .pricing import PROVIDERS, ProviderPricing


def _content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


class CacheOptMiddleware:
    """Drop-in scheduler & payload compiler for multi-turn LLM agents."""

    def __init__(
        self,
        provider_key: str = "anthropic_sonnet55",
        compression_ratio: float = 0.15,
        default_horizon: int = 20,
    ) -> None:
        if provider_key not in PROVIDERS:
            raise ValueError(f"Unknown provider_key={provider_key!r}; choose from {sorted(PROVIDERS)}")
        self.prov: ProviderPricing = PROVIDERS[provider_key]
        self.default_horizon = default_horizon
        self.order_scheduler = OnlineBlockOrderScheduler()
        self.compaction_controller = PricingAwareCompactionController(
            self.prov, compression_ratio=compression_ratio
        )
        self._last_ordered: List[ContextBlockSpec] = []
        self._last_bp_plan: BreakpointPlan | None = None
        self._last_history_cached: bool = True

    def start_session(self, initial_blocks: Sequence[ContextBlockSpec]) -> None:
        self._last_ordered = self.order_scheduler.start_new_session(initial_blocks)
        self._last_history_cached = True
        self.compaction_controller.reset()

    def build_anthropic_payload(
        self,
        context_blocks: Sequence[ContextBlockSpec],
        conversation_messages: Sequence[Dict[str, Any]],
        remaining_turns: int | None = None,
    ) -> Dict[str, Any]:
        """Emit Anthropic Messages API system blocks (with optimal cache_control) + messages."""
        versions = {b.block_id: _content_hash(b.content) for b in context_blocks}
        ordered, did_reorder = self.order_scheduler.step(
            context_blocks, versions, remaining_turns=remaining_turns
        )
        self._last_ordered = ordered

        horizon = remaining_turns if remaining_turns is not None else self.default_horizon
        scored_seq = [
            (b.block_id, b.size, self.order_scheduler.estimate_p(b.block_id)) for b in ordered
        ]
        hist_tok = sum(max(1, len(str(m.get("content", ""))) // 4) for m in conversation_messages)
        dp_seq = list(scored_seq)
        has_hist = hist_tok > 0 and len(conversation_messages) > 0
        if has_hist:
            dp_seq.append(("__history__", hist_tok, 0.08))
        bp_plan = optimal_breakpoints_dp(dp_seq, self.prov, horizon_turns=max(2, horizon))
        self._last_bp_plan = bp_plan
        bp_set = set(bp_plan.breakpoints)
        self._last_history_cached = (len(ordered) + 1) in bp_set if has_hist else True

        system_blocks: List[Dict[str, Any]] = []
        for idx, blk in enumerate(ordered, start=1):
            entry: Dict[str, Any] = {"type": "text", "text": blk.content}
            if idx in bp_set:
                entry["cache_control"] = {"type": "ephemeral"}
            system_blocks.append(entry)

        out_messages = [dict(m) for m in conversation_messages]
        if has_hist and self._last_history_cached:
            out_messages[-1]["cache_control"] = {"type": "ephemeral"}

        return {
            "system": system_blocks,
            "messages": out_messages,
            "_cacheopt_meta": {
                "order": [b.block_id for b in ordered],
                "did_reorder": did_reorder,
                "breakpoints": list(bp_plan.breakpoints),
                "history_cached": self._last_history_cached,
                "expected_saving_usd_per_turn": round(bp_plan.expected_saving_per_turn_usd, 6),
            },
        }

    def build_openai_messages(
        self,
        context_blocks: Sequence[ContextBlockSpec],
        conversation_messages: Sequence[Dict[str, Any]],
        remaining_turns: int | None = None,
    ) -> Dict[str, Any]:
        """Emit OpenAI/vLLM-compatible Chat Completions messages with optimal prefix ordering."""
        versions = {b.block_id: _content_hash(b.content) for b in context_blocks}
        ordered, did_reorder = self.order_scheduler.step(
            context_blocks, versions, remaining_turns=remaining_turns
        )
        self._last_ordered = ordered

        system_content = "\n\n".join(
            f"<{b.block_id}>\n{b.content}\n</{b.block_id}>" for b in ordered
        )
        messages = [{"role": "system", "content": system_content}] + list(conversation_messages)
        return {
            "messages": messages,
            "_cacheopt_meta": {
                "order": [b.block_id for b in ordered],
                "did_reorder": did_reorder,
                "posteriors": self.order_scheduler.posterior_summary(b.block_id for b in ordered),
            },
        }

    def estimated_upstream_survival_q(self) -> float:
        """Return Module 1's estimated survival probability Q_ctx = prod(1 - p_hat_i) of context blocks."""
        q = 1.0
        for blk in self._last_ordered:
            p_hat = self.order_scheduler.estimate_p(blk.block_id)
            q *= max(0.0, min(1.0, 1.0 - p_hat))
        return q

    def is_history_marked(self) -> bool:
        """Return whether conversation history is currently inside a cached breakpoint span."""
        if self.prov.max_breakpoints == 0:
            return True
        return self._last_history_cached

    def check_compaction(
        self,
        new_turn_tokens: int,
        current_total_input_tokens: int,
        current_summary_tokens: int,
        current_tail_tokens: int,
        remaining_turns_estimate: int | None = None,
        coupled: bool = True,
    ) -> CompactionDecision:
        self.compaction_controller.observe_turn_growth(new_turn_tokens)
        q_ctx = self.estimated_upstream_survival_q() if coupled else 1.0
        hist_marked = self.is_history_marked() if coupled else True
        return self.compaction_controller.decide(
            current_total_input_tokens=current_total_input_tokens,
            current_summary_tokens=current_summary_tokens,
            current_tail_tokens=current_tail_tokens,
            remaining_turns_estimate=remaining_turns_estimate,
            upstream_survival_q=q_ctx,
            history_marked=hist_marked,
        )
