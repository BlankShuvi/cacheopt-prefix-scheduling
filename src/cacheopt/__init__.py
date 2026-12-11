"""CacheOpt: Optimal Dynamic Context Ordering, Explicit Breakpoint DP, and Pricing-Aware Prefix-Cache Scheduling."""

from .breakpoints import BreakpointPlan, optimal_breakpoints_dp
from .compaction import CompactionDecision, PricingAwareCompactionController
from .ordering import (
    ContextBlockSpec,
    OnlineBlockOrderScheduler,
    expected_hit_tokens,
    odds_to_size,
    optimal_block_order,
)
from .pricing import (
    PROVIDERS,
    SENSITIVITY_PROVIDERS,
    ProviderPricing,
    TurnBilling,
    bill_turn_explicit_or_auto,
)
from .proxy import CacheOptMiddleware

__all__ = [
    "PROVIDERS",
    "SENSITIVITY_PROVIDERS",
    "ProviderPricing",
    "TurnBilling",
    "bill_turn_explicit_or_auto",
    "ContextBlockSpec",
    "odds_to_size",
    "expected_hit_tokens",
    "optimal_block_order",
    "OnlineBlockOrderScheduler",
    "BreakpointPlan",
    "optimal_breakpoints_dp",
    "CompactionDecision",
    "PricingAwareCompactionController",
    "CacheOptMiddleware",
]
