"""Versioned token-based cost calculation.

Never silently assumes zero cost when pricing is unavailable: returns
`cost_status="unknown"` with `None` USD values instead.
"""

from __future__ import annotations

from collections.abc import Iterable
from decimal import Decimal

from common.models import CostResult, PricingEntry

_ONE_MILLION = Decimal("1000000")


def lookup_pricing(
    entries: Iterable[PricingEntry],
    provider: str,
    model: str,
) -> PricingEntry | None:
    """Resolve the best matching pricing row for (provider, model).

    Matches exact (provider, model) first, then falls back to exact model match
    across providers only when unique (avoiding cross-vendor misattribution).
    """
    norm_provider = provider.strip().lower()
    norm_model = model.strip().lower()
    entry_list = list(entries)

    for entry in entry_list:
        if entry.provider.lower() == norm_provider and entry.model.lower() == norm_model:
            return entry

    # Exact model match only if unambiguous across providers.
    model_matches = [e for e in entry_list if e.model.lower() == norm_model]
    if len(model_matches) == 1:
        return model_matches[0]

    return None


def calculate_cost(
    *,
    input_tokens: int,
    output_tokens: int,
    pricing: PricingEntry | None,
) -> CostResult:
    """Compute token costs using Decimal precision.

    input_cost = input_tokens * (input_per_1m_usd / 1_000_000)
    output_cost = output_tokens * (output_per_1m_usd / 1_000_000)
    total_cost = input_cost + output_cost
    """
    if pricing is None:
        return CostResult(
            cost_status="unknown",
            input_cost_usd=None,
            output_cost_usd=None,
            total_cost_usd=None,
            pricing_version="unknown",
        )

    safe_in = max(0, input_tokens)
    safe_out = max(0, output_tokens)

    in_cost = (Decimal(safe_in) * pricing.input_per_1m_usd) / _ONE_MILLION
    out_cost = (Decimal(safe_out) * pricing.output_per_1m_usd) / _ONE_MILLION
    total = in_cost + out_cost

    return CostResult(
        cost_status="known",
        input_cost_usd=float(round(in_cost, 10)),
        output_cost_usd=float(round(out_cost, 10)),
        total_cost_usd=float(round(total, 10)),
        pricing_version=pricing.version,
    )
