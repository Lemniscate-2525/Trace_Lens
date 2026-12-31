"""Unit tests for token-based cost calculation and unknown pricing handling."""

from decimal import Decimal

from common.cost import calculate_cost, lookup_pricing
from common.models import PricingEntry

SAMPLE_CATALOG = [
    PricingEntry(
        provider="openai",
        model="gpt-4o-mini",
        input_per_1m_usd=Decimal("0.15"),
        output_per_1m_usd=Decimal("0.60"),
        version="v1-test",
    ),
    PricingEntry(
        provider="anthropic",
        model="claude-shared",
        input_per_1m_usd=Decimal("1.00"),
        output_per_1m_usd=Decimal("2.00"),
        version="v1-test",
    ),
    PricingEntry(
        provider="google",
        model="claude-shared",
        input_per_1m_usd=Decimal("3.00"),
        output_per_1m_usd=Decimal("4.00"),
        version="v1-test",
    ),
]


def test_known_pricing_exact_calculation() -> None:
    entry = lookup_pricing(SAMPLE_CATALOG, "openai", "gpt-4o-mini")
    assert entry is not None
    cost = calculate_cost(input_tokens=1000, output_tokens=500, pricing=entry)
    assert cost.cost_status == "known"
    assert cost.pricing_version == "v1-test"
    # 1000 * 0.15 / 1e6 = 0.00015 ; 500 * 0.60 / 1e6 = 0.00030
    assert cost.input_cost_usd == 0.00015
    assert cost.output_cost_usd == 0.0003
    assert cost.total_cost_usd == 0.00045


def test_missing_pricing_marked_unknown_not_zero() -> None:
    entry = lookup_pricing(SAMPLE_CATALOG, "openai", "non-existent-model-x")
    assert entry is None
    cost = calculate_cost(input_tokens=500, output_tokens=200, pricing=entry)
    assert cost.cost_status == "unknown"
    assert cost.input_cost_usd is None
    assert cost.output_cost_usd is None
    assert cost.total_cost_usd is None
    assert cost.pricing_version == "unknown"


def test_ambiguous_model_across_providers_does_not_misattribute() -> None:
    entry = lookup_pricing(SAMPLE_CATALOG, "unknown-provider", "claude-shared")
    assert entry is None
