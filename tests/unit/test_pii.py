"""Unit tests for synthetic PII detection, Luhn validation, and log scrubbing."""

from common.logging import scrub_log_text
from common.pii import passes_luhn, redact_text


def test_luhn_validation() -> None:
    # Synthetic Visa-shaped test number (passes Luhn)
    assert passes_luhn("4111 1111 1111 1111") is True
    assert passes_luhn("4242-4242-4242-4242") is True
    # Altered last digit fails Luhn
    assert passes_luhn("4111 1111 1111 1112") is False
    # All identical digits rejected
    assert passes_luhn("0000000000000000") is False
    # Too short
    assert passes_luhn("12345") is False


def test_redacts_all_required_synthetic_pii_categories() -> None:
    fake_openai = "sk-proj-" + "A1b2C3d4E5f6G7h8I9j0K1l2"
    fake_anthropic = "sk-ant-" + "api03_FakeKeyValue987654321"
    fake_google = "AIza" + "SyFakeGoogleKeyValue1234567890abcdef"
    fake_bearer = "Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.synthetic_token_payload"
    sample = (
        f"Email: jane.doe@example.com | Phone: +1-555-234-5678 | "
        f"SSN: 123-45-6789 | Card: 4111 1111 1111 1111 | "
        f"InvalidCard: 4111 1111 1111 1112 | {fake_bearer} | "
        f"Keys: {fake_openai}, {fake_anthropic}, {fake_google}"
    )

    res = redact_text(sample)
    assert res.pii_detected is True
    assert set(res.entity_types) == {
        "EMAIL",
        "PHONE",
        "SSN",
        "CREDIT_CARD",
        "BEARER_TOKEN",
        "API_KEY",
    }
    assert "jane.doe@example.com" not in res.redacted_text
    assert "555-234-5678" not in res.redacted_text
    assert "123-45-6789" not in res.redacted_text
    assert "4111 1111 1111 1111" not in res.redacted_text
    # Non-Luhn number must NOT be misclassified as a credit card
    assert "4111 1111 1111 1112" in res.redacted_text
    assert "synthetic_token_payload" not in res.redacted_text
    assert fake_openai not in res.redacted_text
    assert fake_anthropic not in res.redacted_text
    assert fake_google not in res.redacted_text
    assert res.pii_score == 1.0


def test_clean_text_has_no_false_positives() -> None:
    res = redact_text("Summarize quarterly latency metrics for release 2026-12-29.")
    assert res.pii_detected is False
    assert res.entity_types == []
    assert res.pii_score == 0.0


def test_log_scrubber_masks_api_keys() -> None:
    raw = "auth failed for key=tl_ing_abcdef1234567890 and Bearer mysecretbearertoken12345"
    scrubbed = scrub_log_text(raw)
    assert "tl_ing_abcdef1234567890" not in scrubbed
    assert "mysecretbearertoken12345" not in scrubbed
