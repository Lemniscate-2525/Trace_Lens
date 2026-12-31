"""Pre-persistence deterministic PII detection and redaction module.

Detects and masks:
  - Email addresses
  - Phone numbers
  - Synthetic SSNs (NNN-NN-NNNN)
  - Credit card numbers (verified via Luhn checksum)
  - Bearer tokens
  - Common provider-shaped API keys (OpenAI, Anthropic, Google, GitHub, AWS, TraceLens)

All regression tests use synthetic values only.
"""

from __future__ import annotations

import re
from collections import Counter

from common.models import RedactionResult

# Ordered so more specific credential formats match before generic digit sequences (e.g., phone).
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
_SSN_RE = re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)")
_CARD_CANDIDATE_RE = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")
_BEARER_RE = re.compile(r"\bBearer\s+([A-Za-z0-9\-._~+/]{12,}=*)", re.IGNORECASE)
_API_KEY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("API_KEY_ANTHROPIC", re.compile(r"\bsk-ant-[A-Za-z0-9_\-]{12,}\b")),
    ("API_KEY_OPENAI", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_\-]{20,}\b")),
    ("API_KEY_GOOGLE", re.compile(r"\bAIza[0-9A-Za-z\-_]{30,}\b")),
    ("API_KEY_AWS", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("API_KEY_GITHUB", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
    ("API_KEY_TRACELENS", re.compile(r"\btl_(?:ing|read|adm)_[A-Za-z0-9_\-]{10,}\b")),
)
_PHONE_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:\+?\d{1,3}[\s.\-]?)?(?:\(\d{3}\)|\d{3})[\s.\-]\d{3}[\s.\-]\d{4}(?![A-Za-z0-9])"
)

_ENTITY_SEVERITY_WEIGHTS: dict[str, float] = {
    "SSN": 1.0,
    "CREDIT_CARD": 1.0,
    "BEARER_TOKEN": 1.0,
    "API_KEY": 1.0,
    "EMAIL": 0.6,
    "PHONE": 0.6,
}


def passes_luhn(digits: str) -> bool:
    """Return True if a digit string of length 13..19 passes the Luhn checksum."""
    clean = re.sub(r"[ -]", "", digits)
    if not clean.isdigit() or not (13 <= len(clean) <= 19):
        return False
    # Reject trivial repeated digits such as all zeros.
    if len(set(clean)) == 1:
        return False
    total = 0
    reverse_digits = [int(ch) for ch in reversed(clean)]
    for idx, digit in enumerate(reverse_digits):
        if idx % 2 == 1:
            doubled = digit * 2
            total += doubled - 9 if doubled > 9 else doubled
        else:
            total += digit
    return total % 10 == 0


def redact_text(text: str) -> RedactionResult:
    """Scan and mask PII/secrets in a single text string."""
    if not text:
        return RedactionResult(redacted_text="", pii_detected=False)

    counts: Counter[str] = Counter()
    working = text

    # 1. Provider-shaped API keys
    for _label, pattern in _API_KEY_PATTERNS:

        def _replace_key(_match: re.Match[str]) -> str:
            counts["API_KEY"] += 1
            return "[REDACTED:API_KEY]"

        working = pattern.sub(_replace_key, working)

    # 2. Bearer tokens (keep 'Bearer ' scheme prefix for structural readability)
    def _replace_bearer(_match: re.Match[str]) -> str:
        counts["BEARER_TOKEN"] += 1
        return "Bearer [REDACTED:BEARER_TOKEN]"

    working = _BEARER_RE.sub(_replace_bearer, working)

    # 3. Credit card numbers validated via Luhn checksum
    def _replace_card(match: re.Match[str]) -> str:
        raw = match.group(0)
        if passes_luhn(raw):
            counts["CREDIT_CARD"] += 1
            return "[REDACTED:CREDIT_CARD]"
        return raw

    working = _CARD_CANDIDATE_RE.sub(_replace_card, working)

    # 4. Synthetic SSNs
    def _replace_ssn(_match: re.Match[str]) -> str:
        counts["SSN"] += 1
        return "[REDACTED:SSN]"

    working = _SSN_RE.sub(_replace_ssn, working)

    # 5. Emails
    def _replace_email(_match: re.Match[str]) -> str:
        counts["EMAIL"] += 1
        return "[REDACTED:EMAIL]"

    working = _EMAIL_RE.sub(_replace_email, working)

    # 6. Phone numbers
    def _replace_phone(_match: re.Match[str]) -> str:
        counts["PHONE"] += 1
        return "[REDACTED:PHONE]"

    working = _PHONE_RE.sub(_replace_phone, working)

    if not counts:
        return RedactionResult(redacted_text=working, pii_detected=False)

    score = max(_ENTITY_SEVERITY_WEIGHTS.get(k, 0.5) for k in counts)
    # Slight boost when multiple entity categories co-occur, capped at 1.0.
    if len(counts) > 1:
        score = min(1.0, score + 0.1 * (len(counts) - 1))

    return RedactionResult(
        redacted_text=working,
        pii_detected=True,
        entity_types=sorted(counts.keys()),
        entity_counts=dict(counts),
        pii_score=round(score, 3),
    )


def merge_redaction_results(*results: RedactionResult) -> tuple[bool, list[str], float]:
    """Combine PII findings across prompt, completion, status, and attributes."""
    detected = any(r.pii_detected for r in results)
    entities: set[str] = set()
    max_score = 0.0
    for res in results:
        entities.update(res.entity_types)
        max_score = max(max_score, res.pii_score)
    return detected, sorted(entities), round(max_score, 3)
