"""Structured JSON logging with automatic API key and secret scrubbing."""

from __future__ import annotations

import json
import logging
import re
import sys
from datetime import UTC, datetime
from typing import Any

_SECRET_PATTERNS = (
    re.compile(r"(Bearer\s+)[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE),
    re.compile(r"\b(sk-(?:proj-|ant-|live-|test-)?[A-Za-z0-9_\-]{12,})\b"),
    re.compile(r"\b(AIza[0-9A-Za-z\-_]{20,})\b"),
    re.compile(r"\b(tl_(?:ing|read|adm)_[A-Za-z0-9_\-]{8,})\b"),
    re.compile(r"\b(AKIA[0-9A-Z]{16})\b"),
    re.compile(r"\b(ghp_[A-Za-z0-9]{20,})\b"),
)

_SENSITIVE_FIELD_NAMES = frozenset(
    {
        "api_key",
        "x-api-key",
        "x-collector-token",
        "authorization",
        "password",
        "secret",
        "token",
        "prompt",
        "completion",
        "prompt_raw",
        "completion_raw",
    }
)


def scrub_log_text(text: str) -> str:
    """Mask secret-shaped values before any text is written to logs."""
    result = text
    for pattern in _SECRET_PATTERNS:
        if pattern.pattern.startswith("(Bearer"):
            result = pattern.sub(r"\1[REDACTED:BEARER_TOKEN]", result)
        else:
            result = pattern.sub("[REDACTED:SECRET]", result)
    return result


class JsonSecretScrubbingFormatter(logging.Formatter):
    """Formats log records as single-line JSON while scrubbing sensitive keys/values."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "msg": scrub_log_text(record.getMessage()),
        }
        extra_fields = getattr(record, "extra_fields", None)
        if isinstance(extra_fields, dict):
            for key, value in extra_fields.items():
                if key.lower() in _SENSITIVE_FIELD_NAMES:
                    payload[key] = "[REDACTED]"
                elif isinstance(value, str):
                    payload[key] = scrub_log_text(value)
                else:
                    payload[key] = value
        if record.exc_info:
            payload["exc"] = scrub_log_text(self.formatException(record.exc_info))
        return json.dumps(payload, default=str)


def configure_logging(level: str = "INFO") -> None:
    root = logging.getLogger()
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonSecretScrubbingFormatter())
    root.handlers = [handler]


def log_event(logger: logging.Logger, level: int, msg: str, **fields: Any) -> None:
    logger.log(level, msg, extra={"extra_fields": fields})
