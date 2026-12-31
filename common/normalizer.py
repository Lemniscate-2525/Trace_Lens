"""OpenTelemetry GenAI semantic convention normalizer with legacy mappings.

Normalizes canonical `gen_ai.*` attributes while documenting and supporting legacy
aliases (e.g. `gen_ai.system`, `gen_ai.usage.prompt_tokens`, `llm.model_name`).
Preserves bounded, non-sensitive unknown attributes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# Keys mapped into first-class columns (still safe to inspect; excluded from `attributes` map).
_PROVIDER_KEYS = ("gen_ai.provider.name", "gen_ai.system", "llm.provider")
_OPERATION_KEYS = ("gen_ai.operation.name", "llm.request.type")
_REQUEST_MODEL_KEYS = ("gen_ai.request.model", "llm.model_name", "llm.request.model")
_RESPONSE_MODEL_KEYS = ("gen_ai.response.model", "llm.response.model")
_INPUT_TOKEN_KEYS = (
    "gen_ai.usage.input_tokens",
    "gen_ai.usage.prompt_tokens",
    "llm.usage.prompt_tokens",
    "llm.token_count.prompt",
)
_OUTPUT_TOKEN_KEYS = (
    "gen_ai.usage.output_tokens",
    "gen_ai.usage.completion_tokens",
    "llm.usage.completion_tokens",
    "llm.token_count.completion",
)
_TOTAL_TOKEN_KEYS = (
    "gen_ai.usage.total_tokens",
    "llm.usage.total_tokens",
    "llm.token_count.total",
)
_FINISH_REASON_KEYS = ("gen_ai.response.finish_reasons", "gen_ai.response.finish_reason")
_USER_ID_KEYS = ("enduser.id", "tracelens.user_id", "user.id", "gen_ai.user.id")
_ENV_KEYS = ("deployment.environment.name", "deployment.environment", "tracelens.environment")
_APP_ID_KEYS = ("tracelens.app_id", "tracelens.app.id", "service.name")
_COLLECTOR_POLICY_KEYS = ("tracelens.collector.tail_policy", "sampling.policy")

_PROMPT_KEYS = (
    "gen_ai.prompt",
    "gen_ai.input.messages",
    "tracelens.prompt",
    "llm.prompts",
    "input.value",
)
_COMPLETION_KEYS = (
    "gen_ai.completion",
    "gen_ai.output.messages",
    "tracelens.completion",
    "llm.completions",
    "output.value",
)

# Sensitive attribute names that must never be copied verbatim into ClickHouse extra `attributes`.
_FORBIDDEN_EXTRA_ATTR_KEYS = frozenset(
    {
        "x-api-key",
        "x-collector-token",
        "tracelens.app_key",
        "tracelens.api_key",
        "authorization",
        "api_key",
        "openai.api_key",
        "anthropic.api_key",
        "google.api_key",
        "password",
        "secret",
        *_PROMPT_KEYS,
        *_COMPLETION_KEYS,
    }
)

_CONSUMED_KEYS = frozenset(
    {
        *_PROVIDER_KEYS,
        *_OPERATION_KEYS,
        *_REQUEST_MODEL_KEYS,
        *_RESPONSE_MODEL_KEYS,
        *_INPUT_TOKEN_KEYS,
        *_OUTPUT_TOKEN_KEYS,
        *_TOTAL_TOKEN_KEYS,
        *_FINISH_REASON_KEYS,
        *_USER_ID_KEYS,
        *_ENV_KEYS,
        *_APP_ID_KEYS,
        *_COLLECTOR_POLICY_KEYS,
    }
)

_PROVIDER_CANONICAL_MAP = {
    "google_genai": "google",
    "google-genai": "google",
    "gemini": "google",
    "vertex_ai": "gcp.vertex_ai",
    "vertexai": "gcp.vertex_ai",
    "azure_openai": "az.ai.openai",
    "bedrock": "aws.bedrock",
}


@dataclass
class NormalizedAttributes:
    """Extracted canonical GenAI fields plus bounded extra metadata."""

    provider_name: str = "unknown"
    operation_name: str = "chat"
    request_model: str = "unknown"
    response_model: str = "unknown"
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    finish_reason: str = ""
    user_id: str = "anonymous"
    environment: str = "development"
    claimed_app_id: str | None = None
    collector_tail_policy: str = "unspecified"
    prompt_raw: str | None = None
    completion_raw: str | None = None
    extra_attributes: dict[str, str] = field(default_factory=dict)
    attributes_truncated: bool = False


def _first_non_empty(attrs: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        if key in attrs and attrs[key] is not None and attrs[key] != "":
            return attrs[key]
    return None


def _to_non_negative_int(value: Any) -> int:
    if value is None or isinstance(value, bool):
        return 0
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return 0


def _stringify(value: Any) -> str:
    if isinstance(value, list):
        return ", ".join(str(item) for item in value)
    return str(value)


def normalize_genai_attributes(
    resource_attrs: dict[str, Any],
    span_attrs: dict[str, Any],
    *,
    event_prompts: list[str] | None = None,
    event_completions: list[str] | None = None,
    max_extra_attributes: int = 32,
    max_value_len: int = 512,
) -> NormalizedAttributes:
    """Normalize resource + span + event attributes into canonical GenAI fields."""
    # Span attributes take precedence over resource attributes for per-call GenAI values.
    merged: dict[str, Any] = {**resource_attrs, **span_attrs}

    raw_provider = _first_non_empty(merged, _PROVIDER_KEYS)
    provider = str(raw_provider).strip().lower() if raw_provider is not None else "unknown"
    provider = _PROVIDER_CANONICAL_MAP.get(provider, provider)

    raw_op = _first_non_empty(merged, _OPERATION_KEYS)
    operation = str(raw_op).strip().lower() if raw_op is not None else "chat"

    raw_req_model = _first_non_empty(merged, _REQUEST_MODEL_KEYS)
    req_model = str(raw_req_model).strip() if raw_req_model is not None else "unknown"

    raw_resp_model = _first_non_empty(merged, _RESPONSE_MODEL_KEYS)
    resp_model = str(raw_resp_model).strip() if raw_resp_model is not None else req_model

    input_tokens = _to_non_negative_int(_first_non_empty(merged, _INPUT_TOKEN_KEYS))
    output_tokens = _to_non_negative_int(_first_non_empty(merged, _OUTPUT_TOKEN_KEYS))
    raw_total = _first_non_empty(merged, _TOTAL_TOKEN_KEYS)
    total_tokens = (
        _to_non_negative_int(raw_total) if raw_total is not None else (input_tokens + output_tokens)
    )
    if total_tokens == 0 and (input_tokens or output_tokens):
        total_tokens = input_tokens + output_tokens

    raw_finish = _first_non_empty(merged, _FINISH_REASON_KEYS)
    finish_reason = _stringify(raw_finish)[:64] if raw_finish is not None else ""

    raw_user = _first_non_empty(merged, _USER_ID_KEYS)
    user_id = str(raw_user).strip()[:128] if raw_user is not None else "anonymous"

    raw_env = _first_non_empty(merged, _ENV_KEYS)
    environment = str(raw_env).strip()[:64] if raw_env is not None else "development"

    # Prefer explicit `tracelens.app_id` before `service.name` from resource attributes.
    claimed_app_raw = _first_non_empty(resource_attrs, _APP_ID_KEYS)
    if claimed_app_raw is None:
        claimed_app_raw = _first_non_empty(span_attrs, ("tracelens.app_id", "tracelens.app.id"))
    claimed_app_id = str(claimed_app_raw).strip() if claimed_app_raw is not None else None

    raw_policy = _first_non_empty(merged, _COLLECTOR_POLICY_KEYS)
    collector_policy = str(raw_policy).strip()[:64] if raw_policy is not None else "unspecified"

    # Gather prompt/completion content from attributes or OTel GenAI events (in-memory only).
    prompt_parts: list[str] = []
    attr_prompt = _first_non_empty(span_attrs, _PROMPT_KEYS)
    if attr_prompt is not None:
        prompt_parts.append(_stringify(attr_prompt))
    if event_prompts:
        prompt_parts.extend(event_prompts)
    prompt_raw = "\n".join(p for p in prompt_parts if p) or None

    completion_parts: list[str] = []
    attr_completion = _first_non_empty(span_attrs, _COMPLETION_KEYS)
    if attr_completion is not None:
        completion_parts.append(_stringify(attr_completion))
    if event_completions:
        completion_parts.extend(event_completions)
    completion_raw = "\n".join(c for c in completion_parts if c) or None

    # Preserve bounded non-sensitive unknown attributes (record truncation explicitly).
    extra: dict[str, str] = {}
    truncated = False
    for key in sorted(span_attrs.keys()):
        lower_key = key.lower()
        if lower_key in _CONSUMED_KEYS or lower_key in _FORBIDDEN_EXTRA_ATTR_KEYS:
            continue
        if len(extra) >= max_extra_attributes:
            truncated = True
            break
        val_str = _stringify(span_attrs[key])
        if len(val_str) > max_value_len:
            val_str = val_str[:max_value_len]
            truncated = True
        extra[key[:128]] = val_str

    return NormalizedAttributes(
        provider_name=provider[:64],
        operation_name=operation[:64],
        request_model=req_model[:128],
        response_model=resp_model[:128],
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
        finish_reason=finish_reason,
        user_id=user_id or "anonymous",
        environment=environment or "development",
        claimed_app_id=claimed_app_id,
        collector_tail_policy=collector_policy,
        prompt_raw=prompt_raw,
        completion_raw=completion_raw,
        extra_attributes=extra,
        attributes_truncated=truncated,
    )
