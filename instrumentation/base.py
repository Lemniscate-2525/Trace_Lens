"""Base helpers and canonical GenAI semantic-convention attribute writers."""

from __future__ import annotations

import importlib
import time
from typing import Any

from opentelemetry.trace import Span, Status, StatusCode

from common.logging import scrub_log_text
from instrumentation.config import InstrumentationConfig
from instrumentation.context import get_current_session_id, get_current_user_id


def apply_common_attribution(span: Span, *, role: str, user_id: str | None = None) -> None:
    """Attach canonical role and request-scoped user/session attributes."""
    span.set_attribute("tracelens.span_role", role)
    effective_user = user_id or get_current_user_id()
    if effective_user:
        span.set_attribute("enduser.id", effective_user)
    session_id = get_current_session_id()
    if session_id:
        span.set_attribute("tracelens.session_id", session_id)


def set_genai_request_attributes(
    span: Span,
    *,
    provider_name: str,
    operation_name: str,
    request_model: str,
    streaming: bool = False,
) -> None:
    """Set canonical OpenTelemetry GenAI request attributes."""
    span.set_attribute("gen_ai.provider.name", provider_name)
    span.set_attribute("gen_ai.operation.name", operation_name)
    span.set_attribute("gen_ai.request.model", request_model)
    if streaming:
        span.set_attribute("tracelens.streaming", True)


def set_genai_response_attributes(
    span: Span,
    *,
    response_model: str | None = None,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    finish_reason: str | None = None,
    ttft_ms: float | None = None,
) -> None:
    """Set canonical response and usage attributes ONLY when actually returned."""
    if response_model:
        span.set_attribute("gen_ai.response.model", response_model)
    if input_tokens is not None:
        span.set_attribute("gen_ai.usage.input_tokens", int(input_tokens))
    if output_tokens is not None:
        span.set_attribute("gen_ai.usage.output_tokens", int(output_tokens))
    if input_tokens is not None and output_tokens is not None:
        span.set_attribute("gen_ai.usage.total_tokens", int(input_tokens) + int(output_tokens))
    if finish_reason:
        span.set_attribute("gen_ai.response.finish_reasons", [str(finish_reason)])
    if ttft_ms is not None:
        span.set_attribute("gen_ai.response.time_to_first_token_ms", round(ttft_ms, 3))


def maybe_set_content(
    span: Span,
    *,
    config: InstrumentationConfig,
    prompt: str | None = None,
    completion: str | None = None,
) -> None:
    """Attach prompt/completion ONLY when opt-in `capture_content` is explicitly True."""
    if not config.capture_content:
        return
    if prompt is not None:
        span.set_attribute("gen_ai.prompt", prompt)
    if completion is not None:
        span.set_attribute("gen_ai.completion", completion)


def record_safe_exception(span: Span, exc: BaseException) -> None:
    """Record scrubbed exception details and ERROR status without leaking secrets."""
    safe_message = scrub_log_text(str(exc))
    span.set_status(Status(StatusCode.ERROR, safe_message[:256]))
    span.set_attribute("error.type", type(exc).__name__)
    span.add_event(
        "exception",
        attributes={
            "exception.type": type(exc).__name__,
            "exception.message": safe_message[:512],
        },
    )


class StreamTimer:
    """Tracks wall-clock duration and true Time To First Token (TTFT) in milliseconds."""

    def __init__(self) -> None:
        self._start = time.perf_counter()
        self.ttft_ms: float | None = None

    def mark_token(self) -> None:
        if self.ttft_ms is None:
            self.ttft_ms = (time.perf_counter() - self._start) * 1000.0

    def elapsed_ms(self) -> float:
        return (time.perf_counter() - self._start) * 1000.0


def try_enable_auto_instrumentor(
    *,
    module_name: str,
    class_name: str,
    telemetry: Any,
    **kwargs: Any,
) -> bool:
    """Attempt to activate an official OpenTelemetry auto-instrumentor if installed.

    Returns True on success, False if the package is unavailable or fails to bind.
    """
    if telemetry.provider is None:
        return False
    try:
        mod = importlib.import_module(module_name)
        cls = getattr(mod, class_name)
        cls().instrument(tracer_provider=telemetry.provider, **kwargs)
        return True
    except (ImportError, AttributeError):
        return False


class BaseLLMAdapter:
    """Shared base for TraceLens provider and framework instrumentation adapters."""

    def __init__(self, telemetry: Any, *, provider_name: str, role: str = "provider") -> None:
        self.telemetry = telemetry
        self.config: InstrumentationConfig = telemetry.config
        self.provider_name = provider_name
        self.role = role

    @property
    def tracer(self):
        return self.telemetry.tracer
