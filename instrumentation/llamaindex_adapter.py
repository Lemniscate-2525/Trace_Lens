"""LlamaIndex callback handler preserving RAG hierarchy without double-counting tokens."""

from __future__ import annotations

from typing import Any

from opentelemetry import context as otel_context
from opentelemetry.trace import Span, SpanKind, Status, StatusCode, set_span_in_context

from instrumentation.base import (
    BaseLLMAdapter,
    apply_common_attribution,
    maybe_set_content,
    record_safe_exception,
    set_genai_request_attributes,
    set_genai_response_attributes,
    try_enable_auto_instrumentor,
)
from instrumentation.context import is_provider_span_active
from instrumentation.provider import TraceLensTelemetry


def enable_llamaindex_auto_instrumentation(telemetry: TraceLensTelemetry) -> bool:
    """Activate official `opentelemetry-instrumentation-llamaindex` when installed."""
    return try_enable_auto_instrumentor(
        module_name="opentelemetry.instrumentation.llamaindex",
        class_name="LlamaIndexInstrumentor",
        telemetry=telemetry,
    )


class TraceLensLlamaIndexHandler(BaseLLMAdapter):
    """Framework-role callback handler compatible with LlamaIndex event lifecycle.

    Supports both direct calls and LlamaIndex `CallbackManager` integration.
    Prevents double counting when an underlying provider adapter wraps the LLM call.
    """

    def __init__(
        self,
        telemetry: TraceLensTelemetry,
        *,
        emit_framework_usage: bool = False,
    ) -> None:
        super().__init__(telemetry, provider_name="llamaindex", role="framework")
        self.emit_framework_usage = emit_framework_usage
        self._spans: dict[str, tuple[Span, Any]] = {}
        self.event_starts_to_ignore: list[Any] = []
        self.event_ends_to_ignore: list[Any] = []

    def on_event_start(
        self,
        event_type: Any,
        payload: dict[str, Any] | None = None,
        event_id: str = "",
        parent_id: str = "",
        **kwargs: Any,
    ) -> str:
        ev_name = str(getattr(event_type, "value", event_type)).lower()
        data = payload or {}
        parent_ctx = None
        if parent_id and parent_id in self._spans:
            parent_ctx = set_span_in_context(self._spans[parent_id][0])

        span = self.tracer.start_span(
            f"llamaindex.{ev_name}",
            context=parent_ctx,
            kind=SpanKind.INTERNAL,
        )
        token = otel_context.attach(set_span_in_context(span))
        apply_common_attribution(span, role=self.role)
        model = str(data.get("model_name") or ("workflow" if ev_name != "llm" else "unknown"))
        set_genai_request_attributes(
            span,
            provider_name=self.provider_name,
            operation_name=ev_name,
            request_model=model,
        )
        if ev_name == "llm" and self.config.capture_content and "prompt" in data:
            maybe_set_content(span, config=self.config, prompt=str(data["prompt"]))

        self._spans[event_id] = (span, token)
        return event_id

    def on_event_end(
        self,
        event_type: Any,
        payload: dict[str, Any] | None = None,
        event_id: str = "",
        **kwargs: Any,
    ) -> None:
        entry = self._spans.pop(event_id, None)
        if entry is None:
            return
        span, token = entry
        data = payload or {}
        err = data.get("exception")
        if isinstance(err, BaseException):
            record_safe_exception(span, err)
        else:
            in_tok = data.get("prompt_tokens")
            out_tok = data.get("completion_tokens")
            if self.emit_framework_usage and not is_provider_span_active():
                set_genai_response_attributes(
                    span,
                    response_model=data.get("model_name"),
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                )
            elif in_tok is not None or out_tok is not None:
                span.set_attribute("tracelens.usage_suppressed_for_dedup", True)
            if self.config.capture_content and "response" in data:
                maybe_set_content(span, config=self.config, completion=str(data["response"]))
            span.set_status(Status(StatusCode.OK))
        try:
            otel_context.detach(token)
        finally:
            span.end()

    def start_trace(self, trace_id: str | None = None) -> None:
        return None

    def end_trace(
        self,
        trace_id: str | None = None,
        trace_map: dict[str, list[str]] | None = None,
    ) -> None:
        return None
