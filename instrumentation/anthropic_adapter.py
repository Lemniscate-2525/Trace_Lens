"""Anthropic Python SDK adapter (sync, streaming w/ TTFT, and optional auto-instrumentation)."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from opentelemetry.trace import SpanKind, Status, StatusCode

from instrumentation.base import (
    BaseLLMAdapter,
    StreamTimer,
    apply_common_attribution,
    maybe_set_content,
    record_safe_exception,
    set_genai_request_attributes,
    set_genai_response_attributes,
    try_enable_auto_instrumentor,
)
from instrumentation.context import enter_provider_span
from instrumentation.provider import TraceLensTelemetry


def enable_anthropic_auto_instrumentation(telemetry: TraceLensTelemetry) -> bool:
    """Activate official `opentelemetry-instrumentation-anthropic` when installed."""
    return try_enable_auto_instrumentor(
        module_name="opentelemetry.instrumentation.anthropic",
        class_name="AnthropicInstrumentor",
        telemetry=telemetry,
    )


def _extract_anthropic_text(content_blocks: Any) -> str:
    if not content_blocks:
        return ""
    parts = []
    for block in content_blocks:
        text = getattr(block, "text", None)
        if text:
            parts.append(str(text))
    return "".join(parts)


class AnthropicAdapter(BaseLLMAdapter):
    """Canonical TraceLens wrapper for Anthropic `client.messages.create`."""

    def __init__(self, telemetry: TraceLensTelemetry, client: Any | None = None) -> None:
        super().__init__(telemetry, provider_name="anthropic", role="provider")
        self._client = client

    def messages_create(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        max_tokens: int = 256,
        client: Any | None = None,
        user_id: str | None = None,
        **kwargs: Any,
    ) -> Any:
        target = client or self._client
        if target is None:
            raise ValueError("An Anthropic client instance is required")

        prompt_text = "\n".join(str(m.get("content", "")) for m in messages if m.get("content"))
        with (
            enter_provider_span(),
            self.tracer.start_as_current_span(
                f"chat {model}",
                kind=SpanKind.CLIENT,
                record_exception=False,
                set_status_on_exception=False,
            ) as span,
        ):
            apply_common_attribution(span, role=self.role, user_id=user_id)
            set_genai_request_attributes(
                span,
                provider_name=self.provider_name,
                operation_name="chat",
                request_model=model,
                streaming=False,
            )
            try:
                response = target.messages.create(
                    model=model, messages=messages, max_tokens=max_tokens, **kwargs
                )
            except BaseException as exc:
                record_safe_exception(span, exc)
                raise

            usage = getattr(response, "usage", None)
            completion_text = _extract_anthropic_text(getattr(response, "content", None))
            set_genai_response_attributes(
                span,
                response_model=getattr(response, "model", None) or model,
                input_tokens=getattr(usage, "input_tokens", None) if usage else None,
                output_tokens=getattr(usage, "output_tokens", None) if usage else None,
                finish_reason=getattr(response, "stop_reason", None),
            )
            maybe_set_content(
                span, config=self.config, prompt=prompt_text, completion=completion_text
            )
            span.set_status(Status(StatusCode.OK))
            return response

    def messages_stream(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        max_tokens: int = 256,
        client: Any | None = None,
        user_id: str | None = None,
        **kwargs: Any,
    ) -> Iterator[Any]:
        target = client or self._client
        if target is None:
            raise ValueError("An Anthropic client instance is required")

        prompt_text = "\n".join(str(m.get("content", "")) for m in messages if m.get("content"))
        with (
            enter_provider_span(),
            self.tracer.start_as_current_span(
                f"chat {model}",
                kind=SpanKind.CLIENT,
                record_exception=False,
                set_status_on_exception=False,
            ) as span,
        ):
            apply_common_attribution(span, role=self.role, user_id=user_id)
            set_genai_request_attributes(
                span,
                provider_name=self.provider_name,
                operation_name="chat",
                request_model=model,
                streaming=True,
            )
            timer = StreamTimer()
            text_parts: list[str] = []
            resp_model: str | None = None
            finish_reason: str | None = None
            in_tokens: int | None = None
            out_tokens: int | None = None

            try:
                stream = target.messages.create(
                    model=model,
                    messages=messages,
                    max_tokens=max_tokens,
                    stream=True,
                    **kwargs,
                )
                for event in stream:
                    ev_type = getattr(event, "type", "")
                    if ev_type == "message_start":
                        msg = getattr(event, "message", None)
                        if msg is not None:
                            resp_model = getattr(msg, "model", None) or resp_model
                            usage = getattr(msg, "usage", None)
                            if usage is not None:
                                in_tokens = getattr(usage, "input_tokens", in_tokens)
                    elif ev_type == "content_block_delta":
                        delta = getattr(event, "delta", None)
                        text = getattr(delta, "text", None) if delta else None
                        if text:
                            timer.mark_token()
                            if self.config.capture_content:
                                text_parts.append(str(text))
                    elif ev_type == "message_delta":
                        delta = getattr(event, "delta", None)
                        if delta is not None:
                            finish_reason = getattr(delta, "stop_reason", None) or finish_reason
                        usage = getattr(event, "usage", None)
                        if usage is not None:
                            out_tokens = getattr(usage, "output_tokens", out_tokens)
                    yield event
            except BaseException as exc:
                record_safe_exception(span, exc)
                raise

            set_genai_response_attributes(
                span,
                response_model=resp_model or model,
                input_tokens=in_tokens,
                output_tokens=out_tokens,
                finish_reason=finish_reason,
                ttft_ms=timer.ttft_ms,
            )
            maybe_set_content(
                span,
                config=self.config,
                prompt=prompt_text,
                completion="".join(text_parts) if self.config.capture_content else None,
            )
            span.set_status(Status(StatusCode.OK))
