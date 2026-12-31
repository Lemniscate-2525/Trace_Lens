"""OpenAI Python SDK adapter (sync, streaming w/ TTFT, and optional auto-instrumentation)."""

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


def enable_openai_auto_instrumentation(telemetry: TraceLensTelemetry) -> bool:
    """Activate official `opentelemetry-instrumentation-openai` when installed."""
    return try_enable_auto_instrumentor(
        module_name="opentelemetry.instrumentation.openai",
        class_name="OpenAIInstrumentor",
        telemetry=telemetry,
    )


def _messages_to_text(messages: list[dict[str, Any]]) -> str:
    return "\n".join(str(m.get("content", "")) for m in messages if m.get("content"))


class OpenAIAdapter(BaseLLMAdapter):
    """Canonical TraceLens wrapper for OpenAI-compatible `client.chat.completions.create`."""

    def __init__(self, telemetry: TraceLensTelemetry, client: Any | None = None) -> None:
        super().__init__(telemetry, provider_name="openai", role="provider")
        self._client = client

    def chat_completion(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        client: Any | None = None,
        user_id: str | None = None,
        **kwargs: Any,
    ) -> Any:
        target = client or self._client
        if target is None:
            raise ValueError("An OpenAI client instance is required")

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
            prompt_text = _messages_to_text(messages)
            try:
                response = target.chat.completions.create(model=model, messages=messages, **kwargs)
            except BaseException as exc:
                record_safe_exception(span, exc)
                raise

            usage = getattr(response, "usage", None)
            choices = getattr(response, "choices", None) or []
            first = choices[0] if choices else None
            finish = getattr(first, "finish_reason", None) if first else None
            msg = getattr(first, "message", None) if first else None
            completion_text = getattr(msg, "content", None) if msg else None

            set_genai_response_attributes(
                span,
                response_model=getattr(response, "model", None) or model,
                input_tokens=getattr(usage, "prompt_tokens", None) if usage else None,
                output_tokens=getattr(usage, "completion_tokens", None) if usage else None,
                finish_reason=finish,
            )
            maybe_set_content(
                span, config=self.config, prompt=prompt_text, completion=completion_text
            )
            span.set_status(Status(StatusCode.OK))
            return response

    def stream_chat_completion(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        client: Any | None = None,
        user_id: str | None = None,
        **kwargs: Any,
    ) -> Iterator[Any]:
        target = client or self._client
        if target is None:
            raise ValueError("An OpenAI client instance is required")

        prompt_text = _messages_to_text(messages)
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
            chunks_text: list[str] = []
            resp_model: str | None = None
            finish_reason: str | None = None
            in_tokens: int | None = None
            out_tokens: int | None = None

            try:
                stream = target.chat.completions.create(
                    model=model, messages=messages, stream=True, **kwargs
                )
                for chunk in stream:
                    resp_model = getattr(chunk, "model", None) or resp_model
                    choices = getattr(chunk, "choices", None) or []
                    if choices:
                        delta = getattr(choices[0], "delta", None)
                        content = getattr(delta, "content", None) if delta else None
                        if content:
                            timer.mark_token()
                            if self.config.capture_content:
                                chunks_text.append(str(content))
                        finish_reason = getattr(choices[0], "finish_reason", None) or finish_reason
                    # Never fabricate token counts if the stream does not emit usage.
                    usage = getattr(chunk, "usage", None)
                    if usage is not None:
                        in_tokens = getattr(usage, "prompt_tokens", None)
                        out_tokens = getattr(usage, "completion_tokens", None)
                    yield chunk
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
                completion="".join(chunks_text) if self.config.capture_content else None,
            )
            span.set_status(Status(StatusCode.OK))
