"""Google GenAI Python SDK adapter (sync, streaming w/ TTFT, and optional auto-instrumentation)."""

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


def enable_google_genai_auto_instrumentation(telemetry: TraceLensTelemetry) -> bool:
    """Activate official `opentelemetry-instrumentation-google-genai` when installed."""
    return try_enable_auto_instrumentor(
        module_name="opentelemetry.instrumentation.google_genai",
        class_name="GoogleGenAiSdkInstrumentor",
        telemetry=telemetry,
    )


class GoogleGenAIAdapter(BaseLLMAdapter):
    """Canonical TraceLens wrapper for `google.genai.Client.models.generate_content`."""

    def __init__(self, telemetry: TraceLensTelemetry, client: Any | None = None) -> None:
        super().__init__(telemetry, provider_name="google", role="provider")
        self._client = client

    def generate_content(
        self,
        *,
        model: str,
        contents: Any,
        client: Any | None = None,
        user_id: str | None = None,
        **kwargs: Any,
    ) -> Any:
        target = client or self._client
        if target is None:
            raise ValueError("A google.genai Client instance is required")

        prompt_text = str(contents) if self.config.capture_content else None
        with (
            enter_provider_span(),
            self.tracer.start_as_current_span(
                f"generate_content {model}",
                kind=SpanKind.CLIENT,
                record_exception=False,
                set_status_on_exception=False,
            ) as span,
        ):
            apply_common_attribution(span, role=self.role, user_id=user_id)
            set_genai_request_attributes(
                span,
                provider_name=self.provider_name,
                operation_name="generate_content",
                request_model=model,
                streaming=False,
            )
            try:
                response = target.models.generate_content(model=model, contents=contents, **kwargs)
            except BaseException as exc:
                record_safe_exception(span, exc)
                raise

            usage = getattr(response, "usage_metadata", None)
            candidates = getattr(response, "candidates", None) or []
            finish = getattr(candidates[0], "finish_reason", None) if candidates else None
            set_genai_response_attributes(
                span,
                response_model=getattr(response, "model_version", None) or model,
                input_tokens=getattr(usage, "prompt_token_count", None) if usage else None,
                output_tokens=getattr(usage, "candidates_token_count", None) if usage else None,
                finish_reason=str(finish) if finish is not None else None,
            )
            maybe_set_content(
                span,
                config=self.config,
                prompt=prompt_text,
                completion=getattr(response, "text", None) if self.config.capture_content else None,
            )
            span.set_status(Status(StatusCode.OK))
            return response

    def generate_content_stream(
        self,
        *,
        model: str,
        contents: Any,
        client: Any | None = None,
        user_id: str | None = None,
        **kwargs: Any,
    ) -> Iterator[Any]:
        target = client or self._client
        if target is None:
            raise ValueError("A google.genai Client instance is required")

        prompt_text = str(contents) if self.config.capture_content else None
        with (
            enter_provider_span(),
            self.tracer.start_as_current_span(
                f"generate_content {model}",
                kind=SpanKind.CLIENT,
                record_exception=False,
                set_status_on_exception=False,
            ) as span,
        ):
            apply_common_attribution(span, role=self.role, user_id=user_id)
            set_genai_request_attributes(
                span,
                provider_name=self.provider_name,
                operation_name="generate_content",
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
                for chunk in target.models.generate_content_stream(
                    model=model, contents=contents, **kwargs
                ):
                    text = getattr(chunk, "text", None)
                    if text:
                        timer.mark_token()
                        if self.config.capture_content:
                            text_parts.append(str(text))
                    resp_model = getattr(chunk, "model_version", None) or resp_model
                    usage = getattr(chunk, "usage_metadata", None)
                    if usage is not None:
                        in_tokens = getattr(usage, "prompt_token_count", in_tokens)
                        out_tokens = getattr(usage, "candidates_token_count", out_tokens)
                    candidates = getattr(chunk, "candidates", None) or []
                    if candidates:
                        fr = getattr(candidates[0], "finish_reason", None)
                        if fr is not None:
                            finish_reason = str(fr)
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
                completion="".join(text_parts) if self.config.capture_content else None,
            )
            span.set_status(Status(StatusCode.OK))
