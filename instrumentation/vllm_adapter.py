"""vLLM OpenAI-compatible HTTP server adapter (no local GPU required for tests)."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from typing import Any

import httpx
from opentelemetry.trace import SpanKind, Status, StatusCode

from instrumentation.base import (
    BaseLLMAdapter,
    StreamTimer,
    apply_common_attribution,
    maybe_set_content,
    record_safe_exception,
    set_genai_request_attributes,
    set_genai_response_attributes,
)
from instrumentation.context import enter_provider_span
from instrumentation.provider import TraceLensTelemetry


class VLLMAdapter(BaseLLMAdapter):
    """Instruments HTTP calls to an OpenAI-compatible vLLM `/v1/chat/completions` server."""

    def __init__(
        self,
        telemetry: TraceLensTelemetry,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        http_client: httpx.Client | None = None,
        timeout: float = 30.0,
    ) -> None:
        super().__init__(telemetry, provider_name="vllm", role="provider")
        self.base_url = (base_url or self.config.vllm_base_url).rstrip("/")
        self._api_key = api_key if api_key is not None else os.environ.get("VLLM_API_KEY")
        self._http_client = http_client
        self._timeout = timeout

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    def chat_completion(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        user_id: str | None = None,
        **extra_payload: Any,
    ) -> dict[str, Any]:
        payload = {"model": model, "messages": messages, "stream": False, **extra_payload}
        prompt_text = "\n".join(str(m.get("content", "")) for m in messages if m.get("content"))
        owns_client = self._http_client is None
        client = self._http_client or httpx.Client(timeout=self._timeout)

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
                resp = client.post(
                    f"{self.base_url}/chat/completions",
                    json=payload,
                    headers=self._headers(),
                )
                resp.raise_for_status()
                data = resp.json()
            except BaseException as exc:
                record_safe_exception(span, exc)
                raise
            finally:
                if owns_client:
                    client.close()

            usage = data.get("usage") or {}
            choices = data.get("choices") or []
            first = choices[0] if choices else {}
            completion_text = (first.get("message") or {}).get("content")
            set_genai_response_attributes(
                span,
                response_model=data.get("model") or model,
                input_tokens=usage.get("prompt_tokens"),
                output_tokens=usage.get("completion_tokens"),
                finish_reason=first.get("finish_reason"),
            )
            maybe_set_content(
                span, config=self.config, prompt=prompt_text, completion=completion_text
            )
            span.set_status(Status(StatusCode.OK))
            return data

    def stream_chat_completion(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        user_id: str | None = None,
        **extra_payload: Any,
    ) -> Iterator[dict[str, Any]]:
        payload = {"model": model, "messages": messages, "stream": True, **extra_payload}
        prompt_text = "\n".join(str(m.get("content", "")) for m in messages if m.get("content"))
        owns_client = self._http_client is None
        client = self._http_client or httpx.Client(timeout=self._timeout)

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
                with client.stream(
                    "POST",
                    f"{self.base_url}/chat/completions",
                    json=payload,
                    headers=self._headers(),
                ) as resp:
                    resp.raise_for_status()
                    for line in resp.iter_lines():
                        if not line or not line.startswith("data:"):
                            continue
                        raw = line[5:].strip()
                        if raw == "[DONE]":
                            break
                        chunk = json.loads(raw)
                        resp_model = chunk.get("model") or resp_model
                        choices = chunk.get("choices") or []
                        if choices:
                            delta_text = (choices[0].get("delta") or {}).get("content")
                            if delta_text:
                                timer.mark_token()
                                if self.config.capture_content:
                                    text_parts.append(str(delta_text))
                            finish_reason = choices[0].get("finish_reason") or finish_reason
                        # Only record token usage when vLLM stream actually sends it.
                        usage = chunk.get("usage")
                        if isinstance(usage, dict):
                            in_tokens = usage.get("prompt_tokens", in_tokens)
                            out_tokens = usage.get("completion_tokens", out_tokens)
                        yield chunk
            except BaseException as exc:
                record_safe_exception(span, exc)
                raise
            finally:
                if owns_client:
                    client.close()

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
