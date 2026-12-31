"""LangChain callback handler preserving hierarchy without double-counting provider tokens."""

from __future__ import annotations

from typing import Any
from uuid import UUID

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

try:
    from langchain_core.callbacks import BaseCallbackHandler as _LCBaseCallbackHandler
except ImportError:  # pragma: no cover - optional dependency fallback
    _LCBaseCallbackHandler = object  # type: ignore[misc,assignment]


def enable_langchain_auto_instrumentation(telemetry: TraceLensTelemetry) -> bool:
    """Activate official `opentelemetry-instrumentation-langchain` when installed."""
    return try_enable_auto_instrumentor(
        module_name="opentelemetry.instrumentation.langchain",
        class_name="LangchainInstrumentor",
        telemetry=telemetry,
    )


class TraceLensLangChainCallback(BaseLLMAdapter, _LCBaseCallbackHandler):  # type: ignore[misc]
    """Framework-role callback handler for LangChain chains, tools, and LLM invocations.

    Double-counting prevention:
      By default (`emit_framework_usage=False`), LangChain spans represent workflow
      orchestration and latency (`tracelens.span_role="framework"`) and do NOT write
      `gen_ai.usage.*` token counts so underlying provider spans remain the single
      canonical source for token and cost accounting.
    """

    def __init__(
        self,
        telemetry: TraceLensTelemetry,
        *,
        emit_framework_usage: bool = False,
    ) -> None:
        super().__init__(telemetry, provider_name="langchain", role="framework")
        self.emit_framework_usage = emit_framework_usage
        self._spans: dict[str, tuple[Span, Any]] = {}

    def _start_run(
        self,
        run_id: UUID | str,
        *,
        name: str,
        operation: str,
        model: str = "workflow",
        parent_run_id: UUID | str | None = None,
    ) -> Span:
        parent_ctx = None
        if parent_run_id is not None and str(parent_run_id) in self._spans:
            parent_span, _ = self._spans[str(parent_run_id)]
            parent_ctx = set_span_in_context(parent_span)

        span = self.tracer.start_span(name, context=parent_ctx, kind=SpanKind.INTERNAL)
        token = otel_context.attach(set_span_in_context(span))
        apply_common_attribution(span, role=self.role)
        set_genai_request_attributes(
            span,
            provider_name=self.provider_name,
            operation_name=operation,
            request_model=model,
        )
        self._spans[str(run_id)] = (span, token)
        return span

    def _end_run(self, run_id: UUID | str, *, error: BaseException | None = None) -> Span | None:
        entry = self._spans.pop(str(run_id), None)
        if entry is None:
            return None
        span, token = entry
        if error is not None:
            record_safe_exception(span, error)
        else:
            span.set_status(Status(StatusCode.OK))
        try:
            otel_context.detach(token)
        finally:
            span.end()
        return span

    def on_chain_start(
        self,
        serialized: dict[str, Any] | None,
        inputs: dict[str, Any],
        *,
        run_id: UUID | str,
        parent_run_id: UUID | str | None = None,
        **kwargs: Any,
    ) -> None:
        chain_name = (serialized or {}).get("name") or kwargs.get("name") or "langchain.chain"
        self._start_run(
            run_id,
            name=str(chain_name),
            operation="workflow",
            model="workflow",
            parent_run_id=parent_run_id,
        )

    def on_chain_end(self, outputs: dict[str, Any], *, run_id: UUID | str, **kwargs: Any) -> None:
        self._end_run(run_id)

    def on_chain_error(self, error: BaseException, *, run_id: UUID | str, **kwargs: Any) -> None:
        self._end_run(run_id, error=error)

    def on_llm_start(
        self,
        serialized: dict[str, Any] | None,
        prompts: list[str],
        *,
        run_id: UUID | str,
        parent_run_id: UUID | str | None = None,
        **kwargs: Any,
    ) -> None:
        inv_params = kwargs.get("invocation_params") or {}
        model = str(inv_params.get("model_name") or inv_params.get("model") or "unknown")
        span = self._start_run(
            run_id,
            name=f"langchain.llm {model}",
            operation="chat",
            model=model,
            parent_run_id=parent_run_id,
        )
        maybe_set_content(
            span,
            config=self.config,
            prompt="\n".join(prompts) if self.config.capture_content else None,
        )

    def on_llm_end(self, response: Any, *, run_id: UUID | str, **kwargs: Any) -> None:
        entry = self._spans.get(str(run_id))
        if entry is not None:
            span, _ = entry
            llm_output = getattr(response, "llm_output", None) or {}
            token_usage = llm_output.get("token_usage") or {}
            in_tok = token_usage.get("prompt_tokens")
            out_tok = token_usage.get("completion_tokens")

            # Record usage ONLY when explicitly opted in AND no nested provider span is active.
            if self.emit_framework_usage and not is_provider_span_active():
                set_genai_response_attributes(
                    span,
                    response_model=llm_output.get("model_name"),
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                )
            else:
                span.set_attribute("tracelens.usage_suppressed_for_dedup", True)
                if in_tok is not None:
                    span.set_attribute("tracelens.framework.reported_input_tokens", int(in_tok))
                if out_tok is not None:
                    span.set_attribute("tracelens.framework.reported_output_tokens", int(out_tok))
        self._end_run(run_id)

    def on_llm_error(self, error: BaseException, *, run_id: UUID | str, **kwargs: Any) -> None:
        self._end_run(run_id, error=error)
