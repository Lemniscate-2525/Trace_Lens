"""Explicit test proving nested LangChain + OpenAI preserves hierarchy without double counting."""

from __future__ import annotations

from types import SimpleNamespace
from uuid import uuid4

from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from instrumentation import (
    InstrumentationConfig,
    OpenAIAdapter,
    TraceLensLangChainCallback,
    TraceLensTelemetry,
    user_context,
)


def test_nested_langchain_and_openai_no_double_counting() -> None:
    exporter = InMemorySpanExporter()
    cfg = InstrumentationConfig(
        app_id="test-nested-app",
        capture_content=False,
        use_batch_processor=False,
    )
    telemetry = TraceLensTelemetry(cfg, exporter=exporter, set_global=False)

    lc = TraceLensLangChainCallback(telemetry, emit_framework_usage=False)
    oai = OpenAIAdapter(
        telemetry,
        client=SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    create=lambda **_: SimpleNamespace(
                        model="gpt-4o-mini",
                        usage=SimpleNamespace(prompt_tokens=100, completion_tokens=40),
                        choices=[
                            SimpleNamespace(
                                finish_reason="stop",
                                message=SimpleNamespace(content="nested response"),
                            )
                        ],
                    )
                )
            )
        ),
    )

    chain_id = uuid4()
    llm_id = uuid4()
    with user_context(user_id="nested-user"):
        lc.on_chain_start({"name": "rag_chain"}, {"question": "test"}, run_id=chain_id)
        lc.on_llm_start(
            {"name": "chat_openai"},
            ["test prompt"],
            run_id=llm_id,
            parent_run_id=chain_id,
            invocation_params={"model_name": "gpt-4o-mini"},
        )
        oai.chat_completion(model="gpt-4o-mini", messages=[{"role": "user", "content": "test"}])
        lc.on_llm_end(
            SimpleNamespace(
                llm_output={
                    "model_name": "gpt-4o-mini",
                    "token_usage": {"prompt_tokens": 100, "completion_tokens": 40},
                }
            ),
            run_id=llm_id,
        )
        lc.on_chain_end({"answer": "nested response"}, run_id=chain_id)

    telemetry.force_flush()
    spans = exporter.get_finished_spans()
    assert len(spans) == 3

    by_name = {s.name: s for s in spans}
    chain_span = by_name["rag_chain"]
    fw_llm_span = by_name["langchain.llm gpt-4o-mini"]
    provider_span = by_name["chat gpt-4o-mini"]

    # All three share a single trace_id with exact parent-child hierarchy
    assert (
        chain_span.context.trace_id
        == fw_llm_span.context.trace_id
        == provider_span.context.trace_id
    )
    assert fw_llm_span.parent.span_id == chain_span.context.span_id
    assert provider_span.parent.span_id == fw_llm_span.context.span_id

    # Roles clearly distinguish framework vs canonical provider spans
    assert chain_span.attributes["tracelens.span_role"] == "framework"
    assert fw_llm_span.attributes["tracelens.span_role"] == "framework"
    assert provider_span.attributes["tracelens.span_role"] == "provider"

    # Total canonical gen_ai.usage.* tokens MUST equal provider span ONLY (100 / 40, NOT 200 / 80)
    total_in = sum(int(s.attributes.get("gen_ai.usage.input_tokens", 0)) for s in spans)
    total_out = sum(int(s.attributes.get("gen_ai.usage.output_tokens", 0)) for s in spans)
    assert total_in == 100
    assert total_out == 40
    assert fw_llm_span.attributes["tracelens.usage_suppressed_for_dedup"] is True
