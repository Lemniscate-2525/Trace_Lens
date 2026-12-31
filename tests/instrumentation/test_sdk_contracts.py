"""Independent contract tests for all six TraceLens LLM SDK/framework adapters.

Uses mocked provider responses / httpx.MockTransport so default CI requires zero paid API keys
or local GPUs. Live external provider tests are NOT performed in this suite.
"""

from __future__ import annotations

import json
import time
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from common.normalizer import normalize_genai_attributes
from common.pii import redact_text
from instrumentation import (
    AnthropicAdapter,
    GoogleGenAIAdapter,
    InstrumentationConfig,
    OpenAIAdapter,
    TraceLensLangChainCallback,
    TraceLensLlamaIndexHandler,
    TraceLensTelemetry,
    VLLMAdapter,
    user_context,
)


def _new_telemetry(*, capture_content: bool = False, enabled: bool = True):
    exporter = InMemorySpanExporter()
    cfg = InstrumentationConfig(
        app_id="test-contract-app",
        environment="test",
        capture_content=capture_content,
        enabled=enabled,
        use_batch_processor=False,
    )
    telemetry = TraceLensTelemetry(cfg, exporter=exporter, set_global=False)
    return telemetry, exporter


def test_openai_contract_sync_stream_error_and_privacy() -> None:
    telemetry, exporter = _new_telemetry(capture_content=False)
    synthetic_secret = "sk-proj-FakeOpenAISecretKey9876543210"
    synthetic_email = "contract.user@example.com"

    def _create(**kwargs):
        if kwargs.get("stream"):

            def _gen():
                time.sleep(0.01)
                yield SimpleNamespace(
                    model="gpt-4o-mini",
                    usage=None,
                    choices=[
                        SimpleNamespace(delta=SimpleNamespace(content="Hi "), finish_reason=None)
                    ],
                )
                # Intentionally omit usage on final chunk to prove no fabrication!
                yield SimpleNamespace(
                    model="gpt-4o-mini",
                    usage=None,
                    choices=[
                        SimpleNamespace(
                            delta=SimpleNamespace(content="there"), finish_reason="stop"
                        )
                    ],
                )

            return _gen()
        if kwargs.get("model") == "fail-model":
            raise RuntimeError(f"auth failed with {synthetic_secret}")
        return SimpleNamespace(
            model="gpt-4o-mini-2024-07-18",
            usage=SimpleNamespace(prompt_tokens=11, completion_tokens=7),
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(content=f"Reply for {synthetic_email}"),
                )
            ],
        )

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=_create)))
    adapter = OpenAIAdapter(telemetry, client=client)

    with user_context(user_id="u-openai"):
        adapter.chat_completion(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": f"Email {synthetic_email}"}],
        )
        chunks = list(
            adapter.stream_chat_completion(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": "stream test"}],
            )
        )
        assert len(chunks) == 2
        with pytest.raises(RuntimeError):
            adapter.chat_completion(model="fail-model", messages=[{"role": "user", "content": "x"}])

    telemetry.force_flush()
    spans = exporter.get_finished_spans()
    assert len(spans) == 3

    sync_span, stream_span, err_span = spans
    attrs = dict(sync_span.attributes or {})
    assert attrs["gen_ai.provider.name"] == "openai"
    assert attrs["gen_ai.operation.name"] == "chat"
    assert attrs["gen_ai.request.model"] == "gpt-4o-mini"
    assert attrs["gen_ai.response.model"] == "gpt-4o-mini-2024-07-18"
    assert attrs["gen_ai.usage.input_tokens"] == 11
    assert attrs["gen_ai.usage.output_tokens"] == 7
    assert attrs["enduser.id"] == "u-openai"
    assert attrs["tracelens.span_role"] == "provider"
    # Content capture MUST default OFF
    assert "gen_ai.prompt" not in attrs
    assert "gen_ai.completion" not in attrs

    # Stream span records TTFT and does NOT fabricate missing token counts
    s_attrs = dict(stream_span.attributes or {})
    assert s_attrs["gen_ai.response.time_to_first_token_ms"] > 0
    assert "gen_ai.usage.input_tokens" not in s_attrs
    assert "gen_ai.usage.output_tokens" not in s_attrs

    # Error span sets ERROR status and scrubs secrets from exception message
    assert err_span.status.status_code == StatusCode.ERROR
    assert synthetic_secret not in (err_span.status.description or "")
    for ev in err_span.events:
        assert synthetic_secret not in str(dict(ev.attributes or {}))

    # Compatible with Phase 2 normalizer
    norm = normalize_genai_attributes(dict(sync_span.resource.attributes), attrs)
    assert norm.provider_name == "openai"
    assert norm.total_tokens == 18


def test_anthropic_contract_sync_stream_and_error() -> None:
    telemetry, exporter = _new_telemetry(capture_content=False)

    def _create(**kwargs):
        if kwargs.get("stream"):

            def _gen():
                yield SimpleNamespace(
                    type="message_start",
                    message=SimpleNamespace(
                        model="claude-3-5-haiku",
                        usage=SimpleNamespace(input_tokens=15),
                    ),
                )
                time.sleep(0.01)
                yield SimpleNamespace(
                    type="content_block_delta",
                    delta=SimpleNamespace(text="Hello"),
                )
                yield SimpleNamespace(
                    type="message_delta",
                    delta=SimpleNamespace(stop_reason="end_turn"),
                    usage=SimpleNamespace(output_tokens=9),
                )

            return _gen()
        if kwargs.get("model") == "bad":
            raise ValueError("anthropic error")
        return SimpleNamespace(
            model="claude-3-5-haiku-20241022",
            stop_reason="end_turn",
            usage=SimpleNamespace(input_tokens=20, output_tokens=10),
            content=[SimpleNamespace(text="Hi!")],
        )

    client = SimpleNamespace(messages=SimpleNamespace(create=_create))
    adapter = AnthropicAdapter(telemetry, client=client)
    adapter.messages_create(model="claude-3-5-haiku", messages=[{"role": "user", "content": "hi"}])
    assert (
        len(
            list(
                adapter.messages_stream(
                    model="claude-3-5-haiku", messages=[{"role": "user", "content": "hi"}]
                )
            )
        )
        == 3
    )
    with pytest.raises(ValueError):
        adapter.messages_create(model="bad", messages=[{"role": "user", "content": "hi"}])

    telemetry.force_flush()
    sync_span, stream_span, err_span = exporter.get_finished_spans()
    assert sync_span.attributes["gen_ai.provider.name"] == "anthropic"
    assert sync_span.attributes["gen_ai.usage.input_tokens"] == 20
    assert sync_span.attributes["gen_ai.usage.output_tokens"] == 10
    assert "gen_ai.prompt" not in sync_span.attributes
    assert stream_span.attributes["gen_ai.response.time_to_first_token_ms"] > 0
    assert stream_span.attributes["gen_ai.usage.input_tokens"] == 15
    assert stream_span.attributes["gen_ai.usage.output_tokens"] == 9
    assert err_span.status.status_code == StatusCode.ERROR


def test_google_genai_contract_sync_stream_and_error() -> None:
    telemetry, exporter = _new_telemetry(capture_content=False)

    def _gen(**kwargs):
        if kwargs.get("model") == "bad":
            raise RuntimeError("google error")
        return SimpleNamespace(
            model_version="gemini-2.0-flash",
            text="Gemini output",
            usage_metadata=SimpleNamespace(prompt_token_count=33, candidates_token_count=17),
            candidates=[SimpleNamespace(finish_reason="STOP")],
        )

    def _gen_stream(**kwargs):
        time.sleep(0.01)
        yield SimpleNamespace(
            model_version="gemini-2.0-flash",
            text="chunk1",
            usage_metadata=None,
            candidates=[],
        )
        yield SimpleNamespace(
            model_version="gemini-2.0-flash",
            text="chunk2",
            usage_metadata=SimpleNamespace(prompt_token_count=12, candidates_token_count=8),
            candidates=[SimpleNamespace(finish_reason="STOP")],
        )

    client = SimpleNamespace(
        models=SimpleNamespace(generate_content=_gen, generate_content_stream=_gen_stream)
    )
    adapter = GoogleGenAIAdapter(telemetry, client=client)
    adapter.generate_content(model="gemini-2.0-flash", contents="hello")
    assert (
        len(list(adapter.generate_content_stream(model="gemini-2.0-flash", contents="hello"))) == 2
    )
    with pytest.raises(RuntimeError):
        adapter.generate_content(model="bad", contents="hello")

    telemetry.force_flush()
    sync_span, stream_span, err_span = exporter.get_finished_spans()
    assert sync_span.attributes["gen_ai.provider.name"] == "google"
    assert sync_span.attributes["gen_ai.operation.name"] == "generate_content"
    assert sync_span.attributes["gen_ai.usage.input_tokens"] == 33
    assert sync_span.attributes["gen_ai.usage.output_tokens"] == 17
    assert "gen_ai.prompt" not in sync_span.attributes
    assert stream_span.attributes["gen_ai.response.time_to_first_token_ms"] > 0
    assert stream_span.attributes["gen_ai.usage.input_tokens"] == 12
    assert err_span.status.status_code == StatusCode.ERROR


def test_langchain_standalone_hierarchy_and_error() -> None:
    telemetry, exporter = _new_telemetry(capture_content=False)
    lc = TraceLensLangChainCallback(telemetry, emit_framework_usage=True)
    chain_id = uuid4()
    llm_id = uuid4()

    lc.on_chain_start({"name": "support_chain"}, {"input": "secret"}, run_id=chain_id)
    lc.on_llm_start(
        {"name": "chat"},
        ["secret prompt"],
        run_id=llm_id,
        parent_run_id=chain_id,
        invocation_params={"model_name": "gpt-4o-mini"},
    )
    lc.on_llm_end(
        SimpleNamespace(
            llm_output={
                "model_name": "gpt-4o-mini",
                "token_usage": {"prompt_tokens": 22, "completion_tokens": 8},
            }
        ),
        run_id=llm_id,
    )
    lc.on_chain_end({"output": "done"}, run_id=chain_id)

    err_run = uuid4()
    lc.on_chain_start({"name": "failing_chain"}, {}, run_id=err_run)
    lc.on_chain_error(RuntimeError("chain failed"), run_id=err_run)

    telemetry.force_flush()
    spans = exporter.get_finished_spans()
    assert len(spans) == 3
    llm_span, chain_span, err_span = spans
    assert llm_span.parent.span_id == chain_span.context.span_id
    assert llm_span.context.trace_id == chain_span.context.trace_id
    assert llm_span.attributes["gen_ai.provider.name"] == "langchain"
    assert llm_span.attributes["tracelens.span_role"] == "framework"
    assert llm_span.attributes["gen_ai.usage.input_tokens"] == 22
    assert "gen_ai.prompt" not in llm_span.attributes
    assert err_span.status.status_code == StatusCode.ERROR


def test_llamaindex_rag_hierarchy_and_dedup() -> None:
    telemetry, exporter = _new_telemetry(capture_content=False)
    handler = TraceLensLlamaIndexHandler(telemetry, emit_framework_usage=False)

    handler.on_event_start("QUERY", event_id="q1")
    handler.on_event_start("RETRIEVE", event_id="r1", parent_id="q1")
    handler.on_event_end("RETRIEVE", payload={"nodes": 4}, event_id="r1")
    handler.on_event_start(
        "LLM",
        payload={"model_name": "gpt-4o-mini", "prompt": "secret"},
        event_id="l1",
        parent_id="q1",
    )
    handler.on_event_end(
        "LLM",
        payload={"prompt_tokens": 50, "completion_tokens": 12, "response": "secret out"},
        event_id="l1",
    )
    handler.on_event_end("QUERY", event_id="q1")

    telemetry.force_flush()
    ret_span, llm_span, query_span = exporter.get_finished_spans()
    assert ret_span.parent.span_id == query_span.context.span_id
    assert llm_span.parent.span_id == query_span.context.span_id
    assert llm_span.attributes["gen_ai.provider.name"] == "llamaindex"
    assert llm_span.attributes["tracelens.span_role"] == "framework"
    # Usage suppressed by default for dedup safety
    assert "gen_ai.usage.input_tokens" not in llm_span.attributes
    assert llm_span.attributes["tracelens.usage_suppressed_for_dedup"] is True
    assert "gen_ai.prompt" not in llm_span.attributes


def test_vllm_contract_mock_http_and_sse_streaming() -> None:
    telemetry, exporter = _new_telemetry(capture_content=False)

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if body.get("model") == "fail":
            return httpx.Response(500, json={"error": "vllm crash"})
        if body.get("stream"):
            sse_chunk_2 = json.dumps(
                {
                    "model": "local-open-model",
                    "choices": [{"delta": {"content": "vLLM"}, "finish_reason": "stop"}],
                }
            )
            sse = (
                'data: {"model":"local-open-model","choices":[{"delta":{"content":"Hi "}}]}\n\n'
                f"data: {sse_chunk_2}\n\n"
                "data: [DONE]\n\n"
            )
            return httpx.Response(200, text=sse, headers={"Content-Type": "text/event-stream"})
        return httpx.Response(
            200,
            json={
                "model": "local-open-model",
                "usage": {"prompt_tokens": 40, "completion_tokens": 20},
                "choices": [{"finish_reason": "stop", "message": {"content": "ok"}}],
            },
        )

    http_client = httpx.Client(transport=httpx.MockTransport(_handler))
    adapter = VLLMAdapter(
        telemetry,
        base_url="http://mock-vllm.local/v1",
        api_key="synthetic-vllm-bearer",
        http_client=http_client,
    )
    resp = adapter.chat_completion(
        model="local-open-model",
        messages=[{"role": "user", "content": "hello"}],
    )
    assert resp["model"] == "local-open-model"

    chunks = list(
        adapter.stream_chat_completion(
            model="local-open-model",
            messages=[{"role": "user", "content": "stream"}],
        )
    )
    assert len(chunks) == 2

    with pytest.raises(httpx.HTTPStatusError):
        adapter.chat_completion(model="fail", messages=[{"role": "user", "content": "boom"}])

    telemetry.force_flush()
    sync_span, stream_span, err_span = exporter.get_finished_spans()
    assert sync_span.attributes["gen_ai.provider.name"] == "vllm"
    assert sync_span.attributes["gen_ai.usage.input_tokens"] == 40
    assert sync_span.attributes["gen_ai.usage.output_tokens"] == 20
    # Bearer key must NEVER be placed on span attributes
    assert "synthetic-vllm-bearer" not in str(dict(sync_span.attributes or {}))
    assert stream_span.attributes["gen_ai.response.time_to_first_token_ms"] >= 0
    # SSE stream omitted usage -> never fabricate
    assert "gen_ai.usage.input_tokens" not in stream_span.attributes
    assert err_span.status.status_code == StatusCode.ERROR


def test_disabled_instrumentation_emits_no_spans() -> None:
    telemetry, exporter = _new_telemetry(enabled=False)
    adapter = OpenAIAdapter(
        telemetry,
        client=SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    create=lambda **_: SimpleNamespace(
                        model="gpt-4o-mini",
                        usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1),
                        choices=[],
                    )
                )
            )
        ),
    )
    adapter.chat_completion(model="gpt-4o-mini", messages=[{"role": "user", "content": "hi"}])
    assert exporter.get_finished_spans() == ()


def test_opt_in_content_capture_still_redacts_synthetic_pii() -> None:
    telemetry, exporter = _new_telemetry(capture_content=True)
    fake_email = "pii.test@example.com"
    client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **_: SimpleNamespace(
                    model="gpt-4o-mini",
                    usage=SimpleNamespace(prompt_tokens=5, completion_tokens=5),
                    choices=[
                        SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content="ok"))
                    ],
                )
            )
        )
    )
    adapter = OpenAIAdapter(telemetry, client=client)
    adapter.chat_completion(
        model="gpt-4o-mini", messages=[{"role": "user", "content": f"hi {fake_email}"}]
    )
    telemetry.force_flush()
    span = exporter.get_finished_spans()[0]
    assert span.attributes["gen_ai.prompt"] == f"hi {fake_email}"
    # Phase 2 redaction boundary strips raw synthetic PII prior to storage
    red = redact_text(str(span.attributes["gen_ai.prompt"]))
    assert red.pii_detected is True
    assert fake_email not in red.redacted_text
