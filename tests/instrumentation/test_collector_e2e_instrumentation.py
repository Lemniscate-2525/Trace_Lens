"""Live Collector E2E test for TraceLens Phase 3 instrumentation adapters.

Sends mocked-provider operations (OpenAI, Anthropic, Google GenAI, vLLM, nested LangChain+OpenAI)
through the REAL TraceLens OTel Collector (:4318) -> FastAPI (:8000) -> ClickHouse + PostgreSQL.
Note: External paid LLM APIs and GPU vLLM servers are NOT called.
"""

from __future__ import annotations

import os
import secrets
import time
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import clickhouse_connect
import httpx
import psycopg
import pytest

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
from services.api.repositories import generate_api_key


def _load_env() -> dict[str, str]:
    values = dict(os.environ)
    env_file = Path(".env")
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                values.setdefault(k.strip(), v.strip())
    return values


@pytest.fixture(scope="module")
def p3_live_env():
    env = _load_env()
    api_url = f"http://127.0.0.1:{env.get('API_PORT', '8000')}"
    collector_url = f"http://127.0.0.1:{env.get('OTEL_COLLECTOR_HTTP_PORT', '4318')}/v1/traces"
    pg_dsn = (
        f"postgresql://{env['POSTGRES_USER']}:{env['POSTGRES_PASSWORD']}"
        f"@127.0.0.1:{env.get('POSTGRES_HOST_PORT', '5433')}/{env['POSTGRES_DB']}"
    )
    ch_kwargs = {
        "host": "127.0.0.1",
        "port": int(env.get("CLICKHOUSE_PORT", "8123")),
        "database": env.get("CLICKHOUSE_DB", "tracelens"),
        "username": env.get("CLICKHOUSE_USER", "tracelens"),
        "password": env.get("CLICKHOUSE_PASSWORD", ""),
    }

    run_id = secrets.token_hex(4)
    app_key = f"test-p3-sdk-{run_id}"
    read_key, read_pref, read_hash = generate_api_key("read")

    with psycopg.connect(pg_dsn) as conn, conn.cursor() as cur:
        cur.execute(
            "INSERT INTO applications (app_key, name, capture_raw_content, eval_sample_rate) "
            "VALUES (%s, %s, FALSE, 1.0) RETURNING id",
            (app_key, f"Phase 3 SDK Test {run_id}"),
        )
        app_uuid = cur.fetchone()[0]
        cur.execute(
            "INSERT INTO api_keys (app_id, key_prefix, key_hash, scope, label) "
            "VALUES (%s, %s, %s, 'read', 'p3-test-read')",
            (app_uuid, read_pref, read_hash),
        )
        conn.commit()

    yield {
        "api_url": api_url,
        "collector_url": collector_url,
        "app_key": app_key,
        "read_key": read_key,
        "pg_dsn": pg_dsn,
        "ch_kwargs": ch_kwargs,
    }

    with psycopg.connect(pg_dsn) as conn, conn.cursor() as cur:
        cur.execute("DELETE FROM applications WHERE app_key = %s", (app_key,))
        conn.commit()
    client = clickhouse_connect.get_client(**ch_kwargs)
    try:
        client.command(
            "DELETE FROM tracelens.spans WHERE app_id = {a:String}",
            parameters={"a": app_key},
        )
    finally:
        client.close()


def test_adapters_export_through_live_collector_without_double_counting(p3_live_env) -> None:
    cfg = InstrumentationConfig(
        app_id=p3_live_env["app_key"],
        otlp_endpoint=p3_live_env["collector_url"],
        capture_content=False,
        use_batch_processor=False,
    )
    # Collector tail_sampling keeps 100% of ERROR traces and slow traces (>=2s);
    # mark ERROR on the chain end so this deterministic CI test is never dropped
    # by the 20% baseline probabilistic policy.
    with TraceLensTelemetry(cfg) as telemetry:
        lc = TraceLensLangChainCallback(telemetry, emit_framework_usage=False)
        oai = OpenAIAdapter(
            telemetry,
            client=SimpleNamespace(
                chat=SimpleNamespace(
                    completions=SimpleNamespace(
                        create=lambda **_: SimpleNamespace(
                            model="gpt-4o-mini",
                            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=50),
                            choices=[
                                SimpleNamespace(
                                    finish_reason="stop",
                                    message=SimpleNamespace(content="mock ok"),
                                )
                            ],
                        )
                    )
                )
            ),
        )
        anth = AnthropicAdapter(
            telemetry,
            client=SimpleNamespace(
                messages=SimpleNamespace(
                    create=lambda **_: (_ for _ in ()).throw(RuntimeError("mock-anthropic-err"))
                )
            ),
        )
        goog = GoogleGenAIAdapter(
            telemetry,
            client=SimpleNamespace(
                models=SimpleNamespace(
                    generate_content=lambda **_: (_ for _ in ()).throw(
                        RuntimeError("mock-google-err")
                    )
                )
            ),
        )
        vllm = VLLMAdapter(
            telemetry,
            base_url="http://mock-vllm.local/v1",
            http_client=httpx.Client(
                transport=httpx.MockTransport(
                    lambda _r: httpx.Response(500, json={"error": "mock-vllm-err"})
                )
            ),
        )
        llama = TraceLensLlamaIndexHandler(telemetry, emit_framework_usage=False)

        # Nested LangChain + OpenAI (ERROR on outer chain guarantees 100% Collector tail keep)
        chain_id, llm_id = uuid4(), uuid4()
        with user_context(user_id="p3-e2e-user"):
            lc.on_chain_start({"name": "p3_nested_chain"}, {}, run_id=chain_id)
            lc.on_llm_start(
                {"name": "lc_llm"},
                ["hello"],
                run_id=llm_id,
                parent_run_id=chain_id,
                invocation_params={"model_name": "gpt-4o-mini"},
            )
            oai.chat_completion(model="gpt-4o-mini", messages=[{"role": "user", "content": "hi"}])
            lc.on_llm_end(
                SimpleNamespace(
                    llm_output={
                        "model_name": "gpt-4o-mini",
                        "token_usage": {"prompt_tokens": 100, "completion_tokens": 50},
                    }
                ),
                run_id=llm_id,
            )
            lc.on_chain_error(RuntimeError("synthetic-keep-trigger"), run_id=chain_id)

            # Independent provider ERROR spans (guaranteed kept by Collector tail_sampling)
            with pytest.raises(RuntimeError):
                anth.messages_create(
                    model="claude-3-5-haiku", messages=[{"role": "user", "content": "hi"}]
                )
            with pytest.raises(RuntimeError):
                goog.generate_content(model="gemini-2.0-flash", contents="hi")
            with pytest.raises(httpx.HTTPStatusError):
                vllm.chat_completion(
                    model="local-open-model", messages=[{"role": "user", "content": "hi"}]
                )

            llama.on_event_start("QUERY", event_id="p3q")
            llama.on_event_end(
                "QUERY", payload={"exception": RuntimeError("synthetic-llama-err")}, event_id="p3q"
            )

    headers = {"X-API-Key": p3_live_env["read_key"]}
    api_url = p3_live_env["api_url"]
    deadline = time.time() + 25.0
    total = 0
    while time.time() < deadline:
        resp = httpx.get(f"{api_url}/v1/traces", headers=headers, params={"limit": 50}, timeout=5)
        if resp.status_code == 200:
            total = resp.json()["total"]
            if total >= 7:
                break
        time.sleep(1.0)

    assert total == 7, f"Expected 7 spans exported through live Collector, got {total}"

    items = httpx.get(
        f"{api_url}/v1/traces", headers=headers, params={"limit": 50}, timeout=5
    ).json()["items"]
    providers = {item["gen_ai_provider_name"] for item in items}
    assert {"langchain", "openai", "anthropic", "google", "vllm", "llamaindex"}.issubset(providers)

    # Confirm zero raw content persisted by default
    assert all(
        item["content_captured"] is False and item["prompt_redacted"] is None for item in items
    )

    # Confirm nested OpenAI + LangChain hierarchy shares ONE trace_id and costs are NOT doubled
    costs = httpx.get(f"{api_url}/v1/costs", headers=headers, timeout=5).json()
    assert costs["total_input_tokens"] == 100
    assert costs["total_output_tokens"] == 50
    # 100*0.15/1e6 + 50*0.60/1e6 = 0.000045
    assert costs["total_known_cost_usd"] == pytest.approx(0.000045)

    oai_span = next(i for i in items if i["gen_ai_provider_name"] == "openai")
    detail = httpx.get(
        f"{api_url}/v1/traces/{oai_span['trace_id']}", headers=headers, timeout=5
    ).json()
    assert len(detail["spans"]) == 3
    by_name = {s["span_name"]: s for s in detail["spans"]}
    assert (
        by_name["langchain.llm gpt-4o-mini"]["parent_span_id"]
        == by_name["p3_nested_chain"]["span_id"]
    )
    assert (
        by_name["chat gpt-4o-mini"]["parent_span_id"]
        == by_name["langchain.llm gpt-4o-mini"]["span_id"]
    )
