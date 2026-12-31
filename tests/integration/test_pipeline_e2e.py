"""End-to-end Phase 2 integration tests against live Docker infrastructure.

Verifies the complete path:
  Synthetic OTLP/HTTP trace -> OTel Collector (:4318) -> FastAPI (:8000)
    -> ClickHouse (tracelens.spans) + PostgreSQL (eval_jobs)
    -> Authenticated REST APIs (/v1/traces, /v1/costs, /v1/apps)
    -> Prometheus /metrics

Prerequisites: Phase 1 + Phase 2 Compose profiles running
(`infra`, `collector`, `observability`, `core`).
"""

from __future__ import annotations

import os
import secrets
import time
from pathlib import Path

import clickhouse_connect
import httpx
import psycopg
import pytest
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from opentelemetry.proto.common.v1.common_pb2 import AnyValue, KeyValue
from opentelemetry.proto.trace.v1.trace_pb2 import ResourceSpans, ScopeSpans, Span, Status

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


def _build_otlp_payload(
    *,
    app_id: str,
    user_id: str,
    trace_hex: str,
    span_hex: str,
    provider_key: str,
    provider_val: str,
    model: str,
    input_tokens: int,
    output_tokens: int,
    prompt_text: str,
    status_code: int = Status.STATUS_CODE_ERROR,
    extra_attrs: dict[str, str] | None = None,
) -> bytes:
    now_ns = time.time_ns()
    req = ExportTraceServiceRequest()
    rs = ResourceSpans()
    rs.resource.attributes.append(
        KeyValue(key="tracelens.app_id", value=AnyValue(string_value=app_id))
    )
    ss = ScopeSpans()
    ss.scope.name = "tracelens.integration"
    ss.scope.version = "0.2.0"
    span = Span(
        trace_id=bytes.fromhex(trace_hex),
        span_id=bytes.fromhex(span_hex),
        name=f"chat {model}",
        kind=Span.SPAN_KIND_CLIENT,
        start_time_unix_nano=now_ns - 300_000_000,
        end_time_unix_nano=now_ns,
        status=Status(code=status_code, message="synthetic-test"),
    )
    span.attributes.append(KeyValue(key=provider_key, value=AnyValue(string_value=provider_val)))
    span.attributes.append(KeyValue(key="gen_ai.request.model", value=AnyValue(string_value=model)))
    span.attributes.append(
        KeyValue(key="gen_ai.usage.input_tokens", value=AnyValue(int_value=input_tokens))
    )
    span.attributes.append(
        KeyValue(key="gen_ai.usage.output_tokens", value=AnyValue(int_value=output_tokens))
    )
    span.attributes.append(KeyValue(key="enduser.id", value=AnyValue(string_value=user_id)))
    span.attributes.append(KeyValue(key="gen_ai.prompt", value=AnyValue(string_value=prompt_text)))
    for k, v in (extra_attrs or {}).items():
        span.attributes.append(KeyValue(key=k, value=AnyValue(string_value=v)))
    ss.spans.append(span)
    rs.scope_spans.append(ss)
    req.resource_spans.append(rs)
    return req.SerializeToString()


@pytest.fixture(scope="module")
def live_env():
    env = _load_env()
    api_url = f"http://127.0.0.1:{env.get('API_PORT', '8000')}"
    collector_url = f"http://127.0.0.1:{env.get('OTEL_COLLECTOR_HTTP_PORT', '4318')}"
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
    app_a = f"test-p2-alpha-{run_id}"
    app_b = f"test-p2-beta-{run_id}"
    ing_a, pref_ia, hash_ia = generate_api_key("ingest")
    read_a, pref_ra, hash_ra = generate_api_key("read")
    read_b, pref_rb, hash_rb = generate_api_key("read")

    with psycopg.connect(pg_dsn) as conn, conn.cursor() as cur:
        cur.execute(
            "INSERT INTO applications (app_key, name, capture_raw_content, eval_sample_rate) "
            "VALUES (%s, %s, FALSE, 1.0) RETURNING id",
            (app_a, f"Test Alpha {run_id}"),
        )
        id_a = cur.fetchone()[0]
        cur.execute(
            "INSERT INTO applications (app_key, name, capture_raw_content, eval_sample_rate) "
            "VALUES (%s, %s, TRUE, 1.0) RETURNING id",
            (app_b, f"Test Beta {run_id}"),
        )
        id_b = cur.fetchone()[0]
        cur.execute(
            "INSERT INTO api_keys (app_id, key_prefix, key_hash, scope, label) "
            "VALUES (%s, %s, %s, 'ingest', 'p2-test-ing-a')",
            (id_a, pref_ia, hash_ia),
        )
        cur.execute(
            "INSERT INTO api_keys (app_id, key_prefix, key_hash, scope, label) "
            "VALUES (%s, %s, %s, 'read', 'p2-test-read-a')",
            (id_a, pref_ra, hash_ra),
        )
        cur.execute(
            "INSERT INTO api_keys (app_id, key_prefix, key_hash, scope, label) "
            "VALUES (%s, %s, %s, 'read', 'p2-test-read-b')",
            (id_b, pref_rb, hash_rb),
        )
        conn.commit()

    yield {
        "api_url": api_url,
        "collector_url": collector_url,
        "pg_dsn": pg_dsn,
        "ch_kwargs": ch_kwargs,
        "app_a": app_a,
        "app_b": app_b,
        "ing_a": ing_a,
        "read_a": read_a,
        "read_b": read_b,
        "run_id": run_id,
    }

    # Cleanup isolated synthetic test applications (cascades api_keys & eval_jobs)
    with psycopg.connect(pg_dsn) as conn, conn.cursor() as cur:
        cur.execute("DELETE FROM applications WHERE app_key IN (%s, %s)", (app_a, app_b))
        conn.commit()
    client = clickhouse_connect.get_client(**ch_kwargs)
    try:
        client.command(
            "DELETE FROM tracelens.spans WHERE app_id IN ({a:String}, {b:String})",
            parameters={"a": app_a, "b": app_b},
        )
    finally:
        client.close()


def test_health_endpoints_ready(live_env) -> None:
    assert httpx.get(f"{live_env['api_url']}/health/live", timeout=5).status_code == 200
    ready = httpx.get(f"{live_env['api_url']}/health/ready", timeout=5)
    assert ready.status_code == 200
    assert ready.json() == {"status": "ready", "postgres": True, "clickhouse": True}


def test_invalid_payloads_rejected(live_env) -> None:
    headers_json = {"Content-Type": "application/json", "X-API-Key": live_env["ing_a"]}
    r_bad_json = httpx.post(
        f"{live_env['api_url']}/v1/traces",
        content=b'{"not": "valid-otlp"}',
        headers=headers_json,
        timeout=5,
    )
    assert r_bad_json.status_code == 400

    r_bad_ct = httpx.post(
        f"{live_env['api_url']}/v1/traces",
        content=b"hello",
        headers={"Content-Type": "text/plain", "X-API-Key": live_env["ing_a"]},
        timeout=5,
    )
    assert r_bad_ct.status_code == 415

    r_no_auth = httpx.post(
        f"{live_env['api_url']}/v1/traces",
        content=b"\x0a\x00",
        headers={"Content-Type": "application/x-protobuf"},
        timeout=5,
    )
    assert r_no_auth.status_code == 401

    r_wrong_scope = httpx.post(
        f"{live_env['api_url']}/v1/traces",
        content=b"\x0a\x00",
        headers={"Content-Type": "application/x-protobuf", "X-API-Key": live_env["read_a"]},
        timeout=5,
    )
    assert r_wrong_scope.status_code == 403


def test_collector_to_api_to_clickhouse_postgres_isolation_and_metrics(live_env) -> None:
    trace_a = secrets.token_hex(16)
    span_a = secrets.token_hex(8)
    trace_b = secrets.token_hex(16)
    span_b = secrets.token_hex(8)
    trace_unknown = secrets.token_hex(16)
    span_unknown = secrets.token_hex(8)

    fake_email = "synthetic.user@example.com"
    fake_ssn = "123-45-6789"
    fake_card = "4111 1111 1111 1111"
    fake_sk = "sk-proj-" + "SyntheticKeyValue9876543210"

    # App A: capture_raw_content=FALSE, legacy gen_ai.system=openai, known pricing,
    # synthetic PII, and ERROR status (Collector tail_sampling keeps 100%).
    payload_a = _build_otlp_payload(
        app_id=live_env["app_a"],
        user_id="user-alpha-1",
        trace_hex=trace_a,
        span_hex=span_a,
        provider_key="gen_ai.system",
        provider_val="openai",
        model="gpt-4o-mini",
        input_tokens=1000,
        output_tokens=500,
        prompt_text=f"Email {fake_email}, SSN {fake_ssn}, card {fake_card}, key {fake_sk}",
        status_code=Status.STATUS_CODE_ERROR,
        extra_attrs={"custom.release": "p2-e2e"},
    )
    # App B: capture_raw_content = TRUE, must still redact BEFORE persisting!
    payload_b = _build_otlp_payload(
        app_id=live_env["app_b"],
        user_id="user-beta-1",
        trace_hex=trace_b,
        span_hex=span_b,
        provider_key="gen_ai.provider.name",
        provider_val="anthropic",
        model="claude-3-5-sonnet",
        input_tokens=200,
        output_tokens=100,
        prompt_text=f"Help {fake_email} please",
        status_code=Status.STATUS_CODE_ERROR,
    )
    # Unknown model pricing -> must be marked 'unknown' (NOT zero)
    payload_unknown = _build_otlp_payload(
        app_id=live_env["app_a"],
        user_id="user-alpha-1",
        trace_hex=trace_unknown,
        span_hex=span_unknown,
        provider_key="gen_ai.provider.name",
        provider_val="openai",
        model="mystery-unpriced-model-99",
        input_tokens=300,
        output_tokens=100,
        prompt_text="normal safe prompt",
        status_code=Status.STATUS_CODE_ERROR,
    )

    # Send all three through the REAL OpenTelemetry Collector!
    for body in (payload_a, payload_b, payload_unknown):
        r = httpx.post(
            f"{live_env['collector_url']}/v1/traces",
            content=body,
            headers={"Content-Type": "application/x-protobuf"},
            timeout=10,
        )
        assert r.status_code == 200

    # Wait for Collector tail_sampling (5s) + batch (2s) -> FastAPI -> ClickHouse.
    api_url = live_env["api_url"]
    headers_a = {"X-API-Key": live_env["read_a"]}
    headers_b = {"X-API-Key": live_env["read_b"]}
    deadline = time.time() + 25.0
    found_a = found_b = found_u = False
    while time.time() < deadline and not (found_a and found_b and found_u):
        found_a = (
            httpx.get(f"{api_url}/v1/traces/{trace_a}", headers=headers_a, timeout=5).status_code
            == 200
        )
        found_b = (
            httpx.get(f"{api_url}/v1/traces/{trace_b}", headers=headers_b, timeout=5).status_code
            == 200
        )
        found_u = (
            httpx.get(
                f"{api_url}/v1/traces/{trace_unknown}", headers=headers_a, timeout=5
            ).status_code
            == 200
        )
        if not (found_a and found_b and found_u):
            time.sleep(1.0)

    assert found_a and found_b and found_u, (
        f"Timed out waiting for Collector pipeline: a={found_a}, b={found_b}, u={found_u}"
    )

    # Verify App A normalization, redaction, opt-in raw capture OFF, and exact cost math
    detail_a = httpx.get(f"{api_url}/v1/traces/{trace_a}", headers=headers_a, timeout=5).json()
    span_row = detail_a["spans"][0]
    assert span_row["app_id"] == live_env["app_a"]
    assert span_row["identity_source"] == "collector_resource"
    assert span_row["gen_ai_provider_name"] == "openai"
    assert span_row["gen_ai_request_model"] == "gpt-4o-mini"
    assert span_row["cost_status"] == "known"
    assert span_row["total_cost_usd"] == pytest.approx(0.00045)
    assert span_row["content_captured"] is False
    assert span_row["prompt_redacted"] is None
    assert span_row["pii_detected"] is True
    assert {"EMAIL", "SSN", "CREDIT_CARD", "API_KEY"}.issubset(set(span_row["pii_entity_types"]))
    assert span_row["app_sampling_reason"] == "pii_force"
    assert span_row["attributes"]["custom.release"] == "p2-e2e"

    # Verify raw synthetic PII is NOT anywhere in App B's opted-in redacted prompt
    detail_b = httpx.get(f"{api_url}/v1/traces/{trace_b}", headers=headers_b, timeout=5).json()
    span_b_row = detail_b["spans"][0]
    assert span_b_row["content_captured"] is True
    assert fake_email not in (span_b_row["prompt_redacted"] or "")
    assert "[REDACTED:EMAIL]" in (span_b_row["prompt_redacted"] or "")

    # Verify unknown pricing is NOT zero
    detail_u = httpx.get(
        f"{api_url}/v1/traces/{trace_unknown}", headers=headers_a, timeout=5
    ).json()
    span_u_row = detail_u["spans"][0]
    assert span_u_row["cost_status"] == "unknown"
    assert span_u_row["total_cost_usd"] is None

    # Verify cross-app isolation across traces, costs, and apps
    assert (
        httpx.get(f"{api_url}/v1/traces/{trace_a}", headers=headers_b, timeout=5).status_code == 404
    )
    assert (
        httpx.get(f"{api_url}/v1/traces/{trace_b}", headers=headers_a, timeout=5).status_code == 404
    )
    costs_a = httpx.get(f"{api_url}/v1/costs", headers=headers_a, timeout=5).json()
    assert costs_a["app_id"] == live_env["app_a"]
    assert costs_a["total_known_cost_usd"] == pytest.approx(0.00045)
    assert costs_a["unknown_cost_span_count"] == 1
    apps_a = httpx.get(f"{api_url}/v1/apps", headers=headers_a, timeout=5).json()
    assert [a["app_key"] for a in apps_a["items"]] == [live_env["app_a"]]

    # Verify eval_jobs row created in PostgreSQL with priority=1 & trigger_reason='pii_force'
    with psycopg.connect(live_env["pg_dsn"]) as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT trigger_reason, priority, status FROM eval_jobs "
            "WHERE app_id=%s AND trace_id=%s AND span_id=%s",
            (live_env["app_a"], trace_a, span_a),
        )
        rows = cur.fetchall()
    # Evaluator container may already be running and transition queued -> running -> done/skipped.
    assert len(rows) == 1
    assert rows[0][0] == "pii_force"
    assert rows[0][1] == 1
    assert rows[0][2] in {"queued", "running", "done", "skipped"}

    # Duplicate ingestion retry MUST NOT duplicate eval_jobs
    dup_resp = httpx.post(
        f"{api_url}/v1/traces",
        content=payload_a,
        headers={"Content-Type": "application/x-protobuf", "X-API-Key": live_env["ing_a"]},
        timeout=5,
    )
    assert dup_resp.status_code == 200
    with psycopg.connect(live_env["pg_dsn"]) as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT count(*) FROM eval_jobs WHERE app_id=%s AND trace_id=%s AND span_id=%s",
            (live_env["app_a"], trace_a, span_a),
        )
        assert cur.fetchone()[0] == 1

    # Verify Prometheus /metrics exposes all 7 required metrics without high-cardinality labels
    metrics_text = httpx.get(f"{api_url}/metrics", timeout=5).text
    for metric_name in (
        "tracelens_spans_received_total",
        "tracelens_spans_persisted_total",
        "tracelens_spans_dropped_total",
        "tracelens_ingestion_errors_total",
        "tracelens_ingestion_latency_seconds",
        "tracelens_pii_detected_total",
        "tracelens_eval_jobs_enqueued_total",
    ):
        assert metric_name in metrics_text
    assert trace_a not in metrics_text
    assert "user-alpha-1" not in metrics_text
    assert fake_email not in metrics_text


def test_retry_idempotency_no_inflated_counts_or_costs(live_env) -> None:
    """Confirm retried batches do not inflate counts, tokens, costs, or eval jobs."""
    api_url = live_env["api_url"]
    ing_headers = {"Content-Type": "application/x-protobuf", "X-API-Key": live_env["ing_a"]}
    read_headers = {"X-API-Key": live_env["read_a"]}

    # Build a distinct trace with 2 distinct spans (known pricing) + 1 span (unknown pricing)
    trace_idem = secrets.token_hex(16)
    span_1 = secrets.token_hex(8)
    span_2 = secrets.token_hex(8)
    trace_idem_2 = secrets.token_hex(16)
    span_3 = secrets.token_hex(8)

    batch = _build_otlp_payload(
        app_id=live_env["app_a"],
        user_id="user-idem-1",
        trace_hex=trace_idem,
        span_hex=span_1,
        provider_key="gen_ai.provider.name",
        provider_val="openai",
        model="gpt-4o-mini",
        input_tokens=1000,
        output_tokens=1000,
        prompt_text="idempotency test span 1",
        status_code=Status.STATUS_CODE_OK,
        extra_attrs={"custom.version": "v1"},
    )
    batch_distinct_span = _build_otlp_payload(
        app_id=live_env["app_a"],
        user_id="user-idem-1",
        trace_hex=trace_idem,
        span_hex=span_2,
        provider_key="gen_ai.provider.name",
        provider_val="openai",
        model="gpt-4o-mini",
        input_tokens=500,
        output_tokens=200,
        prompt_text="idempotency test distinct sibling span",
        status_code=Status.STATUS_CODE_OK,
    )
    batch_unknown_model = _build_otlp_payload(
        app_id=live_env["app_a"],
        user_id="user-idem-1",
        trace_hex=trace_idem_2,
        span_hex=span_3,
        provider_key="gen_ai.provider.name",
        provider_val="openai",
        model="unpriced-idem-model",
        input_tokens=300,
        output_tokens=100,
        prompt_text="idempotency test unknown pricing span",
        status_code=Status.STATUS_CODE_OK,
    )

    # 1. Initial ingest of all 3 genuinely distinct spans
    for body in (batch, batch_distinct_span, batch_unknown_model):
        assert (
            httpx.post(
                f"{api_url}/v1/traces", content=body, headers=ing_headers, timeout=5
            ).status_code
            == 200
        )

    # 2. Capture baseline trace counts and costs for user-idem-1
    traces_before = httpx.get(
        f"{api_url}/v1/traces",
        params={"user_id": "user-idem-1"},
        headers=read_headers,
        timeout=5,
    ).json()
    costs_before = httpx.get(
        f"{api_url}/v1/costs",
        params={"user_id": "user-idem-1"},
        headers=read_headers,
        timeout=5,
    ).json()
    assert traces_before["total"] == 3
    assert costs_before["total_spans"] == 3
    assert costs_before["total_input_tokens"] == 1800
    assert costs_before["total_output_tokens"] == 1300
    # span_1: 1000*0.15/1e6 + 1000*0.60/1e6 = 0.00075
    # span_2: 500*0.15/1e6 + 200*0.60/1e6 = 0.000195
    expected_known = 0.00075 + 0.000195
    assert costs_before["total_known_cost_usd"] == pytest.approx(expected_known)
    assert costs_before["unknown_cost_span_count"] == 1

    # 3. Retry exact same batches twice (simulates network retry / Collector retry storm)
    for _ in range(2):
        for body in (batch, batch_distinct_span, batch_unknown_model):
            assert (
                httpx.post(
                    f"{api_url}/v1/traces", content=body, headers=ing_headers, timeout=5
                ).status_code
                == 200
            )

    # 4. Verify zero duplication in raw trace counts, trace detail, tokens, and costs
    traces_after = httpx.get(
        f"{api_url}/v1/traces",
        params={"user_id": "user-idem-1"},
        headers=read_headers,
        timeout=5,
    ).json()
    costs_after = httpx.get(
        f"{api_url}/v1/costs",
        params={"user_id": "user-idem-1"},
        headers=read_headers,
        timeout=5,
    ).json()
    detail_after = httpx.get(
        f"{api_url}/v1/traces/{trace_idem}", headers=read_headers, timeout=5
    ).json()

    assert traces_after["total"] == 3
    assert len(detail_after["spans"]) == 2
    assert costs_after["total_spans"] == 3
    assert costs_after["total_input_tokens"] == 1800
    assert costs_after["total_output_tokens"] == 1300
    assert costs_after["total_known_cost_usd"] == pytest.approx(expected_known)
    assert costs_after["unknown_cost_span_count"] == 1

    # 5. Re-ingest legitimate update to span_1 with same (app_id, trace_id, span_id)
    updated_batch = _build_otlp_payload(
        app_id=live_env["app_a"],
        user_id="user-idem-1",
        trace_hex=trace_idem,
        span_hex=span_1,
        provider_key="gen_ai.provider.name",
        provider_val="openai",
        model="gpt-4o-mini",
        input_tokens=1000,
        output_tokens=1000,
        prompt_text="idempotency test span 1",
        status_code=Status.STATUS_CODE_OK,
        extra_attrs={"custom.version": "v2"},
    )
    assert (
        httpx.post(
            f"{api_url}/v1/traces", content=updated_batch, headers=ing_headers, timeout=5
        ).status_code
        == 200
    )

    detail_updated = httpx.get(
        f"{api_url}/v1/traces/{trace_idem}", headers=read_headers, timeout=5
    ).json()
    assert len(detail_updated["spans"]) == 2
    by_id = {s["span_id"]: s for s in detail_updated["spans"]}
    assert by_id[span_1]["attributes"]["custom.version"] == "v2"
    assert by_id[span_2]["span_id"] == span_2

    # 6. Verify PostgreSQL eval_jobs deduplicated across all retries
    with psycopg.connect(live_env["pg_dsn"]) as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT count(*) FROM eval_jobs WHERE app_id=%s AND trace_id IN (%s, %s)",
            (live_env["app_a"], trace_idem, trace_idem_2),
        )
        assert cur.fetchone()[0] == 3
