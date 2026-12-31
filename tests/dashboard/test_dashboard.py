"""Unit and live API integration tests for the TraceLens Streamlit dashboard (Phase 6)."""

from __future__ import annotations

import os
import secrets
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import clickhouse_connect
import httpx
import psycopg
import pytest
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from opentelemetry.proto.common.v1.common_pb2 import AnyValue, KeyValue
from opentelemetry.proto.trace.v1.trace_pb2 import ResourceSpans, ScopeSpans, Span, Status

from apps.dashboard.api_client import TraceLensAPIClient, TraceLensAPIError
from apps.dashboard.pages_impl import (
    alerts,
    cost_analytics,
    drift_monitoring,
    evaluations,
    overview,
    trace_explorer,
)
from apps.dashboard.transforms import (
    build_cost_timeseries,
    build_waterfall_dataframe,
    compute_overview_kpis,
    eval_framework_label,
    scrub_records,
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


def test_all_dashboard_pages_import_cleanly() -> None:
    for mod in (overview, trace_explorer, cost_analytics, evaluations, drift_monitoring, alerts):
        assert mod is not None


def test_api_client_auth_errors_and_timeouts() -> None:
    # Missing API key fails fast before network call
    empty_client = TraceLensAPIClient(base_url="http://example.local", api_key="")
    with pytest.raises(TraceLensAPIError) as exc:
        empty_client.list_traces()
    assert exc.value.status_code == 401

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/timeout":
            raise httpx.ReadTimeout("timed out")
        if request.url.path == "/v1/apps":
            if request.headers.get("X-API-Key") != "tl_read_valid":
                return httpx.Response(401, json={"detail": "bad key"})
            return httpx.Response(200, json={"items": [{"app_key": "app-1"}]})
        if request.url.path == "/v1/traces/missing":
            return httpx.Response(404, json={"detail": "missing"})
        return httpx.Response(403, json={"detail": "forbidden"})

    transport = httpx.MockTransport(_handler)
    client = TraceLensAPIClient(
        base_url="http://example.local", api_key="tl_read_valid", transport=transport
    )
    assert client.list_apps()["items"][0]["app_key"] == "app-1"

    bad_client = TraceLensAPIClient(
        base_url="http://example.local", api_key="tl_read_wrong", transport=transport
    )
    with pytest.raises(TraceLensAPIError) as e401:
        bad_client.list_apps()
    assert e401.value.status_code == 401

    with pytest.raises(TraceLensAPIError) as e404:
        client.get_trace_detail("missing")
    assert e404.value.status_code == 404

    with pytest.raises(TraceLensAPIError) as e403:
        client.list_traces()
    assert e403.value.status_code == 403

    with pytest.raises(TraceLensAPIError):
        client._get("/v1/timeout")


def test_privacy_scrub_kpis_waterfall_and_cost_transforms() -> None:
    raw = [
        {
            "trace_id": "t1",
            "span_id": "root",
            "parent_span_id": "",
            "span_name": "rag_chain",
            "start_time": "2026-12-30T10:00:00+00:00",
            "end_time": "2026-12-30T10:00:01+00:00",
            "duration_ms": 1000.0,
            "status_code": "OK",
            "cost_status": "unknown",
            "total_cost_usd": None,
            "prompt_redacted": "MUST_NOT_DISPLAY",
            "completion_redacted": "MUST_NOT_DISPLAY",
            "embedding": [0.1, 0.2],
        },
        {
            "trace_id": "t1",
            "span_id": "child",
            "parent_span_id": "root",
            "span_name": "chat gpt-4o-mini",
            "start_time": "2026-12-30T10:00:00.200000+00:00",
            "end_time": "2026-12-30T10:00:00.700000+00:00",
            "duration_ms": 500.0,
            "status_code": "ERROR",
            "cost_status": "known",
            "total_cost_usd": 0.0025,
            "gen_ai_input_tokens": 100,
            "gen_ai_output_tokens": 50,
        },
    ]
    scrubbed = scrub_records(raw)
    assert "prompt_redacted" not in scrubbed[0]
    assert "completion_redacted" not in scrubbed[0]
    assert "embedding" not in scrubbed[0]

    wf = build_waterfall_dataframe(raw)
    assert list(wf["span_id"]) == ["root", "child"]
    assert list(wf["depth"]) == [0, 1]
    assert wf.iloc[1]["start_offset_ms"] == pytest.approx(200.0, abs=1.0)

    ts = build_cost_timeseries(raw)
    assert len(ts) == 1
    assert ts.iloc[0]["known_cost_usd"] == pytest.approx(0.0025)

    kpis = compute_overview_kpis(
        spans=scrubbed,
        total_spans_api=2,
        costs=None,
        evals=[{"eval_status": "completed"}, {"eval_status": "skipped"}],
        drift_items=[{"status": "warning"}],
        alerts=[{"resolved_at": None}],
    )
    assert kpis["total_known_cost_usd"] is None
    assert kpis["avg_latency_ms"] == 750.0
    assert kpis["error_rate_pct"] == 50.0
    assert kpis["evals_completed"] == 1
    assert kpis["evals_skipped"] == 1
    assert kpis["overall_drift_status"] == "warning"
    assert kpis["firing_alerts"] == 1

    # Empty state avoids misleading zeros
    empty_kpis = compute_overview_kpis(
        spans=[], total_spans_api=0, costs=None, evals=[], drift_items=[], alerts=[]
    )
    assert empty_kpis["avg_latency_ms"] is None
    assert empty_kpis["error_rate_pct"] is None
    assert empty_kpis["overall_drift_status"] == "unavailable"

    assert "heuristic" in eval_framework_label("offline_rubric").lower()
    assert "llm judge" in eval_framework_label("deepeval").lower()


def test_dashboard_api_client_against_live_stack_and_isolation() -> None:
    env = _load_env()
    api_url = f"http://127.0.0.1:{env.get('API_PORT', '8000')}"
    dash_url = f"http://127.0.0.1:{env.get('DASHBOARD_PORT', '8501')}"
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
    app_a = f"test-p6-a-{run_id}"
    app_b = f"test-p6-b-{run_id}"
    ing_a, p_ia, h_ia = generate_api_key("ingest")
    read_a, p_ra, h_ra = generate_api_key("read")
    read_b, p_rb, h_rb = generate_api_key("read")

    with psycopg.connect(pg_dsn) as conn, conn.cursor() as cur:
        cur.execute(
            "INSERT INTO applications (app_key, name, capture_raw_content, eval_sample_rate) "
            "VALUES (%s, %s, TRUE, 1.0) RETURNING id",
            (app_a, f"P6 A {run_id}"),
        )
        id_a = cur.fetchone()[0]
        cur.execute(
            "INSERT INTO applications (app_key, name, capture_raw_content, eval_sample_rate) "
            "VALUES (%s, %s, FALSE, 1.0) RETURNING id",
            (app_b, f"P6 B {run_id}"),
        )
        id_b = cur.fetchone()[0]
        for uuid_id, pref, digest, scope, label in (
            (id_a, p_ia, h_ia, "ingest", "p6-ia"),
            (id_a, p_ra, h_ra, "read", "p6-ra"),
            (id_b, p_rb, h_rb, "read", "p6-rb"),
        ):
            cur.execute(
                "INSERT INTO api_keys (app_id, key_prefix, key_hash, scope, label) "
                "VALUES (%s, %s, %s, %s, %s)",
                (uuid_id, pref, digest, scope, label),
            )
        # Seed a redacted alert event for app_a
        cur.execute(
            "INSERT INTO alert_events (app_id, alert_name, severity, summary_redacted) "
            "VALUES (%s, 'TestP6Alert', 'warning', 'Synthetic test alert')",
            (app_a,),
        )
        conn.commit()

    trace_hex = secrets.token_hex(16)
    span_hex = secrets.token_hex(8)
    now_ns = time.time_ns()
    req = ExportTraceServiceRequest()
    rs = ResourceSpans()
    rs.resource.attributes.append(
        KeyValue(key="tracelens.app_id", value=AnyValue(string_value=app_a))
    )
    ss = ScopeSpans()
    sp = Span(
        trace_id=bytes.fromhex(trace_hex),
        span_id=bytes.fromhex(span_hex),
        name="chat gpt-4o-mini",
        start_time_unix_nano=now_ns - 200_000_000,
        end_time_unix_nano=now_ns,
        status=Status(code=Status.STATUS_CODE_OK),
    )
    sp.attributes.append(
        KeyValue(key="gen_ai.provider.name", value=AnyValue(string_value="openai"))
    )
    sp.attributes.append(
        KeyValue(key="gen_ai.request.model", value=AnyValue(string_value="gpt-4o-mini"))
    )
    sp.attributes.append(KeyValue(key="gen_ai.usage.input_tokens", value=AnyValue(int_value=120)))
    sp.attributes.append(KeyValue(key="gen_ai.usage.output_tokens", value=AnyValue(int_value=40)))
    sp.attributes.append(KeyValue(key="gen_ai.prompt", value=AnyValue(string_value="hello secret")))
    sp.attributes.append(
        KeyValue(key="gen_ai.completion", value=AnyValue(string_value="world secret"))
    )
    ss.spans.append(sp)
    rs.scope_spans.append(ss)
    req.resource_spans.append(rs)

    try:
        assert (
            httpx.post(
                f"{api_url}/v1/traces",
                content=req.SerializeToString(),
                headers={"Content-Type": "application/x-protobuf", "X-API-Key": ing_a},
                timeout=5,
            ).status_code
            == 200
        )

        client_a = TraceLensAPIClient(base_url=api_url, api_key=read_a)
        client_b = TraceLensAPIClient(base_url=api_url, api_key=read_b)

        # Verify all API endpoints used by all 6 dashboard pages
        assert client_a.health_ready()["status"] == "ready"
        assert [a["app_key"] for a in client_a.list_apps()["items"]] == [app_a]
        traces_a = client_a.list_traces(
            start_time=(datetime.now(UTC) - timedelta(hours=1)).isoformat()
        )
        assert traces_a["total"] == 1
        detail_a = client_a.get_trace_detail(trace_hex)
        # Dashboard scrubbing removes prompt/completion even when API opted in
        safe_spans = scrub_records(detail_a["spans"])
        assert "prompt_redacted" not in safe_spans[0]
        assert "completion_redacted" not in safe_spans[0]

        costs_a = client_a.get_costs()
        assert costs_a["total_input_tokens"] == 120
        assert client_a.get_current_drift()["app_id"] == app_a
        assert client_a.get_drift_history()["app_id"] == app_a
        assert client_a.get_drift_baselines()["app_id"] == app_a
        assert client_a.list_alerts()["total"] == 1

        # Cross-app isolation verified
        with pytest.raises(TraceLensAPIError) as exc:
            client_b.get_trace_detail(trace_hex)
        assert exc.value.status_code == 404
        assert client_b.list_traces()["total"] == 0
        assert client_b.list_alerts()["total"] == 0

        # Dashboard container health endpoint live
        dash_health = httpx.get(f"{dash_url}/_stcore/health", timeout=5)
        assert dash_health.status_code == 200
        assert "ok" in dash_health.text.lower()
    finally:
        with psycopg.connect(pg_dsn) as conn, conn.cursor() as cur:
            cur.execute("DELETE FROM applications WHERE app_key IN (%s, %s)", (app_a, app_b))
            cur.execute("DELETE FROM alert_events WHERE app_id IN (%s, %s)", (app_a, app_b))
            conn.commit()
        client = clickhouse_connect.get_client(**ch_kwargs)
        try:
            for tbl in ("spans", "eval_spans"):
                client.command(
                    f"DELETE FROM tracelens.{tbl} WHERE app_id IN ({{a:String}}, {{b:String}})",  # noqa: S608
                    parameters={"a": app_a, "b": app_b},
                )
        finally:
            client.close()
