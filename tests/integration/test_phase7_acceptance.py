"""Phase 7 security, isolation, revoked-key, and RAG hierarchy acceptance tests."""

from __future__ import annotations

import os
import secrets
import time
from pathlib import Path

import clickhouse_connect
import httpx
import psycopg
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from opentelemetry.proto.common.v1.common_pb2 import AnyValue, KeyValue
from opentelemetry.proto.trace.v1.trace_pb2 import ResourceSpans, ScopeSpans, Span, Status

from services.api.repositories import generate_api_key


def _load_env() -> dict[str, str]:
    values = dict(os.environ)
    for line in Path(".env").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            values.setdefault(k.strip(), v.strip())
    return values


def test_revoked_invalid_keys_scope_enforcement_and_cross_app_isolation() -> None:
    env = _load_env()
    api_url = f"http://127.0.0.1:{env.get('API_PORT', '8000')}"
    prom_url = f"http://127.0.0.1:{env.get('PROMETHEUS_PORT', '9090')}"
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
    app_a = f"test-p7-sec-a-{run_id}"
    app_b = f"test-p7-sec-b-{run_id}"
    ing_a, p_ia, h_ia = generate_api_key("ingest")
    read_a, p_ra, h_ra = generate_api_key("read")
    rev_a, p_va, h_va = generate_api_key("read")
    read_b, p_rb, h_rb = generate_api_key("read")

    with psycopg.connect(pg_dsn) as conn, conn.cursor() as cur:
        cur.execute(
            "INSERT INTO applications (app_key, name, capture_raw_content) "
            "VALUES (%s, %s, FALSE) RETURNING id",
            (app_a, app_a),
        )
        id_a = cur.fetchone()[0]
        cur.execute(
            "INSERT INTO applications (app_key, name, capture_raw_content) "
            "VALUES (%s, %s, FALSE) RETURNING id",
            (app_b, app_b),
        )
        id_b = cur.fetchone()[0]
        cur.execute(
            "INSERT INTO api_keys (app_id, key_prefix, key_hash, scope, label) "
            "VALUES (%s, %s, %s, 'ingest', 'p7-ia')",
            (id_a, p_ia, h_ia),
        )
        cur.execute(
            "INSERT INTO api_keys (app_id, key_prefix, key_hash, scope, label) "
            "VALUES (%s, %s, %s, 'read', 'p7-ra')",
            (id_a, p_ra, h_ra),
        )
        cur.execute(
            "INSERT INTO api_keys (app_id, key_prefix, key_hash, scope, label, revoked_at) "
            "VALUES (%s, %s, %s, 'read', 'p7-rev', NOW())",
            (id_a, p_va, h_va),
        )
        cur.execute(
            "INSERT INTO api_keys (app_id, key_prefix, key_hash, scope, label) "
            "VALUES (%s, %s, %s, 'read', 'p7-rb')",
            (id_b, p_rb, h_rb),
        )
        cur.execute(
            "INSERT INTO alert_events (app_id, alert_name, severity, summary_redacted) "
            "VALUES (%s, 'P7SecAlert', 'warning', 'Isolated test alert')",
            (app_a,),
        )
        conn.commit()

    ch_client = clickhouse_connect.get_client(**ch_kwargs)
    try:
        # 1. Invalid key -> 401
        assert (
            httpx.get(
                f"{api_url}/v1/traces",
                headers={"X-API-Key": "tl_read_totally_invalid"},
                timeout=5,
            ).status_code
            == 401
        )
        # 2. Revoked key -> 401
        assert (
            httpx.get(f"{api_url}/v1/traces", headers={"X-API-Key": rev_a}, timeout=5).status_code
            == 401
        )
        # 3. Ingest key cannot read traces -> 403
        assert (
            httpx.get(f"{api_url}/v1/traces", headers={"X-API-Key": ing_a}, timeout=5).status_code
            == 403
        )
        # 4. Read key cannot ingest or trigger evals -> 403
        assert (
            httpx.post(
                f"{api_url}/v1/evals/trigger",
                json={"trace_id": "0" * 32},
                headers={"X-API-Key": read_a},
                timeout=5,
            ).status_code
            == 403
        )

        # 5. Ingest a trace with synthetic secret -> confirm privacy default OFF
        trace_hex = secrets.token_hex(16)
        span_hex = secrets.token_hex(8)
        now_ns = time.time_ns()
        fake_secret = "sk-proj-NeverPersistMe9876543210"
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
            start_time_unix_nano=now_ns - 50_000_000,
            end_time_unix_nano=now_ns,
            status=Status(code=Status.STATUS_CODE_OK),
        )
        sp.attributes.append(
            KeyValue(key="gen_ai.provider.name", value=AnyValue(string_value="openai"))
        )
        sp.attributes.append(
            KeyValue(key="gen_ai.request.model", value=AnyValue(string_value="gpt-4o-mini"))
        )
        sp.attributes.append(
            KeyValue(key="gen_ai.prompt", value=AnyValue(string_value=fake_secret))
        )
        ss.spans.append(sp)
        rs.scope_spans.append(ss)
        req.resource_spans.append(rs)

        assert (
            httpx.post(
                f"{api_url}/v1/traces",
                content=req.SerializeToString(),
                headers={"Content-Type": "application/x-protobuf", "X-API-Key": ing_a},
                timeout=5,
            ).status_code
            == 200
        )

        detail_a = httpx.get(
            f"{api_url}/v1/traces/{trace_hex}", headers={"X-API-Key": read_a}, timeout=5
        ).json()
        assert detail_a["spans"][0]["content_captured"] is False
        assert detail_a["spans"][0]["prompt_redacted"] is None
        assert fake_secret not in str(detail_a)

        # 6. Cross-app isolation on traces, evals, drift, and alerts
        assert (
            httpx.get(
                f"{api_url}/v1/traces/{trace_hex}", headers={"X-API-Key": read_b}, timeout=5
            ).status_code
            == 404
        )
        assert (
            httpx.get(
                f"{api_url}/v1/evals/{trace_hex}", headers={"X-API-Key": read_b}, timeout=5
            ).status_code
            == 404
        )
        assert (
            httpx.get(f"{api_url}/v1/alerts", headers={"X-API-Key": read_b}, timeout=5).json()[
                "total"
            ]
            == 0
        )
        assert (
            httpx.get(f"{api_url}/v1/alerts", headers={"X-API-Key": read_a}, timeout=5).json()[
                "total"
            ]
            == 1
        )
        assert (
            httpx.get(f"{api_url}/v1/drift", headers={"X-API-Key": read_b}, timeout=5).json()[
                "app_id"
            ]
            == app_b
        )

        # 7. No raw secrets or high-cardinality trace IDs in Prometheus metrics
        for url in (f"{api_url}/metrics", f"{prom_url}/metrics"):
            text = httpx.get(url, timeout=5).text
            assert fake_secret not in text
            assert trace_hex not in text
            assert read_a not in text
            assert ing_a not in text
    finally:
        with psycopg.connect(pg_dsn) as conn, conn.cursor() as cur:
            cur.execute("DELETE FROM applications WHERE app_key IN (%s, %s)", (app_a, app_b))
            cur.execute("DELETE FROM alert_events WHERE app_id IN (%s, %s)", (app_a, app_b))
            conn.commit()
        for tbl in ("spans", "eval_spans"):
            ch_client.command(
                f"DELETE FROM tracelens.{tbl} WHERE app_id IN ({{a:String}}, {{b:String}})",  # noqa: S608
                parameters={"a": app_a, "b": app_b},
            )
        ch_client.close()


def test_rag_demo_runs_offline_and_labels_mocked_mode() -> None:
    from demo.rag_demo import run_rag_demo

    result = run_rag_demo(app_id="demo-rag-assistant")
    assert result["mode"] == "mocked_generation"
    assert len(result["retrieved_docs"]) == 2
    assert result["answer_preview"].startswith("[MOCKED GENERATION]")
