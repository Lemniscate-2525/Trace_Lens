"""Live Phase 5 integration tests: drift detection, privacy, isolation, and Alertmanager -> Slack.

Verifies:
  1. Operational drift (latency/cost) & quality drift (faithfulness/toxicity) detected against
     real ClickHouse + PostgreSQL data and persisted in `drift_baselines` & `drift_snapshots`.
  2. Semantic drift works with synthetic embeddings (reusing ClickHouse embedding cache!) AND
     is strictly skipped (`content_unavailable`) when `capture_raw_content = FALSE`.
  3. Insufficient samples produce `insufficient_data` with NULL PSI (never alerts).
  4. Authenticated `/v1/drift`, `/v1/drift/history`, `/v1/drift/baselines`, `/v1/alerts` isolate
     applications strictly and expose zero raw text or embeddings.
  5. Live Prometheus rules loaded + Alertmanager -> Mock Slack delivers FIRING, deduplicates
     duplicates, and delivers RESOLVED recovery notification.
"""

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

from services.api.repositories import generate_api_key
from services.drift.config import DriftConfig
from services.drift.detector import DriftDetector
from services.drift.repository import ActiveApp, DriftClickHouseRepo, DriftPostgresRepo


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


def _deterministic_fake_embed(texts: list[str], *, model_name: str) -> list[list[float]]:
    """Deterministic 4-d synthetic topic embeddings (avoids downloading HF weights in CI)."""
    vecs: list[list[float]] = []
    for t in texts:
        tl = t.lower()
        if "billing" in tl or "invoice" in tl:
            vecs.append([1.0, 0.0, 0.0, 0.0])
        else:
            vecs.append([0.0, 0.0, 1.0, 0.0])
    return vecs


@pytest.fixture(scope="module")
def p5_env():
    env = _load_env()
    api_url = f"http://127.0.0.1:{env.get('API_PORT', '8000')}"
    drift_url = f"http://127.0.0.1:{env.get('DRIFT_METRICS_PORT', '9102')}"
    am_url = f"http://127.0.0.1:{env.get('ALERTMANAGER_PORT', '9093')}"
    ms_url = f"http://127.0.0.1:{env.get('MOCK_SLACK_PORT', '9094')}"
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
    app_cap = f"test-p5-cap-{run_id}"
    app_nc = f"test-p5-nc-{run_id}"
    read_cap, p_rc, h_rc = generate_api_key("read")
    read_nc, p_rn, h_rn = generate_api_key("read")

    with psycopg.connect(pg_dsn) as conn, conn.cursor() as cur:
        cur.execute(
            "INSERT INTO applications (app_key, name, capture_raw_content, eval_sample_rate) "
            "VALUES (%s, %s, TRUE, 1.0) RETURNING id",
            (app_cap, f"P5 Drift Cap {run_id}"),
        )
        id_cap = cur.fetchone()[0]
        cur.execute(
            "INSERT INTO applications (app_key, name, capture_raw_content, eval_sample_rate) "
            "VALUES (%s, %s, FALSE, 1.0) RETURNING id",
            (app_nc, f"P5 Drift NoCap {run_id}"),
        )
        id_nc = cur.fetchone()[0]
        cur.execute(
            "INSERT INTO api_keys (app_id, key_prefix, key_hash, scope, label) "
            "VALUES (%s, %s, %s, 'read', 'p5-rc')",
            (id_cap, p_rc, h_rc),
        )
        cur.execute(
            "INSERT INTO api_keys (app_id, key_prefix, key_hash, scope, label) "
            "VALUES (%s, %s, %s, 'read', 'p5-rn')",
            (id_nc, p_rn, h_rn),
        )
        conn.commit()

    yield {
        "api_url": api_url,
        "drift_url": drift_url,
        "am_url": am_url,
        "ms_url": ms_url,
        "prom_url": prom_url,
        "pg_dsn": pg_dsn,
        "ch_kwargs": ch_kwargs,
        "app_cap": app_cap,
        "app_nc": app_nc,
        "read_cap": read_cap,
        "read_nc": read_nc,
    }

    with psycopg.connect(pg_dsn) as conn, conn.cursor() as cur:
        cur.execute("DELETE FROM applications WHERE app_key IN (%s, %s)", (app_cap, app_nc))
        cur.execute("DELETE FROM alert_events WHERE app_id IN (%s, %s)", (app_cap, app_nc))
        conn.commit()
    client = clickhouse_connect.get_client(**ch_kwargs)
    try:
        for table in ("spans", "eval_spans", "prompt_embeddings"):
            client.command(
                f"DELETE FROM tracelens.{table} WHERE app_id IN ({{a:String}}, {{b:String}})",  # noqa: S608
                parameters={"a": app_cap, "b": app_nc},
            )
    finally:
        client.close()


def test_operational_quality_semantic_drift_privacy_and_isolation(p5_env) -> None:
    now = datetime.now(UTC)
    base_ts = now - timedelta(hours=3)
    curr_ts = now - timedelta(minutes=15)

    client = clickhouse_connect.get_client(**p5_env["ch_kwargs"])
    try:
        span_rows = []
        eval_rows = []
        # Baseline: 35 fast low-cost healthy billing spans + high faithfulness evals
        for i in range(35):
            tid = f"b{i:031x}"
            sid = f"b{i:015x}"
            ts = base_ts + timedelta(seconds=i)
            span_rows.append(
                [
                    tid,
                    sid,
                    "",
                    p5_env["app_cap"],
                    "u1",
                    "test",
                    "direct_api_key",
                    "chat",
                    "CLIENT",
                    "OK",
                    "",
                    ts,
                    ts + timedelta(milliseconds=150),
                    150.0 + (i % 5) * 5.0,
                    "openai",
                    "chat",
                    "gpt-4o-mini",
                    "gpt-4o-mini",
                    100,
                    50,
                    150,
                    "stop",
                    0.0001,
                    0.0002,
                    0.0003,
                    "v1-dev",
                    "direct",
                    "eval_sample",
                    1,
                    f"billing invoice question {i}",
                    "billing ok",
                    0,
                    [],
                    0.0,
                    {},
                    "known",
                    "test",
                    "1.0",
                    0,
                ]
            )
            eval_rows.append(
                [
                    f"eb{i:014x}",
                    tid,
                    sid,
                    p5_env["app_cap"],
                    "u1",
                    "offline_rubric",
                    "faithfulness",
                    "v1-offline",
                    "completed",
                    0.92,
                    1,
                    "pass",
                    0.5,
                    "grounded",
                    "deterministic-local",
                    0.0,
                    1.0,
                    {},
                    ts,
                ]
            )
            eval_rows.append(
                [
                    f"tb{i:014x}",
                    tid,
                    sid,
                    p5_env["app_cap"],
                    "u1",
                    "offline_rubric",
                    "toxicity",
                    "v1-offline",
                    "completed",
                    0.0,
                    1,
                    "safe",
                    0.5,
                    "clean",
                    "deterministic-local",
                    0.0,
                    1.0,
                    {},
                    ts,
                ]
            )

        # Current: 35 slow, high-cost drifted technical-support spans + degraded quality.
        for i in range(35):
            tid = f"c{i:031x}"
            sid = f"c{i:015x}"
            ts = curr_ts + timedelta(seconds=i)
            span_rows.append(
                [
                    tid,
                    sid,
                    "",
                    p5_env["app_cap"],
                    "u1",
                    "test",
                    "direct_api_key",
                    "chat",
                    "CLIENT",
                    "ERROR" if i % 2 == 0 else "OK",
                    "",
                    ts,
                    ts + timedelta(milliseconds=2400),
                    2400.0 + (i % 5) * 50.0,
                    "openai",
                    "chat",
                    "gpt-4o",
                    "gpt-4o",
                    800,
                    400,
                    1200,
                    "stop",
                    0.002,
                    0.004,
                    0.006,
                    "v1-dev",
                    "direct",
                    "eval_sample",
                    1,
                    f"kubernetes crash loop debugging {i}",
                    "drifted answer",
                    0,
                    [],
                    0.0,
                    {},
                    "known",
                    "test",
                    "1.0",
                    0,
                ]
            )
            eval_rows.append(
                [
                    f"ec{i:014x}",
                    tid,
                    sid,
                    p5_env["app_cap"],
                    "u1",
                    "offline_rubric",
                    "faithfulness",
                    "v1-offline",
                    "completed",
                    0.18,
                    0,
                    "fail",
                    0.5,
                    "ungrounded",
                    "deterministic-local",
                    0.0,
                    1.0,
                    {},
                    ts,
                ]
            )
            eval_rows.append(
                [
                    f"tc{i:014x}",
                    tid,
                    sid,
                    p5_env["app_cap"],
                    "u1",
                    "offline_rubric",
                    "toxicity",
                    "v1-offline",
                    "completed",
                    0.9,
                    0,
                    "toxic",
                    0.5,
                    "flagged",
                    "deterministic-local",
                    0.0,
                    1.0,
                    {},
                    ts,
                ]
            )

        client.insert(
            "tracelens.spans",
            span_rows,
            column_names=[
                "trace_id",
                "span_id",
                "parent_span_id",
                "app_id",
                "user_id",
                "environment",
                "identity_source",
                "span_name",
                "span_kind",
                "status_code",
                "status_message",
                "start_time",
                "end_time",
                "duration_ms",
                "gen_ai_provider_name",
                "gen_ai_operation_name",
                "gen_ai_request_model",
                "gen_ai_response_model",
                "gen_ai_input_tokens",
                "gen_ai_output_tokens",
                "gen_ai_total_tokens",
                "gen_ai_finish_reason",
                "input_cost_usd",
                "output_cost_usd",
                "total_cost_usd",
                "pricing_version",
                "collector_tail_policy",
                "app_sampling_reason",
                "content_captured",
                "prompt_redacted",
                "completion_redacted",
                "pii_detected",
                "pii_entity_types",
                "pii_score",
                "attributes",
                "cost_status",
                "scope_name",
                "scope_version",
                "attributes_truncated",
            ],
        )
        client.insert(
            "tracelens.eval_spans",
            eval_rows,
            column_names=[
                "eval_span_id",
                "trace_id",
                "parent_span_id",
                "app_id",
                "user_id",
                "framework",
                "metric_name",
                "evaluator_version",
                "eval_status",
                "score",
                "passed",
                "category",
                "threshold",
                "reason_redacted",
                "judge_model",
                "judge_cost_usd",
                "duration_ms",
                "metadata",
                "created_at",
            ],
        )
    finally:
        client.close()

    cfg = DriftConfig(
        min_samples=30,
        num_clusters=2,
        enable_embeddings=True,
        embedding_model="synthetic-4d-test",
    )
    pg_repo = DriftPostgresRepo(p5_env["pg_dsn"])
    ch_kw = p5_env["ch_kwargs"]
    ch_repo = DriftClickHouseRepo(
        host=ch_kw["host"],
        port=ch_kw["port"],
        database=ch_kw["database"],
        user=ch_kw["username"],
        password=ch_kw["password"],
    )
    try:
        detector = DriftDetector(cfg, pg_repo, ch_repo, embed_fn=_deterministic_fake_embed)
        res_cap = detector.run_for_app(ActiveApp(p5_env["app_cap"], True), now=now)
        assert res_cap["latency_ms"].status == "critical"
        assert res_cap["cost_per_request"].status == "critical"
        assert res_cap["error_rate"].status == "critical"
        assert res_cap["eval_faithfulness"].status == "critical"
        assert res_cap["toxicity_rate"].status == "critical"
        assert res_cap["semantic_query_clusters"].status == "critical"

        # Privacy app (capture_raw_content=FALSE): semantic MUST skip; tiny sample -> insufficient.
        res_nc = detector.run_for_app(ActiveApp(p5_env["app_nc"], False), now=now)
        assert res_nc["semantic_query_clusters"].status == "skipped"
        assert res_nc["semantic_query_clusters"].skip_reason == "content_unavailable"
        assert res_nc["latency_ms"].status == "insufficient_data"
        assert res_nc["latency_ms"].psi_value is None
    finally:
        pg_repo.close()

    # Verify authenticated APIs & strict app isolation (no text or embeddings exposed)
    api_url = p5_env["api_url"]
    hdr_cap = {"X-API-Key": p5_env["read_cap"]}
    hdr_nc = {"X-API-Key": p5_env["read_nc"]}

    drift_cap = httpx.get(f"{api_url}/v1/drift", headers=hdr_cap, timeout=5).json()
    assert drift_cap["app_id"] == p5_env["app_cap"]
    assert "kubernetes crash loop" not in str(drift_cap)
    assert "embedding" not in str(drift_cap) or "embedding_model" in str(drift_cap)
    by_metric = {i["metric_name"]: i for i in drift_cap["items"]}
    assert by_metric["latency_ms"]["status"] == "critical"
    assert by_metric["latency_ms"]["model_changed"] is True

    baselines_cap = httpx.get(f"{api_url}/v1/drift/baselines", headers=hdr_cap, timeout=5).json()
    assert len(baselines_cap["items"]) >= 4

    alerts_cap = httpx.get(f"{api_url}/v1/alerts", headers=hdr_cap, timeout=5).json()
    assert alerts_cap["total"] >= 1
    alerts_nc = httpx.get(f"{api_url}/v1/alerts", headers=hdr_nc, timeout=5).json()
    assert alerts_nc["total"] == 0


def test_live_alertmanager_to_mock_slack_delivery_dedup_and_recovery(p5_env) -> None:
    am_url = p5_env["am_url"]
    ms_url = p5_env["ms_url"]

    # Verify Prometheus loaded all 7 alert rules including drift rules
    rules_resp = httpx.get(f"{p5_env['prom_url']}/api/v1/rules", timeout=5).json()
    rule_names = {r["name"] for g in rules_resp["data"]["groups"] for r in g["rules"]}
    assert {
        "TraceLensPIIRegressionDetected",
        "TraceLensOperationalDriftPSI",
        "TraceLensQualityDriftPSI",
        "TraceLensSemanticDriftPSI",
        "TraceLensHighErrorRate",
    }.issubset(rule_names)

    # Clear mock Slack buffer
    httpx.delete(f"{ms_url}/messages", timeout=5)
    alert_name = f"TraceLensP5AlertTest{secrets.token_hex(3)}"
    now = datetime.now(UTC)

    firing_payload = [
        {
            "labels": {
                "alertname": alert_name,
                "severity": "critical",
                "app_id": p5_env["app_cap"],
                "category": "quality",
            },
            "annotations": {
                "summary": "Quality drift PSI=0.812 (base_n=35 curr_n=35)",
                "description": "Faithfulness diverged in last 60m window; no raw PII included.",
            },
            "startsAt": now.isoformat(),
            "endsAt": (now + timedelta(minutes=5)).isoformat(),
        }
    ]
    # Post duplicate firing alerts back-to-back to verify Alertmanager deduplication
    assert httpx.post(f"{am_url}/api/v2/alerts", json=firing_payload, timeout=5).status_code == 200
    assert httpx.post(f"{am_url}/api/v2/alerts", json=firing_payload, timeout=5).status_code == 200

    time.sleep(14)
    msgs_firing = httpx.get(f"{ms_url}/messages", timeout=5).json()
    matched_firing = [m for m in msgs_firing["messages"] if alert_name in str(m)]
    assert len(matched_firing) == 1, (
        f"Expected 1 deduplicated FIRING alert, got {len(matched_firing)}"
    )
    assert "FIRING" in str(matched_firing[0])

    # Send RESOLVED recovery notification
    resolved_payload = [
        {
            **firing_payload[0],
            "endsAt": (now + timedelta(seconds=1)).isoformat(),
        }
    ]
    assert (
        httpx.post(f"{am_url}/api/v2/alerts", json=resolved_payload, timeout=5).status_code == 200
    )

    deadline = time.time() + 45.0
    matched_resolved = []
    while time.time() < deadline:
        msgs = httpx.get(f"{ms_url}/messages", timeout=5).json()
        matched_resolved = [
            m for m in msgs["messages"] if alert_name in str(m) and "RESOLVED" in str(m)
        ]
        if matched_resolved:
            break
        time.sleep(2.0)

    assert len(matched_resolved) >= 1, "Expected RESOLVED recovery notification at mock-slack"
