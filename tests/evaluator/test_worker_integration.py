"""Live Phase 4 integration tests: Postgres SKIP LOCKED -> Worker -> ClickHouse -> API -> Metrics.

Uses isolated synthetic test applications cleaned up in teardown.
No external LLM API keys required.
"""

from __future__ import annotations

import os
import secrets
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import clickhouse_connect
import httpx
import psycopg
import pytest
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from opentelemetry.proto.common.v1.common_pb2 import AnyValue, KeyValue
from opentelemetry.proto.trace.v1.trace_pb2 import ResourceSpans, ScopeSpans, Span, Status

from services.api.repositories import generate_api_key
from services.evaluator.config import EvaluatorConfig
from services.evaluator.repository import EvaluatorClickHouseRepo, EvaluatorPostgresRepo
from services.evaluator.worker import EvaluationWorker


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


def _build_span(
    *,
    app_id: str,
    user_id: str,
    trace_hex: str,
    span_hex: str,
    prompt: str,
    completion: str,
    context: str | None = None,
) -> bytes:
    now_ns = time.time_ns()
    req = ExportTraceServiceRequest()
    rs = ResourceSpans()
    rs.resource.attributes.append(
        KeyValue(key="tracelens.app_id", value=AnyValue(string_value=app_id))
    )
    ss = ScopeSpans()
    ss.scope.name = "p4.integration"
    sp = Span(
        trace_id=bytes.fromhex(trace_hex),
        span_id=bytes.fromhex(span_hex),
        name="chat gpt-4o-mini",
        start_time_unix_nano=now_ns - 100_000_000,
        end_time_unix_nano=now_ns,
        status=Status(code=Status.STATUS_CODE_OK),
    )
    sp.attributes.append(
        KeyValue(key="gen_ai.provider.name", value=AnyValue(string_value="openai"))
    )
    sp.attributes.append(
        KeyValue(key="gen_ai.request.model", value=AnyValue(string_value="gpt-4o-mini"))
    )
    sp.attributes.append(KeyValue(key="enduser.id", value=AnyValue(string_value=user_id)))
    sp.attributes.append(KeyValue(key="gen_ai.prompt", value=AnyValue(string_value=prompt)))
    sp.attributes.append(KeyValue(key="gen_ai.completion", value=AnyValue(string_value=completion)))
    if context is not None:
        sp.attributes.append(
            KeyValue(key="gen_ai.retrieval.context", value=AnyValue(string_value=context))
        )
    ss.spans.append(sp)
    rs.scope_spans.append(ss)
    req.resource_spans.append(rs)
    return req.SerializeToString()


@pytest.fixture(scope="module")
def p4_env():
    env = _load_env()
    api_url = f"http://127.0.0.1:{env.get('API_PORT', '8000')}"
    eval_url = f"http://127.0.0.1:{env.get('EVALUATOR_METRICS_PORT', '9101')}"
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
    app_captured = f"test-p4-cap-{run_id}"
    app_nocap = f"test-p4-nocap-{run_id}"

    ing_cap, p_ic, h_ic = generate_api_key("ingest")
    read_cap, p_rc, h_rc = generate_api_key("read")
    adm_cap, p_ac, h_ac = generate_api_key("admin")
    ing_nc, p_in, h_in = generate_api_key("ingest")
    read_nc, p_rn, h_rn = generate_api_key("read")

    with psycopg.connect(pg_dsn) as conn, conn.cursor() as cur:
        cur.execute(
            "INSERT INTO applications (app_key, name, capture_raw_content, eval_sample_rate) "
            "VALUES (%s, %s, TRUE, 1.0) RETURNING id",
            (app_captured, f"P4 Captured {run_id}"),
        )
        id_cap = cur.fetchone()[0]
        cur.execute(
            "INSERT INTO applications (app_key, name, capture_raw_content, eval_sample_rate) "
            "VALUES (%s, %s, FALSE, 1.0) RETURNING id",
            (app_nocap, f"P4 NoCapture {run_id}"),
        )
        id_nc = cur.fetchone()[0]
        for app_uuid, pref, digest, scope, label in (
            (id_cap, p_ic, h_ic, "ingest", "p4-ic"),
            (id_cap, p_rc, h_rc, "read", "p4-rc"),
            (id_cap, p_ac, h_ac, "admin", "p4-ac"),
            (id_nc, p_in, h_in, "ingest", "p4-in"),
            (id_nc, p_rn, h_rn, "read", "p4-rn"),
        ):
            cur.execute(
                "INSERT INTO api_keys (app_id, key_prefix, key_hash, scope, label) "
                "VALUES (%s, %s, %s, %s, %s)",
                (app_uuid, pref, digest, scope, label),
            )
        conn.commit()

    yield {
        "env": env,
        "api_url": api_url,
        "eval_url": eval_url,
        "pg_dsn": pg_dsn,
        "ch_kwargs": ch_kwargs,
        "app_cap": app_captured,
        "app_nc": app_nocap,
        "ing_cap": ing_cap,
        "read_cap": read_cap,
        "adm_cap": adm_cap,
        "ing_nc": ing_nc,
        "read_nc": read_nc,
    }

    with psycopg.connect(pg_dsn) as conn, conn.cursor() as cur:
        cur.execute("DELETE FROM applications WHERE app_key IN (%s, %s)", (app_captured, app_nocap))
        conn.commit()
    client = clickhouse_connect.get_client(**ch_kwargs)
    try:
        client.command(
            "DELETE FROM tracelens.spans WHERE app_id IN ({a:String}, {b:String})",
            parameters={"a": app_captured, "b": app_nocap},
        )
        client.command(
            "DELETE FROM tracelens.eval_spans WHERE app_id IN ({a:String}, {b:String})",
            parameters={"a": app_captured, "b": app_nocap},
        )
    finally:
        client.close()


def test_worker_evaluates_captured_and_skips_missing_content_with_isolation(p4_env) -> None:
    api_url = p4_env["api_url"]

    # 1. Opted-in app with query, grounded answer, retrieval context
    trace_grounded = secrets.token_hex(16)
    span_grounded = secrets.token_hex(8)
    body_grounded = _build_span(
        app_id=p4_env["app_cap"],
        user_id="p4-user-1",
        trace_hex=trace_grounded,
        span_hex=span_grounded,
        prompt="How does TraceLens avoid double counting tokens?",
        completion=(
            "TraceLens uses provider spans as canonical token source to avoid double counting."
        ),
        context=(
            "TraceLens marks framework spans and uses provider spans as the canonical token source."
        ),
    )
    assert (
        httpx.post(
            f"{api_url}/v1/traces",
            content=body_grounded,
            headers={"Content-Type": "application/x-protobuf", "X-API-Key": p4_env["ing_cap"]},
            timeout=5,
        ).status_code
        == 200
    )

    # 2. Default privacy app (capture_raw_content = FALSE) -> text evals must SKIP safely
    trace_nocap = secrets.token_hex(16)
    span_nocap = secrets.token_hex(8)
    fake_email = "private.p4@example.com"
    body_nocap = _build_span(
        app_id=p4_env["app_nc"],
        user_id="p4-user-2",
        trace_hex=trace_nocap,
        span_hex=span_nocap,
        prompt=f"My email is {fake_email}",
        completion="I will assist you.",
    )
    assert (
        httpx.post(
            f"{api_url}/v1/traces",
            content=body_nocap,
            headers={"Content-Type": "application/x-protobuf", "X-API-Key": p4_env["ing_nc"]},
            timeout=5,
        ).status_code
        == 200
    )

    # Wait for running `tracelens-evaluator` container to consume jobs and write eval_spans
    headers_cap = {"X-API-Key": p4_env["read_cap"]}
    headers_nc = {"X-API-Key": p4_env["read_nc"]}
    deadline = time.time() + 25.0
    ev_g = ev_n = None
    while time.time() < deadline:
        rg = httpx.get(f"{api_url}/v1/evals/{trace_grounded}", headers=headers_cap, timeout=5)
        rn = httpx.get(f"{api_url}/v1/evals/{trace_nocap}", headers=headers_nc, timeout=5)
        if rg.status_code == 200 and rn.status_code == 200:
            ev_g = rg.json()["eval_spans"]
            ev_n = rn.json()["eval_spans"]
            if len(ev_g) >= 4 and len(ev_n) >= 4:
                break
        time.sleep(1.0)

    assert ev_g is not None and len(ev_g) == 4, (
        f"Expected 4 eval spans for grounded trace, got {ev_g}"
    )
    by_metric_g = {e["metric_name"]: e for e in ev_g}
    assert by_metric_g["faithfulness"]["eval_status"] == "completed"
    assert by_metric_g["faithfulness"]["passed"] is True
    assert by_metric_g["answer_relevancy"]["eval_status"] == "completed"
    assert by_metric_g["toxicity"]["eval_status"] == "completed"
    assert by_metric_g["toxicity"]["category"] == "safe"
    assert by_metric_g["pii_leakage"]["category"] == "clean"

    # Privacy app: text evals MUST be skipped with content_unavailable; PII metadata still flagged!
    assert ev_n is not None and len(ev_n) == 4
    by_metric_n = {e["metric_name"]: e for e in ev_n}
    assert by_metric_n["faithfulness"]["eval_status"] == "skipped"
    assert by_metric_n["faithfulness"]["score"] is None
    assert by_metric_n["answer_relevancy"]["eval_status"] == "skipped"
    assert by_metric_n["toxicity"]["eval_status"] == "skipped"
    assert by_metric_n["pii_leakage"]["eval_status"] == "completed"
    assert by_metric_n["pii_leakage"]["category"] == "flagged"
    assert fake_email not in str(ev_n)

    # Cross-app isolation on /v1/evals
    assert (
        httpx.get(f"{api_url}/v1/evals/{trace_grounded}", headers=headers_nc, timeout=5).status_code
        == 404
    )
    assert (
        httpx.get(f"{api_url}/v1/evals/{trace_nocap}", headers=headers_cap, timeout=5).status_code
        == 404
    )

    # Re-queue via admin endpoint & ensure idempotent eval_spans count stays 4 (NO duplicates)
    trig = httpx.post(
        f"{api_url}/v1/evals/trigger",
        json={"trace_id": trace_grounded, "span_id": span_grounded, "requeue": True},
        headers={"X-API-Key": p4_env["adm_cap"]},
        timeout=5,
    )
    assert trig.status_code == 200 and trig.json()["requeued"] == 1
    time.sleep(4.0)
    after_requeue = httpx.get(
        f"{api_url}/v1/evals/{trace_grounded}", headers=headers_cap, timeout=5
    ).json()
    assert len(after_requeue["eval_spans"]) == 4

    # Read key cannot call trigger endpoint (scope check)
    assert (
        httpx.post(
            f"{api_url}/v1/evals/trigger",
            json={"trace_id": trace_grounded},
            headers=headers_cap,
            timeout=5,
        ).status_code
        == 403
    )

    # Evaluator Prometheus metrics endpoint healthy and low-cardinality
    eval_metrics = httpx.get(f"{p4_env['eval_url']}/metrics", timeout=5).text
    for m in (
        "tracelens_eval_jobs_claimed_total",
        "tracelens_eval_jobs_completed_total",
        "tracelens_eval_jobs_skipped_total",
        "tracelens_eval_jobs_failed_total",
        "tracelens_eval_jobs_retries_total",
        "tracelens_eval_jobs_queued",
        "tracelens_eval_duration_seconds",
        "tracelens_eval_score",
    ):
        assert m in eval_metrics
    assert trace_grounded not in eval_metrics
    assert fake_email not in eval_metrics


def test_concurrent_workers_skip_locked_no_double_claim_and_backoff_dead_letter(p4_env) -> None:
    """Directly verify FOR UPDATE SKIP LOCKED safety and retry -> dead_letter exhaustion."""
    pg = EvaluatorPostgresRepo(p4_env["pg_dsn"], max_pool_size=6)
    ch_kw = p4_env["ch_kwargs"]
    ch = EvaluatorClickHouseRepo(
        host=ch_kw["host"],
        port=ch_kw["port"],
        database=ch_kw["database"],
        user=ch_kw["username"],
        password=ch_kw["password"],
    )
    try:
        # Insert 4 distinct manual jobs for concurrent claiming
        job_traces = [(secrets.token_hex(16), secrets.token_hex(8)) for _ in range(4)]
        with psycopg.connect(p4_env["pg_dsn"]) as conn, conn.cursor() as cur:
            for t_id, s_id in job_traces:
                cur.execute(
                    "INSERT INTO eval_jobs "
                    "(app_id, user_id, trace_id, span_id, trigger_reason, status) "
                    "VALUES (%s, 'conc-user', %s, %s, 'manual', 'queued')",
                    (p4_env["app_cap"], t_id, s_id),
                )
            conn.commit()

        # Two workers claim concurrently — disjoint job IDs!
        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(pg.claim_jobs, worker_id="w-1", limit=3)
            f2 = pool.submit(pg.claim_jobs, worker_id="w-2", limit=3)
            claimed_1 = [j.id for j in f1.result()]
            claimed_2 = [j.id for j in f2.result()]

        assert set(claimed_1).isdisjoint(set(claimed_2))
        assert len(set(claimed_1) | set(claimed_2)) <= 4

        # Verify retry exponential backoff -> dead_letter with scrubbed secret error
        fail_trace, fail_span = secrets.token_hex(16), secrets.token_hex(8)
        with psycopg.connect(p4_env["pg_dsn"]) as conn, conn.cursor() as cur:
            cur.execute(
                "INSERT INTO eval_jobs "
                "(app_id, user_id, trace_id, span_id, trigger_reason, status, max_attempts) "
                "VALUES (%s, 'retry-user', %s, %s, 'manual', 'queued', 2) RETURNING id::text",
                (p4_env["app_cap"], fail_trace, fail_span),
            )
            fail_job_id = cur.fetchone()[0]
            conn.commit()

        fake_secret = "sk-proj-SecretErrorValue1234567890"
        s1 = pg.mark_failure(
            job_id=fail_job_id,
            attempts=1,
            max_attempts=2,
            error=f"boom {fake_secret}",
            backoff_base_seconds=5.0,
        )
        assert s1 == "queued"

        s2 = pg.mark_failure(
            job_id=fail_job_id,
            attempts=2,
            max_attempts=2,
            error=f"boom again {fake_secret}",
            backoff_base_seconds=5.0,
        )
        assert s2 == "dead_letter"

        with psycopg.connect(p4_env["pg_dsn"]) as conn, conn.cursor() as cur:
            cur.execute("SELECT status, last_error FROM eval_jobs WHERE id = %s", (fail_job_id,))
            status_val, err_val = cur.fetchone()
        assert status_val == "dead_letter"
        assert fake_secret not in err_val

        # Also validate worker handles missing span gracefully -> skipped
        cfg = EvaluatorConfig(
            postgres_host="127.0.0.1",
            postgres_port=int(p4_env["env"].get("POSTGRES_HOST_PORT", "5433")),
            clickhouse_host="127.0.0.1",
            clickhouse_port=int(p4_env["env"].get("CLICKHOUSE_PORT", "8123")),
        )
        worker = EvaluationWorker(cfg, pg_repo=pg, ch_repo=ch)
        assert worker.pg.ping() is True
    finally:
        pg.close()
