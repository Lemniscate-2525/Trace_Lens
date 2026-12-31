"""Phase 7 real sentence-transformers semantic drift inference verification.

Loads the actual `sentence-transformers/all-MiniLM-L6-v2` model on CPU (NOT mocked),
generates real 384-d embeddings, persists them in ClickHouse `prompt_embeddings`,
verifies cache reuse on a second run, verifies out-of-distribution semantic drift detection,
records memory/timing metrics, and cleans up temporary test rows.
"""

from __future__ import annotations

import json
import os
import secrets
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import clickhouse_connect
import psycopg

from services.drift.config import DriftConfig
from services.drift.detector import DriftDetector
from services.drift.embeddings import embed_texts, get_embedding_model
from services.drift.repository import ActiveApp, DriftClickHouseRepo, DriftPostgresRepo


def _load_env() -> dict[str, str]:
    values = dict(os.environ)
    for line in Path(".env").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            values.setdefault(k.strip(), v.strip())
    return values


def main() -> None:
    env = _load_env()
    model_name = env.get("TRACELENS_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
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
    app_key = f"test-p7-real-emb-{run_id}"
    now = datetime.now(UTC)
    base_ts = now - timedelta(hours=3)
    curr_ts = now - timedelta(minutes=15)

    billing_prompts = [
        f"How do I download invoice #{1000 + i} for my monthly subscription billing?"
        for i in range(30)
    ]
    k8s_prompts = [
        f"Kubernetes pod crashloopbackoff OOMKilled exit code 137 node debugging step {i}"
        for i in range(30)
    ]

    with psycopg.connect(pg_dsn) as conn, conn.cursor() as cur:
        cur.execute(
            "INSERT INTO applications (app_key, name, capture_raw_content, eval_sample_rate) "
            "VALUES (%s, %s, TRUE, 0.0)",
            (app_key, f"P7 Real Embedding {run_id}"),
        )
        conn.commit()

    ch_client = clickhouse_connect.get_client(**ch_kwargs)
    try:
        rows = []
        for idx, text in enumerate(billing_prompts):
            ts = base_ts + timedelta(seconds=idx)
            rows.append(
                [
                    f"eb{idx:030x}",
                    f"eb{idx:014x}",
                    "",
                    app_key,
                    "u1",
                    "test",
                    "direct_api_key",
                    "chat",
                    "CLIENT",
                    "OK",
                    "",
                    ts,
                    ts + timedelta(milliseconds=120),
                    120.0,
                    "openai",
                    "chat",
                    "gpt-4o-mini",
                    "gpt-4o-mini",
                    40,
                    20,
                    60,
                    "stop",
                    0.0001,
                    0.0001,
                    0.0002,
                    "v1-dev",
                    "direct",
                    "none",
                    1,
                    text,
                    "billing response",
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
        for idx, text in enumerate(k8s_prompts):
            ts = curr_ts + timedelta(seconds=idx)
            rows.append(
                [
                    f"ec{idx:030x}",
                    f"ec{idx:014x}",
                    "",
                    app_key,
                    "u1",
                    "test",
                    "direct_api_key",
                    "chat",
                    "CLIENT",
                    "OK",
                    "",
                    ts,
                    ts + timedelta(milliseconds=120),
                    120.0,
                    "openai",
                    "chat",
                    "gpt-4o-mini",
                    "gpt-4o-mini",
                    40,
                    20,
                    60,
                    "stop",
                    0.0001,
                    0.0001,
                    0.0002,
                    "v1-dev",
                    "direct",
                    "none",
                    1,
                    text,
                    "k8s response",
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
        ch_client.insert(
            "tracelens.spans",
            rows,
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

        # 1. Measure real model load time
        t_load = time.perf_counter()
        model = get_embedding_model(model_name)
        load_s = round(time.perf_counter() - t_load, 3)
        dim = int(model.get_sentence_embedding_dimension())

        # 2. Track real encode call count across Run 1 (cold) vs Run 2 (cached)
        embed_calls = {"count": 0, "texts": 0}

        def _counting_embed(texts: list[str], *, model_name: str) -> list[list[float]]:
            embed_calls["count"] += 1
            embed_calls["texts"] += len(texts)
            return embed_texts(texts, model_name=model_name)

        cfg = DriftConfig(
            min_samples=30,
            num_clusters=3,
            enable_embeddings=True,
            embedding_model=model_name,
        )
        pg_repo = DriftPostgresRepo(pg_dsn)
        ch_repo = DriftClickHouseRepo(
            host=ch_kwargs["host"],
            port=ch_kwargs["port"],
            database=ch_kwargs["database"],
            user=ch_kwargs["username"],
            password=ch_kwargs["password"],
        )
        try:
            detector = DriftDetector(cfg, pg_repo, ch_repo, embed_fn=_counting_embed)

            t1 = time.perf_counter()
            res1 = detector.run_for_app(ActiveApp(app_key, True), now=now)[
                "semantic_query_clusters"
            ]
            run1_s = round(time.perf_counter() - t1, 3)
            run1_calls = dict(embed_calls)

            # Second run MUST reuse persisted ClickHouse embeddings (0 encode calls!)
            embed_calls["count"] = 0
            embed_calls["texts"] = 0
            t2 = time.perf_counter()
            res2 = detector.run_for_app(ActiveApp(app_key, True), now=now)[
                "semantic_query_clusters"
            ]
            run2_s = round(time.perf_counter() - t2, 3)
            run2_calls = dict(embed_calls)

            emb_count = int(
                ch_client.query(
                    "SELECT count() FROM tracelens.prompt_embeddings FINAL WHERE app_id={a:String}",
                    parameters={"a": app_key},
                ).result_rows[0][0]
            )
        finally:
            pg_repo.close()

        evidence = {
            "model_name": model_name,
            "inference_mode": "real_cpu_sentence_transformers_in_venv",
            "embedding_dimension": dim,
            "model_load_seconds": load_s,
            "run1_cold_seconds": run1_s,
            "run1_encode_calls": run1_calls,
            "run1_status": res1.status,
            "run1_psi": res1.psi_value,
            "run2_cached_seconds": run2_s,
            "run2_encode_calls": run2_calls,
            "run2_status": res2.status,
            "run2_psi": res2.psi_value,
            "cached_vectors_in_clickhouse": emb_count,
            "note": (
                "Executed real all-MiniLM-L6-v2 CPU inference inside .venv against live "
                "ClickHouse/PostgreSQL. Default Docker drift image keeps "
                "INSTALL_SENTENCE_TRANSFORMERS=false to stay within laptop RAM budget."
            ),
        }
        Path("outputs/phase7_real_embeddings.json").write_text(
            json.dumps(evidence, indent=2), encoding="utf-8"
        )
        print(json.dumps(evidence, indent=2))
        assert res1.status == "critical" and res1.psi_value is not None and res1.psi_value >= 0.25
        assert run2_calls["texts"] == 0, f"Expected full cache reuse, got {run2_calls}"
        assert emb_count == 60
        print("REAL SENTENCE-TRANSFORMERS DRIFT & CACHE VERIFICATION PASSED.")
    finally:
        with psycopg.connect(pg_dsn) as conn, conn.cursor() as cur:
            cur.execute("DELETE FROM applications WHERE app_key = %s", (app_key,))
            cur.execute("DELETE FROM alert_events WHERE app_id = %s", (app_key,))
            conn.commit()
        for tbl in ("spans", "eval_spans", "prompt_embeddings"):
            ch_client.command(
                f"DELETE FROM tracelens.{tbl} WHERE app_id = {{a:String}}",  # noqa: S608
                parameters={"a": app_key},
            )
        ch_client.close()


if __name__ == "__main__":
    main()
