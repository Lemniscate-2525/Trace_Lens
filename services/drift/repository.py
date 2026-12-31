"""PostgreSQL and ClickHouse repositories for `services/drift`."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import clickhouse_connect
from clickhouse_connect.driver.client import Client as ClickHouseClient
from psycopg_pool import ConnectionPool


@dataclass
class ActiveApp:
    app_key: str
    capture_raw_content: bool


@dataclass
class SpanWindowRow:
    span_id: str
    trace_id: str
    user_id: str
    duration_ms: float
    input_tokens: int
    output_tokens: int
    cost_status: str
    total_cost_usd: float
    status_code: str
    pii_detected: bool
    provider: str
    model: str
    pricing_version: str
    content_captured: bool
    prompt_redacted: str | None


@dataclass
class EvalWindowRow:
    metric_name: str
    eval_status: str
    score: float | None
    passed: bool | None
    category: str


@dataclass
class BaselineRecord:
    id: str
    app_id: str
    metric_name: str
    category: str
    model_key: str
    embedding_model: str
    baseline_version: int
    window_start: datetime
    window_end: datetime
    sample_count: int
    params_json: dict[str, Any]
    created_at: datetime
    updated_at: datetime


class DriftPostgresRepo:
    """Stores versioned drift baselines, drift snapshot history, and redacted alert events."""

    def __init__(self, dsn: str) -> None:
        self._pool = ConnectionPool(conninfo=dsn, min_size=1, max_size=4, open=True)

    def close(self) -> None:
        self._pool.close()

    def ping(self) -> bool:
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute("SELECT 1")
            return cur.fetchone() == (1,)

    def list_active_apps(self) -> list[ActiveApp]:
        sql = (
            "SELECT app_key, capture_raw_content FROM applications "
            "WHERE is_active = TRUE ORDER BY app_key"
        )
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(sql)
            return [ActiveApp(app_key=r[0], capture_raw_content=bool(r[1])) for r in cur.fetchall()]

    def get_latest_baseline(
        self,
        *,
        app_id: str,
        metric_name: str,
        model_key: str = "*",
    ) -> BaselineRecord | None:
        sql = """
            SELECT id::text, app_id, metric_name, category, model_key, embedding_model,
                   baseline_version, window_start, window_end, sample_count, params_json,
                   created_at, updated_at
            FROM drift_baselines
            WHERE app_id = %s AND metric_name = %s AND model_key = %s
            ORDER BY baseline_version DESC
            LIMIT 1
        """
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(sql, (app_id, metric_name, model_key))
            r = cur.fetchone()
            if r is None:
                return None
            return BaselineRecord(
                id=r[0],
                app_id=r[1],
                metric_name=r[2],
                category=r[3],
                model_key=r[4],
                embedding_model=r[5],
                baseline_version=int(r[6]),
                window_start=r[7],
                window_end=r[8],
                sample_count=int(r[9]),
                params_json=dict(r[10] or {}),
                created_at=r[11],
                updated_at=r[12],
            )

    def upsert_baseline(
        self,
        *,
        app_id: str,
        metric_name: str,
        category: str,
        window_start: datetime,
        window_end: datetime,
        sample_count: int,
        params_json: dict[str, Any],
        model_key: str = "*",
        embedding_model: str = "",
        baseline_version: int = 1,
    ) -> str:
        sql = """
            INSERT INTO drift_baselines (
                app_id, metric_name, category, model_key, embedding_model,
                baseline_version, window_start, window_end, sample_count, params_json
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb)
            ON CONFLICT (app_id, metric_name, model_key, baseline_version)
            DO UPDATE SET
                embedding_model = EXCLUDED.embedding_model,
                window_start = EXCLUDED.window_start,
                window_end = EXCLUDED.window_end,
                sample_count = EXCLUDED.sample_count,
                params_json = EXCLUDED.params_json,
                updated_at = NOW()
            RETURNING id::text
        """
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                sql,
                (
                    app_id,
                    metric_name,
                    category,
                    model_key,
                    embedding_model,
                    baseline_version,
                    window_start,
                    window_end,
                    sample_count,
                    json.dumps(params_json),
                ),
            )
            bid = str(cur.fetchone()[0])
            conn.commit()
        return bid

    def record_snapshot(
        self,
        *,
        app_id: str,
        metric_name: str,
        category: str,
        status: str,
        baseline_start: datetime,
        baseline_end: datetime,
        current_start: datetime,
        current_end: datetime,
        psi_value: float | None,
        sample_count_baseline: int,
        sample_count_current: int,
        bins_json: dict[str, Any],
        baseline_id: str | None = None,
        baseline_version: int | None = None,
        skip_reason: str = "",
        model_changed: bool = False,
        summary_json: dict[str, Any] | None = None,
    ) -> None:
        sql = """
            INSERT INTO drift_snapshots (
                app_id, metric_name, category, status, severity,
                baseline_start, baseline_end, current_start, current_end,
                psi_value, bins_json, sample_count_baseline, sample_count_current,
                baseline_id, baseline_version, skip_reason, model_changed, summary_json
            )
            VALUES (
                %s, %s, %s, %s, %s, %s, %s, %s, %s,
                %s, %s::jsonb, %s, %s, %s, %s, %s, %s, %s::jsonb
            )
        """
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                sql,
                (
                    app_id,
                    metric_name,
                    category,
                    status,
                    status,
                    baseline_start,
                    baseline_end,
                    current_start,
                    current_end,
                    psi_value,
                    json.dumps(bins_json),
                    sample_count_baseline,
                    sample_count_current,
                    baseline_id,
                    baseline_version,
                    skip_reason,
                    model_changed,
                    json.dumps(summary_json or {}),
                ),
            )
            conn.commit()

    def record_alert_event(
        self,
        *,
        app_id: str,
        alert_name: str,
        severity: str,
        summary_redacted: str,
        labels: dict[str, str],
    ) -> None:
        sql = """
            INSERT INTO alert_events (app_id, alert_name, severity, summary_redacted, labels_json)
            VALUES (%s, %s, %s, %s, %s::jsonb)
        """
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                sql, (app_id, alert_name, severity, summary_redacted[:512], json.dumps(labels))
            )
            conn.commit()


class DriftClickHouseRepo:
    """ClickHouse window reader and idempotent embedding cache."""

    def __init__(
        self,
        *,
        host: str,
        port: int,
        database: str,
        user: str,
        password: str,
    ) -> None:
        self._database = database
        self._client_kwargs = {
            "host": host,
            "port": port,
            "database": database,
            "username": user,
            "password": password,
            "connect_timeout": 5,
            "send_receive_timeout": 15,
        }

    def _get_client(self) -> ClickHouseClient:
        return clickhouse_connect.get_client(**self._client_kwargs)

    def ping(self) -> bool:
        client = self._get_client()
        try:
            return bool(client.ping())
        finally:
            client.close()

    def fetch_spans_window(
        self,
        *,
        app_id: str,
        start_time: datetime,
        end_time: datetime,
    ) -> list[SpanWindowRow]:
        sql = f"""
            SELECT
                span_id, trace_id, user_id, duration_ms,
                gen_ai_input_tokens, gen_ai_output_tokens,
                cost_status, total_cost_usd, status_code,
                pii_detected, gen_ai_provider_name, gen_ai_request_model,
                pricing_version, content_captured, prompt_redacted
            FROM {self._database}.spans FINAL
            WHERE app_id = {{app_id:String}}
              AND start_time >= {{start_time:DateTime64(9, 'UTC')}}
              AND start_time < {{end_time:DateTime64(9, 'UTC')}}
        """  # noqa: S608
        client = self._get_client()
        try:
            res = client.query(
                sql,
                parameters={"app_id": app_id, "start_time": start_time, "end_time": end_time},
            )
            return [
                SpanWindowRow(
                    span_id=r[0],
                    trace_id=r[1],
                    user_id=r[2],
                    duration_ms=float(r[3]),
                    input_tokens=int(r[4]),
                    output_tokens=int(r[5]),
                    cost_status=r[6],
                    total_cost_usd=float(r[7]),
                    status_code=r[8],
                    pii_detected=bool(r[9]),
                    provider=r[10],
                    model=r[11],
                    pricing_version=r[12],
                    content_captured=bool(r[13]),
                    prompt_redacted=r[14] if bool(r[13]) else None,
                )
                for r in res.result_rows
            ]
        finally:
            client.close()

    def fetch_evals_window(
        self,
        *,
        app_id: str,
        start_time: datetime,
        end_time: datetime,
    ) -> list[EvalWindowRow]:
        sql = f"""
            SELECT metric_name, eval_status, score, passed, category
            FROM {self._database}.eval_spans FINAL
            WHERE app_id = {{app_id:String}}
              AND created_at >= {{start_time:DateTime64(3, 'UTC')}}
              AND created_at < {{end_time:DateTime64(3, 'UTC')}}
        """  # noqa: S608
        client = self._get_client()
        try:
            res = client.query(
                sql,
                parameters={"app_id": app_id, "start_time": start_time, "end_time": end_time},
            )
            return [
                EvalWindowRow(
                    metric_name=r[0],
                    eval_status=r[1],
                    score=float(r[2]) if r[2] is not None else None,
                    passed=bool(r[3]) if r[3] is not None else None,
                    category=r[4],
                )
                for r in res.result_rows
            ]
        finally:
            client.close()

    def fetch_cached_embeddings(
        self,
        *,
        app_id: str,
        embedding_model: str,
        span_ids: list[str],
    ) -> dict[str, list[float]]:
        if not span_ids:
            return {}
        sql = f"""
            SELECT span_id, embedding
            FROM {self._database}.prompt_embeddings FINAL
            WHERE app_id = {{app_id:String}}
              AND embedding_model = {{model:String}}
              AND span_id IN {{ids:Array(String)}}
        """  # noqa: S608
        client = self._get_client()
        try:
            res = client.query(
                sql,
                parameters={"app_id": app_id, "model": embedding_model, "ids": span_ids},
            )
            return {r[0]: [float(x) for x in r[1]] for r in res.result_rows}
        finally:
            client.close()

    def store_embeddings(
        self,
        rows: list[tuple[str, str, str, str, str, int, list[float]]],
    ) -> None:
        if not rows:
            return
        client = self._get_client()
        try:
            client.insert(
                table=f"{self._database}.prompt_embeddings",
                data=[list(r) for r in rows],
                column_names=[
                    "span_id",
                    "trace_id",
                    "app_id",
                    "user_id",
                    "embedding_model",
                    "centroid_cluster",
                    "embedding",
                ],
            )
        finally:
            client.close()
