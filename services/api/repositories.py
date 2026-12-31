"""PostgreSQL and ClickHouse repository layer for TraceLens API."""

from __future__ import annotations

import hashlib
import secrets
import time
from datetime import datetime
from typing import Any

import clickhouse_connect
from clickhouse_connect.driver.client import Client as ClickHouseClient
from psycopg_pool import ConnectionPool

from common.models import (
    ApplicationRecord,
    AuthContext,
    NormalizedSpan,
    PricingEntry,
    TriggerReason,
)


def hash_api_key(raw_key: str) -> str:
    """Return hex SHA-256 digest of a raw API key (never persist raw keys)."""
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def generate_api_key(scope: str) -> tuple[str, str, str]:
    """Generate `(raw_key, key_prefix, key_hash)` for provisioning helpers/tests."""
    scope_tag = {"ingest": "ing", "read": "read", "admin": "adm"}[scope]
    secret_part = secrets.token_urlsafe(24)
    raw_key = f"tl_{scope_tag}_{secret_part}"
    prefix = raw_key[:14]
    return raw_key, prefix, hash_api_key(raw_key)


class PostgresRepository:
    """Thread-safe PostgreSQL control-plane repository using psycopg connection pooling."""

    def __init__(self, dsn: str, pricing_cache_ttl_seconds: int = 60) -> None:
        self._pool = ConnectionPool(conninfo=dsn, min_size=1, max_size=6, open=True)
        self._pricing_cache_ttl = pricing_cache_ttl_seconds
        self._pricing_cache: list[PricingEntry] = []
        self._pricing_loaded_at = 0.0

    def close(self) -> None:
        self._pool.close()

    def ping(self) -> bool:
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute("SELECT 1")
            return cur.fetchone() == (1,)

    def authenticate_api_key(self, raw_key: str) -> AuthContext | None:
        """Resolve scoped AuthContext from a hashed API key. Updates `last_used_at`."""
        digest = hash_api_key(raw_key)
        sql = """
            SELECT
                k.id::text,
                k.key_prefix,
                k.scope,
                a.id::text,
                a.app_key,
                a.name,
                a.description,
                a.capture_raw_content,
                a.eval_sample_rate,
                a.pii_threshold,
                a.is_active,
                u.external_user_id
            FROM api_keys k
            JOIN applications a ON a.id = k.app_id
            LEFT JOIN users u ON u.id = k.user_id
            WHERE k.key_hash = %s
              AND k.is_active = TRUE
              AND k.revoked_at IS NULL
              AND a.is_active = TRUE
        """
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(sql, (digest,))
            row = cur.fetchone()
            if row is None:
                return None
            cur.execute("UPDATE api_keys SET last_used_at = NOW() WHERE id = %s", (row[0],))
            conn.commit()
            return AuthContext(
                key_id=row[0],
                key_prefix=row[1],
                scope=row[2],
                app=ApplicationRecord(
                    id=row[3],
                    app_key=row[4],
                    name=row[5],
                    description=row[6],
                    capture_raw_content=bool(row[7]),
                    eval_sample_rate=float(row[8]),
                    pii_threshold=float(row[9]),
                    is_active=bool(row[10]),
                ),
                scoped_external_user_id=row[11],
            )

    def get_application_by_key(self, app_key: str) -> ApplicationRecord | None:
        sql = """
            SELECT id::text, app_key, name, description, capture_raw_content,
                   eval_sample_rate, pii_threshold, is_active
            FROM applications
            WHERE app_key = %s AND is_active = TRUE
        """
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(sql, (app_key,))
            row = cur.fetchone()
            if row is None:
                return None
            return ApplicationRecord(
                id=row[0],
                app_key=row[1],
                name=row[2],
                description=row[3],
                capture_raw_content=bool(row[4]),
                eval_sample_rate=float(row[5]),
                pii_threshold=float(row[6]),
                is_active=bool(row[7]),
            )

    def list_applications(self, *, only_app_key: str | None = None) -> list[ApplicationRecord]:
        if only_app_key is not None:
            app = self.get_application_by_key(only_app_key)
            return [app] if app else []
        sql = """
            SELECT id::text, app_key, name, description, capture_raw_content,
                   eval_sample_rate, pii_threshold, is_active
            FROM applications
            WHERE is_active = TRUE
            ORDER BY app_key
        """
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(sql)
            rows = cur.fetchall()
            return [
                ApplicationRecord(
                    id=r[0],
                    app_key=r[1],
                    name=r[2],
                    description=r[3],
                    capture_raw_content=bool(r[4]),
                    eval_sample_rate=float(r[5]),
                    pii_threshold=float(r[6]),
                    is_active=bool(r[7]),
                )
                for r in rows
            ]

    def get_pricing_catalog(self, *, force_refresh: bool = False) -> list[PricingEntry]:
        now = time.monotonic()
        if (
            not force_refresh
            and self._pricing_cache
            and (now - self._pricing_loaded_at) < self._pricing_cache_ttl
        ):
            return self._pricing_cache
        sql = """
            SELECT DISTINCT ON (provider, model)
                provider, model, input_per_1m_usd, output_per_1m_usd, version
            FROM model_pricing
            ORDER BY provider, model, effective_from DESC, id DESC
        """
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(sql)
            rows = cur.fetchall()
        entries = [
            PricingEntry(
                provider=r[0],
                model=r[1],
                input_per_1m_usd=r[2],
                output_per_1m_usd=r[3],
                version=r[4],
            )
            for r in rows
        ]
        self._pricing_cache = entries
        self._pricing_loaded_at = now
        return entries

    def enqueue_eval_jobs(
        self,
        jobs: list[tuple[str, str, str, str, list[str], int, TriggerReason]],
    ) -> list[tuple[str, TriggerReason]]:
        """Idempotently enqueue eval jobs inside a single transaction.

        Each tuple is `(app_id, user_id, trace_id, span_id, frameworks, priority, trigger_reason)`.
        Returns `(app_id, trigger_reason)` for each *newly inserted* job
        (duplicates silently skipped via ON CONFLICT).
        """
        if not jobs:
            return []
        sql = """
            INSERT INTO eval_jobs (
                app_id, user_id, trace_id, span_id, frameworks, priority, trigger_reason, status
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, 'queued')
            ON CONFLICT (app_id, trace_id, span_id, trigger_reason) DO NOTHING
        """
        inserted: list[tuple[str, TriggerReason]] = []
        with self._pool.connection() as conn, conn.cursor() as cur:
            for job in jobs:
                cur.execute(sql, job)
                if cur.rowcount == 1:
                    inserted.append((job[0], job[6]))
            conn.commit()
        return inserted

    def requeue_manual_eval_job(
        self,
        *,
        app_id: str,
        user_id: str,
        trace_id: str,
        span_id: str,
        frameworks: list[str],
    ) -> str:
        """Create or reset a manual evaluation job for an eligible span."""
        sql = """
            INSERT INTO eval_jobs (
                app_id, user_id, trace_id, span_id, frameworks, priority,
                trigger_reason, status, attempts, skip_reason, last_error, next_run_at
            )
            VALUES (%s, %s, %s, %s, %s, 3, 'manual', 'queued', 0, '', '', NOW())
            ON CONFLICT (app_id, trace_id, span_id, trigger_reason)
            DO UPDATE SET
                frameworks = EXCLUDED.frameworks,
                status = 'queued',
                attempts = 0,
                locked_by = NULL,
                locked_at = NULL,
                skip_reason = '',
                last_error = '',
                next_run_at = NOW(),
                completed_at = NULL,
                updated_at = NOW()
            RETURNING id::text
        """
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(sql, (app_id, user_id, trace_id, span_id, frameworks))
            job_id = str(cur.fetchone()[0])
            conn.commit()
        return job_id

    def query_latest_drift(self, *, app_id: str) -> list[dict[str, Any]]:
        sql = """
            SELECT DISTINCT ON (metric_name)
                id::text, app_id, metric_name, category, status, severity,
                psi_value, sample_count_baseline, sample_count_current,
                baseline_start, baseline_end, current_start, current_end,
                baseline_version, skip_reason, model_changed, summary_json,
                bins_json, created_at
            FROM drift_snapshots
            WHERE app_id = %s
            ORDER BY metric_name, created_at DESC
        """
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(sql, (app_id,))
            rows = cur.fetchall()
        return [self._serialize_drift_row(r) for r in rows]

    def query_drift_history(
        self,
        *,
        app_id: str,
        category: str | None = None,
        metric_name: str | None = None,
        status: str | None = None,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[dict[str, Any]], int]:
        where = ["app_id = %s"]
        params: list[Any] = [app_id]
        if category:
            where.append("category = %s")
            params.append(category)
        if metric_name:
            where.append("metric_name = %s")
            params.append(metric_name)
        if status:
            where.append("status = %s")
            params.append(status)
        if start_time:
            where.append("created_at >= %s")
            params.append(start_time)
        if end_time:
            where.append("created_at <= %s")
            params.append(end_time)
        where_sql = " AND ".join(where)
        count_sql = f"SELECT count(*) FROM drift_snapshots WHERE {where_sql}"  # noqa: S608
        data_sql = f"""
            SELECT
                id::text, app_id, metric_name, category, status, severity,
                psi_value, sample_count_baseline, sample_count_current,
                baseline_start, baseline_end, current_start, current_end,
                baseline_version, skip_reason, model_changed, summary_json,
                bins_json, created_at
            FROM drift_snapshots
            WHERE {where_sql}
            ORDER BY created_at DESC
            LIMIT %s OFFSET %s
        """  # noqa: S608
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(count_sql, params)
            total = int(cur.fetchone()[0])
            cur.execute(data_sql, [*params, limit, offset])
            rows = cur.fetchall()
        return [self._serialize_drift_row(r) for r in rows], total

    def query_drift_baselines(self, *, app_id: str) -> list[dict[str, Any]]:
        sql = """
            SELECT
                id::text, app_id, metric_name, category, model_key,
                embedding_model, baseline_version, window_start, window_end,
                sample_count, params_json, created_at, updated_at
            FROM drift_baselines
            WHERE app_id = %s
            ORDER BY metric_name ASC, baseline_version DESC
        """
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(sql, (app_id,))
            rows = cur.fetchall()
        return [
            {
                "id": r[0],
                "app_id": r[1],
                "metric_name": r[2],
                "category": r[3],
                "model_key": r[4],
                "embedding_model": r[5],
                "baseline_version": int(r[6]),
                "window_start": r[7].isoformat(),
                "window_end": r[8].isoformat(),
                "sample_count": int(r[9]),
                "params": r[10] or {},
                "created_at": r[11].isoformat(),
                "updated_at": r[12].isoformat(),
            }
            for r in rows
        ]

    def query_alerts(
        self,
        *,
        app_id: str,
        severity: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[dict[str, Any]], int]:
        where = ["app_id = %s"]
        params: list[Any] = [app_id]
        if severity:
            where.append("severity = %s")
            params.append(severity)
        where_sql = " AND ".join(where)
        count_sql = f"SELECT count(*) FROM alert_events WHERE {where_sql}"  # noqa: S608
        data_sql = f"""
            SELECT id::text, app_id, alert_name, severity, summary_redacted,
                   labels_json, fired_at, resolved_at
            FROM alert_events
            WHERE {where_sql}
            ORDER BY fired_at DESC
            LIMIT %s OFFSET %s
        """  # noqa: S608
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(count_sql, params)
            total = int(cur.fetchone()[0])
            cur.execute(data_sql, [*params, limit, offset])
            rows = cur.fetchall()
        items = [
            {
                "id": r[0],
                "app_id": r[1],
                "alert_name": r[2],
                "severity": r[3],
                "summary_redacted": r[4],
                "labels": r[5] or {},
                "fired_at": r[6].isoformat(),
                "resolved_at": r[7].isoformat() if r[7] else None,
            }
            for r in rows
        ]
        return items, total

    @staticmethod
    def _serialize_drift_row(r: tuple[Any, ...]) -> dict[str, Any]:
        return {
            "id": r[0],
            "app_id": r[1],
            "metric_name": r[2],
            "category": r[3],
            "status": r[4],
            "severity": r[5],
            "psi_value": float(r[6]) if r[6] is not None else None,
            "sample_count_baseline": int(r[7]),
            "sample_count_current": int(r[8]),
            "baseline_start": r[9].isoformat(),
            "baseline_end": r[10].isoformat(),
            "current_start": r[11].isoformat(),
            "current_end": r[12].isoformat(),
            "baseline_version": r[13],
            "skip_reason": r[14],
            "model_changed": bool(r[15]),
            "summary": r[16] or {},
            "bins": r[17] or {},
            "created_at": r[18].isoformat(),
        }


class ClickHouseRepository:
    """Typed ClickHouse analytics repository enforcing explicit `app_id` isolation."""

    SPAN_COLUMNS = [
        "trace_id",
        "span_id",
        "parent_span_id",
        "app_id",
        "user_id",
        "environment",
        "identity_source",
        "scope_name",
        "scope_version",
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
        "cost_status",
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
        "attributes_truncated",
    ]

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
            "send_receive_timeout": 10,
        }
        self._client: ClickHouseClient | None = None

    def _get_client(self) -> ClickHouseClient:
        # ClickHouse HTTP clients aren't safe to share concurrently across threads without pooling;
        # create lazily or via clickhouse_connect fresh client helper.
        return clickhouse_connect.get_client(**self._client_kwargs)

    def ping(self) -> bool:
        client = self._get_client()
        try:
            return bool(client.ping())
        finally:
            client.close()

    def insert_spans(self, spans: list[NormalizedSpan]) -> int:
        if not spans:
            return 0
        rows = [
            [
                s.trace_id,
                s.span_id,
                s.parent_span_id,
                s.app_id,
                s.user_id,
                s.environment,
                s.identity_source,
                s.scope_name,
                s.scope_version,
                s.span_name,
                s.span_kind,
                s.status_code,
                s.status_message,
                s.start_time,
                s.end_time,
                s.duration_ms,
                s.gen_ai_provider_name,
                s.gen_ai_operation_name,
                s.gen_ai_request_model,
                s.gen_ai_response_model,
                s.gen_ai_input_tokens,
                s.gen_ai_output_tokens,
                s.gen_ai_total_tokens,
                s.gen_ai_finish_reason,
                s.cost_status,
                s.input_cost_usd if s.input_cost_usd is not None else 0.0,
                s.output_cost_usd if s.output_cost_usd is not None else 0.0,
                s.total_cost_usd if s.total_cost_usd is not None else 0.0,
                s.pricing_version,
                s.collector_tail_policy,
                s.app_sampling_reason,
                1 if s.content_captured else 0,
                s.prompt_redacted,
                s.completion_redacted,
                1 if s.pii_detected else 0,
                s.pii_entity_types,
                s.pii_score,
                s.attributes,
                1 if s.attributes_truncated else 0,
            ]
            for s in spans
        ]
        client = self._get_client()
        try:
            client.insert(
                table=f"{self._database}.spans",
                data=rows,
                column_names=self.SPAN_COLUMNS,
            )
            return len(rows)
        finally:
            client.close()

    def _serialize_span_row(self, cols: list[str], row: tuple[Any, ...]) -> dict[str, Any]:
        item = dict(zip(cols, row, strict=True))
        # Never present unknown cost as numeric zero.
        if item.get("cost_status") == "unknown":
            item["input_cost_usd"] = None
            item["output_cost_usd"] = None
            item["total_cost_usd"] = None
        if isinstance(item.get("start_time"), datetime):
            item["start_time"] = item["start_time"].isoformat()
        if isinstance(item.get("end_time"), datetime):
            item["end_time"] = item["end_time"].isoformat()
        if isinstance(item.get("ingested_at"), datetime):
            item["ingested_at"] = item["ingested_at"].isoformat()
        item["pii_detected"] = bool(item.get("pii_detected"))
        item["content_captured"] = bool(item.get("content_captured"))
        return item

    def query_traces(
        self,
        *,
        app_id: str,
        user_id: str | None = None,
        provider: str | None = None,
        model: str | None = None,
        status_code: str | None = None,
        trace_id: str | None = None,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[dict[str, Any]], int]:
        where_clauses = ["app_id = {app_id:String}"]
        params: dict[str, Any] = {"app_id": app_id, "limit": limit, "offset": offset}

        if user_id:
            where_clauses.append("user_id = {user_id:String}")
            params["user_id"] = user_id
        if provider:
            where_clauses.append("gen_ai_provider_name = {provider:String}")
            params["provider"] = provider.lower()
        if model:
            where_clauses.append("gen_ai_request_model = {model:String}")
            params["model"] = model
        if status_code:
            where_clauses.append("status_code = {status_code:String}")
            params["status_code"] = status_code.upper()
        if trace_id:
            where_clauses.append("trace_id = {trace_id:String}")
            params["trace_id"] = trace_id
        if start_time:
            where_clauses.append("start_time >= {start_time:DateTime64(9, 'UTC')}")
            params["start_time"] = start_time
        if end_time:
            where_clauses.append("start_time <= {end_time:DateTime64(9, 'UTC')}")
            params["end_time"] = end_time

        where_sql = " AND ".join(where_clauses)
        count_sql = f"SELECT count() FROM {self._database}.spans FINAL WHERE {where_sql}"  # noqa: S608
        data_sql = f"""
            SELECT
                trace_id, span_id, parent_span_id, app_id, user_id, environment,
                identity_source, scope_name, scope_version, span_name, span_kind,
                status_code, status_message, start_time, end_time, duration_ms,
                gen_ai_provider_name, gen_ai_operation_name, gen_ai_request_model,
                gen_ai_response_model, gen_ai_input_tokens, gen_ai_output_tokens,
                gen_ai_total_tokens, gen_ai_finish_reason, cost_status,
                input_cost_usd, output_cost_usd, total_cost_usd, pricing_version,
                collector_tail_policy, app_sampling_reason, content_captured,
                prompt_redacted, completion_redacted, pii_detected, pii_entity_types,
                pii_score, attributes, ingested_at
            FROM {self._database}.spans FINAL
            WHERE {where_sql}
            ORDER BY start_time DESC
            LIMIT {{limit:UInt32}} OFFSET {{offset:UInt32}}
        """  # noqa: S608
        client = self._get_client()
        try:
            total = int(client.query(count_sql, parameters=params).result_rows[0][0])
            result = client.query(data_sql, parameters=params)
            items = [
                self._serialize_span_row(list(result.column_names), r) for r in result.result_rows
            ]
            return items, total
        finally:
            client.close()

    def get_trace_detail(
        self,
        *,
        app_id: str,
        trace_id: str,
        user_id: str | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        where_clauses = ["app_id = {app_id:String}", "trace_id = {trace_id:String}"]
        params: dict[str, Any] = {"app_id": app_id, "trace_id": trace_id}
        if user_id:
            where_clauses.append("user_id = {user_id:String}")
            params["user_id"] = user_id
        where_sql = " AND ".join(where_clauses)

        span_sql = f"""
            SELECT
                trace_id, span_id, parent_span_id, app_id, user_id, environment,
                identity_source, scope_name, scope_version, span_name, span_kind,
                status_code, status_message, start_time, end_time, duration_ms,
                gen_ai_provider_name, gen_ai_operation_name, gen_ai_request_model,
                gen_ai_response_model, gen_ai_input_tokens, gen_ai_output_tokens,
                gen_ai_total_tokens, gen_ai_finish_reason, cost_status,
                input_cost_usd, output_cost_usd, total_cost_usd, pricing_version,
                collector_tail_policy, app_sampling_reason, content_captured,
                prompt_redacted, completion_redacted, pii_detected, pii_entity_types,
                pii_score, attributes, ingested_at
            FROM {self._database}.spans FINAL
            WHERE {where_sql}
            ORDER BY start_time ASC, ingested_at DESC
        """  # noqa: S608
        eval_sql = f"""
            SELECT
                eval_span_id, trace_id, parent_span_id, app_id, user_id,
                framework, metric_name, evaluator_version, eval_status,
                score, passed, category, threshold, reason_redacted,
                judge_model, judge_cost_usd, duration_ms, metadata,
                created_at, updated_at
            FROM {self._database}.eval_spans FINAL
            WHERE {where_sql}
            ORDER BY created_at ASC, metric_name ASC
        """  # noqa: S608
        client = self._get_client()
        try:
            res_spans = client.query(span_sql, parameters=params)
            # Deduplication guaranteed directly by ClickHouse ReplacingMergeTree(ingested_at) FINAL.
            spans = [
                self._serialize_span_row(list(res_spans.column_names), row)
                for row in res_spans.result_rows
            ]

            res_evals = client.query(eval_sql, parameters=params)
            evals = [
                self._serialize_eval_row(list(res_evals.column_names), row)
                for row in res_evals.result_rows
            ]
            return spans, evals
        finally:
            client.close()

    def _serialize_eval_row(self, cols: list[str], row: tuple[Any, ...]) -> dict[str, Any]:
        ev = dict(zip(cols, row, strict=True))
        if isinstance(ev.get("created_at"), datetime):
            ev["created_at"] = ev["created_at"].isoformat()
        if isinstance(ev.get("updated_at"), datetime):
            ev["updated_at"] = ev["updated_at"].isoformat()
        ev["passed"] = bool(ev["passed"]) if ev.get("passed") is not None else None
        return ev

    def query_evals(
        self,
        *,
        app_id: str,
        user_id: str | None = None,
        framework: str | None = None,
        metric_name: str | None = None,
        eval_status: str | None = None,
        trace_id: str | None = None,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[dict[str, Any]], int]:
        where_clauses = ["app_id = {app_id:String}"]
        params: dict[str, Any] = {"app_id": app_id, "limit": limit, "offset": offset}
        if user_id:
            where_clauses.append("user_id = {user_id:String}")
            params["user_id"] = user_id
        if framework:
            where_clauses.append("framework = {framework:String}")
            params["framework"] = framework
        if metric_name:
            where_clauses.append("metric_name = {metric_name:String}")
            params["metric_name"] = metric_name
        if eval_status:
            where_clauses.append("eval_status = {eval_status:String}")
            params["eval_status"] = eval_status
        if trace_id:
            where_clauses.append("trace_id = {trace_id:String}")
            params["trace_id"] = trace_id
        if start_time:
            where_clauses.append("created_at >= {start_time:DateTime64(3, 'UTC')}")
            params["start_time"] = start_time
        if end_time:
            where_clauses.append("created_at <= {end_time:DateTime64(3, 'UTC')}")
            params["end_time"] = end_time

        where_sql = " AND ".join(where_clauses)
        count_sql = f"SELECT count() FROM {self._database}.eval_spans FINAL WHERE {where_sql}"  # noqa: S608
        data_sql = f"""
            SELECT
                eval_span_id, trace_id, parent_span_id, app_id, user_id,
                framework, metric_name, evaluator_version, eval_status,
                score, passed, category, threshold, reason_redacted,
                judge_model, judge_cost_usd, duration_ms, metadata,
                created_at, updated_at
            FROM {self._database}.eval_spans FINAL
            WHERE {where_sql}
            ORDER BY created_at DESC, metric_name ASC
            LIMIT {{limit:UInt32}} OFFSET {{offset:UInt32}}
        """  # noqa: S608
        client = self._get_client()
        try:
            total = int(client.query(count_sql, parameters=params).result_rows[0][0])
            res = client.query(data_sql, parameters=params)
            items = [self._serialize_eval_row(list(res.column_names), r) for r in res.result_rows]
            return items, total
        finally:
            client.close()

    def query_costs(
        self,
        *,
        app_id: str,
        user_id: str | None = None,
        provider: str | None = None,
        model: str | None = None,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
    ) -> dict[str, Any]:
        where_clauses = ["app_id = {app_id:String}"]
        params: dict[str, Any] = {"app_id": app_id}
        if user_id:
            where_clauses.append("user_id = {user_id:String}")
            params["user_id"] = user_id
        if provider:
            where_clauses.append("gen_ai_provider_name = {provider:String}")
            params["provider"] = provider.lower()
        if model:
            where_clauses.append("gen_ai_request_model = {model:String}")
            params["model"] = model
        if start_time:
            where_clauses.append("start_time >= {start_time:DateTime64(9, 'UTC')}")
            params["start_time"] = start_time
        if end_time:
            where_clauses.append("start_time <= {end_time:DateTime64(9, 'UTC')}")
            params["end_time"] = end_time
        where_sql = " AND ".join(where_clauses)

        sql = f"""
            SELECT
                user_id,
                gen_ai_provider_name,
                gen_ai_request_model,
                count() AS span_count,
                countIf(cost_status = 'unknown') AS unknown_cost_spans,
                sum(toUInt64(gen_ai_input_tokens)) AS input_tokens,
                sum(toUInt64(gen_ai_output_tokens)) AS output_tokens,
                sumIf(total_cost_usd, cost_status = 'known') AS known_cost_usd
            FROM {self._database}.spans FINAL
            WHERE {where_sql}
            GROUP BY user_id, gen_ai_provider_name, gen_ai_request_model
            ORDER BY known_cost_usd DESC, span_count DESC
        """  # noqa: S608
        client = self._get_client()
        try:
            res = client.query(sql, parameters=params)
            groups: list[dict[str, Any]] = []
            total_known = 0.0
            total_unknown_spans = 0
            total_spans = 0
            total_in = 0
            total_out = 0
            for r in res.result_rows:
                span_count = int(r[3])
                unknown_cnt = int(r[4])
                in_tok = int(r[5])
                out_tok = int(r[6])
                known_cost = float(r[7])
                total_spans += span_count
                total_unknown_spans += unknown_cnt
                total_in += in_tok
                total_out += out_tok
                total_known += known_cost
                groups.append(
                    {
                        "user_id": r[0],
                        "provider": r[1],
                        "model": r[2],
                        "span_count": span_count,
                        "unknown_cost_spans": unknown_cnt,
                        "input_tokens": in_tok,
                        "output_tokens": out_tok,
                        "known_cost_usd": round(known_cost, 10),
                    }
                )
            return {
                "app_id": app_id,
                "total_known_cost_usd": round(total_known, 10),
                "unknown_cost_span_count": total_unknown_spans,
                "total_spans": total_spans,
                "total_input_tokens": total_in,
                "total_output_tokens": total_out,
                "groups": groups,
            }
        finally:
            client.close()
