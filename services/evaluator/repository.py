"""PostgreSQL job-queue and ClickHouse eval-span repositories for `services/evaluator`."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import clickhouse_connect
from clickhouse_connect.driver.client import Client as ClickHouseClient
from psycopg_pool import ConnectionPool

from common.logging import scrub_log_text
from services.evaluator.engines import EvaluationOutcome, deterministic_eval_span_id


@dataclass
class EvalJob:
    id: str
    app_id: str
    user_id: str
    trace_id: str
    span_id: str
    frameworks: list[str]
    priority: int
    trigger_reason: str
    attempts: int
    max_attempts: int


@dataclass
class SpanEvalInput:
    """Safe evaluation input snapshot fetched from `tracelens.spans FINAL`."""

    app_id: str
    user_id: str
    trace_id: str
    span_id: str
    content_captured: bool
    prompt_redacted: str | None
    completion_redacted: str | None
    retrieval_context: str | None
    pii_detected: bool
    pii_entity_types: list[str]
    pii_score: float


class EvaluatorPostgresRepo:
    """PostgreSQL `eval_jobs` queue using atomic `SELECT ... FOR UPDATE SKIP LOCKED`."""

    def __init__(self, dsn: str, *, max_pool_size: int = 8) -> None:
        self._pool = ConnectionPool(conninfo=dsn, min_size=1, max_size=max_pool_size, open=True)

    def close(self) -> None:
        self._pool.close()

    def ping(self) -> bool:
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute("SELECT 1")
            return cur.fetchone() == (1,)

    def claim_jobs(self, *, worker_id: str, limit: int = 1) -> list[EvalJob]:
        """Atomically claim up to `limit` queued jobs without double-claiming across workers."""
        sql = """
            WITH candidate AS (
                SELECT id
                FROM eval_jobs
                WHERE status = 'queued'
                  AND next_run_at <= NOW()
                ORDER BY priority ASC, next_run_at ASC, created_at ASC
                FOR UPDATE SKIP LOCKED
                LIMIT %s
            )
            UPDATE eval_jobs j
            SET status = 'running',
                attempts = j.attempts + 1,
                locked_by = %s,
                locked_at = NOW(),
                updated_at = NOW()
            FROM candidate c
            WHERE j.id = c.id
            RETURNING
                j.id::text, j.app_id, j.user_id, j.trace_id, j.span_id,
                j.frameworks, j.priority, j.trigger_reason, j.attempts, j.max_attempts
        """
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(sql, (limit, worker_id))
            rows = cur.fetchall()
            conn.commit()
        return [
            EvalJob(
                id=r[0],
                app_id=r[1],
                user_id=r[2],
                trace_id=r[3],
                span_id=r[4],
                frameworks=list(r[5]),
                priority=int(r[6]),
                trigger_reason=r[7],
                attempts=int(r[8]),
                max_attempts=int(r[9]),
            )
            for r in rows
        ]

    def mark_done(self, job_id: str) -> None:
        sql = """
            UPDATE eval_jobs
            SET status = 'done',
                locked_by = NULL,
                locked_at = NULL,
                skip_reason = '',
                last_error = '',
                completed_at = NOW(),
                updated_at = NOW()
            WHERE id = %s
        """
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(sql, (job_id,))
            conn.commit()

    def mark_skipped(self, job_id: str, reason: str) -> None:
        sql = """
            UPDATE eval_jobs
            SET status = 'skipped',
                locked_by = NULL,
                locked_at = NULL,
                skip_reason = %s,
                last_error = '',
                completed_at = NOW(),
                updated_at = NOW()
            WHERE id = %s
        """
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(sql, (reason[:128], job_id))
            conn.commit()

    def mark_failure(
        self,
        *,
        job_id: str,
        attempts: int,
        max_attempts: int,
        error: str,
        backoff_base_seconds: float,
    ) -> str:
        """Schedule exponential-backoff retry or transition to `dead_letter` when exhausted."""
        safe_error = scrub_log_text(error)[:512]
        if attempts >= max_attempts:
            new_status = "dead_letter"
            sql = """
                UPDATE eval_jobs
                SET status = 'dead_letter',
                    locked_by = NULL,
                    locked_at = NULL,
                    last_error = %s,
                    completed_at = NOW(),
                    updated_at = NOW()
                WHERE id = %s
            """
            params: tuple[Any, ...] = (safe_error, job_id)
        else:
            new_status = "queued"
            delay_seconds = backoff_base_seconds * (2 ** max(0, attempts - 1))
            next_run = datetime.now(UTC) + timedelta(seconds=delay_seconds)
            sql = """
                UPDATE eval_jobs
                SET status = 'queued',
                    locked_by = NULL,
                    locked_at = NULL,
                    last_error = %s,
                    next_run_at = %s,
                    updated_at = NOW()
                WHERE id = %s
            """
            params = (safe_error, next_run, job_id)

        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(sql, params)
            conn.commit()
        return new_status

    def count_queued_jobs(self) -> int:
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute("SELECT count(*) FROM eval_jobs WHERE status = 'queued'")
            return int(cur.fetchone()[0])


class EvaluatorClickHouseRepo:
    """ClickHouse span reader and idempotent `eval_spans` writer."""

    EVAL_COLUMNS = [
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

    def _get_client(self) -> ClickHouseClient:
        return clickhouse_connect.get_client(**self._client_kwargs)

    def ping(self) -> bool:
        client = self._get_client()
        try:
            return bool(client.ping())
        finally:
            client.close()

    def fetch_span_input(self, *, app_id: str, trace_id: str, span_id: str) -> SpanEvalInput | None:
        sql = f"""
            SELECT
                app_id,
                user_id,
                trace_id,
                span_id,
                content_captured,
                prompt_redacted,
                completion_redacted,
                pii_detected,
                pii_entity_types,
                pii_score,
                attributes
            FROM {self._database}.spans FINAL
            WHERE app_id = {{app_id:String}}
              AND trace_id = {{trace_id:String}}
              AND span_id = {{span_id:String}}
            LIMIT 1
        """  # noqa: S608
        client = self._get_client()
        try:
            res = client.query(
                sql,
                parameters={"app_id": app_id, "trace_id": trace_id, "span_id": span_id},
            )
            if not res.result_rows:
                return None
            r = res.result_rows[0]
            attrs: dict[str, str] = r[10] or {}
            # Only read retrieval context when content capture was explicitly enabled.
            ctx = (
                attrs.get("gen_ai.retrieval.context")
                or attrs.get("retrieval.context")
                or attrs.get("rag.context")
                if bool(r[4])
                else None
            )
            return SpanEvalInput(
                app_id=r[0],
                user_id=r[1],
                trace_id=r[2],
                span_id=r[3],
                content_captured=bool(r[4]),
                prompt_redacted=r[5] if bool(r[4]) else None,
                completion_redacted=r[6] if bool(r[4]) else None,
                retrieval_context=ctx,
                pii_detected=bool(r[7]),
                pii_entity_types=list(r[8] or []),
                pii_score=float(r[9] or 0.0),
            )
        finally:
            client.close()

    def write_eval_outcomes(
        self,
        *,
        app_id: str,
        user_id: str,
        trace_id: str,
        parent_span_id: str,
        outcomes: list[EvaluationOutcome],
    ) -> int:
        if not outcomes:
            return 0
        rows = [
            [
                deterministic_eval_span_id(
                    app_id=app_id,
                    trace_id=trace_id,
                    parent_span_id=parent_span_id,
                    framework=o.framework,
                    metric_name=o.metric_name,
                ),
                trace_id,
                parent_span_id,
                app_id,
                user_id,
                o.framework,
                o.metric_name,
                o.evaluator_version,
                o.eval_status,
                o.score,
                (1 if o.passed else 0) if o.passed is not None else None,
                o.category,
                o.threshold,
                scrub_log_text(o.reason_redacted)[:512],
                o.judge_model,
                o.judge_cost_usd,
                o.duration_ms,
                {k: scrub_log_text(str(v))[:256] for k, v in o.metadata.items()},
            ]
            for o in outcomes
        ]
        client = self._get_client()
        try:
            client.insert(
                table=f"{self._database}.eval_spans",
                data=rows,
                column_names=self.EVAL_COLUMNS,
            )
            return len(rows)
        finally:
            client.close()
