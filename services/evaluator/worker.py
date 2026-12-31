"""Asynchronous evaluation worker polling PostgreSQL `eval_jobs` -> ClickHouse `eval_spans`."""

from __future__ import annotations

import logging
import signal
import threading
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from common.logging import configure_logging, log_event
from services.evaluator.config import EvaluatorConfig
from services.evaluator.engines import (
    EvaluationOutcome,
    evaluate_answer_relevance,
    evaluate_faithfulness,
    evaluate_pii_leakage,
    evaluate_toxicity,
)
from services.evaluator.frameworks import run_optional_deepeval, run_optional_ragas
from services.evaluator.metrics import (
    EVAL_DURATION,
    EVAL_JOBS_CLAIMED,
    EVAL_JOBS_COMPLETED,
    EVAL_JOBS_FAILED,
    EVAL_JOBS_QUEUED,
    EVAL_JOBS_RETRIES,
    EVAL_JOBS_SKIPPED,
    EVAL_SCORE,
)
from services.evaluator.repository import (
    EvalJob,
    EvaluatorClickHouseRepo,
    EvaluatorPostgresRepo,
)

logger = logging.getLogger("tracelens.evaluator")


class _MetricsHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:  # noqa: ANN002
        return

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/health":
            body = b'{"status":"ok"}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path == "/metrics":
            body = generate_latest()
            self.send_response(200)
            self.send_header("Content-Type", CONTENT_TYPE_LATEST)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.end_headers()


class EvaluationWorker:
    """Thread-pooled worker claiming PostgreSQL jobs with `FOR UPDATE SKIP LOCKED`."""

    def __init__(
        self,
        config: EvaluatorConfig,
        pg_repo: EvaluatorPostgresRepo | None = None,
        ch_repo: EvaluatorClickHouseRepo | None = None,
    ) -> None:
        self.config = config
        self.pg = pg_repo or EvaluatorPostgresRepo(
            config.postgres_dsn, max_pool_size=max(4, config.concurrency + 2)
        )
        self.ch = ch_repo or EvaluatorClickHouseRepo(
            host=config.clickhouse_host,
            port=config.clickhouse_port,
            database=config.clickhouse_db,
            user=config.clickhouse_user,
            password=config.clickhouse_password,
        )
        self._stop_event = threading.Event()
        self._metrics_server: ThreadingHTTPServer | None = None

    def start_metrics_server(self) -> None:
        server = ThreadingHTTPServer(
            (self.config.metrics_host, self.config.metrics_port), _MetricsHandler
        )
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self._metrics_server = server

    def stop(self) -> None:
        self._stop_event.set()
        if self._metrics_server is not None:
            self._metrics_server.shutdown()
            self._metrics_server = None

    def evaluate_job(self, job: EvalJob) -> str:
        """Process one claimed job and return terminal/next status."""
        EVAL_JOBS_CLAIMED.labels(app_id=job.app_id).inc()
        try:
            span_input = self.ch.fetch_span_input(
                app_id=job.app_id, trace_id=job.trace_id, span_id=job.span_id
            )
            if span_input is None:
                self.pg.mark_skipped(job.id, "span_not_found")
                EVAL_JOBS_SKIPPED.labels(app_id=job.app_id, reason="span_not_found").inc()
                return "skipped"

            outcomes: list[EvaluationOutcome] = []
            requested = set(job.frameworks or ["offline_rubric", "custom_pii"])

            if "offline_rubric" in requested:
                outcomes.append(
                    evaluate_faithfulness(
                        answer=span_input.completion_redacted,
                        context=span_input.retrieval_context,
                        threshold=self.config.faithfulness_threshold,
                    )
                )
                outcomes.append(
                    evaluate_answer_relevance(
                        query=span_input.prompt_redacted,
                        answer=span_input.completion_redacted,
                        threshold=self.config.relevance_threshold,
                    )
                )
                outcomes.append(
                    evaluate_toxicity(
                        answer=span_input.completion_redacted,
                        threshold=self.config.toxicity_threshold,
                    )
                )

            if "custom_pii" in requested:
                outcomes.append(
                    evaluate_pii_leakage(
                        answer=span_input.completion_redacted,
                        span_pii_detected=span_input.pii_detected,
                        span_pii_entity_types=span_input.pii_entity_types,
                        span_pii_score=span_input.pii_score,
                        content_captured=span_input.content_captured,
                        threshold=self.config.pii_threshold,
                    )
                )

            if "deepeval" in requested:
                outcomes.extend(
                    run_optional_deepeval(
                        cfg=self.config,
                        query=span_input.prompt_redacted,
                        answer=span_input.completion_redacted,
                        context=span_input.retrieval_context,
                    )
                )
            if "ragas" in requested:
                outcomes.extend(
                    run_optional_ragas(
                        cfg=self.config,
                        query=span_input.prompt_redacted,
                        answer=span_input.completion_redacted,
                        context=span_input.retrieval_context,
                    )
                )

            self.ch.write_eval_outcomes(
                app_id=job.app_id,
                user_id=job.user_id,
                trace_id=job.trace_id,
                parent_span_id=job.span_id,
                outcomes=outcomes,
            )

            for outcome in outcomes:
                EVAL_DURATION.labels(
                    framework=outcome.framework, metric_name=outcome.metric_name
                ).observe(outcome.duration_ms / 1000.0)
                if outcome.score is not None:
                    EVAL_SCORE.labels(
                        framework=outcome.framework, metric_name=outcome.metric_name
                    ).observe(outcome.score)

            all_skipped = bool(outcomes) and all(o.eval_status == "skipped" for o in outcomes)
            if all_skipped:
                reason = outcomes[0].metadata.get("skip_reason", "content_unavailable")
                self.pg.mark_skipped(job.id, reason)
                EVAL_JOBS_SKIPPED.labels(app_id=job.app_id, reason=reason).inc()
                return "skipped"

            self.pg.mark_done(job.id)
            EVAL_JOBS_COMPLETED.labels(app_id=job.app_id).inc()
            log_event(
                logger,
                logging.INFO,
                "eval_job_processed",
                app_id=job.app_id,
                outcomes=len(outcomes),
                status="done",
            )
            return "done"
        except Exception as exc:  # noqa: BLE001
            next_status = self.pg.mark_failure(
                job_id=job.id,
                attempts=job.attempts,
                max_attempts=job.max_attempts,
                error=str(exc),
                backoff_base_seconds=self.config.backoff_base_seconds,
            )
            terminal = "true" if next_status == "dead_letter" else "false"
            EVAL_JOBS_FAILED.labels(app_id=job.app_id, terminal=terminal).inc()
            if next_status == "queued":
                EVAL_JOBS_RETRIES.labels(app_id=job.app_id).inc()
            log_event(
                logger,
                logging.ERROR,
                "eval_job_failed",
                app_id=job.app_id,
                attempt=job.attempts,
                next_status=next_status,
                error=str(exc),
            )
            return next_status

    def run_once(self, *, max_jobs: int | None = None) -> int:
        """Claim and evaluate up to `max_jobs` (defaults to worker concurrency)."""
        batch = max_jobs or self.config.concurrency
        jobs = self.pg.claim_jobs(worker_id=self.config.worker_id, limit=batch)
        if not jobs:
            return 0
        with ThreadPoolExecutor(max_workers=min(self.config.concurrency, len(jobs))) as pool:
            list(pool.map(self.evaluate_job, jobs))
        return len(jobs)

    def run_forever(self) -> None:
        self.start_metrics_server()
        log_event(
            logger,
            logging.INFO,
            "evaluator_worker_started",
            worker_id=self.config.worker_id,
            concurrency=self.config.concurrency,
            eval_mode=self.config.eval_mode,
        )
        while not self._stop_event.is_set():
            try:
                EVAL_JOBS_QUEUED.set(self.pg.count_queued_jobs())
                processed = self.run_once()
                if processed == 0:
                    self._stop_event.wait(self.config.poll_interval_seconds)
            except Exception as exc:  # noqa: BLE001
                log_event(logger, logging.ERROR, "evaluator_loop_error", error=str(exc))
                self._stop_event.wait(self.config.poll_interval_seconds)
        log_event(logger, logging.INFO, "evaluator_worker_stopped", worker_id=self.config.worker_id)


def main() -> None:
    cfg = EvaluatorConfig()
    configure_logging(cfg.log_level)
    worker = EvaluationWorker(cfg)

    def _handle_signal(signum, _frame) -> None:  # noqa: ANN001
        log_event(logger, logging.INFO, "evaluator_shutdown_signal", signal=signum)
        worker.stop()

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)
    try:
        worker.run_forever()
    finally:
        worker.pg.close()


if __name__ == "__main__":
    main()
