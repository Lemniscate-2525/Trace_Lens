"""Prometheus metrics for the TraceLens evaluation worker (strictly low-cardinality)."""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

EVAL_JOBS_CLAIMED = Counter(
    "tracelens_eval_jobs_claimed_total",
    "Total evaluation jobs claimed from PostgreSQL.",
    labelnames=("app_id",),
)

EVAL_JOBS_COMPLETED = Counter(
    "tracelens_eval_jobs_completed_total",
    "Total evaluation jobs completed successfully.",
    labelnames=("app_id",),
)

EVAL_JOBS_SKIPPED = Counter(
    "tracelens_eval_jobs_skipped_total",
    "Total evaluation jobs skipped due to missing inputs or disabled judge mode.",
    labelnames=("app_id", "reason"),
)

EVAL_JOBS_FAILED = Counter(
    "tracelens_eval_jobs_failed_total",
    "Total evaluation job execution failures (including dead-letter transitions).",
    labelnames=("app_id", "terminal"),
)

EVAL_JOBS_RETRIES = Counter(
    "tracelens_eval_jobs_retries_total",
    "Total evaluation job retries scheduled with exponential backoff.",
    labelnames=("app_id",),
)

EVAL_JOBS_QUEUED = Gauge(
    "tracelens_eval_jobs_queued",
    "Current count of queued evaluation jobs in PostgreSQL.",
)

EVAL_DURATION = Histogram(
    "tracelens_eval_duration_seconds",
    "Execution duration of individual evaluators.",
    labelnames=("framework", "metric_name"),
    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
)

EVAL_SCORE = Histogram(
    "tracelens_eval_score",
    "Distribution of numeric evaluation scores.",
    labelnames=("framework", "metric_name"),
    buckets=(0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
)
