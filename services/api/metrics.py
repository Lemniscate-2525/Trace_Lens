"""Prometheus metrics for TraceLens ingestion and query API.

All labels are strictly low-cardinality (never raw trace IDs, user IDs, or prompts).
"""

from __future__ import annotations

from prometheus_client import Counter, Histogram

SPANS_RECEIVED = Counter(
    "tracelens_spans_received_total",
    "Total OTLP spans received by the ingestion endpoint.",
    labelnames=("app_id",),
)

SPANS_PERSISTED = Counter(
    "tracelens_spans_persisted_total",
    "Total normalized spans persisted to ClickHouse.",
    labelnames=("app_id", "status_code"),
)

SPANS_DROPPED = Counter(
    "tracelens_spans_dropped_total",
    "Total spans dropped prior to persistence.",
    labelnames=("reason",),
)

INGESTION_ERRORS = Counter(
    "tracelens_ingestion_errors_total",
    "Total ingestion request or persistence errors.",
    labelnames=("stage", "reason"),
)

INGESTION_LATENCY = Histogram(
    "tracelens_ingestion_latency_seconds",
    "End-to-end latency of POST /v1/traces ingestion requests.",
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
)

PII_DETECTED = Counter(
    "tracelens_pii_detected_total",
    "Total spans where PII/secret indicators were detected prior to persistence.",
    labelnames=("app_id", "entity_type"),
)

EVAL_JOBS_ENQUEUED = Counter(
    "tracelens_eval_jobs_enqueued_total",
    "Total evaluation jobs newly enqueued into PostgreSQL eval_jobs.",
    labelnames=("app_id", "trigger_reason"),
)
