"""Prometheus metrics for the TraceLens drift detection service (low-cardinality)."""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

DRIFT_CHECKS = Counter(
    "tracelens_drift_checks_total",
    "Total drift checks executed.",
    labelnames=("category", "status"),
)

DRIFT_CHECKS_SKIPPED = Counter(
    "tracelens_drift_checks_skipped_total",
    "Total drift checks skipped or marked insufficient data.",
    labelnames=("category", "reason"),
)

DRIFT_PSI = Gauge(
    "tracelens_drift_psi",
    "Latest PSI divergence score per application, category, and metric.",
    labelnames=("app_id", "category", "metric_name"),
)

DRIFT_ALERTS = Counter(
    "tracelens_drift_alerts_total",
    "Total drift alerts emitted at warning or critical severity.",
    labelnames=("severity", "category"),
)

DRIFT_BASELINE_SAMPLES = Gauge(
    "tracelens_drift_baseline_samples",
    "Sample count used to construct the active baseline.",
    labelnames=("app_id", "metric_name"),
)

DRIFT_MODEL_CHANGED = Gauge(
    "tracelens_drift_model_changed",
    "1 when model/pricing config changed relative to baseline, else 0.",
    labelnames=("app_id",),
)

DRIFT_DURATION = Histogram(
    "tracelens_drift_duration_seconds",
    "Duration of drift detection cycles.",
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 15.0, 30.0),
)
