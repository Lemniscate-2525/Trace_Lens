"""Configuration for the TraceLens drift detection service (Phase 5)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class DriftConfig:
    """Environment-driven settings for `services/drift`."""

    metrics_host: str = field(
        default_factory=lambda: os.environ.get("DRIFT_METRICS_HOST", "127.0.0.1")
    )
    metrics_port: int = field(
        default_factory=lambda: int(os.environ.get("DRIFT_METRICS_PORT", "9102"))
    )
    poll_interval_seconds: float = field(
        default_factory=lambda: float(os.environ.get("TRACELENS_DRIFT_POLL_INTERVAL_SECONDS", "30"))
    )
    baseline_hours: int = field(
        default_factory=lambda: max(1, int(os.environ.get("TRACELENS_DRIFT_BASELINE_HOURS", "24")))
    )
    current_minutes: int = field(
        default_factory=lambda: max(1, int(os.environ.get("TRACELENS_DRIFT_CURRENT_MINUTES", "60")))
    )
    min_samples: int = field(
        default_factory=lambda: max(5, int(os.environ.get("TRACELENS_DRIFT_MIN_SAMPLES", "30")))
    )
    num_bins: int = field(
        default_factory=lambda: max(2, int(os.environ.get("TRACELENS_DRIFT_NUM_BINS", "10")))
    )
    num_clusters: int = field(
        default_factory=lambda: max(2, int(os.environ.get("TRACELENS_DRIFT_NUM_CLUSTERS", "5")))
    )
    psi_warning: float = field(
        default_factory=lambda: float(os.environ.get("TRACELENS_DRIFT_PSI_WARNING", "0.10"))
    )
    psi_critical: float = field(
        default_factory=lambda: float(os.environ.get("TRACELENS_DRIFT_PSI_CRITICAL", "0.25"))
    )
    embedding_model: str = field(
        default_factory=lambda: os.environ.get(
            "TRACELENS_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        )
    )
    enable_embeddings: bool = field(
        default_factory=lambda: _env_bool("TRACELENS_DRIFT_ENABLE_EMBEDDINGS", True)
    )

    # ClickHouse
    clickhouse_host: str = field(
        default_factory=lambda: os.environ.get("CLICKHOUSE_HOST", "127.0.0.1")
    )
    clickhouse_port: int = field(
        default_factory=lambda: int(os.environ.get("CLICKHOUSE_PORT", "8123"))
    )
    clickhouse_db: str = field(default_factory=lambda: os.environ.get("CLICKHOUSE_DB", "tracelens"))
    clickhouse_user: str = field(
        default_factory=lambda: os.environ.get("CLICKHOUSE_USER", "tracelens")
    )
    clickhouse_password: str = field(
        default_factory=lambda: os.environ.get("CLICKHOUSE_PASSWORD", "")
    )

    # PostgreSQL
    postgres_host: str = field(default_factory=lambda: os.environ.get("POSTGRES_HOST", "127.0.0.1"))
    postgres_port: int = field(default_factory=lambda: int(os.environ.get("POSTGRES_PORT", "5433")))
    postgres_db: str = field(default_factory=lambda: os.environ.get("POSTGRES_DB", "tracelens"))
    postgres_user: str = field(default_factory=lambda: os.environ.get("POSTGRES_USER", "tracelens"))
    postgres_password: str = field(default_factory=lambda: os.environ.get("POSTGRES_PASSWORD", ""))

    log_level: str = field(default_factory=lambda: os.environ.get("TRACELENS_LOG_LEVEL", "INFO"))

    @property
    def postgres_dsn(self) -> str:
        return (
            f"postgresql://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )
