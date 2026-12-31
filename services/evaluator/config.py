"""Configuration for the TraceLens asynchronous evaluation worker."""

from __future__ import annotations

import os
import socket
from dataclasses import dataclass, field


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class EvaluatorConfig:
    """Environment-driven settings for `services/evaluator`."""

    eval_mode: str = field(default_factory=lambda: os.environ.get("TRACELENS_EVAL_MODE", "offline"))
    enable_llm_judge: bool = field(
        default_factory=lambda: _env_bool("TRACELENS_ENABLE_LLM_JUDGE", False)
    )
    concurrency: int = field(
        default_factory=lambda: max(1, int(os.environ.get("TRACELENS_EVAL_CONCURRENCY", "2")))
    )
    poll_interval_seconds: float = field(
        default_factory=lambda: float(os.environ.get("TRACELENS_EVAL_POLL_INTERVAL_SECONDS", "2.0"))
    )
    backoff_base_seconds: float = field(
        default_factory=lambda: float(os.environ.get("TRACELENS_EVAL_BACKOFF_BASE_SECONDS", "5.0"))
    )
    max_attempts: int = field(
        default_factory=lambda: max(1, int(os.environ.get("TRACELENS_EVAL_MAX_ATTEMPTS", "3")))
    )
    metrics_host: str = field(
        default_factory=lambda: os.environ.get("EVALUATOR_METRICS_HOST", "127.0.0.1")
    )
    metrics_port: int = field(
        default_factory=lambda: int(os.environ.get("EVALUATOR_METRICS_PORT", "9101"))
    )
    worker_id: str = field(
        default_factory=lambda: os.environ.get(
            "TRACELENS_EVAL_WORKER_ID", f"evaluator-{socket.gethostname()}-{os.getpid()}"
        )
    )
    faithfulness_threshold: float = 0.5
    relevance_threshold: float = 0.35
    toxicity_threshold: float = 0.5
    pii_threshold: float = 0.0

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
