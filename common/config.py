"""Shared runtime configuration loaded strictly from environment variables."""

from __future__ import annotations

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings for TraceLens services."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    tracelens_env: str = "development"
    tracelens_log_level: str = "INFO"

    # ClickHouse
    clickhouse_host: str = "127.0.0.1"
    clickhouse_port: int = 8123
    clickhouse_db: str = "tracelens"
    clickhouse_user: str = "tracelens"
    clickhouse_password: str = ""

    # PostgreSQL
    postgres_host: str = "127.0.0.1"
    postgres_port: int = 5433
    postgres_db: str = "tracelens"
    postgres_user: str = "tracelens"
    postgres_password: str = ""

    # Collector -> FastAPI internal trust boundary token
    tracelens_collector_token: str = ""

    # Privacy & limits
    tracelens_capture_raw_content: bool = False
    tracelens_max_payload_bytes: int = Field(default=4_194_304, gt=0)
    tracelens_max_spans_per_request: int = Field(default=1000, gt=0)
    tracelens_max_extra_attributes: int = Field(default=32, gt=0)
    tracelens_max_attribute_value_len: int = Field(default=512, gt=0)
    tracelens_default_eval_sample_rate: float = Field(default=0.2, ge=0.0, le=1.0)
    tracelens_pricing_cache_ttl_seconds: int = Field(default=60, ge=1)

    @property
    def postgres_dsn(self) -> str:
        return (
            f"postgresql://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
