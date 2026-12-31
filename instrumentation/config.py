"""Configuration for TraceLens SDK instrumentation."""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class InstrumentationConfig:
    """Runtime configuration for exporting OpenTelemetry GenAI spans to TraceLens.

    Content capture (`capture_content`) is strictly DISABLED by default.
    API keys are read from environment variables and never logged or attached as span attributes.
    """

    app_id: str = field(
        default_factory=lambda: os.environ.get("TRACELENS_APP_ID", "demo-support-bot")
    )
    service_name: str | None = field(
        default_factory=lambda: os.environ.get("OTEL_SERVICE_NAME") or None
    )
    environment: str = field(default_factory=lambda: os.environ.get("TRACELENS_ENV", "development"))
    otlp_endpoint: str = field(
        default_factory=lambda: os.environ.get(
            "TRACELENS_OTLP_ENDPOINT", "http://127.0.0.1:4318/v1/traces"
        )
    )
    api_key: str | None = field(default_factory=lambda: os.environ.get("TRACELENS_API_KEY") or None)
    enabled: bool = field(
        default_factory=lambda: _env_bool("TRACELENS_INSTRUMENTATION_ENABLED", True)
    )
    capture_content: bool = field(
        default_factory=lambda: _env_bool("TRACELENS_CAPTURE_RAW_CONTENT", False)
    )
    use_batch_processor: bool = field(
        default_factory=lambda: _env_bool("TRACELENS_USE_BATCH_PROCESSOR", True)
    )
    export_timeout_ms: int = 5000
    vllm_base_url: str = field(
        default_factory=lambda: os.environ.get("VLLM_BASE_URL", "http://127.0.0.1:8001/v1")
    )

    @property
    def resolved_service_name(self) -> str:
        return self.service_name or self.app_id

    def exporter_headers(self) -> dict[str, str]:
        """Return HTTP headers sent to the OTel Collector or TraceLens API."""
        headers = {"X-TraceLens-App-Id": self.app_id}
        if self.api_key:
            headers["X-API-Key"] = self.api_key
        return headers
