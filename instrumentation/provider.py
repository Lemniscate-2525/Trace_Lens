"""Centralized OpenTelemetry TracerProvider lifecycle management for TraceLens."""

from __future__ import annotations

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    SimpleSpanProcessor,
    SpanExporter,
)

from instrumentation.config import InstrumentationConfig


class TraceLensTelemetry:
    """Manages an OpenTelemetry TracerProvider configured for TraceLens.

    Supports both global registration (`set_global=True`) and isolated per-instance
    providers (ideal for unit/contract testing without global state collisions).
    """

    def __init__(
        self,
        config: InstrumentationConfig,
        *,
        exporter: SpanExporter | None = None,
        set_global: bool = False,
    ) -> None:
        self.config = config
        self._shutdown = False

        if not config.enabled:
            self.provider: TracerProvider | None = None
            self.tracer: trace.Tracer = trace.NoOpTracer()
            return

        resource = Resource.create(
            {
                "tracelens.app_id": config.app_id,
                "service.name": config.resolved_service_name,
                "deployment.environment.name": config.environment,
            }
        )
        self.provider = TracerProvider(resource=resource)

        resolved_exporter = exporter or OTLPSpanExporter(
            endpoint=config.otlp_endpoint,
            headers=config.exporter_headers(),
            timeout=max(1, config.export_timeout_ms // 1000),
        )
        if config.use_batch_processor and exporter is None:
            processor = BatchSpanProcessor(resolved_exporter)
        else:
            processor = SimpleSpanProcessor(resolved_exporter)

        self.provider.add_span_processor(processor)

        if set_global:
            trace.set_tracer_provider(self.provider)

        self.tracer = self.provider.get_tracer("tracelens.instrumentation", "0.3.0")

    def force_flush(self, timeout_millis: int = 5000) -> bool:
        if self.provider is None or self._shutdown:
            return True
        return self.provider.force_flush(timeout_millis=timeout_millis)

    def shutdown(self) -> None:
        if self.provider is None or self._shutdown:
            return
        self._shutdown = True
        self.provider.shutdown()

    def __enter__(self) -> TraceLensTelemetry:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:  # noqa: ANN001
        self.force_flush()
        self.shutdown()
