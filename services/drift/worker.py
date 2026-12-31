"""Standalone TraceLens drift detection worker daemon with /health and /metrics."""

from __future__ import annotations

import logging
import signal
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from common.logging import configure_logging, log_event
from services.drift.config import DriftConfig
from services.drift.detector import DriftDetector
from services.drift.repository import DriftClickHouseRepo, DriftPostgresRepo

logger = logging.getLogger("tracelens.drift")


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


class DriftWorker:
    def __init__(self, config: DriftConfig) -> None:
        self.config = config
        self.pg = DriftPostgresRepo(config.postgres_dsn)
        self.ch = DriftClickHouseRepo(
            host=config.clickhouse_host,
            port=config.clickhouse_port,
            database=config.clickhouse_db,
            user=config.clickhouse_user,
            password=config.clickhouse_password,
        )
        self.detector = DriftDetector(config, self.pg, self.ch)
        self._stop_event = threading.Event()
        self._metrics_server: ThreadingHTTPServer | None = None

    def start_metrics_server(self) -> None:
        server = ThreadingHTTPServer(
            (self.config.metrics_host, self.config.metrics_port), _MetricsHandler
        )
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self._metrics_server = server

    def stop(self) -> None:
        self._stop_event.set()
        if self._metrics_server is not None:
            self._metrics_server.shutdown()
            self._metrics_server = None

    def run_forever(self) -> None:
        self.start_metrics_server()
        log_event(
            logger,
            logging.INFO,
            "drift_worker_started",
            poll_interval_seconds=self.config.poll_interval_seconds,
            min_samples=self.config.min_samples,
            embeddings_enabled=self.config.enable_embeddings,
        )
        while not self._stop_event.is_set():
            try:
                count = self.detector.run_cycle()
                log_event(logger, logging.INFO, "drift_cycle_completed", apps_checked=count)
            except Exception as exc:  # noqa: BLE001
                log_event(logger, logging.ERROR, "drift_cycle_failed", error=str(exc))
            self._stop_event.wait(self.config.poll_interval_seconds)
        log_event(logger, logging.INFO, "drift_worker_stopped")


def main() -> None:
    cfg = DriftConfig()
    configure_logging(cfg.log_level)
    worker = DriftWorker(cfg)

    def _handle_signal(signum, _frame) -> None:  # noqa: ANN001
        log_event(logger, logging.INFO, "drift_shutdown_signal", signal=signum)
        worker.stop()

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)
    try:
        worker.run_forever()
    finally:
        worker.pg.close()


if __name__ == "__main__":
    main()
