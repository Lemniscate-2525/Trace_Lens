"""Lightweight local mock Slack incoming webhook receiver (Python stdlib only).

Accepts Alertmanager `slack_configs` webhook POST payloads, stores a bounded ring buffer
for verification tests, and exposes Prometheus metrics without logging sensitive content.
"""

from __future__ import annotations

import json
import os
import threading
from collections import deque
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

MAX_BODY_BYTES = 65_536
MAX_MESSAGES = 200

_lock = threading.Lock()
_messages: deque[dict[str, Any]] = deque(maxlen=MAX_MESSAGES)
_received_total = 0


class MockSlackHandler(BaseHTTPRequestHandler):
    """HTTP handler compatible with Slack incoming webhook responses."""

    server_version = "TraceLensMockSlack/0.1"

    def log_message(self, fmt: str, *args: Any) -> None:
        # Suppress verbose per-request stdout noise; log explicit structured events only.
        return

    def _send_json(self, status: int, payload: Any) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_text(self, status: int, text: str, content_type: str = "text/plain") -> None:
        body = text.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/health":
            self._send_json(200, {"status": "ok", "messages_stored": len(_messages)})
            return

        if self.path == "/messages":
            with _lock:
                items = list(_messages)
            self._send_json(200, {"count": len(items), "messages": items})
            return

        if self.path == "/metrics":
            with _lock:
                total = _received_total
                buffered = len(_messages)
            metrics = (
                "# HELP mock_slack_messages_received_total Total webhook messages received.\n"
                "# TYPE mock_slack_messages_received_total counter\n"
                f"mock_slack_messages_received_total {total}\n"
                "# HELP mock_slack_messages_buffered Current buffered webhook messages.\n"
                "# TYPE mock_slack_messages_buffered gauge\n"
                f"mock_slack_messages_buffered {buffered}\n"
            )
            self._send_text(200, metrics, content_type="text/plain; version=0.0.4")
            return

        self._send_json(404, {"error": "not_found"})

    def do_DELETE(self) -> None:  # noqa: N802
        if self.path == "/messages":
            with _lock:
                _messages.clear()
            self._send_json(200, {"status": "cleared"})
            return
        self._send_json(404, {"error": "not_found"})

    def do_POST(self) -> None:  # noqa: N802
        global _received_total
        if self.path != "/slack/webhook":
            self._send_json(404, {"error": "not_found"})
            return

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json(400, {"error": "invalid_content_length"})
            return

        if content_length <= 0 or content_length > MAX_BODY_BYTES:
            self._send_json(413, {"error": "payload_size_out_of_bounds"})
            return

        raw_body = self.rfile.read(content_length)
        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_json(400, {"error": "invalid_json"})
            return

        if not isinstance(payload, dict):
            self._send_json(400, {"error": "payload_must_be_object"})
            return

        record = {
            "received_at": datetime.now(timezone.utc).isoformat(),
            "channel": payload.get("channel", ""),
            "username": payload.get("username", ""),
            "text": payload.get("text", ""),
            "attachments": payload.get("attachments", []),
        }
        with _lock:
            _messages.append(record)
            _received_total += 1
            count = _received_total

        print(
            json.dumps(
                {
                    "event": "mock_slack_webhook_received",
                    "count": count,
                    "channel": record["channel"],
                    "received_at": record["received_at"],
                }
            ),
            flush=True,
        )
        # Match Slack incoming webhook success contract.
        self._send_text(200, "ok")


def main() -> None:
    port = int(os.environ.get("MOCK_SLACK_PORT", "9094"))
    server = ThreadingHTTPServer(("0.0.0.0", port), MockSlackHandler)
    print(f"TraceLens mock Slack receiver listening on 0.0.0.0:{port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
