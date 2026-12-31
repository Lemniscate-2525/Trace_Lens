"""Example: Anthropic SDK instrumented with TraceLens.

Env vars:
  TRACELENS_APP_ID=demo-support-bot
  TRACELENS_OTLP_ENDPOINT=http://127.0.0.1:4318/v1/traces
  ANTHROPIC_API_KEY=<required only for live provider calls; omit for --mock>

Run:
  python -m instrumentation.examples.anthropic_example --mock
"""

from __future__ import annotations

import argparse
import os
from types import SimpleNamespace

from instrumentation import (
    AnthropicAdapter,
    InstrumentationConfig,
    TraceLensTelemetry,
    user_context,
)


def _mock_anthropic_client() -> SimpleNamespace:
    def _create(**_kwargs):
        return SimpleNamespace(
            model="claude-3-5-haiku",
            stop_reason="end_turn",
            usage=SimpleNamespace(input_tokens=36, output_tokens=24),
            content=[SimpleNamespace(text="Mock Anthropic response.")],
        )

    return SimpleNamespace(messages=SimpleNamespace(create=_create))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mock", action="store_true", help="Use mocked provider response")
    args = parser.parse_args()

    with TraceLensTelemetry(InstrumentationConfig()) as telemetry:
        if args.mock or not os.environ.get("ANTHROPIC_API_KEY"):
            client = _mock_anthropic_client()
        else:
            from anthropic import Anthropic

            client = Anthropic()

        adapter = AnthropicAdapter(telemetry, client=client)
        with user_context(user_id="example-user"):
            resp = adapter.messages_create(
                model="claude-3-5-haiku",
                messages=[{"role": "user", "content": "Summarize TraceLens."}],
            )
        print("Anthropic example completed:", resp.model)


if __name__ == "__main__":
    main()
