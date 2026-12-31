"""Example: OpenAI SDK instrumented with TraceLens.

Env vars:
  TRACELENS_APP_ID=demo-support-bot
  TRACELENS_OTLP_ENDPOINT=http://127.0.0.1:4318/v1/traces
  TRACELENS_API_KEY=<optional ingest key for direct API mode>
  OPENAI_API_KEY=<required only for live provider calls; omit for --mock>

Run:
  python -m instrumentation.examples.openai_example --mock
"""

from __future__ import annotations

import argparse
import os
from types import SimpleNamespace

from instrumentation import InstrumentationConfig, OpenAIAdapter, TraceLensTelemetry, user_context


def _mock_openai_client() -> SimpleNamespace:
    def _create(**_kwargs):
        return SimpleNamespace(
            model="gpt-4o-mini",
            usage=SimpleNamespace(prompt_tokens=42, completion_tokens=18),
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(content="Mock OpenAI response."),
                )
            ],
        )

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=_create)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mock", action="store_true", help="Use mocked provider response")
    args = parser.parse_args()

    cfg = InstrumentationConfig()
    with TraceLensTelemetry(cfg) as telemetry:
        if args.mock or not os.environ.get("OPENAI_API_KEY"):
            client = _mock_openai_client()
        else:
            from openai import OpenAI

            client = OpenAI()

        adapter = OpenAIAdapter(telemetry, client=client)
        with user_context(user_id="example-user"):
            resp = adapter.chat_completion(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": "Say hello to TraceLens."}],
            )
        print("OpenAI example completed:", resp.model)


if __name__ == "__main__":
    main()
