"""Example: Google GenAI SDK instrumented with TraceLens.

Env vars:
  TRACELENS_APP_ID=demo-support-bot
  TRACELENS_OTLP_ENDPOINT=http://127.0.0.1:4318/v1/traces
  GOOGLE_API_KEY=<required only for live provider calls; omit for --mock>

Run:
  python -m instrumentation.examples.google_genai_example --mock
"""

from __future__ import annotations

import argparse
import os
from types import SimpleNamespace

from instrumentation import (
    GoogleGenAIAdapter,
    InstrumentationConfig,
    TraceLensTelemetry,
    user_context,
)


def _mock_google_client() -> SimpleNamespace:
    def _gen(**_kwargs):
        return SimpleNamespace(
            model_version="gemini-2.0-flash",
            text="Mock Google GenAI response.",
            usage_metadata=SimpleNamespace(prompt_token_count=30, candidates_token_count=15),
            candidates=[SimpleNamespace(finish_reason="STOP")],
        )

    return SimpleNamespace(models=SimpleNamespace(generate_content=_gen))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mock", action="store_true", help="Use mocked provider response")
    args = parser.parse_args()

    with TraceLensTelemetry(InstrumentationConfig()) as telemetry:
        if args.mock or not os.environ.get("GOOGLE_API_KEY"):
            client = _mock_google_client()
        else:
            from google import genai

            client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])

        adapter = GoogleGenAIAdapter(telemetry, client=client)
        with user_context(user_id="example-user"):
            resp = adapter.generate_content(
                model="gemini-2.0-flash",
                contents="List three observability signals.",
            )
        print("Google GenAI example completed:", resp.model_version)


if __name__ == "__main__":
    main()
