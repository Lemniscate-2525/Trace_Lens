"""Example: LlamaIndex RAG callback lifecycle instrumented with TraceLens.

Env vars:
  TRACELENS_APP_ID=demo-rag-assistant
  TRACELENS_OTLP_ENDPOINT=http://127.0.0.1:4318/v1/traces

Run:
  python -m instrumentation.examples.llamaindex_example
"""

from __future__ import annotations

from instrumentation import (
    InstrumentationConfig,
    TraceLensLlamaIndexHandler,
    TraceLensTelemetry,
    user_context,
)


def main() -> None:
    with TraceLensTelemetry(InstrumentationConfig(app_id="demo-rag-assistant")) as telemetry:
        handler = TraceLensLlamaIndexHandler(telemetry, emit_framework_usage=True)
        with user_context(user_id="example-user"):
            handler.on_event_start("QUERY", event_id="q1")
            handler.on_event_start("RETRIEVE", event_id="r1", parent_id="q1")
            handler.on_event_end("RETRIEVE", payload={"nodes": 3}, event_id="r1")
            handler.on_event_start(
                "LLM", payload={"model_name": "gpt-4o-mini"}, event_id="l1", parent_id="q1"
            )
            handler.on_event_end(
                "LLM",
                payload={
                    "model_name": "gpt-4o-mini",
                    "prompt_tokens": 45,
                    "completion_tokens": 15,
                },
                event_id="l1",
            )
            handler.on_event_end("QUERY", event_id="q1")
        print("LlamaIndex example completed.")


if __name__ == "__main__":
    main()
