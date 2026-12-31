"""Example: LangChain workflow callback handler instrumented with TraceLens.

Env vars:
  TRACELENS_APP_ID=demo-rag-assistant
  TRACELENS_OTLP_ENDPOINT=http://127.0.0.1:4318/v1/traces

Run:
  python -m instrumentation.examples.langchain_example
"""

from __future__ import annotations

from types import SimpleNamespace
from uuid import uuid4

from instrumentation import (
    InstrumentationConfig,
    TraceLensLangChainCallback,
    TraceLensTelemetry,
    user_context,
)


def main() -> None:
    with TraceLensTelemetry(InstrumentationConfig(app_id="demo-rag-assistant")) as telemetry:
        callback = TraceLensLangChainCallback(telemetry, emit_framework_usage=True)
        chain_run = uuid4()
        llm_run = uuid4()
        with user_context(user_id="example-user"):
            callback.on_chain_start(
                {"name": "qa_chain"},
                {"question": "What is TraceLens?"},
                run_id=chain_run,
            )
            callback.on_llm_start(
                {"name": "chat_model"},
                ["What is TraceLens?"],
                run_id=llm_run,
                parent_run_id=chain_run,
                invocation_params={"model_name": "gpt-4o-mini"},
            )
            callback.on_llm_end(
                SimpleNamespace(
                    llm_output={
                        "model_name": "gpt-4o-mini",
                        "token_usage": {"prompt_tokens": 20, "completion_tokens": 12},
                    }
                ),
                run_id=llm_run,
            )
            callback.on_chain_end({"answer": "Self-hosted LLM observability."}, run_id=chain_run)
        print("LangChain example completed.")


if __name__ == "__main__":
    main()
