"""Example: Nested LangChain + OpenAI instrumentation without double counting tokens.

Hierarchy produced under a single trace_id:
  rag_qa_chain (framework span, no gen_ai.usage.* tokens)
    -> langchain.llm gpt-4o-mini (framework span, usage suppressed for dedup)
         -> chat gpt-4o-mini (provider span, canonical source of tokens & cost)

Run:
  python -m instrumentation.examples.nested_langchain_openai
"""

from __future__ import annotations

from types import SimpleNamespace
from uuid import uuid4

from instrumentation import (
    InstrumentationConfig,
    OpenAIAdapter,
    TraceLensLangChainCallback,
    TraceLensTelemetry,
    user_context,
)


def _mock_openai_client() -> SimpleNamespace:
    def _create(**_kwargs):
        return SimpleNamespace(
            model="gpt-4o-mini",
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=40),
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(content="TraceLens avoids token double-counting."),
                )
            ],
        )

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=_create)))


def main() -> None:
    cfg = InstrumentationConfig(app_id="demo-rag-assistant")
    with TraceLensTelemetry(cfg) as telemetry:
        lc = TraceLensLangChainCallback(telemetry, emit_framework_usage=False)
        oai = OpenAIAdapter(telemetry, client=_mock_openai_client())

        chain_id = uuid4()
        llm_id = uuid4()
        with user_context(user_id="nested-demo-user"):
            lc.on_chain_start({"name": "rag_qa_chain"}, {"q": "demo"}, run_id=chain_id)
            lc.on_llm_start(
                {"name": "openai_chat"},
                ["Explain TraceLens."],
                run_id=llm_id,
                parent_run_id=chain_id,
                invocation_params={"model_name": "gpt-4o-mini"},
            )
            resp = oai.chat_completion(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": "Explain TraceLens."}],
            )
            lc.on_llm_end(
                SimpleNamespace(
                    llm_output={
                        "model_name": "gpt-4o-mini",
                        "token_usage": {"prompt_tokens": 100, "completion_tokens": 40},
                    }
                ),
                run_id=llm_id,
            )
            lc.on_chain_end({"answer": resp.choices[0].message.content}, run_id=chain_id)
        print("Nested LangChain + OpenAI example completed.")


if __name__ == "__main__":
    main()
