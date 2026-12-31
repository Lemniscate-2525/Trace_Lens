"""Minimal local RAG demonstration instrumented with TraceLens (mocked generation).

Hierarchy produced under one trace_id:
  llamaindex.query (framework)
    -> llamaindex.retrieve (framework)
    -> llamaindex.llm (framework, token usage suppressed for dedup)
         -> chat gpt-4o-mini (provider, canonical source of tokens & cost)

NOTE: Generation is MOCKED locally (no paid OpenAI API call).
"""

from __future__ import annotations

import os
from types import SimpleNamespace

from instrumentation import (
    InstrumentationConfig,
    OpenAIAdapter,
    TraceLensLlamaIndexHandler,
    TraceLensTelemetry,
    user_context,
)

_LOCAL_CORPUS = [
    ("doc-1", "TraceLens stores normalized spans in ClickHouse using ReplacingMergeTree."),
    ("doc-2", "TraceLens evaluates jobs from PostgreSQL using FOR UPDATE SKIP LOCKED."),
    ("doc-3", "Raw prompt capture defaults to FALSE and PII is redacted before persistence."),
]


def _retrieve(query: str, top_k: int = 2) -> list[tuple[str, str]]:
    q_words = set(query.lower().split())
    scored = []
    for doc_id, text in _LOCAL_CORPUS:
        score = len(q_words & set(text.lower().split()))
        scored.append((score, doc_id, text))
    scored.sort(reverse=True)
    return [(doc_id, text) for _, doc_id, text in scored[:top_k]]


def _mock_openai_generate(prompt: str, context: str) -> SimpleNamespace:
    return SimpleNamespace(
        model="gpt-4o-mini",
        usage=SimpleNamespace(prompt_tokens=96, completion_tokens=38),
        choices=[
            SimpleNamespace(
                finish_reason="stop",
                message=SimpleNamespace(
                    content=(f"[MOCKED GENERATION] Based on retrieved context: {context[:140]}...")
                ),
            )
        ],
    )


def run_rag_demo(*, app_id: str = "demo-rag-assistant", collector_url: str | None = None) -> dict:
    endpoint = collector_url or os.environ.get(
        "TRACELENS_OTLP_ENDPOINT", "http://127.0.0.1:4318/v1/traces"
    )
    query = "How does TraceLens store spans and protect privacy?"
    cfg = InstrumentationConfig(
        app_id=app_id,
        otlp_endpoint=endpoint,
        environment="demo-rag",
        capture_content=False,
        use_batch_processor=False,
    )
    with TraceLensTelemetry(cfg) as telemetry:
        handler = TraceLensLlamaIndexHandler(telemetry, emit_framework_usage=False)
        oai = OpenAIAdapter(
            telemetry,
            client=SimpleNamespace(
                chat=SimpleNamespace(
                    completions=SimpleNamespace(
                        create=lambda **kw: _mock_openai_generate(
                            str(kw.get("messages")), str(kw.get("messages"))
                        )
                    )
                )
            ),
        )
        with user_context(user_id="rag-demo-user", session_id="rag-sess-1"):
            handler.on_event_start("QUERY", event_id="rag-q1")
            handler.on_event_start("RETRIEVE", event_id="rag-r1", parent_id="rag-q1")
            docs = _retrieve(query, top_k=2)
            context_text = " ".join(text for _, text in docs)
            handler.on_event_end("RETRIEVE", payload={"nodes": len(docs)}, event_id="rag-r1")

            handler.on_event_start(
                "LLM",
                payload={"model_name": "gpt-4o-mini"},
                event_id="rag-l1",
                parent_id="rag-q1",
            )
            resp = oai.chat_completion(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": context_text},
                    {"role": "user", "content": query},
                ],
            )
            handler.on_event_end(
                "LLM",
                payload={
                    "model_name": "gpt-4o-mini",
                    "prompt_tokens": 96,
                    "completion_tokens": 38,
                },
                event_id="rag-l1",
            )
            handler.on_event_end("QUERY", event_id="rag-q1")

    return {
        "mode": "mocked_generation",
        "retrieved_docs": [d[0] for d in docs],
        "answer_preview": resp.choices[0].message.content,
    }


if __name__ == "__main__":
    result = run_rag_demo()
    print("RAG demo completed:", result)
