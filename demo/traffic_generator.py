"""Deterministic synthetic LLM traffic generator for TraceLens demos and acceptance tests.

Populates multiple applications, users, providers (OpenAI, Anthropic, Google GenAI, vLLM),
nested LangChain/LlamaIndex workflows, varying latencies, known/unknown costs, and OK/ERROR
statuses through the real OpenTelemetry Collector.

NOTE: All data generated is 100% synthetic — NOT real provider traffic.
"""

from __future__ import annotations

import argparse
import os
import random
import time
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import httpx
import psycopg

from instrumentation import (
    AnthropicAdapter,
    GoogleGenAIAdapter,
    InstrumentationConfig,
    OpenAIAdapter,
    TraceLensLangChainCallback,
    TraceLensTelemetry,
    VLLMAdapter,
    user_context,
)
from services.api.repositories import generate_api_key


def load_env() -> dict[str, str]:
    values = dict(os.environ)
    env_file = Path(".env")
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                values.setdefault(k.strip(), v.strip())
    return values


def provision_demo_keys(pg_dsn: str, app_key: str) -> dict[str, str]:
    """Mint fresh scoped keys for an existing app (hashes stored only in PostgreSQL)."""
    ing_key, p_ing, h_ing = generate_api_key("ingest")
    read_key, p_read, h_read = generate_api_key("read")
    with psycopg.connect(pg_dsn) as conn, conn.cursor() as cur:
        cur.execute("SELECT id FROM applications WHERE app_key = %s", (app_key,))
        row = cur.fetchone()
        if row is None:
            raise RuntimeError(f"Application '{app_key}' not found in PostgreSQL")
        app_uuid = row[0]
        cur.execute(
            "INSERT INTO api_keys (app_id, key_prefix, key_hash, scope, label) "
            "VALUES (%s, %s, %s, 'ingest', 'demo-script-ingest')",
            (app_uuid, p_ing, h_ing),
        )
        cur.execute(
            "INSERT INTO api_keys (app_id, key_prefix, key_hash, scope, label) "
            "VALUES (%s, %s, %s, 'read', 'demo-script-read')",
            (app_uuid, p_read, h_read),
        )
        conn.commit()
    return {"ingest": ing_key, "read": read_key}


def _mock_openai(model: str, in_tok: int, out_tok: int, fail: bool) -> SimpleNamespace:
    def _create(**_kwargs):
        if fail:
            raise RuntimeError("Synthetic OpenAI rate-limit error")
        return SimpleNamespace(
            model=model,
            usage=SimpleNamespace(prompt_tokens=in_tok, completion_tokens=out_tok),
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(content="Synthetic support response grounded in docs."),
                )
            ],
        )

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=_create)))


def _mock_anthropic(model: str, in_tok: int, out_tok: int, fail: bool) -> SimpleNamespace:
    def _create(**_kwargs):
        if fail:
            raise RuntimeError("Synthetic Anthropic timeout error")
        return SimpleNamespace(
            model=model,
            stop_reason="end_turn",
            usage=SimpleNamespace(input_tokens=in_tok, output_tokens=out_tok),
            content=[SimpleNamespace(text="Synthetic Anthropic summary.")],
        )

    return SimpleNamespace(messages=SimpleNamespace(create=_create))


def _mock_google(model: str, in_tok: int, out_tok: int, fail: bool) -> SimpleNamespace:
    def _gen(**_kwargs):
        if fail:
            raise RuntimeError("Synthetic Google quota error")
        return SimpleNamespace(
            model_version=model,
            text="Synthetic Gemini answer.",
            usage_metadata=SimpleNamespace(
                prompt_token_count=in_tok, candidates_token_count=out_tok
            ),
            candidates=[SimpleNamespace(finish_reason="STOP")],
        )

    return SimpleNamespace(models=SimpleNamespace(generate_content=_gen))


def _mock_vllm(model: str, in_tok: int, out_tok: int) -> httpx.Client:
    def _handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": model,
                "usage": {"prompt_tokens": in_tok, "completion_tokens": out_tok},
                "choices": [{"finish_reason": "stop", "message": {"content": "Mock vLLM reply."}}],
            },
        )

    return httpx.Client(transport=httpx.MockTransport(_handler))


def generate_app_traffic(
    *,
    app_id: str,
    collector_url: str,
    count: int,
    seed: int,
    capture_content: bool = False,
) -> int:
    rng = random.Random(seed)  # noqa: S311 - deterministic synthetic demo traffic
    users = ["alice", "bob", "carol", "dave"]
    cfg = InstrumentationConfig(
        app_id=app_id,
        otlp_endpoint=collector_url,
        environment="demo",
        capture_content=capture_content,
        use_batch_processor=False,
    )
    sent = 0
    with TraceLensTelemetry(cfg) as telemetry:
        for idx in range(count):
            user = rng.choice(users)
            fail = idx % 5 == 4  # 20% errors (always kept by Collector tail_sampling)
            in_tok = rng.randint(80, 450)
            out_tok = rng.randint(30, 220)
            with user_context(user_id=user, session_id=f"sess-{idx % 6}"):
                choice = idx % 4
                if choice == 0:
                    lc = TraceLensLangChainCallback(telemetry, emit_framework_usage=False)
                    oai = OpenAIAdapter(
                        telemetry, client=_mock_openai("gpt-4o-mini", in_tok, out_tok, fail)
                    )
                    cid, lid = uuid4(), uuid4()
                    lc.on_chain_start({"name": "support_qa_chain"}, {"q": "demo"}, run_id=cid)
                    lc.on_llm_start(
                        {"name": "openai_chat"},
                        ["How do I check my invoice status?"],
                        run_id=lid,
                        parent_run_id=cid,
                        invocation_params={"model_name": "gpt-4o-mini"},
                    )
                    try:
                        oai.chat_completion(
                            model="gpt-4o-mini",
                            messages=[
                                {"role": "user", "content": "How do I check my invoice status?"}
                            ],
                        )
                        lc.on_llm_end(
                            SimpleNamespace(
                                llm_output={
                                    "model_name": "gpt-4o-mini",
                                    "token_usage": {
                                        "prompt_tokens": in_tok,
                                        "completion_tokens": out_tok,
                                    },
                                }
                            ),
                            run_id=lid,
                        )
                        lc.on_chain_end({"ok": True}, run_id=cid)
                    except RuntimeError as exc:
                        lc.on_llm_error(exc, run_id=lid)
                        lc.on_chain_error(exc, run_id=cid)
                    sent += 3
                elif choice == 1:
                    anth = AnthropicAdapter(
                        telemetry,
                        client=_mock_anthropic("claude-3-5-haiku", in_tok, out_tok, fail),
                    )
                    try:
                        anth.messages_create(
                            model="claude-3-5-haiku",
                            messages=[{"role": "user", "content": "Summarize billing policy."}],
                        )
                    except RuntimeError:
                        pass
                    sent += 1
                elif choice == 2:
                    goog = GoogleGenAIAdapter(
                        telemetry,
                        client=_mock_google("gemini-2.0-flash", in_tok, out_tok, fail),
                    )
                    try:
                        goog.generate_content(
                            model="gemini-2.0-flash", contents="Explain refund window."
                        )
                    except RuntimeError:
                        pass
                    sent += 1
                else:
                    vllm = VLLMAdapter(
                        telemetry,
                        base_url="http://mock-vllm.local/v1",
                        http_client=_mock_vllm("local-open-model", in_tok, out_tok),
                    )
                    vllm.chat_completion(
                        model="local-open-model",
                        messages=[{"role": "user", "content": "Status update check."}],
                    )
                    sent += 1
            time.sleep(0.05)
    return sent


def main() -> None:
    parser = argparse.ArgumentParser(description="TraceLens synthetic demo traffic generator")
    parser.add_argument("--count", type=int, default=16, help="Requests per demo app")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    parser.add_argument("--provision-keys", action="store_true", help="Mint scoped demo read keys")
    args = parser.parse_args()

    env = load_env()
    collector_url = f"http://127.0.0.1:{env.get('OTEL_COLLECTOR_HTTP_PORT', '4318')}/v1/traces"
    pg_dsn = (
        f"postgresql://{env['POSTGRES_USER']}:{env['POSTGRES_PASSWORD']}"
        f"@127.0.0.1:{env.get('POSTGRES_HOST_PORT', '5433')}/{env['POSTGRES_DB']}"
    )

    for app_key, offset in (("demo-support-bot", 0), ("demo-rag-assistant", 100)):
        spans = generate_app_traffic(
            app_id=app_key,
            collector_url=collector_url,
            count=args.count,
            seed=args.seed + offset,
        )
        print(f"Sent ~{spans} synthetic spans for {app_key} to {collector_url}")
        if args.provision_keys:
            keys = provision_demo_keys(pg_dsn, app_key)
            print(f"  Provisioned temporary READ key for {app_key}: {keys['read']}")


if __name__ == "__main__":
    main()
