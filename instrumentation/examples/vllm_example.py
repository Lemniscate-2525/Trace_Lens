"""Example: vLLM OpenAI-compatible inference server instrumented with TraceLens.

Env vars:
  TRACELENS_APP_ID=demo-support-bot
  TRACELENS_OTLP_ENDPOINT=http://127.0.0.1:4318/v1/traces
  VLLM_BASE_URL=http://127.0.0.1:8001/v1
  VLLM_API_KEY=<optional bearer key>

Run (uses httpx.MockTransport when --mock is passed; no GPU required):
  python -m instrumentation.examples.vllm_example --mock
"""

from __future__ import annotations

import argparse

import httpx

from instrumentation import InstrumentationConfig, TraceLensTelemetry, VLLMAdapter, user_context


def _mock_http_client() -> httpx.Client:
    def _handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "local-open-model",
                "usage": {"prompt_tokens": 28, "completion_tokens": 16},
                "choices": [
                    {"finish_reason": "stop", "message": {"content": "Mock vLLM response."}}
                ],
            },
        )

    return httpx.Client(transport=httpx.MockTransport(_handler))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mock", action="store_true", help="Use mocked HTTP transport")
    args = parser.parse_args()

    cfg = InstrumentationConfig()
    with TraceLensTelemetry(cfg) as telemetry:
        http_client = _mock_http_client() if args.mock else None
        adapter = VLLMAdapter(telemetry, http_client=http_client)
        with user_context(user_id="example-user"):
            resp = adapter.chat_completion(
                model="local-open-model",
                messages=[{"role": "user", "content": "Hello vLLM!"}],
            )
        print("vLLM example completed:", resp["model"])


if __name__ == "__main__":
    main()
