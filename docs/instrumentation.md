# TraceLens SDK Instrumentation Guide (Phase 3)

## Overview

`instrumentation/` provides a centralized OpenTelemetry GenAI setup (`TraceLensTelemetry`) and six modular adapters covering major LLM SDKs and orchestration frameworks.

```text
Instrumented App -> TraceLens Adapter -> OpenTelemetry SDK -> OTLP/HTTP (:4318)
  -> OTel Collector -> FastAPI (/v1/traces) -> ClickHouse + PostgreSQL
```

## Shared Configuration (`InstrumentationConfig`)

| Environment Variable | Default | Purpose |
|---|---|---|
| `TRACELENS_APP_ID` | `demo-support-bot` | Canonical app slug attached to `tracelens.app_id` |
| `OTEL_SERVICE_NAME` | `TRACELENS_APP_ID` | Standard OTel `service.name` resource attribute |
| `TRACELENS_OTLP_ENDPOINT` | `http://127.0.0.1:4318/v1/traces` | Collector (or direct API) OTLP/HTTP endpoint |
| `TRACELENS_API_KEY` | *(unset)* | Optional scoped `ingest` key for direct-to-API mode |
| `TRACELENS_ENV` | `development` | `deployment.environment.name` resource attribute |
| `TRACELENS_INSTRUMENTATION_ENABLED` | `true` | Global enable/disable toggle (`NoOpTracer` when `false`) |
| `TRACELENS_CAPTURE_RAW_CONTENT` | `false` | Opt-in prompt/completion capture (strictly OFF by default) |
| `VLLM_BASE_URL` | `http://127.0.0.1:8001/v1` | Base URL for OpenAI-compatible vLLM server |

## Supported Integrations & Verified Versions

Install extras: `uv pip install -e ".[sdks,otel-auto]"`

| Ecosystem | Verified SDK Version | Optional OTel Auto Package | Mode | Captured Operations |
|---|---|---|---|---|
| **OpenAI** | `openai==2.54.0` | `opentelemetry-instrumentation-openai==0.64.2` | Manual wrapper (`OpenAIAdapter`) + optional auto (`enable_openai_auto_instrumentation`) | `chat.completions.create` (sync & stream w/ TTFT) |
| **Anthropic** | `anthropic==1.17.0` | `opentelemetry-instrumentation-anthropic==0.64.2` | Manual wrapper (`AnthropicAdapter`) + optional auto (`enable_anthropic_auto_instrumentation`) | `messages.create` (sync & stream w/ TTFT) |
| **Google GenAI** | `google-genai==2.34.0` | `opentelemetry-instrumentation-google-genai==1.4b0` | Manual wrapper (`GoogleGenAIAdapter`) + optional auto (`enable_google_genai_auto_instrumentation`) | `models.generate_content` (sync & stream w/ TTFT) |
| **LangChain** | `langchain-core==1.9.8` | `opentelemetry-instrumentation-langchain==0.64.2` | Callback handler (`TraceLensLangChainCallback`) + optional auto (`enable_langchain_auto_instrumentation`) | Chain & LLM lifecycle callbacks, nested hierarchy |
| **LlamaIndex** | `llama-index-core==0.14.26` | `opentelemetry-instrumentation-llamaindex==0.64.2` | Callback handler (`TraceLensLlamaIndexHandler`) + optional auto (`enable_llamaindex_auto_instrumentation`) | Query, retrieve, and LLM event lifecycle |
| **vLLM** | OpenAI-compatible HTTP (`httpx`) | *(no dedicated package required)* | Manual wrapper (`VLLMAdapter`) | `/v1/chat/completions` (sync & SSE stream w/ TTFT) |

*(OpenTelemetry core pinned alongside: `opentelemetry-api==1.46.2`, `opentelemetry-sdk==1.46.2`, `opentelemetry-exporter-otlp-proto-http==1.46.2`.)*

## Canonical Attributes & Legacy Mappings

All TraceLens adapters emit canonical OpenTelemetry GenAI semantic conventions:
- `gen_ai.provider.name`, `gen_ai.operation.name`, `gen_ai.request.model`, `gen_ai.response.model`
- `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`, `gen_ai.usage.total_tokens`
- `gen_ai.response.finish_reasons`, `gen_ai.response.time_to_first_token_ms` (streaming only when measurable)
- `enduser.id`, `tracelens.span_role` (`provider` or `framework`)

Optional `opentelemetry-instrumentation-*` packages emit a mix of newer `gen_ai.provider.name` and legacy `gen_ai.system` / `gen_ai.usage.prompt_tokens` / `gen_ai.usage.completion_tokens`. TraceLens's Collector `transform/semconv` processor and Phase 2 `common/normalizer.py` map those seamlessly.

## Nested Instrumentation & Zero Double Counting

When LangChain or LlamaIndex wraps an underlying provider SDK (e.g., OpenAI):
- Framework spans emit `tracelens.span_role="framework"` and **suppress `gen_ai.usage.*` token counts by default** (`emit_framework_usage=False`, recording `tracelens.usage_suppressed_for_dedup=true`).
- Provider spans emit `tracelens.span_role="provider"` and act as the **single canonical source** for token counts and cost attribution.
- All spans share one `trace_id` with exact `parent_span_id` nesting.

## Streaming & Missing Usage Policy

- `StreamTimer` captures real `gen_ai.response.time_to_first_token_ms` on the first non-empty text delta.
- Token counts are recorded **only** when the streaming API actually returns usage metadata — never fabricated or estimated.

## Security & Content Capture

- `capture_content` defaults to `False` — prompts/completions are never attached to spans unless explicitly opted in.
- API keys/Authorization headers are never attached to span attributes or logs.
- Exception messages recorded on spans are passed through `common.logging.scrub_log_text` before storage.

## Known Limitations

- **Default test suite uses mocked provider responses** (`httpx.MockTransport` for vLLM, lightweight stubs for cloud SDKs) so zero paid API keys or GPUs are required. Live external provider tests (OpenAI, Anthropic, Google GenAI, live vLLM GPU server) were **not performed** in Phase 3 verification.
- Optional `opentelemetry-instrumentation-*` auto-instrumentors are provided as opt-in helpers; their exact emitted attributes vary by upstream package version and are normalized by Phase 2.
- Runnable examples live under `instrumentation/examples/` (including `nested_langchain_openai.py`).
