# TraceLens Architecture

## 1. End-to-End Design

TraceLens uses a Python-first modular monorepo with clear separation between telemetry edge processing, ingestion/redaction, asynchronous evaluation, drift detection, and dashboard presentation.

```text
SDKs (OpenAI, Anthropic, Google GenAI, LangChain, LlamaIndex, vLLM)
  -> OpenTelemetry Collector (OTLP/HTTP :4318)
       [memory_limiter -> transform/semconv -> tail_sampling -> batch]
  -> FastAPI Ingestion Service (:8000, Phase 2)
       [identity verification -> PII redaction -> opt-in capture -> cost calc -> app sampling]
  -> ClickHouse (spans [ReplacingMergeTree(ingested_at), queried with FINAL], eval_spans, prompt_embeddings)
  -> PostgreSQL (applications, users, api_keys, model_pricing, eval_jobs, drift_snapshots, alert_events)
  -> Evaluator Worker (Phase 4: offline deterministic + custom PII; optional DeepEval/RAGAS)
  -> Drift Worker (Phase 5: sentence-transformers + PSI)
  -> Prometheus (:9090) -> Alertmanager (:9093) -> Mock Slack Receiver (:9094)
  -> Streamlit Dashboard (:8501, Phase 6)
```

## 2. Multi-Tenant Identity Propagation (Refinement 1)

A shared static Collector API key MUST NOT collapse all applications into a single tenant. TraceLens uses a **two-layer identity contract**:

1. **Collector → FastAPI trust boundary (`X-Collector-Token`):**
   - Set by Collector's `headers_setter` extension from `TRACELENS_COLLECTOR_TOKEN`.
   - Proves the HTTP request originated from the trusted internal Collector — **never** used to choose `app_id`.
2. **Per-Application Identity:**
   - Every instrumented SDK sets:
     - `resource.attributes["tracelens.app_id"]` (canonical app slug matching `applications.app_key`)
     - `X-API-Key` HTTP header (scoped `ingest` key bound to that app) and `X-TraceLens-App-Id`
   - Collector configures `include_metadata: true` on the OTLP receiver, `batch.metadata_keys: ["x-api-key", "x-tracelens-app-id"]`, and `headers_setter` `from_context` forwarding.
   - **Important nuance with `tail_sampling`:** Because `tail_sampling` buffers and rebatches traces asynchronously across requests, HTTP headers alone can be dropped or decoupled during rebatching. Therefore, **FastAPI (Phase 2) enforces per-`ResourceSpans` attribution:**
     - **Direct SDK → FastAPI:** Validates `X-API-Key` against PostgreSQL `api_keys.key_hash` and asserts `resource.attributes["tracelens.app_id"]` matches (HTTP `403` on mismatch).
     - **Collector → FastAPI (`X-Collector-Token` verified):** Reads `tracelens.app_id` independently on each `ResourceSpans` entry, verifies it exists and is active in `applications`, and rejects unattributed/unknown entries (`400`/`403`) rather than falling back to a default tenant.
   - `spans.identity_source` records `'direct_api_key'` or `'collector_resource'` for auditability.
   - Phase 2 integration tests will send spans from two distinct apps simultaneously through the Collector and assert zero cross-app contamination in ClickHouse.

## 3. Sampling Responsibility Split (Refinement 2)

To avoid redundant or conflicting sampling logic, each layer owns strictly distinct decisions:

| Layer | Component | What It Decides | What It Does NOT Do |
|---|---|---|---|
| **Operational trace-level tail sampling** | OTel Collector (`tail_sampling`) | Keep **100%** of `ERROR` traces, **100%** of slow traces (`duration >= 2000ms`), and **20%** baseline probabilistic sample (`decision_wait: 5s`). | Does **not** inspect prompts or detect PII. |
| **Content-sensitive & eval sampling** | FastAPI + Evaluator (Phase 2 / 4) | Force-persist & force-enqueue priority-1 eval (`trigger_reason='pii_force'`) for **any** span where pre-persistence PII scanning triggers, regardless of baseline rate. Applies per-app `eval_sample_rate` for non-PII eval jobs. | Does **not** re-run error/latency trace tail sampling. |

Both decisions are persisted separately on `tracelens.spans` as `collector_tail_policy` and `app_sampling_reason`.

## 4. OTLP Compatibility Contract (Refinement 4)

| Contract Field | Agreed Value |
|---|---|
| Endpoint | `POST http://api:8000/v1/traces` |
| Encoding | **Protobuf** (`encoding: proto`) |
| `Content-Type` | `application/x-protobuf` |
| Compression | `none` (simplifies Phase 2 debugging; gzip optional later) |
| Collector Trust Header | `X-Collector-Token: <env>` |
| Tenant Headers (forwarded when present) | `X-API-Key`, `X-TraceLens-App-Id` |
| Success Response | HTTP `200`, `Content-Type: application/x-protobuf`, serialized `ExportTraceServiceResponse` (empty bytes/message for full acceptance) |
| Max Request Body | `4 MiB` (`4194304` bytes) enforced at both Collector and FastAPI |

## 5. Evaluation & Alerting Defaults (Refinement 5)

- **Default evaluation mode:** `TRACELENS_EVAL_MODE=offline` (deterministic local rubric + custom synthetic PII detector; zero external LLM API keys required).
- **Optional LLM-judge modes:** `deepeval` and `ragas` remain available as optional dependency extras and runtime flags (`TRACELENS_ENABLE_LLM_JUDGE=true`).
- **Default Slack target:** Local Python stdlib mock receiver at `http://mock-slack:9094/slack/webhook`.
