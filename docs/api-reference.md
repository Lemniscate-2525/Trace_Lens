# TraceLens API Reference (Phase 2)

Base URL (local Docker): `http://127.0.0.1:8000`

## Health & Metrics

- **`GET /health/live`** — Public liveness probe → `200 {"status": "alive"}`
- **`GET /health/ready`** — Checks live PostgreSQL & ClickHouse connectivity → `200` or `503`
- **`GET /metrics`** — Prometheus exposition format (`tracelens_spans_received_total`, `tracelens_spans_persisted_total`, `tracelens_spans_dropped_total`, `tracelens_ingestion_errors_total`, `tracelens_ingestion_latency_seconds`, `tracelens_pii_detected_total`, `tracelens_eval_jobs_enqueued_total`).

## Telemetry Ingestion

- **`POST /v1/traces`**
  - **Auth:** Scoped `X-API-Key` (`ingest` or `admin`) **or** internal trusted `X-Collector-Token` (per-`ResourceSpans` `tracelens.app_id` required and validated against `applications`).
  - **Content-Type:** `application/x-protobuf` (default) or `application/json` (strict official OTLP protobuf-JSON schema). Supports optional `Content-Encoding: gzip` with bounded decompression.
  - **Response:** `200` with `ExportTraceServiceResponse` (includes `partial_success` when individual `ResourceSpans` fail identity resolution).
  - **Errors:** `400` invalid OTLP payload, `401` missing/invalid credentials, `403` wrong scope or spoofed `tracelens.app_id`, `413` oversized payload/span count, `415` unsupported media type, `503` database write failure.

## Authenticated Query Endpoints

All require `X-API-Key` with `read` (or `admin`) scope. Results are strictly isolated to the key's bound `app_id` (and `user_id` if user-scoped).

- **`GET /v1/traces`**
  - Filters: `user_id`, `provider`, `model`, `status`, `trace_id`, `start_time`, `end_time`, `limit` (`1..200`), `offset` (`>=0`).
  - Returns paginated `{ items, total, limit, offset }`. Unknown-cost spans return `null` USD fields with `cost_status: "unknown"`.
- **`GET /v1/traces/{trace_id}`**
  - Returns `{ trace_id, app_id, spans, eval_spans }` directly from `tracelens.spans FINAL` (`ReplacingMergeTree(ingested_at)`). Returns `404` if not found for the authenticated application.
- **`GET /v1/costs`**
  - Filters: `user_id`, `provider`, `model`, `start_time`, `end_time`.
  - Aggregates over `tracelens.spans FINAL` so retried batches never inflate token counts or cost totals. Returns `{ app_id, total_known_cost_usd, unknown_cost_span_count, total_spans, total_input_tokens, total_output_tokens, groups }`.
- **`GET /v1/apps`**
  - Non-admin keys see only their own application; `admin` keys see all active applications.

## Evaluation Endpoints (Phase 4)

- **`GET /v1/evals`** (`read` or `admin` scope)
  - Filters: `user_id`, `framework`, `metric_name`, `eval_status`, `trace_id`, `start_time`, `end_time`, `limit`, `offset`.
  - Queries `tracelens.eval_spans FINAL`; never returns raw prompt/completion content.
- **`GET /v1/evals/{trace_id}`** (`read` or `admin` scope)
  - Returns `{ trace_id, app_id, eval_spans }` isolated to the authenticated application (`404` if none).
- **`POST /v1/evals/trigger`** (`admin` scope)
  - Body: `{ trace_id, span_id?, frameworks?, requeue? }`. Verifies target trace exists under the authenticated app and enqueues/re-queues manual jobs in `eval_jobs`.

## Drift & Alerting Endpoints (Phase 5)

All require `X-API-Key` with `read` (or `admin`) scope and enforce strict `app_id` isolation. Never expose raw prompt text or embedding vectors.

- **`GET /v1/drift`** — Latest drift status per metric (`latency_ms`, `input_tokens`, `output_tokens`, `cost_per_request`, `error_rate`, `eval_faithfulness`, `eval_answer_relevancy`, `toxicity_rate`, `pii_leakage_rate`, `semantic_query_clusters`).
- **`GET /v1/drift/history`** — Paginated drift snapshots filtered by `category`, `metric_name`, `status`, `start_time`, `end_time`, `limit`, `offset`.
- **`GET /v1/drift/baselines`** — Active versioned baseline metadata (`params`, `window_start`, `window_end`, `sample_count`, `embedding_model`).
- **`GET /v1/alerts`** — Paginated redacted alert event history filtered by `severity`.
