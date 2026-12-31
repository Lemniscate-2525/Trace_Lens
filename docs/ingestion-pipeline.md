# TraceLens Ingestion Pipeline

Complete lifecycle of a span traveling through Phase 2:

```text
Instrumented App
  -> POST http://127.0.0.1:4318/v1/traces (OTLP/HTTP protobuf)
  -> OpenTelemetry Collector
       1. memory_limiter (192 MiB limit)
       2. transform/semconv (gen_ai.system -> gen_ai.provider.name)
       3. tail_sampling (ERROR, latency >= 2000ms, 20% baseline)
       4. batch (metadata_keys: x-api-key, x-tracelens-app-id)
  -> POST http://api:8000/v1/traces (X-Collector-Token + optional forwarded X-API-Key)
  -> FastAPI Ingestion Service
       1. Authenticate Collector token and/or scoped ingest API key
       2. Strict OTLP decode (protobuf or official OTLP JSON; gzip bomb cap; 4 MiB limit)
       3. Per-ResourceSpans application identity resolution (no shared default tenant!)
       4. GenAI semantic-convention normalization + bounded extra attribute capture
       5. Pre-persistence PII scanning & redaction (even when raw capture is OFF)
       6. Token cost calculation against PostgreSQL model_pricing ('unknown' if missing)
       7. Application-level sampling (pii_force=1, error_force=2, deterministic eval_sample=5)
       8. Batch insert accepted spans into ClickHouse (tracelens.spans)
       9. Retry-safe enqueue into PostgreSQL (eval_jobs ON CONFLICT DO NOTHING)
      10. Update low-cardinality Prometheus metrics
  -> OTLP ExportTraceServiceResponse (HTTP 200, partial_success if any spans rejected)
```

## Handling Partial Failures, Retries & Idempotency

- **ClickHouse idempotency (`ReplacingMergeTree`):** `tracelens.spans` uses `ReplacingMergeTree(ingested_at)` (`DateTime64(9, 'UTC')`) ordered by `(app_id, trace_id, span_id)` and partitioned by `toYYYYMM(start_time)`. All API read and aggregation queries (`/v1/traces`, `/v1/traces/{trace_id}`, `/v1/costs`) query `tracelens.spans FINAL`, guaranteeing deterministic deduplication immediately on read — even before ClickHouse background merges run.
  - Re-ingesting the same `(app_id, trace_id, span_id)` never inflates trace counts, token totals, or cost aggregates.
  - Re-ingesting the same key with updated attributes/status retains the latest `ingested_at` version while leaving all distinct sibling spans untouched.
  - The earlier raw insert-triggered materialized view `cost_hourly_mv` was removed in Migration 003 because insert-time `SummingMergeTree` views double-count retries. Future rollups should use scheduled/refreshable materialized views reading `spans FINAL`.
  - **Known trade-offs & limitations:** (1) `FINAL` adds modest query-time merge overhead at very high volume (mitigated by `app_id` prefix sorting and monthly partitioning); (2) deduplication operates within each monthly partition, so mutating a span's `start_time` across a month boundary would create two partitions; (3) the Prometheus counter `tracelens_spans_persisted_total` tracks write attempts accepted by ClickHouse rather than unique span cardinality.
- If **ClickHouse insert fails**, FastAPI returns HTTP `503` so the Collector retries the batch safely.
- If **ClickHouse succeeds** but **PostgreSQL enqueue fails**, FastAPI returns HTTP `503`; on retry, `eval_jobs` skips duplicates via `UNIQUE (app_id, trace_id, span_id, trigger_reason)`.
- Duplicate spans inside the same batch are dropped in-memory (`tracelens_spans_dropped_total{reason="duplicate_in_batch"}`).

## Sampling Interaction

| Layer | Owner | Behavior |
|---|---|---|
| Trace-level operational tail sampling | OTel Collector | Drops healthy fast traces outside 20% baseline; keeps 100% of `ERROR` and slow (`>= 2000ms`) traces. |
| PII-aware & eval sampling | FastAPI (`common/sampling.py`) | Never re-runs operational trace tail sampling; runs post-redaction to force-enqueue `pii_force` (`priority=1`), `error_force` (`priority=2`), and deterministic `eval_sample` (`priority=5`). |

## Metric Accounting for Dropped Spans

`tracelens_spans_dropped_total{reason=...}` increments whenever spans are dropped for:
- `app_id_mismatch`
- `missing_app_id`
- `unknown_app_id`
- `duplicate_in_batch`
- `app_sampling`
