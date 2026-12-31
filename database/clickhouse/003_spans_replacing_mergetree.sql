-- TraceLens ClickHouse Migration 003 (Phase 2 Hardening)
-- Replaces append-only MergeTree on `tracelens.spans` with `ReplacingMergeTree(ingested_at)`
-- keyed on `(app_id, trace_id, span_id)` for idempotent ingestion across retries.
--
-- Also drops `cost_hourly_mv` because raw insert-triggered SummingMergeTree views
-- double-count retried spans. Cost queries now read `tracelens.spans FINAL`.
--
-- Zero-downtime atomic swap using `EXCHANGE TABLES`.

CREATE TABLE IF NOT EXISTS tracelens.spans_v2
(
    trace_id               String,
    span_id                String,
    parent_span_id         String DEFAULT '',

    app_id                 LowCardinality(String),
    user_id                String DEFAULT 'anonymous',
    environment            LowCardinality(String) DEFAULT 'development',
    identity_source        LowCardinality(String) DEFAULT 'collector_resource',

    span_name              LowCardinality(String),
    span_kind              LowCardinality(String) DEFAULT 'CLIENT',
    status_code            LowCardinality(String) DEFAULT 'UNSET',
    status_message         String DEFAULT '',

    start_time             DateTime64(9, 'UTC'),
    end_time               DateTime64(9, 'UTC'),
    duration_ms            Float64,

    gen_ai_provider_name   LowCardinality(String) DEFAULT 'unknown',
    gen_ai_operation_name  LowCardinality(String) DEFAULT 'chat',
    gen_ai_request_model   LowCardinality(String) DEFAULT 'unknown',
    gen_ai_response_model  LowCardinality(String) DEFAULT 'unknown',
    gen_ai_input_tokens    UInt32 DEFAULT 0,
    gen_ai_output_tokens   UInt32 DEFAULT 0,
    gen_ai_total_tokens    UInt32 DEFAULT 0,
    gen_ai_finish_reason   LowCardinality(String) DEFAULT '',

    input_cost_usd         Float64 DEFAULT 0.0,
    output_cost_usd        Float64 DEFAULT 0.0,
    total_cost_usd         Float64 DEFAULT 0.0,
    pricing_version        LowCardinality(String) DEFAULT 'v1-dev',

    collector_tail_policy  LowCardinality(String) DEFAULT 'unspecified',
    app_sampling_reason    LowCardinality(String) DEFAULT 'none',

    content_captured       UInt8 DEFAULT 0,
    prompt_redacted        Nullable(String),
    completion_redacted    Nullable(String),
    pii_detected           UInt8 DEFAULT 0,
    pii_entity_types       Array(LowCardinality(String)) DEFAULT [],
    pii_score              Float32 DEFAULT 0.0,

    attributes             Map(LowCardinality(String), String),

    ingested_at            DateTime64(9, 'UTC') DEFAULT now64(9),

    cost_status            LowCardinality(String) DEFAULT 'unknown',
    scope_name             LowCardinality(String) DEFAULT '',
    scope_version          LowCardinality(String) DEFAULT '',
    attributes_truncated   UInt8 DEFAULT 0
)
ENGINE = ReplacingMergeTree(ingested_at)
PARTITION BY toYYYYMM(start_time)
ORDER BY (app_id, trace_id, span_id)
TTL toDateTime(start_time) + INTERVAL 30 DAY
SETTINGS index_granularity = 8192;

INSERT INTO tracelens.spans_v2
SELECT
    trace_id,
    span_id,
    parent_span_id,
    app_id,
    user_id,
    environment,
    identity_source,
    span_name,
    span_kind,
    status_code,
    status_message,
    start_time,
    end_time,
    duration_ms,
    gen_ai_provider_name,
    gen_ai_operation_name,
    gen_ai_request_model,
    gen_ai_response_model,
    gen_ai_input_tokens,
    gen_ai_output_tokens,
    gen_ai_total_tokens,
    gen_ai_finish_reason,
    input_cost_usd,
    output_cost_usd,
    total_cost_usd,
    pricing_version,
    collector_tail_policy,
    app_sampling_reason,
    content_captured,
    prompt_redacted,
    completion_redacted,
    pii_detected,
    pii_entity_types,
    pii_score,
    attributes,
    toDateTime64(ingested_at, 9, 'UTC'),
    cost_status,
    scope_name,
    scope_version,
    attributes_truncated
FROM tracelens.spans;

DROP VIEW IF EXISTS tracelens.cost_hourly_mv;

EXCHANGE TABLES tracelens.spans AND tracelens.spans_v2;

DROP TABLE IF EXISTS tracelens.spans_v2;
