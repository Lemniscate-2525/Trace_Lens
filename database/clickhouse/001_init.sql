-- TraceLens ClickHouse Schema (Fresh Deploy Canonical Schema — Phase 2 Hardened)
-- Analytics and idempotent telemetry storage with application/user isolation keys.

CREATE DATABASE IF NOT EXISTS tracelens;

-- 1. Core LLM / GenAI spans normalized to canonical OpenTelemetry GenAI semantic conventions.
--    Uses `ReplacingMergeTree(ingested_at)` ordered by `(app_id, trace_id, span_id)` so retries
--    collapse deterministically to the latest version when queried with `FINAL`.
--    Raw prompt/completion fields are nullable and ONLY populated when per-app capture_raw_content
--    is explicitly enabled AND pre-persistence PII redaction has already run.
CREATE TABLE IF NOT EXISTS tracelens.spans
(
    trace_id               String,
    span_id                String,
    parent_span_id         String DEFAULT '',

    -- Verified tenant / identity attribution (never inferred from a shared collector token)
    app_id                 LowCardinality(String),
    user_id                String DEFAULT 'anonymous',
    environment            LowCardinality(String) DEFAULT 'development',
    identity_source        LowCardinality(String) DEFAULT 'collector_resource',

    -- Span metadata
    span_name              LowCardinality(String),
    span_kind              LowCardinality(String) DEFAULT 'CLIENT',
    status_code            LowCardinality(String) DEFAULT 'UNSET',
    status_message         String DEFAULT '',

    -- Timing
    start_time             DateTime64(9, 'UTC'),
    end_time               DateTime64(9, 'UTC'),
    duration_ms            Float64,

    -- Canonical OTel GenAI semantic conventions (gen_ai.system normalized -> gen_ai.provider.name)
    gen_ai_provider_name   LowCardinality(String) DEFAULT 'unknown',
    gen_ai_operation_name  LowCardinality(String) DEFAULT 'chat',
    gen_ai_request_model   LowCardinality(String) DEFAULT 'unknown',
    gen_ai_response_model  LowCardinality(String) DEFAULT 'unknown',
    gen_ai_input_tokens    UInt32 DEFAULT 0,
    gen_ai_output_tokens   UInt32 DEFAULT 0,
    gen_ai_total_tokens    UInt32 DEFAULT 0,
    gen_ai_finish_reason   LowCardinality(String) DEFAULT '',

    -- Cost attribution (cost_status distinguishes 'known' vs 'unknown')
    input_cost_usd         Float64 DEFAULT 0.0,
    output_cost_usd        Float64 DEFAULT 0.0,
    total_cost_usd         Float64 DEFAULT 0.0,
    pricing_version        LowCardinality(String) DEFAULT 'v1-dev',

    -- Explicit separation of sampling layers
    collector_tail_policy  LowCardinality(String) DEFAULT 'unspecified',
    app_sampling_reason    LowCardinality(String) DEFAULT 'none',

    -- Pre-persistence privacy & PII flags
    content_captured       UInt8 DEFAULT 0,
    prompt_redacted        Nullable(String),
    completion_redacted    Nullable(String),
    pii_detected           UInt8 DEFAULT 0,
    pii_entity_types       Array(LowCardinality(String)) DEFAULT [],
    pii_score              Float32 DEFAULT 0.0,

    -- Bounded extra attributes (stripped of secrets/raw content prior to insert)
    attributes             Map(LowCardinality(String), String),

    -- Nanosecond ingestion version used by ReplacingMergeTree(ingested_at)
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

-- 2. Idempotent evaluation child spans (DeepEval, RAGAS, offline deterministic, custom PII).
--    Uses `ReplacingMergeTree(updated_at)` keyed on `(app_id, trace_id, parent_span_id, framework, metric_name)`.
CREATE TABLE IF NOT EXISTS tracelens.eval_spans
(
    eval_span_id           String,
    trace_id               String,
    parent_span_id         String,
    app_id                 LowCardinality(String),
    user_id                String DEFAULT 'anonymous',

    framework              LowCardinality(String),
    metric_name            LowCardinality(String),
    evaluator_version      LowCardinality(String) DEFAULT 'v1-offline',
    eval_status            LowCardinality(String) DEFAULT 'completed',
    score                  Nullable(Float64),
    passed                 Nullable(UInt8),
    category               LowCardinality(String) DEFAULT '',
    threshold              Float64 DEFAULT 0.0,
    reason_redacted        String DEFAULT '',
    judge_model            LowCardinality(String) DEFAULT 'deterministic-local',
    judge_cost_usd         Float64 DEFAULT 0.0,
    duration_ms            Float64 DEFAULT 0.0,
    metadata               Map(LowCardinality(String), String),

    created_at             DateTime64(3, 'UTC') DEFAULT now64(3),
    updated_at             DateTime64(9, 'UTC') DEFAULT now64(9)
)
ENGINE = ReplacingMergeTree(updated_at)
PARTITION BY toYYYYMM(created_at)
ORDER BY (app_id, trace_id, parent_span_id, framework, metric_name)
TTL toDateTime(created_at) + INTERVAL 90 DAY
SETTINGS index_granularity = 8192;

-- 3. Privacy-safe prompt embedding vectors for PSI semantic drift detection (no raw text).
--    Uses `ReplacingMergeTree(created_at)` keyed on `(app_id, embedding_model, span_id)` for reuse.
CREATE TABLE IF NOT EXISTS tracelens.prompt_embeddings
(
    span_id                String,
    trace_id               String,
    app_id                 LowCardinality(String),
    user_id                String DEFAULT 'anonymous',
    embedding_model        LowCardinality(String),
    centroid_cluster       UInt16 DEFAULT 0,
    embedding              Array(Float32),
    created_at             DateTime64(6, 'UTC') DEFAULT now64(6)
)
ENGINE = ReplacingMergeTree(created_at)
PARTITION BY toYYYYMM(created_at)
ORDER BY (app_id, embedding_model, span_id)
TTL toDateTime(created_at) + INTERVAL 30 DAY
SETTINGS index_granularity = 8192;

-- 4. Hourly rollup table retained for future refreshable/scheduled aggregations.
--    NOTE: Raw insert-triggered cost_hourly_mv was intentionally removed in Migration 003
--    to prevent double-counting retried spans; /v1/costs reads `tracelens.spans FINAL`.
CREATE TABLE IF NOT EXISTS tracelens.cost_hourly_agg
(
    app_id                 LowCardinality(String),
    user_id                String,
    hour                   DateTime('UTC'),
    gen_ai_provider_name   LowCardinality(String),
    gen_ai_request_model   LowCardinality(String),
    span_count             UInt64,
    error_count            UInt64,
    pii_flag_count         UInt64,
    input_tokens           UInt64,
    output_tokens          UInt64,
    total_cost_usd         Float64
)
ENGINE = SummingMergeTree
PARTITION BY toYYYYMM(hour)
ORDER BY (app_id, hour, user_id, gen_ai_provider_name, gen_ai_request_model);
