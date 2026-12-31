-- TraceLens ClickHouse Migration 004 (Phase 4)
-- Upgrades `tracelens.eval_spans` to `ReplacingMergeTree(updated_at)` ordered by
-- `(app_id, trace_id, parent_span_id, framework, metric_name)` so worker retries
-- never create duplicate evaluation results.

CREATE TABLE IF NOT EXISTS tracelens.eval_spans_v2
(
    eval_span_id           String,
    trace_id               String,
    parent_span_id         String,
    app_id                 LowCardinality(String),
    user_id                String DEFAULT 'anonymous',

    framework              LowCardinality(String),
    metric_name            LowCardinality(String),
    evaluator_version      LowCardinality(String) DEFAULT 'v1-offline',
    eval_status            LowCardinality(String) DEFAULT 'completed', -- completed | skipped | failed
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

INSERT INTO tracelens.eval_spans_v2
SELECT
    eval_span_id,
    trace_id,
    parent_span_id,
    app_id,
    user_id,
    framework,
    metric_name,
    'v1-offline' AS evaluator_version,
    'completed' AS eval_status,
    score,
    passed,
    if(passed = 1, 'pass', 'fail') AS category,
    threshold,
    reason_redacted,
    judge_model,
    judge_cost_usd,
    0.0 AS duration_ms,
    map() AS metadata,
    created_at,
    now64(9) AS updated_at
FROM tracelens.eval_spans;

EXCHANGE TABLES tracelens.eval_spans AND tracelens.eval_spans_v2;

DROP TABLE IF EXISTS tracelens.eval_spans_v2;
