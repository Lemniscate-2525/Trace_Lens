-- TraceLens ClickHouse Migration 005 (Phase 5)
-- Upgrades `tracelens.prompt_embeddings` to `ReplacingMergeTree(created_at)` keyed on
-- `(app_id, embedding_model, span_id)` for idempotent embedding reuse across drift runs.

CREATE TABLE IF NOT EXISTS tracelens.prompt_embeddings_v2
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

INSERT INTO tracelens.prompt_embeddings_v2
SELECT
    span_id,
    trace_id,
    app_id,
    user_id,
    embedding_model,
    centroid_cluster,
    embedding,
    toDateTime64(created_at, 6, 'UTC')
FROM tracelens.prompt_embeddings;

EXCHANGE TABLES tracelens.prompt_embeddings AND tracelens.prompt_embeddings_v2;

DROP TABLE IF EXISTS tracelens.prompt_embeddings_v2;
