-- TraceLens ClickHouse Migration 002 (Phase 2)
-- Adds explicit cost_status ('known' | 'unknown') so missing pricing is never
-- misrepresented as zero cost, plus scope metadata and truncation indicator.

ALTER TABLE tracelens.spans
    ADD COLUMN IF NOT EXISTS cost_status LowCardinality(String) DEFAULT 'unknown',
    ADD COLUMN IF NOT EXISTS scope_name LowCardinality(String) DEFAULT '',
    ADD COLUMN IF NOT EXISTS scope_version LowCardinality(String) DEFAULT '',
    ADD COLUMN IF NOT EXISTS attributes_truncated UInt8 DEFAULT 0;
