-- TraceLens PostgreSQL Migration 004 (Phase 5)
-- Adds versioned `drift_baselines` and extends `drift_snapshots` to represent
-- skipped / insufficient-data checks explicitly without fake 0.0 PSI values.

CREATE TABLE IF NOT EXISTS drift_baselines (
    id                      UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    app_id                  TEXT NOT NULL REFERENCES applications(app_key) ON DELETE CASCADE,
    metric_name             TEXT NOT NULL,
    category                TEXT NOT NULL CHECK (category IN ('operational', 'quality', 'semantic', 'config')),
    model_key               TEXT NOT NULL DEFAULT '*',
    embedding_model         TEXT NOT NULL DEFAULT '',
    baseline_version        INTEGER NOT NULL DEFAULT 1,
    window_start            TIMESTAMPTZ NOT NULL,
    window_end              TIMESTAMPTZ NOT NULL,
    sample_count            INTEGER NOT NULL DEFAULT 0 CHECK (sample_count >= 0),
    params_json             JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at              TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at              TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (app_id, metric_name, model_key, baseline_version)
);

CREATE INDEX IF NOT EXISTS idx_drift_baselines_lookup
    ON drift_baselines (app_id, metric_name, baseline_version DESC);

ALTER TABLE drift_snapshots ALTER COLUMN psi_value DROP NOT NULL;

ALTER TABLE drift_snapshots DROP CONSTRAINT IF EXISTS drift_snapshots_psi_value_check;
ALTER TABLE drift_snapshots
    ADD CONSTRAINT drift_snapshots_psi_value_check
    CHECK (psi_value IS NULL OR psi_value >= 0.0);

ALTER TABLE drift_snapshots DROP CONSTRAINT IF EXISTS drift_snapshots_severity_check;
ALTER TABLE drift_snapshots
    ADD CONSTRAINT drift_snapshots_severity_check
    CHECK (severity IN ('ok', 'warning', 'critical', 'insufficient_data', 'skipped'));

ALTER TABLE drift_snapshots
    ADD COLUMN IF NOT EXISTS category TEXT NOT NULL DEFAULT 'operational',
    ADD COLUMN IF NOT EXISTS status TEXT NOT NULL DEFAULT 'ok',
    ADD COLUMN IF NOT EXISTS baseline_id UUID REFERENCES drift_baselines(id) ON DELETE SET NULL,
    ADD COLUMN IF NOT EXISTS baseline_version INTEGER,
    ADD COLUMN IF NOT EXISTS skip_reason TEXT NOT NULL DEFAULT '',
    ADD COLUMN IF NOT EXISTS model_changed BOOLEAN NOT NULL DEFAULT FALSE,
    ADD COLUMN IF NOT EXISTS summary_json JSONB NOT NULL DEFAULT '{}'::jsonb;
