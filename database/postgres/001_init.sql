-- TraceLens PostgreSQL Schema (Phase 1)
-- Control plane: application registry, user metadata, scoped API keys, pricing,
-- durable evaluation job queue, drift snapshots, and redacted alert events.

CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- 1. Registered applications (strict isolation boundary / tenant unit)
CREATE TABLE IF NOT EXISTS applications (
    id                      UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    app_key                 TEXT NOT NULL UNIQUE,           -- canonical slug used in tracelens.app_id
    name                    TEXT NOT NULL,
    description             TEXT NOT NULL DEFAULT '',
    capture_raw_content     BOOLEAN NOT NULL DEFAULT FALSE, -- opt-in only, disabled by default
    eval_sample_rate        DOUBLE PRECISION NOT NULL DEFAULT 0.2
                            CHECK (eval_sample_rate >= 0.0 AND eval_sample_rate <= 1.0),
    pii_threshold           DOUBLE PRECISION NOT NULL DEFAULT 0.0
                            CHECK (pii_threshold >= 0.0 AND pii_threshold <= 1.0),
    monthly_eval_budget_usd NUMERIC(10, 4) NOT NULL DEFAULT 25.0000,
    is_active               BOOLEAN NOT NULL DEFAULT TRUE,
    created_at              TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at              TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 2. Application end-users / platform operators metadata
CREATE TABLE IF NOT EXISTS users (
    id                      UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    app_id                  UUID NOT NULL REFERENCES applications(id) ON DELETE CASCADE,
    external_user_id        TEXT NOT NULL,
    display_name            TEXT NOT NULL DEFAULT '',
    role                    TEXT NOT NULL DEFAULT 'viewer'
                            CHECK (role IN ('admin', 'developer', 'viewer')),
    created_at              TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (app_id, external_user_id)
);

-- 3. Scoped API keys (SHA-256 hash stored only; plaintext keys are never persisted)
CREATE TABLE IF NOT EXISTS api_keys (
    id                      UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    app_id                  UUID NOT NULL REFERENCES applications(id) ON DELETE CASCADE,
    user_id                 UUID REFERENCES users(id) ON DELETE SET NULL, -- optional user-level read scoping
    key_prefix              TEXT NOT NULL,                  -- non-secret display prefix (e.g. tl_ing_a1b2)
    key_hash                TEXT NOT NULL UNIQUE,           -- hex SHA-256 digest of full API key
    scope                   TEXT NOT NULL
                            CHECK (scope IN ('ingest', 'read', 'admin')),
    label                   TEXT NOT NULL DEFAULT '',
    rate_limit_rpm          INTEGER NOT NULL DEFAULT 600 CHECK (rate_limit_rpm > 0),
    is_active               BOOLEAN NOT NULL DEFAULT TRUE,
    created_at              TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    last_used_at            TIMESTAMPTZ,
    revoked_at              TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS idx_api_keys_app_active ON api_keys (app_id) WHERE is_active = TRUE;

-- 4. Versioned model pricing catalog (USD per 1M tokens)
CREATE TABLE IF NOT EXISTS model_pricing (
    id                      BIGSERIAL PRIMARY KEY,
    provider                TEXT NOT NULL,
    model                   TEXT NOT NULL,
    input_per_1m_usd        NUMERIC(12, 6) NOT NULL CHECK (input_per_1m_usd >= 0),
    output_per_1m_usd       NUMERIC(12, 6) NOT NULL CHECK (output_per_1m_usd >= 0),
    version                 TEXT NOT NULL DEFAULT 'v1-dev',
    effective_from          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (provider, model, version)
);

-- 5. Durable asynchronous evaluation job queue (polled via FOR UPDATE SKIP LOCKED)
CREATE TABLE IF NOT EXISTS eval_jobs (
    id                      UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    app_id                  TEXT NOT NULL REFERENCES applications(app_key) ON DELETE CASCADE,
    user_id                 TEXT NOT NULL DEFAULT 'anonymous',
    trace_id                TEXT NOT NULL,
    span_id                 TEXT NOT NULL,
    frameworks              TEXT[] NOT NULL DEFAULT ARRAY['offline_rubric', 'custom_pii'],
    priority                SMALLINT NOT NULL DEFAULT 5,    -- lower = higher priority (PII force = 1)
    trigger_reason          TEXT NOT NULL DEFAULT 'eval_sample'
                            CHECK (trigger_reason IN ('pii_force', 'error_force', 'eval_sample', 'manual')),
    status                  TEXT NOT NULL DEFAULT 'queued'
                            CHECK (status IN ('queued', 'running', 'done', 'skipped', 'failed', 'dead_letter')),
    attempts                SMALLINT NOT NULL DEFAULT 0,
    max_attempts            SMALLINT NOT NULL DEFAULT 3,
    locked_by               TEXT,
    locked_at               TIMESTAMPTZ,
    next_run_at             TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    skip_reason             TEXT NOT NULL DEFAULT '',
    last_error              TEXT NOT NULL DEFAULT '',
    completed_at            TIMESTAMPTZ,
    created_at              TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at              TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (app_id, trace_id, span_id, trigger_reason)
);

CREATE INDEX IF NOT EXISTS idx_eval_jobs_poll
    ON eval_jobs (priority ASC, next_run_at ASC, created_at ASC)
    WHERE status = 'queued';

-- 6. Versioned drift baselines & Population Stability Index (PSI) drift snapshots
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

CREATE TABLE IF NOT EXISTS drift_snapshots (
    id                      UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    app_id                  TEXT NOT NULL REFERENCES applications(app_key) ON DELETE CASCADE,
    metric_name             TEXT NOT NULL,
    category                TEXT NOT NULL DEFAULT 'operational',
    status                  TEXT NOT NULL DEFAULT 'ok',
    baseline_start          TIMESTAMPTZ NOT NULL,
    baseline_end            TIMESTAMPTZ NOT NULL,
    current_start           TIMESTAMPTZ NOT NULL,
    current_end             TIMESTAMPTZ NOT NULL,
    psi_value               DOUBLE PRECISION CHECK (psi_value IS NULL OR psi_value >= 0.0),
    severity                TEXT NOT NULL CHECK (severity IN ('ok', 'warning', 'critical', 'insufficient_data', 'skipped')),
    bins_json               JSONB NOT NULL DEFAULT '{}'::jsonb,
    sample_count_baseline   INTEGER NOT NULL DEFAULT 0,
    sample_count_current    INTEGER NOT NULL DEFAULT 0,
    baseline_id             UUID REFERENCES drift_baselines(id) ON DELETE SET NULL,
    baseline_version        INTEGER,
    skip_reason             TEXT NOT NULL DEFAULT '',
    model_changed           BOOLEAN NOT NULL DEFAULT FALSE,
    summary_json            JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at              TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_drift_snapshots_app_metric
    ON drift_snapshots (app_id, metric_name, created_at DESC);

-- 7. Redacted alert event history (no raw prompt text stored)
CREATE TABLE IF NOT EXISTS alert_events (
    id                      UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    app_id                  TEXT REFERENCES applications(app_key) ON DELETE SET NULL,
    alert_name              TEXT NOT NULL,
    severity                TEXT NOT NULL CHECK (severity IN ('info', 'warning', 'critical')),
    summary_redacted        TEXT NOT NULL,
    labels_json             JSONB NOT NULL DEFAULT '{}'::jsonb,
    fired_at                TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    resolved_at             TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS idx_alert_events_fired ON alert_events (fired_at DESC);
