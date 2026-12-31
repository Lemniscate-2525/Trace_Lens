-- TraceLens PostgreSQL Migration 003 (Phase 4)
-- Adds explicit 'skipped' status, skip_reason, and completed_at to eval_jobs.

ALTER TABLE eval_jobs DROP CONSTRAINT IF EXISTS eval_jobs_status_check;

ALTER TABLE eval_jobs
    ADD CONSTRAINT eval_jobs_status_check
    CHECK (status IN ('queued', 'running', 'done', 'skipped', 'failed', 'dead_letter'));

ALTER TABLE eval_jobs
    ADD COLUMN IF NOT EXISTS skip_reason TEXT NOT NULL DEFAULT '',
    ADD COLUMN IF NOT EXISTS completed_at TIMESTAMPTZ;

CREATE INDEX IF NOT EXISTS idx_eval_jobs_app_status
    ON eval_jobs (app_id, status, created_at DESC);
