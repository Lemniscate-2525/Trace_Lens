# TraceLens Operations & Deployment Runbook (v1.0)

## 1. Prerequisites

- Docker Desktop / Engine `>= 24` with Docker Compose v2 (`>= 8 GB` RAM recommended; stack idles at `~664 MiB`).
- Python `3.12+` and `uv` (for running tests, examples, and optional local CPU `sentence-transformers` inference).
- Ports free on `127.0.0.1`: `4317`, `4318`, `5433`, `8000`, `8123`, `8501`, `8888`, `9000`, `9090`, `9093`, `9094`, `9101`, `9102`, `13133`.

## 2. Fresh Deployment

```powershell
# 1. Copy env template and replace CHANGE_ME_* values with strong random secrets
Copy-Item .env.example .env

# 2. Validate Compose configuration
docker compose --env-file .env -f infrastructure/docker-compose.yml `
  --profile infra --profile collector --profile observability --profile mock-slack `
  --profile core --profile eval --profile drift --profile dashboard config --quiet

# 3. Start all 10 services
docker compose --env-file .env -f infrastructure/docker-compose.yml `
  --profile infra --profile collector --profile observability --profile mock-slack `
  --profile core --profile eval --profile drift --profile dashboard up -d --build
```

*(Note: Fresh empty volumes automatically execute `database/clickhouse/001_init.sql` and `database/postgres/001_init.sql` + `002_seed_reference.sql`, which already reflect all Phase 1–5 migrations.)*

## 3. Existing Volume Migrations

If upgrading an older database volume in place, apply migrations in order:
- ClickHouse: `002_cost_status.sql`, `003_spans_replacing_mergetree.sql`, `004_eval_spans_replacing_mergetree.sql`, `005_prompt_embeddings_idempotent.sql`
- PostgreSQL: `003_eval_jobs_skipped.sql`, `004_drift_baselines.sql`

## 4. Provisioning Scoped API Keys & Generating Demo Traffic

```powershell
# Generates deterministic synthetic traffic for demo-support-bot & demo-rag-assistant
# and prints fresh temporary READ API keys (SHA-256 hashed in PostgreSQL only)
.venv\Scripts\python.exe -m demo.traffic_generator --count 16 --seed 42 --provision-keys

# Run offline RAG hierarchy demo (mocked generation)
.venv\Scripts\python.exe -m demo.rag_demo
```

Open **`http://127.0.0.1:8501`** and enter the printed `tl_read_...` key in the sidebar.

## 5. Health Checks & Monitoring

| Component | Endpoint | Expected |
|---|---|---|
| FastAPI | `GET http://127.0.0.1:8000/health/ready` | `{"status":"ready","postgres":true,"clickhouse":true}` |
| ClickHouse | `GET http://127.0.0.1:8123/ping` | `Ok.` |
| OTel Collector | `GET http://127.0.0.1:13133/` | `{"status":"Server available",...}` |
| Evaluator | `GET http://127.0.0.1:9101/health` | `{"status":"ok"}` |
| Drift | `GET http://127.0.0.1:9102/health` | `{"status":"ok"}` |
| Prometheus | `GET http://127.0.0.1:9090/api/v1/targets` | All 7 jobs `up` |
| Alertmanager | `GET http://127.0.0.1:9093/-/healthy` | `OK` |
| Mock Slack | `GET http://127.0.0.1:9094/messages` | Captured webhook alerts |
| Dashboard | `GET http://127.0.0.1:8501/_stcore/health` | `ok` |

## 6. Verification & Acceptance Tests

```powershell
# Ruff lint & format
.venv\Scripts\ruff.exe check common services instrumentation apps tests demo
.venv\Scripts\ruff.exe format --check common services instrumentation apps tests demo

# Full pytest regression suite (Phases 2-7)
.venv\Scripts\pytest.exe tests/

# Timed synthetic PII regression alert test (< 5 min SLA)
.venv\Scripts\python.exe -m demo.inject_pii_regression

# Real CPU sentence-transformers embedding & cache reuse verification
.venv\Scripts\python.exe -m demo.verify_real_embeddings
```

## 7. Troubleshooting

- **Port `5432` already in use on Windows:** TraceLens uses `POSTGRES_HOST_PORT=5433` on the host while containers communicate on internal `postgres:5432`.
- **Docker Desktop pipe error:** Ensure Docker Desktop Linux engine is running (`docker info`).
- **Missing semantic drift scores:** Confirm `applications.capture_raw_content = TRUE` for the target app (defaults to `FALSE` by design) and at least `TRACELENS_DRIFT_MIN_SAMPLES` (`30`) spans exist in both windows.
- **No evaluation scores:** Default `capture_raw_content = FALSE` intentionally skips text evaluators (`content_unavailable`) while still running metadata-based PII checks.

## 8. Shutdown & Cleanup

```powershell
# Stop containers (preserve data volumes)
docker compose --env-file .env -f infrastructure/docker-compose.yml `
  --profile infra --profile collector --profile observability --profile mock-slack `
  --profile core --profile eval --profile drift --profile dashboard down

# DESTRUCTIVE: remove all volumes and reset databases
docker compose --env-file .env -f infrastructure/docker-compose.yml `
  --profile infra --profile collector --profile observability --profile mock-slack `
  --profile core --profile eval --profile drift --profile dashboard down -v
```
