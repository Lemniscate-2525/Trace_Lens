# TraceLens Infrastructure Guide

## Docker Compose Profiles (Refinement 3)

Services are grouped into Compose profiles so you can boot only what you need within laptop RAM limits (host Docker VM measured at ~7.6 GB RAM):

| Profile | Services | Memory Limit | Ports (bound to `127.0.0.1`) |
|---|---|---|---|
| `infra` | `clickhouse`, `postgres` | `1280m` + `384m` = `1.66 GB` | `8123`, `9000`, `5433` (maps to container `5432`) |
| `collector` | `otel-collector` | `256m` | `4318` (HTTP), `4317` (gRPC), `13133` (health), `8888` (metrics) |
| `observability` | `prometheus`, `alertmanager` | `320m` + `128m` = `448 MB` | `9090`, `9093` |
| `mock-slack` | `mock-slack` | `128m` | `9094` |

**Total Phase 1 cap:** `~2.44 GB`, leaving ~5 GB headroom for upcoming Phases 2–6 (`api`, `evaluator`, `drift`, `dashboard`).

Planned future profiles (not yet added until implemented):
- `core` — `api` (`384m`)
- `eval` — `evaluator` (`512m`)
- `drift` — `drift` (`896m`, `sentence-transformers` CPU model)
- `dashboard` — `dashboard` (`384m`, Streamlit)

## Health Checks & Endpoints

- **ClickHouse:** `GET http://127.0.0.1:8123/ping` → `Ok.`
- **PostgreSQL:** `pg_isready -U tracelens -d tracelens`
- **OTel Collector:** `GET http://127.0.0.1:13133/` → `{"status":"Server available",...}` (Note: `otelcol-contrib` image is distroless, so health is probed from the host rather than via an in-container shell command.)
- **Prometheus:** `GET http://127.0.0.1:9090/-/healthy` → `Prometheus Server is Healthy.`
- **Alertmanager:** `GET http://127.0.0.1:9093/-/healthy` → `OK`
- **Mock Slack Receiver:** `GET http://127.0.0.1:9094/health` → `{"status":"ok",...}` · Inspect alerts at `GET /messages` · Reset with `DELETE /messages`

## Lifecycle Commands

```powershell
# Start incrementally (e.g., databases only)
docker compose --env-file .env -f infrastructure/docker-compose.yml --profile infra up -d

# Start full Phase 1 stack
docker compose --env-file .env -f infrastructure/docker-compose.yml `
  --profile infra --profile collector --profile observability --profile mock-slack up -d --build

# Stop containers (preserve data volumes)
docker compose --env-file .env -f infrastructure/docker-compose.yml `
  --profile infra --profile collector --profile observability --profile mock-slack down

# Full reset (DESTRUCTIVE: removes volumes and re-runs init SQL)
docker compose --env-file .env -f infrastructure/docker-compose.yml `
  --profile infra --profile collector --profile observability --profile mock-slack down -v
```

## Notes on Phase 1 Scrape Targets

`prometheus.yml` includes `tracelens-api`, `tracelens-evaluator`, and `tracelens-drift` targets so alert rules are pre-wired. In Phase 1, those three targets naturally show `DOWN` until Phases 2, 4, and 5 are implemented; all Phase 1 targets (`prometheus`, `alertmanager`, `otel-collector`, `mock-slack`) should report `UP`.
