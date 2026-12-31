# TraceLens Streamlit Dashboard Guide (Phase 6)

Pure-Python dark-themed multipage observability UI built with **Streamlit + Plotly + Pandas**.

- **Architecture:** Connects **exclusively** to the authenticated FastAPI REST API (`TRACELENS_API_URL`) using a scoped `X-API-Key`. Never accesses PostgreSQL or ClickHouse directly.
- **Privacy:** Explicitly strips `prompt_redacted`, `completion_redacted`, `api_key`, `key_hash`, and embedding vectors before rendering any UI component.

## Pages

1. **Overview** — Total spans/traces, known cost, avg/P95 latency, error rate, token totals, evaluation status counts, drift badge, firing alert count, latency histogram, and recent alerts.
2. **Trace Explorer** — Trace ID search/selector, hierarchy-preserving nested span **waterfall** chart, span metadata table, and linked evaluation spans.
3. **Cost Analytics** — Known cost vs unpriced (`unknown`) spans, cost by model, input vs output tokens by user, hourly known cost trend, and attribution breakdown table.
4. **Evaluation Dashboard** — Faithfulness, answer relevance, toxicity, and PII findings, skipped/failed counts, score distributions, and clear labeling distinguishing deterministic heuristic baselines from optional DeepEval/RAGAS judges.
5. **Drift Monitoring** — Operational, quality, and semantic PSI cards, baseline vs current distribution bars, drift history trend, versioned baselines table, and model/config change indicators.
6. **Alert History** — Firing/resolved counts, severity & status filters, and redacted alert event table.

## Configuration

| Variable | Default | Description |
|---|---|---|
| `TRACELENS_API_URL` | `http://127.0.0.1:8000` (`http://api:8000` in Compose) | FastAPI base URL |
| `TRACELENS_DASHBOARD_API_KEY` | *(empty — entered via sidebar)* | Optional scoped `read`/`admin` key |
| `TRACELENS_DASHBOARD_TIMEOUT_SECONDS` | `10` | Per-request timeout |
| `TRACELENS_DASHBOARD_CACHE_TTL_SECONDS` | `30` | Read-only cache TTL |
| `DASHBOARD_PORT` | `8501` | Host port bound to `127.0.0.1` |

## Run with Docker Compose

```powershell
docker compose --env-file .env -f infrastructure/docker-compose.yml `
  --profile infra --profile collector --profile observability --profile mock-slack `
  --profile core --profile eval --profile drift --profile dashboard up -d --build
```

Open `http://127.0.0.1:8501`, enter a scoped **read** API key in the sidebar, and explore live telemetry.
