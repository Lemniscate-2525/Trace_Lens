# TraceLens — Self-Hosted LLM Observability & Evaluation Platform (`v1.0`)

A **Python-first**, privacy-by-default, self-hosted observability and evaluation platform for LLM applications, instrumented via OpenTelemetry GenAI semantic conventions and orchestrated with Docker Compose.

## Architecture

```mermaid
flowchart LR
    SDK["LLM Apps + instrumentation/<br/>(OpenAI, Anthropic, Google GenAI,<br/>LangChain, LlamaIndex, vLLM)"] -->|"OTLP/HTTP :4318"| OTEL["OTel Collector<br/>(SemConv • Tail Sampling • Batch)"]
    OTEL -->|"OTLP/HTTP Protobuf<br/>+ X-Collector-Token"| API["services/api (FastAPI :8000)<br/>Auth • Redact PII • Cost • Sampling"]
    API -->|"ReplacingMergeTree FINAL"| CH[("ClickHouse :8123<br/>spans • eval_spans • prompt_embeddings")]
    API -->|"Metadata & eval_jobs"| PG[("PostgreSQL :5433<br/>apps • keys • pricing • baselines • alerts")]
    EVAL["services/evaluator (:9101)<br/>SKIP LOCKED • Offline Rubrics • PII"] -->|"Poll jobs"| PG
    EVAL -->|"Idempotent eval_spans"| CH
    DRIFT["services/drift (:9102)<br/>PSI • sentence-transformers"] -->|"Read windows / cache"| CH
    DRIFT -->|"Baselines & snapshots"| PG
    API & EVAL & DRIFT & OTEL -.->|"/metrics"| PROM["Prometheus (:9090)"]
    PROM --> AM["Alertmanager (:9093)"]
    AM -->|"FIRING / RESOLVED"| SLACK["Mock Slack (:9094) / Slack Webhook"]
    UI["apps/dashboard (Streamlit :8501)<br/>API-Only Dark UI"] -->|"Authenticated REST"| API
```

## Key Capabilities

- **Telemetry Edge & Ingestion:** OpenTelemetry Collector Contrib + FastAPI `/v1/traces` (`application/x-protobuf` & strict official OTLP `application/json`), two-layer multi-tenant identity propagation, separated operational vs. PII-aware sampling, versioned cost attribution (`unknown` pricing never silently `$0`).
- **Six Modular SDK Adapters (`instrumentation/`):** OpenAI, Anthropic, Google GenAI, LangChain, LlamaIndex, and vLLM (OpenAI-compatible HTTP) with nested hierarchy preservation, **zero double counting**, streaming TTFT, default content capture OFF, and scrubbed exception recording.
- **Idempotent Analytics Storage:** ClickHouse `ReplacingMergeTree` (`spans`, `eval_spans`, `prompt_embeddings`) queried with `FINAL` + PostgreSQL control plane (`eval_jobs` `FOR UPDATE SKIP LOCKED`, `drift_baselines`, `drift_snapshots`, `alert_events`).
- **Asynchronous Evaluation (`services/evaluator/`):** Faithfulness, answer relevance, toxicity lexical baseline, and PII leakage (reusing Phase 2 redaction or pre-persistence metadata) plus optional DeepEval/RAGAS LLM-judge hooks.
- **Drift Detection & Alerting (`services/drift/`):** Operational, quality, semantic (`sentence-transformers/all-MiniLM-L6-v2` + spherical k-means + `__unseen__` OOD gating), and separate model/config change tracking, feeding Prometheus → Alertmanager → Slack with deduplication, cooldown, and recovery notifications.
- **Streamlit Dashboard (`apps/dashboard/`):** Pure-Python dark-themed 6-page UI (Overview, Trace Explorer waterfall, Cost Analytics, Evaluation Dashboard, Drift Monitoring, Alert History) talking exclusively to FastAPI REST endpoints with prompt/completion/embedding scrubbing.

## Quick Start

```powershell
# 1. Configure local environment (never commit .env)
Copy-Item .env.example .env

# 2. Start all 10 services
docker compose --env-file .env -f infrastructure/docker-compose.yml `
  --profile infra --profile collector --profile observability --profile mock-slack `
  --profile core --profile eval --profile drift --profile dashboard up -d --build

# 3. Generate synthetic demo traffic & mint temporary read keys
.venv\Scripts\python.exe -m demo.traffic_generator --count 16 --seed 42 --provision-keys

# 4. Open http://127.0.0.1:8501 and paste a printed tl_read_... key in the sidebar
```

## Documentation

- [Architecture & Identity/Sampling Design](docs/architecture.md)
- [Ingestion Pipeline & ClickHouse Idempotency](docs/ingestion-pipeline.md)
- [SDK Instrumentation Guide](docs/instrumentation.md)
- [Evaluation Worker & Methodology](docs/evaluation.md)
- [Drift Detection & Alerting](docs/drift-detection.md)
- [Streamlit Dashboard Guide](docs/dashboard.md)
- [REST API Reference](docs/api-reference.md)
- [Infrastructure & Compose Profiles](docs/infrastructure.md)
- [Security Baseline](docs/security.md)
- [Operations & Deployment Runbook](docs/runbook.md)

## Verification & Tests

```powershell
.venv\Scripts\ruff.exe check common services instrumentation apps tests demo
.venv\Scripts\ruff.exe format --check common services instrumentation apps tests demo
.venv\Scripts\pytest.exe tests/
```

## Known Limitations

- Cloud LLM SDK tests and local RAG demo use mocked responses by default (no paid API keys required).
- Default `offline_rubric` evaluators are deterministic heuristic baselines; real DeepEval/RAGAS LLM-judge calls are opt-in.
- Default `tracelens-drift` Docker image sets `INSTALL_SENTENCE_TRANSFORMERS=false` to conserve laptop RAM; real `all-MiniLM-L6-v2` CPU inference is verified via `demo/verify_real_embeddings.py` inside `.venv` (and can be baked into the image with `--build-arg INSTALL_SENTENCE_TRANSFORMERS=true`).
- Multi-app dashboard comparison requires switching the active scoped `X-API-Key` in the sidebar.
