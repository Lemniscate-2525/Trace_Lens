# TraceLens Drift Detection & Alerting (Phase 5)

## Architecture

```text
ClickHouse (spans FINAL, eval_spans FINAL, prompt_embeddings FINAL)
  -> services/drift/worker.py (independent daemon, :9102/health + /metrics)
  -> PostgreSQL (drift_baselines, drift_snapshots, alert_events)
  -> Prometheus (:9090, 15s scrape/eval) -> Alertmanager (:9093) -> Mock Slack (:9094)
```

## Drift Categories

1. **Operational drift:** `latency_ms`, `input_tokens`, `output_tokens`, `cost_per_request`, `error_rate` (plus `throughput_base_rpm` / `throughput_curr_rpm` metadata).
2. **Evaluation quality drift:** `eval_faithfulness`, `eval_answer_relevancy`, `toxicity_rate`, `pii_leakage_rate`.
3. **Semantic drift:** `semantic_query_clusters` using `sentence-transformers` (`all-MiniLM-L6-v2` CPU, lazy singleton) + deterministic spherical k-means centroids derived from baseline embeddings.
4. **Configuration/model changes:** Tracks model name/pricing version additions & removals separately (`model_changed` flag + `config_diff`), distinct from statistically demonstrated quality degradation.

## Statistical Methods & Limitations

- **PSI Formula:** `sum((P_curr - P_base) * ln(P_curr / P_base))`
  - `< 0.10`: `ok`
  - `0.10 – 0.25`: `warning`
  - `>= 0.25`: `critical`
- **Stable baseline bins:** Quantile edges computed from baseline values and stored in `drift_baselines.params_json`.
- **Zero-frequency & unseen bins:** Epsilon smoothing (`eps=1e-4`) followed by renormalization keeps log ratios finite; unseen current categories bucket into `__unseen__`.
- **Minimum sample size:** Default `min_samples=30` per window. Smaller windows return `status="insufficient_data"` with `psi_value=NULL` and never trigger alerts.
- **Limitations:** PSI quantifies distributional divergence — it does **not** prove causation or model degradation by itself. Always inspect quality drift alongside configuration changes.

## Privacy Policy

- Semantic drift strictly enforces `applications.capture_raw_content`. When OFF (default), checks return `status="skipped"`, `skip_reason="content_unavailable"` without embedding or reconstructing prompts.
- Embeddings are stored solely in `tracelens.prompt_embeddings` (`ReplacingMergeTree`) for cache reuse and are **never** exposed through REST APIs.

## Alerting & Recovery

- `alertmanager.yml` groups by `["alertname", "app_id", "category", "severity"]` for app-level isolation and deduplication.
- `repeat_interval: 15m` enforces cooldown; `send_resolved: true` delivers recovery notifications.
- Warning alerts are inhibited when a critical alert fires for the same `(app_id, category)`.
- Alert annotations include metric name, PSI value, sample counts, and window — never raw prompts or PII.

## Reproduction

```powershell
# Start full stack including drift worker
docker compose --env-file .env -f infrastructure/docker-compose.yml `
  --profile infra --profile collector --profile observability --profile mock-slack --profile core --profile eval --profile drift up -d --build

# Run unit + live integration + alerting tests
.venv\Scripts\pytest.exe tests/drift
```
