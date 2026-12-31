# TraceLens Asynchronous Evaluation Worker (Phase 4)

## Architecture

```text
PostgreSQL eval_jobs (FOR UPDATE SKIP LOCKED)
  -> services/evaluator/worker.py (bounded thread pool, retries w/ exponential backoff, dead_letter)
  -> Reads safe/redacted snapshot from ClickHouse `tracelens.spans FINAL`
  -> Runs offline deterministic evaluators (faithfulness, answer_relevancy, toxicity, pii_leakage)
     + optional DeepEval / RAGAS when `TRACELENS_ENABLE_LLM_JUDGE=true`
  -> Writes idempotent results into ClickHouse `tracelens.eval_spans` (`ReplacingMergeTree(updated_at)`)
  -> Exposes Prometheus metrics on `:9101/metrics` and health on `:9101/health`
```

## Job Lifecycle & State Transitions

```text
queued -> running (attempts += 1, locked_by set)
  ├── success (≥1 completed outcome) -> done
  ├── all outcomes skipped / span missing -> skipped (skip_reason recorded)
  ├── error (attempts < max_attempts) -> queued (exponential backoff: base * 2^(attempts-1))
  └── error (attempts >= max_attempts) -> dead_letter (last_error scrubbed)
```

## Evaluator Matrix, Input Requirements & Limitations

| Evaluator | Framework | Required Inputs | Missing-Input Behaviour | Methodology & Limitations |
|---|---|---|---|---|
| **Faithfulness** | `offline_rubric` | `completion_redacted` + `retrieval_context` | `skipped` (`content_unavailable` / `context_unavailable`) | Token-grounding overlap ratio between answer and context; **heuristic baseline**, not semantic entailment |
| **Answer Relevance** | `offline_rubric` | `prompt_redacted` + `completion_redacted` | `skipped` (`content_unavailable`) | Normalized query-term coverage ratio; **heuristic baseline**, may miss paraphrased answers |
| **Toxicity** | `offline_rubric` | `completion_redacted` | `skipped` (`content_unavailable`) | Deterministic **lexical/pattern baseline** (severe threat, hate/harassment, insult); **NOT a semantic classifier** |
| **PII Leakage** | `custom_pii` | `completion_redacted` OR pre-persistence `pii_*` metadata | Always records metadata-level result (`clean`/`flagged`) | Reuses Phase 2 `common.pii.redact_text()`; never stores plaintext |
| **DeepEval (optional)** | `deepeval` | `prompt` + `completion` + `context` + `OPENAI_API_KEY` | `skipped` (`llm_judge_disabled` / `missing_dependency` / `missing_api_key`) | Delegates `FaithfulnessMetric` & `AnswerRelevancyMetric` when enabled |
| **RAGAS (optional)** | `ragas` | `prompt` + `completion` + `context` + `OPENAI_API_KEY` | `skipped` (`llm_judge_disabled` / `missing_dependency` / `missing_api_key`) | Optional external judge hook (not invoked by default) |

## Privacy Behaviour

- Raw prompt/completion capture remains **OFF by default**.
- Worker **never** reconstructs missing prompt, response, or retrieval context.
- `eval_spans` uses `ReplacingMergeTree(updated_at)` ordered by `(app_id, trace_id, parent_span_id, framework, metric_name)` so retries overwrite cleanly without duplicate rows.
- `score` is `Nullable(Float64)` so skipped evaluations store `NULL` instead of misleading `0.0`.
- All error messages, reasons, and metadata pass through `scrub_log_text()`.

## Configuration Variables

| Variable | Default | Description |
|---|---|---|
| `TRACELENS_EVAL_MODE` | `offline` | Default offline deterministic mode |
| `TRACELENS_ENABLE_LLM_JUDGE` | `false` | Enables optional DeepEval/RAGAS LLM-judge calls |
| `TRACELENS_EVAL_CONCURRENCY` | `2` | Worker thread concurrency |
| `TRACELENS_EVAL_POLL_INTERVAL_SECONDS` | `2.0` (`1.5` in Compose) | Poll sleep when queue is empty |
| `TRACELENS_EVAL_BACKOFF_BASE_SECONDS` | `5.0` | Base exponential backoff delay |
| `TRACELENS_EVAL_MAX_ATTEMPTS` | `3` | Retries before `dead_letter` |
| `EVALUATOR_METRICS_PORT` | `9101` | Prometheus `/metrics` and `/health` port |

## Start & Monitor

```powershell
docker compose --env-file .env -f infrastructure/docker-compose.yml `
  --profile infra --profile collector --profile observability --profile mock-slack --profile core --profile eval up -d --build

curl http://127.0.0.1:9101/health
curl http://127.0.0.1:9101/metrics
```
