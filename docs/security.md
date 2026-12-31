# TraceLens Security Baseline

1. **Secrets Management:**
   - Zero credentials, API keys, or Slack webhook URLs are stored in source control.
   - `.env` is gitignored; `.env.example` contains placeholders only.
   - PostgreSQL `api_keys` stores SHA-256 `key_hash` digests and a non-secret `key_prefix` only.

2. **Network Exposure:**
   - All Docker Compose host port mappings bind strictly to `127.0.0.1` so local dev services are not exposed on public network interfaces.
   - `mock-slack` runs as non-root UID `10001`.

3. **Opt-In Raw Content Capture:**
   - `TRACELENS_CAPTURE_RAW_CONTENT=false` globally and `applications.capture_raw_content = FALSE` by default.
   - `prompt_redacted` and `completion_redacted` in ClickHouse are nullable and only populated after explicit opt-in **and** pre-persistence PII redaction (implemented in Phase 2).

4. **Pre-Persistence PII Redaction & Safe Alerting:**
   - PII scanning and redaction (`common/pii.py`) execute inside FastAPI **before** any ClickHouse write or `eval_jobs` enqueue. Detects email, phone, synthetic SSN, Luhn-validated credit cards, bearer tokens, and provider-shaped API keys.
   - Structured logs (`common/logging.py`) automatically scrub API keys, bearer tokens, and sensitive fields.
   - Prometheus alert annotations and Slack messages contain only metric names, counts, `app_id`, and entity categories — never raw prompt/completion content.
   - `otel-collector` `debug` exporter uses `verbosity: basic` so span bodies are not dumped to logs.

5. **Payload Limits & Validation:**
   - OTel Collector enforces `max_request_body_size: 4194304` (4 MiB).
   - Mock Slack enforces `MAX_BODY_BYTES = 65536` (64 KiB) and JSON object validation.

6. **Synthetic PII Only:**
   - All tests and regression scripts use strictly generated synthetic PII (never real user data).
