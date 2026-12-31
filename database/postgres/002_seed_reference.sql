-- Reference non-secret seed data for Phase 1 verification.
-- NOTE: No plaintext API keys are seeded in SQL. Keys are provisioned securely in Phase 2.

INSERT INTO applications (app_key, name, description, capture_raw_content, eval_sample_rate)
VALUES
    ('demo-support-bot', 'Demo Support Bot', 'Synthetic multi-turn customer support assistant', FALSE, 0.25),
    ('demo-rag-assistant', 'Demo RAG Assistant', 'Synthetic retrieval-augmented internal Q&A assistant', FALSE, 0.25)
ON CONFLICT (app_key) DO NOTHING;

-- Reference placeholder pricing catalog (USD per 1M tokens; update via API/config as vendor rates change)
INSERT INTO model_pricing (provider, model, input_per_1m_usd, output_per_1m_usd, version)
VALUES
    ('openai', 'gpt-4o-mini', 0.150000, 0.600000, 'v1-dev'),
    ('openai', 'gpt-4o', 2.500000, 10.000000, 'v1-dev'),
    ('anthropic', 'claude-3-5-sonnet', 3.000000, 15.000000, 'v1-dev'),
    ('anthropic', 'claude-3-5-haiku', 0.800000, 4.000000, 'v1-dev'),
    ('gcp.vertex_ai', 'gemini-1.5-flash', 0.075000, 0.300000, 'v1-dev'),
    ('google', 'gemini-2.0-flash', 0.100000, 0.400000, 'v1-dev'),
    ('vllm', 'local-open-model', 0.000000, 0.000000, 'v1-dev')
ON CONFLICT (provider, model, version) DO NOTHING;
