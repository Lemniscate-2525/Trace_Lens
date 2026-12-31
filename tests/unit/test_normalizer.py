"""Unit tests for canonical GenAI semantic-convention normalizer."""

from common.normalizer import normalize_genai_attributes


def test_canonical_genai_attributes() -> None:
    res = normalize_genai_attributes(
        {"tracelens.app_id": "demo-support-bot", "deployment.environment.name": "staging"},
        {
            "gen_ai.provider.name": "anthropic",
            "gen_ai.operation.name": "chat",
            "gen_ai.request.model": "claude-3-5-sonnet",
            "gen_ai.response.model": "claude-3-5-sonnet-20241022",
            "gen_ai.usage.input_tokens": 120,
            "gen_ai.usage.output_tokens": 80,
            "gen_ai.response.finish_reasons": ["end_turn"],
            "enduser.id": "user-42",
            "custom.tag": "rag-v2",
        },
    )
    assert res.provider_name == "anthropic"
    assert res.operation_name == "chat"
    assert res.request_model == "claude-3-5-sonnet"
    assert res.response_model == "claude-3-5-sonnet-20241022"
    assert res.input_tokens == 120
    assert res.output_tokens == 80
    assert res.total_tokens == 200
    assert res.finish_reason == "end_turn"
    assert res.user_id == "user-42"
    assert res.environment == "staging"
    assert res.claimed_app_id == "demo-support-bot"
    assert res.extra_attributes == {"custom.tag": "rag-v2"}
    assert res.attributes_truncated is False


def test_legacy_genai_and_llm_mappings() -> None:
    res = normalize_genai_attributes(
        {"service.name": "legacy-app"},
        {
            "gen_ai.system": "google_genai",
            "llm.model_name": "gemini-2.0-flash",
            "gen_ai.usage.prompt_tokens": 50,
            "gen_ai.usage.completion_tokens": 25,
            "user.id": "u-legacy",
        },
    )
    assert res.provider_name == "google"
    assert res.request_model == "gemini-2.0-flash"
    assert res.input_tokens == 50
    assert res.output_tokens == 25
    assert res.total_tokens == 75
    assert res.claimed_app_id == "legacy-app"
    assert res.user_id == "u-legacy"


def test_forbidden_attributes_stripped_and_extra_truncated() -> None:
    attrs = {f"meta.k{i}": "x" * 20 for i in range(10)}
    attrs["api_key"] = "sk-should-never-appear-1234567890123456"
    attrs["x-api-key"] = "tl_ing_secretvalue"
    attrs["tracelens.app_key"] = "should-not-persist"
    attrs["big.note"] = "a" * 1000

    res = normalize_genai_attributes(
        {},
        attrs,
        max_extra_attributes=5,
        max_value_len=50,
    )
    assert "api_key" not in res.extra_attributes
    assert "x-api-key" not in res.extra_attributes
    assert "tracelens.app_key" not in res.extra_attributes
    assert len(res.extra_attributes) == 5
    assert res.attributes_truncated is True
