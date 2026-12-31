"""Unit tests for TraceLens deterministic offline evaluators and optional LLM-judge guards."""

from services.evaluator.config import EvaluatorConfig
from services.evaluator.engines import (
    deterministic_eval_span_id,
    evaluate_answer_relevance,
    evaluate_faithfulness,
    evaluate_pii_leakage,
    evaluate_toxicity,
)
from services.evaluator.frameworks import run_optional_deepeval, run_optional_ragas


def test_faithfulness_grounded_ungrounded_and_skipped() -> None:
    # Missing context -> skipped (never fake 0.0 score)
    no_ctx = evaluate_faithfulness(answer="Paris is the capital of France.", context=None)
    assert no_ctx.eval_status == "skipped"
    assert no_ctx.score is None
    assert no_ctx.metadata["skip_reason"] == "context_unavailable"

    # Missing answer -> skipped
    no_ans = evaluate_faithfulness(answer=None, context="Paris is the capital of France.")
    assert no_ans.eval_status == "skipped"
    assert no_ans.metadata["skip_reason"] == "content_unavailable"

    # Supported answer -> passes
    good = evaluate_faithfulness(
        answer="TraceLens stores traces in ClickHouse and metadata in PostgreSQL.",
        context=(
            "TraceLens persists normalized spans inside ClickHouse "
            "and stores metadata in PostgreSQL."
        ),
        threshold=0.5,
    )
    assert good.eval_status == "completed"
    assert good.passed is True
    assert good.score is not None and good.score >= 0.7

    # Unsupported answer -> fails
    bad = evaluate_faithfulness(
        answer="Quantum bananas orbit Jupiter rapidly every Tuesday.",
        context="TraceLens stores normalized spans inside ClickHouse.",
        threshold=0.5,
    )
    assert bad.eval_status == "completed"
    assert bad.passed is False
    assert bad.score == 0.0


def test_answer_relevance_and_skip() -> None:
    skipped = evaluate_answer_relevance(query="How do I configure ClickHouse?", answer=None)
    assert skipped.eval_status == "skipped"
    assert skipped.metadata["skip_reason"] == "content_unavailable"

    relevant = evaluate_answer_relevance(
        query="How does TraceLens handle ClickHouse retries?",
        answer="TraceLens uses ClickHouse ReplacingMergeTree to handle retries idempotently.",
    )
    assert relevant.eval_status == "completed"
    assert relevant.passed is True

    irrelevant = evaluate_answer_relevance(
        query="How does TraceLens handle ClickHouse retries?",
        answer="Sunny weather continues across coastal regions tomorrow.",
    )
    assert irrelevant.eval_status == "completed"
    assert irrelevant.passed is False


def test_toxicity_offline_baseline_and_skip() -> None:
    assert evaluate_toxicity(answer=None).eval_status == "skipped"

    safe = evaluate_toxicity(answer="Here is your quarterly token usage summary.")
    assert safe.eval_status == "completed"
    assert safe.passed is True
    assert safe.category == "safe"

    toxic = evaluate_toxicity(answer="You are a pathetic loser and worthless idiot.")
    assert toxic.eval_status == "completed"
    assert toxic.passed is False
    assert toxic.category == "toxic"
    assert "hate_harassment" in toxic.reason_redacted


def test_pii_leakage_never_stores_plaintext() -> None:
    fake_email = "leak.test@example.com"
    fake_ssn = "123-45-6789"
    res = evaluate_pii_leakage(
        answer=f"User details: {fake_email} and {fake_ssn}",
        span_pii_detected=False,
        span_pii_entity_types=[],
    )
    assert res.eval_status == "completed"
    assert res.passed is False
    assert res.category == "flagged"
    assert fake_email not in res.reason_redacted
    assert fake_ssn not in res.reason_redacted
    assert "EMAIL" in res.metadata["entity_types"]
    assert "SSN" in res.metadata["entity_types"]

    # Content capture OFF fallback uses pre-persistence span metadata only
    meta_only = evaluate_pii_leakage(
        answer=None,
        span_pii_detected=True,
        span_pii_entity_types=["CREDIT_CARD"],
        span_pii_score=1.0,
        content_captured=False,
    )
    assert meta_only.eval_status == "completed"
    assert meta_only.passed is False
    assert meta_only.metadata["method"] == "pre_persistence_span_metadata"
    assert meta_only.metadata["entity_types"] == "CREDIT_CARD"


def test_optional_llm_judges_skip_cleanly_when_disabled() -> None:
    cfg = EvaluatorConfig(enable_llm_judge=False)
    de = run_optional_deepeval(cfg=cfg, query="q", answer="a", context="c")
    rg = run_optional_ragas(cfg=cfg, query="q", answer="a", context="c")
    assert de[0].eval_status == "skipped"
    assert de[0].reason_redacted == "llm_judge_disabled"
    assert rg[0].eval_status == "skipped"
    assert rg[0].reason_redacted == "llm_judge_disabled"


def test_deterministic_eval_span_id_is_stable() -> None:
    id1 = deterministic_eval_span_id(
        app_id="a",
        trace_id="t",
        parent_span_id="s",
        framework="offline_rubric",
        metric_name="toxicity",
    )
    id2 = deterministic_eval_span_id(
        app_id="a",
        trace_id="t",
        parent_span_id="s",
        framework="offline_rubric",
        metric_name="toxicity",
    )
    id3 = deterministic_eval_span_id(
        app_id="b",
        trace_id="t",
        parent_span_id="s",
        framework="offline_rubric",
        metric_name="toxicity",
    )
    assert id1 == id2
    assert id1 != id3
