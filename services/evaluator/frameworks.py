"""Optional DeepEval and RAGAS LLM-judge adapters.

Kept strictly optional and isolated from the default deterministic offline execution path.
Never calls external LLM APIs unless `TRACELENS_ENABLE_LLM_JUDGE=true` AND credentials are present.
"""

from __future__ import annotations

import importlib.util
import os

from services.evaluator.config import EvaluatorConfig
from services.evaluator.engines import EvaluationOutcome


def _skipped(framework: str, metric_name: str, reason: str, threshold: float) -> EvaluationOutcome:
    return EvaluationOutcome(
        framework=framework,
        metric_name=metric_name,
        eval_status="skipped",
        score=None,
        passed=None,
        category="skipped",
        threshold=threshold,
        reason_redacted=reason,
        evaluator_version="v1-optional-llm",
        judge_model="unavailable",
        metadata={"skip_reason": reason},
    )


def run_optional_deepeval(
    *,
    cfg: EvaluatorConfig,
    query: str | None,
    answer: str | None,
    context: str | None,
) -> list[EvaluationOutcome]:
    """Run optional DeepEval metrics when LLM judge mode and dependency are enabled."""
    if not cfg.enable_llm_judge:
        return [
            _skipped("deepeval", "faithfulness", "llm_judge_disabled", cfg.faithfulness_threshold)
        ]
    if importlib.util.find_spec("deepeval") is None:
        return [
            _skipped("deepeval", "faithfulness", "missing_dependency", cfg.faithfulness_threshold)
        ]
    if not os.environ.get("OPENAI_API_KEY"):
        return [_skipped("deepeval", "faithfulness", "missing_api_key", cfg.faithfulness_threshold)]
    if not query or not answer:
        return [
            _skipped("deepeval", "faithfulness", "content_unavailable", cfg.faithfulness_threshold)
        ]
    if not context:
        return [
            _skipped("deepeval", "faithfulness", "context_unavailable", cfg.faithfulness_threshold)
        ]

    from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
    from deepeval.test_case import LLMTestCase

    test_case = LLMTestCase(input=query, actual_output=answer, retrieval_context=[context])
    results: list[EvaluationOutcome] = []
    for metric_name, metric, threshold in (
        (
            "faithfulness",
            FaithfulnessMetric(threshold=cfg.faithfulness_threshold),
            cfg.faithfulness_threshold,
        ),
        (
            "answer_relevancy",
            AnswerRelevancyMetric(threshold=cfg.relevance_threshold),
            cfg.relevance_threshold,
        ),
    ):
        metric.measure(test_case)
        score = float(metric.score) if metric.score is not None else None
        passed = bool(metric.is_successful()) if score is not None else None
        results.append(
            EvaluationOutcome(
                framework="deepeval",
                metric_name=metric_name,
                eval_status="completed",
                score=round(score, 4) if score is not None else None,
                passed=passed,
                category="pass" if passed else "fail",
                threshold=threshold,
                reason_redacted=str(getattr(metric, "reason", ""))[:256],
                evaluator_version="deepeval-live",
                judge_model=str(getattr(metric, "evaluation_model", "external-judge")),
            )
        )
    return results


def run_optional_ragas(
    *,
    cfg: EvaluatorConfig,
    query: str | None,
    answer: str | None,
    context: str | None,
) -> list[EvaluationOutcome]:
    """Run optional RAGAS metrics when LLM judge mode and dependency are enabled."""
    if not cfg.enable_llm_judge:
        return [_skipped("ragas", "faithfulness", "llm_judge_disabled", cfg.faithfulness_threshold)]
    if importlib.util.find_spec("ragas") is None:
        return [_skipped("ragas", "faithfulness", "missing_dependency", cfg.faithfulness_threshold)]
    if not os.environ.get("OPENAI_API_KEY"):
        return [_skipped("ragas", "faithfulness", "missing_api_key", cfg.faithfulness_threshold)]
    if not query or not answer:
        return [
            _skipped("ragas", "faithfulness", "content_unavailable", cfg.faithfulness_threshold)
        ]
    if not context:
        return [
            _skipped("ragas", "faithfulness", "context_unavailable", cfg.faithfulness_threshold)
        ]

    # Delegated live RAGAS execution requires optional `ragas` extra + OPENAI_API_KEY.
    return [
        _skipped("ragas", "faithfulness", "ragas_live_not_configured", cfg.faithfulness_threshold)
    ]
