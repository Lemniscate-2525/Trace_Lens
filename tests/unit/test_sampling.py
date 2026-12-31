"""Unit tests for application-level PII-aware and deterministic eval sampling."""

from common.sampling import decide_app_sampling


def test_pii_forces_priority_1_eval_even_at_zero_sample_rate() -> None:
    decision = decide_app_sampling(
        app_id="demo-app",
        trace_id="a" * 32,
        status_code="OK",
        pii_detected=True,
        eval_sample_rate=0.0,
    )
    assert decision.persist is True
    assert decision.enqueue_eval is True
    assert decision.app_sampling_reason == "pii_force"
    assert decision.trigger_reason == "pii_force"
    assert decision.priority == 1


def test_error_forces_priority_2_eval() -> None:
    decision = decide_app_sampling(
        app_id="demo-app",
        trace_id="b" * 32,
        status_code="ERROR",
        pii_detected=False,
        eval_sample_rate=0.0,
    )
    assert decision.enqueue_eval is True
    assert decision.app_sampling_reason == "error_force"
    assert decision.priority == 2


def test_healthy_eval_sampling_is_deterministic_across_retries() -> None:
    d1 = decide_app_sampling(
        app_id="demo-app",
        trace_id="c" * 32,
        status_code="OK",
        pii_detected=False,
        eval_sample_rate=0.5,
    )
    d2 = decide_app_sampling(
        app_id="demo-app",
        trace_id="c" * 32,
        status_code="OK",
        pii_detected=False,
        eval_sample_rate=0.5,
    )
    assert d1 == d2


def test_sample_rate_boundaries() -> None:
    d_zero = decide_app_sampling(
        app_id="demo-app",
        trace_id="d" * 32,
        status_code="OK",
        pii_detected=False,
        eval_sample_rate=0.0,
    )
    d_one = decide_app_sampling(
        app_id="demo-app",
        trace_id="d" * 32,
        status_code="OK",
        pii_detected=False,
        eval_sample_rate=1.0,
    )
    assert d_zero.enqueue_eval is False
    assert d_one.enqueue_eval is True
    assert d_one.app_sampling_reason == "eval_sample"
