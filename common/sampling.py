"""Application-level PII-aware and deterministic evaluation sampling.

Sampling Responsibility Split (Refinement 2):
  - OTel Collector `tail_sampling` performs operational trace-level sampling ONLY
    (ERROR traces, slow traces, baseline probabilistic sample).
  - FastAPI runs this module AFTER pre-persistence PII redaction to:
      1. Force-persist and priority-1 enqueue any span where PII was detected.
      2. Force-persist and priority-2 enqueue any ERROR span.
      3. Apply deterministic hash-based per-app `eval_sample_rate` on `trace_id`
         for healthy spans so retries never flip-flop or create duplicate eval jobs.
"""

from __future__ import annotations

import hashlib

from common.models import SamplingDecision, StatusCode

DEFAULT_EVAL_FRAMEWORKS = ["offline_rubric", "custom_pii"]


def _deterministic_bucket(app_id: str, trace_id: str) -> float:
    """Map (app_id, trace_id) deterministically to [0.0, 1.0)."""
    digest = hashlib.sha256(f"{app_id}:{trace_id}".encode()).digest()
    value = int.from_bytes(digest[:8], "big")
    return value / float(1 << 64)


def decide_app_sampling(
    *,
    app_id: str,
    trace_id: str,
    status_code: StatusCode,
    pii_detected: bool,
    eval_sample_rate: float,
) -> SamplingDecision:
    """Return the application-level persistence & eval enqueue decision."""
    if pii_detected:
        return SamplingDecision(
            persist=True,
            enqueue_eval=True,
            app_sampling_reason="pii_force",
            trigger_reason="pii_force",
            priority=1,
            frameworks=list(DEFAULT_EVAL_FRAMEWORKS),
        )

    if status_code == "ERROR":
        return SamplingDecision(
            persist=True,
            enqueue_eval=True,
            app_sampling_reason="error_force",
            trigger_reason="error_force",
            priority=2,
            frameworks=list(DEFAULT_EVAL_FRAMEWORKS),
        )

    clamped_rate = max(0.0, min(1.0, eval_sample_rate))
    if clamped_rate > 0.0 and _deterministic_bucket(app_id, trace_id) < clamped_rate:
        return SamplingDecision(
            persist=True,
            enqueue_eval=True,
            app_sampling_reason="eval_sample",
            trigger_reason="eval_sample",
            priority=5,
            frameworks=list(DEFAULT_EVAL_FRAMEWORKS),
        )

    return SamplingDecision(
        persist=True,
        enqueue_eval=False,
        app_sampling_reason="none",
        trigger_reason=None,
        priority=5,
        frameworks=[],
    )
