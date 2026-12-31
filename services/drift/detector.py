"""Drift detection orchestrator across operational, quality, semantic, and config signals."""

from __future__ import annotations

import logging
import time
from collections import Counter
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np

from common.logging import log_event
from services.drift.config import DriftConfig
from services.drift.embeddings import assign_clusters, embed_texts, fit_spherical_kmeans
from services.drift.metrics import (
    DRIFT_ALERTS,
    DRIFT_BASELINE_SAMPLES,
    DRIFT_CHECKS,
    DRIFT_CHECKS_SKIPPED,
    DRIFT_DURATION,
    DRIFT_MODEL_CHANGED,
    DRIFT_PSI,
)
from services.drift.repository import (
    ActiveApp,
    DriftClickHouseRepo,
    DriftPostgresRepo,
    EvalWindowRow,
    SpanWindowRow,
)
from services.drift.stats import (
    PSIResult,
    compute_psi_categorical,
    compute_psi_numeric,
    compute_quantile_edges,
    detect_config_changes,
)

logger = logging.getLogger("tracelens.drift")


class DriftDetector:
    """Computes drift snapshots per active application while enforcing privacy & min samples."""

    def __init__(
        self,
        config: DriftConfig,
        pg_repo: DriftPostgresRepo,
        ch_repo: DriftClickHouseRepo,
        *,
        embed_fn=embed_texts,  # noqa: ANN001
    ) -> None:
        self.config = config
        self.pg = pg_repo
        self.ch = ch_repo
        self._embed_fn = embed_fn

    def _persist_result(
        self,
        *,
        app_id: str,
        category: str,
        metric_name: str,
        result: PSIResult,
        baseline_start: datetime,
        baseline_end: datetime,
        current_start: datetime,
        current_end: datetime,
        baseline_id: str | None = None,
        baseline_version: int | None = None,
        model_changed: bool = False,
        extra_summary: dict[str, Any] | None = None,
    ) -> None:
        DRIFT_CHECKS.labels(category=category, status=result.status).inc()
        if result.status in {"skipped", "insufficient_data"}:
            DRIFT_CHECKS_SKIPPED.labels(
                category=category, reason=result.skip_reason or result.status
            ).inc()
        else:
            DRIFT_PSI.labels(app_id=app_id, category=category, metric_name=metric_name).set(
                result.psi_value if result.psi_value is not None else 0.0
            )
            if result.status in {"warning", "critical"}:
                DRIFT_ALERTS.labels(severity=result.status, category=category).inc()
                summary = (
                    f"{metric_name} PSI={result.psi_value:.3f} ({result.status}) "
                    f"base_n={result.sample_count_baseline} curr_n={result.sample_count_current}"
                )
                self.pg.record_alert_event(
                    app_id=app_id,
                    alert_name=f"TraceLens{category.capitalize()}DriftPSI",
                    severity=result.status,
                    summary_redacted=summary,
                    labels={"app_id": app_id, "category": category, "metric_name": metric_name},
                )

        if result.sample_count_baseline > 0:
            DRIFT_BASELINE_SAMPLES.labels(app_id=app_id, metric_name=metric_name).set(
                result.sample_count_baseline
            )

        summary_json: dict[str, Any] = {
            "baseline_mean": result.baseline_mean,
            "current_mean": result.current_mean,
            "window_baseline_hours": self.config.baseline_hours,
            "window_current_minutes": self.config.current_minutes,
        }
        if extra_summary:
            summary_json.update(extra_summary)

        bins_json = {
            "edges": result.bin_edges,
            "categories": result.categories,
            "baseline_proportions": result.baseline_proportions,
            "current_proportions": result.current_proportions,
        }
        self.pg.record_snapshot(
            app_id=app_id,
            metric_name=metric_name,
            category=category,
            status=result.status,
            baseline_start=baseline_start,
            baseline_end=baseline_end,
            current_start=current_start,
            current_end=current_end,
            psi_value=result.psi_value,
            sample_count_baseline=result.sample_count_baseline,
            sample_count_current=result.sample_count_current,
            bins_json=bins_json,
            baseline_id=baseline_id,
            baseline_version=baseline_version,
            skip_reason=result.skip_reason,
            model_changed=model_changed,
            summary_json=summary_json,
        )

    def _run_numeric_metric(
        self,
        *,
        app_id: str,
        category: str,
        metric_name: str,
        baseline_values: list[float],
        current_values: list[float],
        baseline_start: datetime,
        baseline_end: datetime,
        current_start: datetime,
        current_end: datetime,
        model_changed: bool = False,
    ) -> PSIResult:
        existing = self.pg.get_latest_baseline(app_id=app_id, metric_name=metric_name)
        edges = None
        baseline_id = existing.id if existing else None
        baseline_version = existing.baseline_version if existing else 1
        if existing and existing.params_json.get("bin_edges"):
            edges = [float(x) for x in existing.params_json["bin_edges"]]

        res = compute_psi_numeric(
            baseline_values,
            current_values,
            bin_edges=edges,
            num_bins=self.config.num_bins,
            min_samples=self.config.min_samples,
            warning_threshold=self.config.psi_warning,
            critical_threshold=self.config.psi_critical,
        )
        if res.status not in {"insufficient_data", "skipped"} and existing is None:
            computed_edges = res.bin_edges or compute_quantile_edges(
                baseline_values, self.config.num_bins
            )
            baseline_id = self.pg.upsert_baseline(
                app_id=app_id,
                metric_name=metric_name,
                category=category,
                window_start=baseline_start,
                window_end=baseline_end,
                sample_count=len(baseline_values),
                params_json={"bin_edges": computed_edges, "mean": res.baseline_mean},
                baseline_version=1,
            )

        self._persist_result(
            app_id=app_id,
            category=category,
            metric_name=metric_name,
            result=res,
            baseline_start=baseline_start,
            baseline_end=baseline_end,
            current_start=current_start,
            current_end=current_end,
            baseline_id=baseline_id,
            baseline_version=baseline_version,
            model_changed=model_changed,
        )
        return res

    def _run_categorical_metric(
        self,
        *,
        app_id: str,
        category: str,
        metric_name: str,
        baseline_counts: dict[str, int],
        current_counts: dict[str, int],
        baseline_start: datetime,
        baseline_end: datetime,
        current_start: datetime,
        current_end: datetime,
        model_changed: bool = False,
        extra_summary: dict[str, Any] | None = None,
    ) -> PSIResult:
        res = compute_psi_categorical(
            baseline_counts,
            current_counts,
            min_samples=self.config.min_samples,
            warning_threshold=self.config.psi_warning,
            critical_threshold=self.config.psi_critical,
        )
        baseline_id = None
        if res.status not in {"insufficient_data", "skipped"}:
            baseline_id = self.pg.upsert_baseline(
                app_id=app_id,
                metric_name=metric_name,
                category=category,
                window_start=baseline_start,
                window_end=baseline_end,
                sample_count=res.sample_count_baseline,
                params_json={"categories": list(baseline_counts.keys())},
                baseline_version=1,
            )
        self._persist_result(
            app_id=app_id,
            category=category,
            metric_name=metric_name,
            result=res,
            baseline_start=baseline_start,
            baseline_end=baseline_end,
            current_start=current_start,
            current_end=current_end,
            baseline_id=baseline_id,
            baseline_version=1,
            model_changed=model_changed,
            extra_summary=extra_summary,
        )
        return res

    def _run_semantic_drift(
        self,
        *,
        app: ActiveApp,
        base_spans: list[SpanWindowRow],
        curr_spans: list[SpanWindowRow],
        baseline_start: datetime,
        baseline_end: datetime,
        current_start: datetime,
        current_end: datetime,
        model_changed: bool,
    ) -> PSIResult:
        if not self.config.enable_embeddings:
            res = PSIResult(
                status="skipped",
                psi_value=None,
                sample_count_baseline=0,
                sample_count_current=0,
                skip_reason="embeddings_disabled",
            )
            self._persist_result(
                app_id=app.app_key,
                category="semantic",
                metric_name="semantic_query_clusters",
                result=res,
                baseline_start=baseline_start,
                baseline_end=baseline_end,
                current_start=current_start,
                current_end=current_end,
                model_changed=model_changed,
            )
            return res

        # Strictly honor privacy policy: never embed when content capture is OFF.
        if not app.capture_raw_content:
            res = PSIResult(
                status="skipped",
                psi_value=None,
                sample_count_baseline=0,
                sample_count_current=0,
                skip_reason="content_unavailable",
            )
            self._persist_result(
                app_id=app.app_key,
                category="semantic",
                metric_name="semantic_query_clusters",
                result=res,
                baseline_start=baseline_start,
                baseline_end=baseline_end,
                current_start=current_start,
                current_end=current_end,
                model_changed=model_changed,
            )
            return res

        base_texts = [
            s
            for s in base_spans
            if s.content_captured and s.prompt_redacted and s.prompt_redacted.strip()
        ]
        curr_texts = [
            s
            for s in curr_spans
            if s.content_captured and s.prompt_redacted and s.prompt_redacted.strip()
        ]
        if len(base_texts) < self.config.min_samples or len(curr_texts) < self.config.min_samples:
            res = PSIResult(
                status="insufficient_data",
                psi_value=None,
                sample_count_baseline=len(base_texts),
                sample_count_current=len(curr_texts),
                skip_reason="insufficient_samples",
            )
            self._persist_result(
                app_id=app.app_key,
                category="semantic",
                metric_name="semantic_query_clusters",
                result=res,
                baseline_start=baseline_start,
                baseline_end=baseline_end,
                current_start=current_start,
                current_end=current_end,
                model_changed=model_changed,
            )
            return res

        # Check embedding-model consistency against stored baseline.
        existing = self.pg.get_latest_baseline(
            app_id=app.app_key, metric_name="semantic_query_clusters"
        )
        if (
            existing
            and existing.embedding_model
            and existing.embedding_model != self.config.embedding_model
        ):
            res = PSIResult(
                status="skipped",
                psi_value=None,
                sample_count_baseline=len(base_texts),
                sample_count_current=len(curr_texts),
                skip_reason="embedding_model_mismatch",
            )
            self._persist_result(
                app_id=app.app_key,
                category="semantic",
                metric_name="semantic_query_clusters",
                result=res,
                baseline_start=baseline_start,
                baseline_end=baseline_end,
                current_start=current_start,
                current_end=current_end,
                model_changed=model_changed,
            )
            return res

        def _get_vectors(rows: list[SpanWindowRow]) -> np.ndarray:
            ids = [r.span_id for r in rows]
            cached = self.ch.fetch_cached_embeddings(
                app_id=app.app_key,
                embedding_model=self.config.embedding_model,
                span_ids=ids,
            )
            missing = [r for r in rows if r.span_id not in cached]
            if missing:
                new_vecs = self._embed_fn(
                    [str(r.prompt_redacted) for r in missing],
                    model_name=self.config.embedding_model,
                )
                to_store = []
                for row, vec in zip(missing, new_vecs, strict=True):
                    cached[row.span_id] = vec
                    to_store.append(
                        (
                            row.span_id,
                            row.trace_id,
                            app.app_key,
                            row.user_id,
                            self.config.embedding_model,
                            0,
                            vec,
                        )
                    )
                self.ch.store_embeddings(to_store)
            return np.asarray([cached[r.span_id] for r in rows], dtype=np.float32)

        try:
            base_mat = _get_vectors(base_texts)
            curr_mat = _get_vectors(curr_texts)
        except ImportError:
            res = PSIResult(
                status="skipped",
                psi_value=None,
                sample_count_baseline=len(base_texts),
                sample_count_current=len(curr_texts),
                skip_reason="embedding_model_unavailable",
            )
            self._persist_result(
                app_id=app.app_key,
                category="semantic",
                metric_name="semantic_query_clusters",
                result=res,
                baseline_start=baseline_start,
                baseline_end=baseline_end,
                current_start=current_start,
                current_end=current_end,
                model_changed=model_changed,
            )
            return res

        centroids, base_labels = fit_spherical_kmeans(
            base_mat, num_clusters=self.config.num_clusters
        )
        curr_labels = assign_clusters(curr_mat, centroids, min_similarity=0.5)

        base_counts = {f"c{k}": int(v) for k, v in Counter(int(x) for x in base_labels).items()}
        curr_counts = {
            ("__unseen__" if int(k) == -1 else f"c{k}"): int(v)
            for k, v in Counter(int(x) for x in curr_labels).items()
        }

        res = compute_psi_categorical(
            base_counts,
            curr_counts,
            min_samples=self.config.min_samples,
            warning_threshold=self.config.psi_warning,
            critical_threshold=self.config.psi_critical,
        )
        baseline_id = self.pg.upsert_baseline(
            app_id=app.app_key,
            metric_name="semantic_query_clusters",
            category="semantic",
            embedding_model=self.config.embedding_model,
            window_start=baseline_start,
            window_end=baseline_end,
            sample_count=len(base_texts),
            params_json={"num_clusters": int(centroids.shape[0]), "base_counts": base_counts},
            baseline_version=1,
        )
        self._persist_result(
            app_id=app.app_key,
            category="semantic",
            metric_name="semantic_query_clusters",
            result=res,
            baseline_start=baseline_start,
            baseline_end=baseline_end,
            current_start=current_start,
            current_end=current_end,
            baseline_id=baseline_id,
            baseline_version=1,
            model_changed=model_changed,
            extra_summary={"embedding_model": self.config.embedding_model},
        )
        return res

    def run_for_app(
        self,
        app: ActiveApp,
        *,
        now: datetime | None = None,
    ) -> dict[str, PSIResult]:
        """Run operational, quality, semantic, and config drift checks for one app."""
        ref = now or datetime.now(UTC)
        current_end = ref
        current_start = ref - timedelta(minutes=self.config.current_minutes)
        baseline_end = current_start
        baseline_start = baseline_end - timedelta(hours=self.config.baseline_hours)

        base_spans = self.ch.fetch_spans_window(
            app_id=app.app_key, start_time=baseline_start, end_time=baseline_end
        )
        curr_spans = self.ch.fetch_spans_window(
            app_id=app.app_key, start_time=current_start, end_time=current_end
        )
        base_evals = self.ch.fetch_evals_window(
            app_id=app.app_key, start_time=baseline_start, end_time=baseline_end
        )
        curr_evals = self.ch.fetch_evals_window(
            app_id=app.app_key, start_time=current_start, end_time=current_end
        )

        # D. Configuration / model change detection (recorded separately from statistical drift).
        cfg_diff = detect_config_changes(
            baseline_models={s.model for s in base_spans},
            current_models={s.model for s in curr_spans},
            baseline_pricing_versions={s.pricing_version for s in base_spans},
            current_pricing_versions={s.pricing_version for s in curr_spans},
        )
        model_changed = bool(cfg_diff["changed"]) and bool(base_spans) and bool(curr_spans)
        DRIFT_MODEL_CHANGED.labels(app_id=app.app_key).set(1.0 if model_changed else 0.0)

        results: dict[str, PSIResult] = {}

        # A. Operational drift
        results["latency_ms"] = self._run_numeric_metric(
            app_id=app.app_key,
            category="operational",
            metric_name="latency_ms",
            baseline_values=[s.duration_ms for s in base_spans],
            current_values=[s.duration_ms for s in curr_spans],
            baseline_start=baseline_start,
            baseline_end=baseline_end,
            current_start=current_start,
            current_end=current_end,
            model_changed=model_changed,
        )
        results["input_tokens"] = self._run_numeric_metric(
            app_id=app.app_key,
            category="operational",
            metric_name="input_tokens",
            baseline_values=[float(s.input_tokens) for s in base_spans],
            current_values=[float(s.input_tokens) for s in curr_spans],
            baseline_start=baseline_start,
            baseline_end=baseline_end,
            current_start=current_start,
            current_end=current_end,
            model_changed=model_changed,
        )
        results["output_tokens"] = self._run_numeric_metric(
            app_id=app.app_key,
            category="operational",
            metric_name="output_tokens",
            baseline_values=[float(s.output_tokens) for s in base_spans],
            current_values=[float(s.output_tokens) for s in curr_spans],
            baseline_start=baseline_start,
            baseline_end=baseline_end,
            current_start=current_start,
            current_end=current_end,
            model_changed=model_changed,
        )
        results["cost_per_request"] = self._run_numeric_metric(
            app_id=app.app_key,
            category="operational",
            metric_name="cost_per_request",
            baseline_values=[s.total_cost_usd for s in base_spans if s.cost_status == "known"],
            current_values=[s.total_cost_usd for s in curr_spans if s.cost_status == "known"],
            baseline_start=baseline_start,
            baseline_end=baseline_end,
            current_start=current_start,
            current_end=current_end,
            model_changed=model_changed,
        )
        results["error_rate"] = self._run_categorical_metric(
            app_id=app.app_key,
            category="operational",
            metric_name="error_rate",
            baseline_counts=dict(Counter(s.status_code for s in base_spans)),
            current_counts=dict(Counter(s.status_code for s in curr_spans)),
            baseline_start=baseline_start,
            baseline_end=baseline_end,
            current_start=current_start,
            current_end=current_end,
            model_changed=model_changed,
            extra_summary={
                "throughput_base_rpm": round(
                    len(base_spans) / max(1, self.config.baseline_hours * 60), 3
                ),
                "throughput_curr_rpm": round(
                    len(curr_spans) / max(1, self.config.current_minutes), 3
                ),
                "config_diff": cfg_diff,
            },
        )

        # B. Evaluation quality drift
        def _eval_scores(rows: list[EvalWindowRow], name: str) -> list[float]:
            return [
                r.score
                for r in rows
                if r.metric_name == name and r.eval_status == "completed" and r.score is not None
            ]

        def _eval_cats(rows: list[EvalWindowRow], name: str) -> dict[str, int]:
            return dict(
                Counter(
                    r.category
                    for r in rows
                    if r.metric_name == name and r.eval_status == "completed"
                )
            )

        results["eval_faithfulness"] = self._run_numeric_metric(
            app_id=app.app_key,
            category="quality",
            metric_name="eval_faithfulness",
            baseline_values=_eval_scores(base_evals, "faithfulness"),
            current_values=_eval_scores(curr_evals, "faithfulness"),
            baseline_start=baseline_start,
            baseline_end=baseline_end,
            current_start=current_start,
            current_end=current_end,
            model_changed=model_changed,
        )
        results["eval_answer_relevancy"] = self._run_numeric_metric(
            app_id=app.app_key,
            category="quality",
            metric_name="eval_answer_relevancy",
            baseline_values=_eval_scores(base_evals, "answer_relevancy"),
            current_values=_eval_scores(curr_evals, "answer_relevancy"),
            baseline_start=baseline_start,
            baseline_end=baseline_end,
            current_start=current_start,
            current_end=current_end,
            model_changed=model_changed,
        )
        results["toxicity_rate"] = self._run_categorical_metric(
            app_id=app.app_key,
            category="quality",
            metric_name="toxicity_rate",
            baseline_counts=_eval_cats(base_evals, "toxicity"),
            current_counts=_eval_cats(curr_evals, "toxicity"),
            baseline_start=baseline_start,
            baseline_end=baseline_end,
            current_start=current_start,
            current_end=current_end,
            model_changed=model_changed,
        )
        results["pii_leakage_rate"] = self._run_categorical_metric(
            app_id=app.app_key,
            category="quality",
            metric_name="pii_leakage_rate",
            baseline_counts={
                "flagged": sum(1 for s in base_spans if s.pii_detected),
                "clean": sum(1 for s in base_spans if not s.pii_detected),
            },
            current_counts={
                "flagged": sum(1 for s in curr_spans if s.pii_detected),
                "clean": sum(1 for s in curr_spans if not s.pii_detected),
            },
            baseline_start=baseline_start,
            baseline_end=baseline_end,
            current_start=current_start,
            current_end=current_end,
            model_changed=model_changed,
        )

        # C. Semantic drift
        results["semantic_query_clusters"] = self._run_semantic_drift(
            app=app,
            base_spans=base_spans,
            curr_spans=curr_spans,
            baseline_start=baseline_start,
            baseline_end=baseline_end,
            current_start=current_start,
            current_end=current_end,
            model_changed=model_changed,
        )
        return results

    def run_cycle(self) -> int:
        t0 = time.perf_counter()
        apps = self.pg.list_active_apps()
        for app in apps:
            try:
                self.run_for_app(app)
            except Exception as exc:  # noqa: BLE001
                log_event(
                    logger,
                    logging.ERROR,
                    "drift_app_check_failed",
                    app_id=app.app_key,
                    error=str(exc),
                )
        DRIFT_DURATION.observe(time.perf_counter() - t0)
        return len(apps)
