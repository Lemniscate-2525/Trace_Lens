"""Statistical drift detection primitives (PSI, stable baseline bins, config diff).

Important statistical limitations:
  - PSI measures distributional divergence, NOT causation or model quality by itself.
  - Small sample sizes produce noisy estimates; checks below `min_samples` are marked
    `insufficient_data` and never trigger alerts.
  - Zero-frequency bins use epsilon smoothing (`eps=1e-4`) followed by renormalization so
    log ratios stay finite and non-negative.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

DEFAULT_EPS = 1e-4


@dataclass
class PSIResult:
    """Result of a single numerical or categorical PSI comparison."""

    status: str  # ok | warning | critical | insufficient_data | skipped
    psi_value: float | None
    sample_count_baseline: int
    sample_count_current: int
    bin_edges: list[float] = field(default_factory=list)
    baseline_proportions: list[float] = field(default_factory=list)
    current_proportions: list[float] = field(default_factory=list)
    categories: list[str] = field(default_factory=list)
    baseline_mean: float | None = None
    current_mean: float | None = None
    skip_reason: str = ""


def classify_psi(
    psi_value: float,
    *,
    warning_threshold: float = 0.10,
    critical_threshold: float = 0.25,
) -> str:
    if psi_value >= critical_threshold:
        return "critical"
    if psi_value >= warning_threshold:
        return "warning"
    return "ok"


def compute_quantile_edges(values: list[float], num_bins: int = 10) -> list[float]:
    """Derive stable interior bin edges strictly from the baseline distribution."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return []
    if float(np.min(arr)) == float(np.max(arr)):
        # Constant baseline: bracket the single value so any upward or downward shift
        # falls into a separate tail bin instead of collapsing into numpy's [v, +inf] bin.
        val = float(arr[0])
        delta = max(abs(val) * 1e-6, 1e-9)
        return [val - delta, val + delta]
    quantiles = np.linspace(0.0, 1.0, max(2, num_bins) + 1)
    edges = np.quantile(arr, quantiles)
    # Deduplicate tied quantile edges (common for discrete metrics).
    unique_interior = sorted({float(e) for e in edges[1:-1]})
    return unique_interior


def _smoothed_proportions(counts: np.ndarray, eps: float = DEFAULT_EPS) -> np.ndarray:
    total = float(np.sum(counts))
    if total <= 0.0:
        return np.full(counts.shape, 1.0 / max(1, counts.size), dtype=np.float64)
    raw = counts.astype(np.float64) / total
    smoothed = np.where(raw <= 0.0, eps, raw)
    return smoothed / float(np.sum(smoothed))


def _psi_from_proportions(base_p: np.ndarray, curr_p: np.ndarray) -> float:
    psi = float(np.sum((curr_p - base_p) * np.log(curr_p / base_p)))
    # Guard tiny floating-point negatives around identical distributions.
    return max(0.0, round(psi, 6))


def compute_psi_numeric(
    baseline_values: list[float],
    current_values: list[float],
    *,
    bin_edges: list[float] | None = None,
    num_bins: int = 10,
    min_samples: int = 30,
    warning_threshold: float = 0.10,
    critical_threshold: float = 0.25,
    eps: float = DEFAULT_EPS,
) -> PSIResult:
    """Compute PSI for numerical series using stable baseline-derived bins."""
    n_base = len(baseline_values)
    n_curr = len(current_values)
    if n_base < min_samples or n_curr < min_samples:
        return PSIResult(
            status="insufficient_data",
            psi_value=None,
            sample_count_baseline=n_base,
            sample_count_current=n_curr,
            baseline_mean=float(np.mean(baseline_values)) if n_base else None,
            current_mean=float(np.mean(current_values)) if n_curr else None,
            skip_reason="insufficient_samples",
        )

    interior = (
        sorted(bin_edges)
        if bin_edges is not None
        else compute_quantile_edges(baseline_values, num_bins)
    )
    full_edges = np.array([-math.inf, *interior, math.inf], dtype=np.float64)

    base_counts, _ = np.histogram(np.asarray(baseline_values, dtype=np.float64), bins=full_edges)
    curr_counts, _ = np.histogram(np.asarray(current_values, dtype=np.float64), bins=full_edges)

    base_p = _smoothed_proportions(base_counts, eps=eps)
    curr_p = _smoothed_proportions(curr_counts, eps=eps)
    psi = _psi_from_proportions(base_p, curr_p)

    return PSIResult(
        status=classify_psi(
            psi, warning_threshold=warning_threshold, critical_threshold=critical_threshold
        ),
        psi_value=psi,
        sample_count_baseline=n_base,
        sample_count_current=n_curr,
        bin_edges=interior,
        baseline_proportions=[round(float(x), 6) for x in base_p],
        current_proportions=[round(float(x), 6) for x in curr_p],
        baseline_mean=round(float(np.mean(baseline_values)), 6),
        current_mean=round(float(np.mean(current_values)), 6),
    )


def compute_psi_categorical(
    baseline_counts: dict[str, int],
    current_counts: dict[str, int],
    *,
    min_samples: int = 30,
    warning_threshold: float = 0.10,
    critical_threshold: float = 0.25,
    eps: float = DEFAULT_EPS,
) -> PSIResult:
    """Compute PSI for categorical distributions (rates, clusters, model mix).

    Categories present in `current_counts` but absent from the baseline are grouped into
    `__unseen__` so the baseline category list stays stable.
    """
    n_base = int(sum(max(0, v) for v in baseline_counts.values()))
    n_curr = int(sum(max(0, v) for v in current_counts.values()))
    if n_base < min_samples or n_curr < min_samples:
        return PSIResult(
            status="insufficient_data",
            psi_value=None,
            sample_count_baseline=n_base,
            sample_count_current=n_curr,
            skip_reason="insufficient_samples",
        )

    base_keys = sorted(baseline_counts.keys())
    has_unseen = any(k not in baseline_counts and v > 0 for k, v in current_counts.items())
    categories = [*base_keys, "__unseen__"] if has_unseen else base_keys
    if not categories:
        return PSIResult(
            status="skipped",
            psi_value=None,
            sample_count_baseline=n_base,
            sample_count_current=n_curr,
            skip_reason="empty_categories",
        )

    base_vec = np.array(
        [max(0, baseline_counts.get(k, 0)) if k != "__unseen__" else 0 for k in categories],
        dtype=np.float64,
    )
    unseen_total = sum(max(0, v) for k, v in current_counts.items() if k not in baseline_counts)
    curr_vec = np.array(
        [
            max(0, current_counts.get(k, 0)) if k != "__unseen__" else unseen_total
            for k in categories
        ],
        dtype=np.float64,
    )

    base_p = _smoothed_proportions(base_vec, eps=eps)
    curr_p = _smoothed_proportions(curr_vec, eps=eps)
    psi = _psi_from_proportions(base_p, curr_p)

    return PSIResult(
        status=classify_psi(
            psi, warning_threshold=warning_threshold, critical_threshold=critical_threshold
        ),
        psi_value=psi,
        sample_count_baseline=n_base,
        sample_count_current=n_curr,
        categories=categories,
        baseline_proportions=[round(float(x), 6) for x in base_p],
        current_proportions=[round(float(x), 6) for x in curr_p],
    )


def detect_config_changes(
    *,
    baseline_models: set[str],
    current_models: set[str],
    baseline_pricing_versions: set[str],
    current_pricing_versions: set[str],
) -> dict[str, Any]:
    """Compare model/version metadata separately from statistical quality degradation."""
    added_models = sorted(current_models - baseline_models)
    removed_models = sorted(baseline_models - current_models)
    added_pricing = sorted(current_pricing_versions - baseline_pricing_versions)
    removed_pricing = sorted(baseline_pricing_versions - current_pricing_versions)
    changed = bool(added_models or removed_models or added_pricing or removed_pricing)
    return {
        "changed": changed,
        "added_models": added_models,
        "removed_models": removed_models,
        "added_pricing_versions": added_pricing,
        "removed_pricing_versions": removed_pricing,
        "note": (
            "Configuration/model change recorded independently; "
            "verify evaluation drift metrics before attributing degradation."
        ),
    }
