"""Unit tests for TraceLens PSI statistics, clustering, and config-change detection."""

import math

import numpy as np
import pytest

from services.drift.embeddings import assign_clusters, fit_spherical_kmeans
from services.drift.stats import (
    classify_psi,
    compute_psi_categorical,
    compute_psi_numeric,
    compute_quantile_edges,
    detect_config_changes,
)


def test_psi_known_numerical_example() -> None:
    # Exact 2-category analytical example:
    # baseline: [50, 50] -> [0.5, 0.5]
    # current : [80, 20] -> [0.8, 0.2]
    # PSI = (0.8 - 0.5) * ln(0.8 / 0.5) + (0.2 - 0.5) * ln(0.2 / 0.5)
    expected = (0.8 - 0.5) * math.log(0.8 / 0.5) + (0.2 - 0.5) * math.log(0.2 / 0.5)
    res = compute_psi_categorical(
        {"ok": 50, "err": 50},
        {"ok": 80, "err": 20},
        min_samples=30,
    )
    assert res.status == "critical"
    assert res.psi_value == pytest.approx(expected, abs=1e-5)


def test_identical_numeric_distribution_has_zero_psi() -> None:
    vals = [float(i) for i in range(1, 101)]
    res = compute_psi_numeric(vals, vals, num_bins=10, min_samples=30)
    assert res.status == "ok"
    assert res.psi_value == pytest.approx(0.0, abs=1e-6)


def test_zero_frequency_bins_and_unseen_category_handled_safely() -> None:
    base = [1.0] * 40 + [2.0] * 40
    curr = [100.0] * 80  # Every value falls into upper tail -> zero bins in lower buckets
    res = compute_psi_numeric(base, curr, num_bins=4, min_samples=30)
    assert res.psi_value is not None and math.isfinite(res.psi_value)
    assert res.status == "critical"

    cat_res = compute_psi_categorical(
        {"c0": 30, "c1": 30},
        {"c0": 10, "c2_new": 50},
        min_samples=30,
    )
    assert "__unseen__" in cat_res.categories
    assert cat_res.psi_value is not None and math.isfinite(cat_res.psi_value)
    assert cat_res.status == "critical"


def test_minimum_sample_size_enforced() -> None:
    res = compute_psi_numeric([1.0] * 10, [100.0] * 10, min_samples=30)
    assert res.status == "insufficient_data"
    assert res.psi_value is None
    assert res.skip_reason == "insufficient_samples"

    cat_res = compute_psi_categorical({"ok": 5}, {"ok": 5}, min_samples=30)
    assert cat_res.status == "insufficient_data"
    assert cat_res.psi_value is None


def test_stable_baseline_edges_and_thresholds() -> None:
    edges = compute_quantile_edges([float(i) for i in range(100)], num_bins=5)
    assert len(edges) == 4
    assert edges == sorted(edges)
    assert classify_psi(0.05) == "ok"
    assert classify_psi(0.15) == "warning"
    assert classify_psi(0.30) == "critical"


def test_spherical_kmeans_separates_synthetic_semantic_clusters() -> None:
    rng = np.random.default_rng(7)
    # Two well-separated topic clusters in 8-d embedding space
    topic_a = np.tile(np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]), (40, 1))
    topic_b = np.tile(np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]), (40, 1))
    base_mat = np.vstack([topic_a, topic_b]) + rng.normal(0.0, 0.05, size=(80, 8))
    curr_mat = np.vstack([topic_b, topic_b]) + rng.normal(0.0, 0.05, size=(80, 8))

    centroids, base_labels = fit_spherical_kmeans(base_mat, num_clusters=2)
    curr_labels = assign_clusters(curr_mat, centroids)

    base_counts = {f"c{k}": int(np.sum(base_labels == k)) for k in range(2)}
    curr_counts = {f"c{k}": int(np.sum(curr_labels == k)) for k in range(2)}
    res = compute_psi_categorical(base_counts, curr_counts, min_samples=30)
    assert res.status == "critical"
    assert res.psi_value is not None and res.psi_value > 0.5


def test_config_changes_tracked_separately() -> None:
    diff = detect_config_changes(
        baseline_models={"gpt-4o-mini"},
        current_models={"gpt-4o"},
        baseline_pricing_versions={"v1-dev"},
        current_pricing_versions={"v1-dev"},
    )
    assert diff["changed"] is True
    assert diff["added_models"] == ["gpt-4o"]
    assert diff["removed_models"] == ["gpt-4o-mini"]


def test_constant_baseline_detects_shift() -> None:
    # Regression test: constant baseline values must detect upward/downward shifts cleanly.
    res = compute_psi_numeric([0.0003] * 35, [0.006] * 35, min_samples=30)
    assert res.status == "critical"
    assert res.psi_value is not None and res.psi_value > 1.0

    same = compute_psi_numeric([0.0003] * 35, [0.0003] * 35, min_samples=30)
    assert same.status == "ok"
    assert same.psi_value == pytest.approx(0.0, abs=1e-6)
