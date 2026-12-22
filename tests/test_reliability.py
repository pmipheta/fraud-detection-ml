"""Tests for bootstrap uncertainty and exact threshold helpers."""
from __future__ import annotations

import numpy as np

from fraud_ml.metrics import best_cost_threshold, cost_summary
from fraud_ml.reliability import (
    bootstrap_metrics,
    bootstrap_model_comparison,
    bootstrap_threshold_ci,
    fast_best_cost_threshold,
    stratified_indices,
    summarize,
)


def sample_data(seed=0):
    rng = np.random.default_rng(seed)
    y = np.array([0] * 80 + [1] * 20)
    scores = np.clip(rng.uniform(0, 0.6, 100) + y * rng.uniform(0.1, 0.4, 100), 0, 1)
    amounts = rng.uniform(5, 500, 100)
    return y, scores, amounts


def test_stratified_bootstrap_preserves_class_counts():
    y, _, _ = sample_data(); rng = np.random.default_rng(1)
    for _ in range(10):
        idx = stratified_indices(y, rng)
        assert len(idx) == len(y) and int(y[idx].sum()) == int(y.sum())
        assert idx.min() >= 0 and idx.max() < len(y)


def test_summarize_returns_bounded_percentile_interval():
    out = summarize(np.arange(100))
    assert out["mean"] == 49.5 and out["std"] > 0
    assert out["ci_low"] < out["mean"] < out["ci_high"]


def test_bootstrap_metrics_returns_ordered_intervals():
    y, s, a = sample_data(); threshold = 0.5
    out = bootstrap_metrics(y, s, threshold, a, review_cost=5.0, n_boot=50, seed=2)
    assert out["n_boot"] == 50 and set(out["metrics"]) == {"pr_auc", "precision", "recall", "f1", "cost", "flagged_rate"}
    for metric in out["metrics"].values():
        assert metric["ci_low"] <= metric["ci_high"]
        assert metric["ci_low"] <= metric["mean"] <= metric["ci_high"]
        assert metric["std"] >= 0
    assert 0 <= out["metrics"]["flagged_rate"]["estimate"] <= 1


def test_paired_bootstrap_identical_models_have_zero_difference():
    y, s, _ = sample_data()
    out = bootstrap_model_comparison(y, {"a": s, "b": s}, reference="a", n_boot=30, seed=3)
    diff = out["pairwise_vs_reference"]["b"]
    assert diff["reference_minus_model"] == 0 and diff["ci_low"] == 0 and diff["ci_high"] == 0
    assert diff["probability_reference_higher"] == 0
    assert out["models"]["a"]["estimate"] == out["models"]["b"]["estimate"]


def test_fast_threshold_matches_exact_best_cost_threshold():
    y, s, a = sample_data(7)
    fast = fast_best_cost_threshold(y, a, s, 5.0)
    threshold, best = best_cost_threshold(y, a, s, 5.0)
    fast_cost = cost_summary(y, a, s, fast, 5.0)["total_cost"]
    assert abs(fast_cost - best["total_cost"]) <= 1e-6
    assert 0 <= threshold <= 1


def test_bootstrap_threshold_interval_returns_ordered_bounds():
    y, s, a = sample_data(11)
    point = fast_best_cost_threshold(y, a, s, 5.0)
    out = bootstrap_threshold_ci(y, a, s, point, review_cost=5.0, n_boot=30, seed=4)
    assert out["point_threshold"] == round(point, 6)
    assert out["ci_low"] <= out["ci_high"] and out["std"] >= 0
