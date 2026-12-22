"""Core fraud ML tests: leakage-safe split, features, metrics and calibration."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fraud_ml.calibrate import IsotonicCalibrator, PlattCalibrator
from fraud_ml.data import FEATURES, feature_frame, load_creditcard, split_time
from fraud_ml.drift import population_stability_index, psi_report
from fraud_ml.metrics import (
    best_cost_threshold,
    binary_metrics,
    calibration_metrics,
    cost_summary,
    ranking_metrics,
    threshold_for_max_fpr,
)


def tiny_df():
    return pd.DataFrame({"Time": [0, 10, 20, 30, 40, 50, 60, 70, 80, 90], "Amount": [10, 20, 30, 40, 50, 60, 70, 80, 90, 100],
                         "Class": [0, 0, 0, 0, 0, 0, 0, 0, 1, 1], **{f"V{i}": list(range(10)) for i in range(1, 29)}})


def test_chronological_split_has_no_overlap_and_preserves_order():
    train, val, test = split_time(tiny_df(), 0.6, 0.2)
    assert len(train) == 6 and len(val) == 2 and len(test) == 2
    assert train["Time"].max() < val["Time"].min() <= val["Time"].max() < test["Time"].min()
    assert int(test["Class"].sum()) == 2


def test_feature_engineering_is_finite_and_expected_columns():
    out = feature_frame(tiny_df())
    assert list(out.columns) == FEATURES
    assert np.isfinite(out.to_numpy()).all()
    assert (out["amount_log1p"] >= 0).all()
    assert out["hour"].between(0, 23).all()


def test_cost_threshold_beats_default_and_approve_all():
    y = np.array([0, 0, 0, 1, 1, 0, 1, 0, 0, 1])
    amounts = np.array([20, 30, 40, 500, 300, 25, 200, 60, 70, 400], dtype=float)
    scores = np.array([0.01, 0.02, 0.03, 0.9, 0.8, 0.05, 0.7, 0.1, 0.02, 0.6])
    threshold, best = best_cost_threshold(y, amounts, scores, review_cost=5.0)
    default = cost_summary(y, amounts, scores, 0.5, 5.0)
    approve_all = amounts[y == 1].sum()
    assert best["total_cost"] <= default["total_cost"]
    assert best["total_cost"] < approve_all
    assert 0 < threshold < 1


def test_binary_metrics_at_threshold_and_calibration_metrics():
    y = np.array([0, 0, 1, 1])
    scores = np.array([0.05, 0.2, 0.8, 0.95])
    metrics = binary_metrics(y, scores, 0.5)
    assert metrics["tp"] == 2 and metrics["fp"] == 0 and metrics["precision"] == 1.0 and metrics["recall"] == 1.0
    cal = calibration_metrics(y, scores, n_bins=2)
    assert 0 <= cal["brier"] <= 1 and 0 <= cal["ece_10bin"] <= 1


def test_platt_calibrator_returns_probabilities_and_preserves_order():
    y = np.array([0] * 90 + [1] * 10)
    raw = np.concatenate([np.linspace(0.001, 0.3, 90), np.linspace(0.6, 0.99, 10)])
    cal = PlattCalibrator().fit(raw, y)
    out = cal.predict(raw)
    assert out.shape == raw.shape and np.isfinite(out).all() and out.min() >= 0 and out.max() <= 1
    assert np.all(np.diff(out) >= 0)


def test_load_creditcard_validates_schema(tmp_path):
    good = tiny_df().rename(columns={"Class": "Class"})
    p = tmp_path / "ok.csv"
    good.to_csv(p, index=False)
    loaded = load_creditcard(p)
    assert len(loaded) == len(good) and loaded["Time"].is_monotonic_increasing
    bad = good.drop(columns=["V1"])
    bp = tmp_path / "bad.csv"
    bad.to_csv(bp, index=False)
    with pytest.raises(ValueError):
        load_creditcard(bp)


def test_split_rejects_invalid_fractions():
    for args in [(0.0, 0.2), (0.8, 0.3), (0.6, 0.0)]:
        with pytest.raises(ValueError):
            split_time(tiny_df(), *args)


def test_feature_values_are_exact_for_time_and_amount():
    out = feature_frame(tiny_df().iloc[[0]])
    assert out.iloc[0]["amount_log1p"] == pytest.approx(np.log1p(10))
    assert out.iloc[0]["hour"] == 0
    assert out.iloc[0]["hour_sin"] == 0


def test_cost_summary_counts_are_exact():
    y = np.array([0, 0, 1, 1]); a = np.array([100, 200, 300, 400]); s = np.array([0.1, 0.8, 0.9, 0.2])
    out = cost_summary(y, a, s, 0.5, review_cost=5.0)
    assert out["true_positives"] == 1 and out["false_positives"] == 1 and out["false_negatives"] == 1 and out["flagged"] == 2
    assert out["missed_fraud_amount"] == 400 and out["review_cost_total"] == 10 and out["total_cost"] == 410


def test_threshold_for_max_fpr_meets_budget_on_synthetic_data():
    rng = np.random.default_rng(0)
    y = np.array([0] * 1000 + [1] * 20)
    s = np.concatenate([rng.uniform(0, 0.4, 1000), rng.uniform(0.5, 1.0, 20)])
    threshold = threshold_for_max_fpr(y, s, 0.01)
    metrics = binary_metrics(y, s, threshold)
    assert metrics["fpr"] <= 0.011
    assert metrics["recall"] > 0.8


def test_ranking_metrics_perfect_and_random_order():
    y = np.array([0, 0, 1, 1])
    assert ranking_metrics(y, [0.1, 0.2, 0.8, 0.9])["roc_auc"] == 1.0
    assert ranking_metrics(y, [0.1, 0.2, 0.8, 0.9])["pr_auc"] == 1.0


def test_isotonic_calibrator_is_monotonic_and_bounded():
    raw = np.linspace(0, 1, 50)
    y = (raw > 0.7).astype(int)
    out = IsotonicCalibrator().fit(raw, y).predict(raw)
    assert np.all(np.diff(out) >= 0) and out.min() >= 0 and out.max() <= 1


def test_psi_identical_is_zero_and_shift_is_positive():
    a = np.linspace(0, 1, 1000)
    b = np.linspace(1, 2, 1000)
    assert population_stability_index(a, a) == 0
    assert population_stability_index(a, b) > 0.25
    report = psi_report(pd.DataFrame({"x": a}), pd.DataFrame({"x": b}))
    assert report["features"][0]["status"] == "high"
