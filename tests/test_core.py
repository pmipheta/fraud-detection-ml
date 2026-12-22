"""Core fraud ML tests: leakage-safe split, features, metrics and calibration."""
from __future__ import annotations

import numpy as np
import pandas as pd

from fraud_ml.calibrate import PlattCalibrator
from fraud_ml.data import FEATURES, feature_frame, split_time
from fraud_ml.metrics import best_cost_threshold, binary_metrics, calibration_metrics, cost_summary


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
