"""Property-style tests: feature boundaries, schema validation and randomized metric invariants."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fraud_ml.calibrate import fit_calibrators
from fraud_ml.data import FEATURES, feature_frame
from fraud_ml.metrics import (
    best_cost_threshold,
    binary_metrics,
    calibration_metrics,
    cost_summary,
    threshold_for_max_fpr,
)
from fraud_ml.schemas import Transaction

V_FIELDS = [f"V{i}" for i in range(1, 29)]
SCHEMA_VALUES = [-1e6, -1000.0, -100.0, -10.0, -1.0, -0.1, 0.0, 0.1, 1.0, 10.0, 100.0, 1000.0, 1e6, 0.000001, -0.000001, 3.14159]


def base_transaction():
    return {"Time": 1000.0, "Amount": 100.0, **{f"V{i}": 0.0 for i in range(1, 29)}}


@pytest.mark.parametrize("field", V_FIELDS)
@pytest.mark.parametrize("value", SCHEMA_VALUES)
def test_schema_accepts_any_numeric_v_feature_value(field, value):
    tx = base_transaction(); tx[field] = value
    parsed = Transaction(**tx)
    assert getattr(parsed, field) == value


@pytest.mark.parametrize("field", ["Time", "Amount"])
@pytest.mark.parametrize("value", [0.0, 0.0001, 0.1, 1.0, 10.0, 100.0, 1000.0, 1e6])
def test_schema_accepts_non_negative_time_and_amount(field, value):
    tx = base_transaction(); tx[field] = value
    assert getattr(Transaction(**tx), field) == value


@pytest.mark.parametrize("field", ["Time", "Amount"])
def test_schema_rejects_negative_time_or_amount(field):
    tx = base_transaction(); tx[field] = -1.0
    with pytest.raises(ValueError):
        Transaction(**tx)


@pytest.mark.parametrize("field", V_FIELDS)
def test_schema_rejects_non_numeric_feature(field):
    tx = base_transaction(); tx[field] = "not-a-number"
    with pytest.raises(ValueError):
        Transaction(**tx)


def base_frame():
    return pd.DataFrame({"Time": [1000.0], "Amount": [100.0], **{f"V{i}": [0.0] for i in range(1, 29)}})


RAW_FIELDS = V_FIELDS + ["Time", "Amount"]
FEATURE_DELTAS = [0.0, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0]


@pytest.mark.parametrize("field", RAW_FIELDS)
@pytest.mark.parametrize("delta", FEATURE_DELTAS)
def test_feature_transform_is_finite_under_numeric_perturbation(field, delta):
    df = base_frame()
    value = float(df.iloc[0][field]) + delta
    df.loc[0, field] = value
    out = feature_frame(df)
    assert out.shape == (1, len(FEATURES))
    assert np.isfinite(out.to_numpy()).all()
    assert float(out.iloc[0]["amount_log1p"]) >= 0


@pytest.mark.parametrize("seed", range(150))
def test_cost_threshold_is_never_worse_than_default(seed):
    rng = np.random.default_rng(seed)
    n = 120
    y = (rng.random(n) < 0.12).astype(int)
    if y.sum() == 0:
        y[0] = 1
    scores = np.clip(rng.beta(0.7, 4.0, n) + y * rng.uniform(0.2, 0.8, n), 0, 1)
    amounts = rng.uniform(5, 500, n)
    threshold, best = best_cost_threshold(y, amounts, scores, review_cost=5.0, n_grid=200)
    default = cost_summary(y, amounts, scores, 0.5, 5.0)
    assert 0 < threshold < 1
    assert best["total_cost"] <= default["total_cost"] + 1e-9
    assert best["total_cost"] >= 0


@pytest.mark.parametrize("seed", range(150))
def test_fpr_budget_threshold_meets_false_positive_budget(seed):
    rng = np.random.default_rng(1000 + seed)
    n = 500
    y = np.concatenate([np.zeros(n - 20, dtype=int), np.ones(20, dtype=int)])
    scores = np.concatenate([rng.uniform(0, 0.5, n - 20), rng.uniform(0.5, 1.0, 20)])
    threshold = threshold_for_max_fpr(y, scores, max_fpr=0.01)
    metrics = binary_metrics(y, scores, threshold)
    assert metrics["fpr"] <= 0.0105
    assert 0 <= metrics["recall"] <= 1


@pytest.mark.parametrize("seed", range(150))
def test_calibration_metrics_stay_bounded_on_random_inputs(seed):
    rng = np.random.default_rng(2000 + seed)
    n = 80
    y = (rng.random(n) < 0.2).astype(int)
    if y.min() == y.max():
        y[0], y[1] = 0, 1
    probs = rng.uniform(0.0001, 0.9999, n)
    result = calibration_metrics(y, probs, n_bins=10)
    assert 0 <= result["brier"] <= 1
    assert 0 <= result["ece_10bin"] <= 1
    assert result["log_loss"] >= 0


def test_fit_calibrators_returns_expected_methods_and_chooses_platt_for_rare_ties():
    raw = np.array([0.001] * 30 + [0.01] * 20 + [0.1] * 10 + [0.5] * 10 + [0.9] * 5)
    y = np.array([0] * 60 + [1] * 15)
    result = fit_calibrators(raw, y)
    assert set(result["validation_brier"]) == {"platt", "isotonic"}
    assert result["chosen"] == "platt"
    assert result["isotonic_unique"] < 50
    for key in ("platt", "isotonic"):
        probs = result[key].predict(raw)
        assert np.isfinite(probs).all() and probs.min() >= 0 and probs.max() <= 1
