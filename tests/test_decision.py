"""Tests for alert-capacity thresholds, policy evaluation and model factory."""
from __future__ import annotations

import numpy as np
import pytest

from fraud_ml.decision import evaluate_policy, threshold_for_alert_rate
from fraud_ml.model_zoo import build_models


def test_threshold_for_alert_rate_uses_validation_quantile():
    scores = np.linspace(0, 1, 1001)
    threshold = threshold_for_alert_rate(scores, 100)
    assert threshold == pytest.approx(np.quantile(scores, 0.99, method="higher"))
    assert np.mean(scores >= threshold) <= 0.011


@pytest.mark.parametrize("capacity", [0, -1, 10001])
def test_threshold_for_alert_rate_rejects_invalid_capacity(capacity):
    with pytest.raises(ValueError):
        threshold_for_alert_rate(np.linspace(0, 1, 100), capacity)


def test_evaluate_policy_counts_and_cost():
    y = np.array([0, 0, 1, 1]); scores = np.array([0.1, 0.9, 0.9, 0.1]); amounts = np.array([10, 20, 100, 300])
    out = evaluate_policy(y, scores, amounts, 0.5, review_cost=5.0)
    assert out["flagged"] == 2 and out["tp"] == 1 and out["fp"] == 1 and out["fn"] == 1
    assert out["precision"] == 0.5 and out["recall"] == 0.5
    assert out["total_cost"] == 310.0


def test_model_zoo_returns_all_eleven_fresh_models():
    models = build_models(np.array([0] * 10 + [1] * 2))
    assert len(models) == 11
    assert set(models) == {"logistic_balanced", "lightgbm_balanced", "xgboost_weighted", "hist_gradient_boosting",
                           "random_forest_balanced", "catboost_balanced", "extra_trees_balanced", "decision_tree_balanced",
                           "gaussian_nb", "sgd_logistic_balanced", "lda"}
    assert models["xgboost_weighted"].scale_pos_weight == pytest.approx(5.0)
