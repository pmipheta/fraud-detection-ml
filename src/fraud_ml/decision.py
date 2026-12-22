"""Decision-policy helpers: alert-capacity thresholds and policy evaluation."""
from __future__ import annotations

import numpy as np

from .metrics import binary_metrics, cost_summary


def threshold_for_alert_rate(validation_scores, alerts_per_10k: float) -> float:
    """Pick a validation threshold so at most the requested fraction is flagged."""
    if not 0 < alerts_per_10k <= 10000:
        raise ValueError("alerts_per_10k must be in (0, 10000]")
    frac = alerts_per_10k / 10000.0
    return float(np.quantile(np.asarray(validation_scores, dtype=float), 1.0 - frac, method="higher"))


def evaluate_policy(y_true, scores, amounts, threshold: float, review_cost: float = 5.0) -> dict:
    m = binary_metrics(y_true, scores, threshold)
    c = cost_summary(y_true, amounts, scores, threshold, review_cost)
    return {"threshold": round(float(threshold), 6), "flagged": m["tp"] + m["fp"],
            "flagged_rate": round((m["tp"] + m["fp"]) / len(y_true), 6),
            "precision": m["precision"], "recall": m["recall"], "f1": m["f1"], "fpr": m["fpr"],
            "tp": m["tp"], "fp": m["fp"], "fn": m["fn"], "tn": m["tn"], "total_cost": c["total_cost"],
            "missed_fraud_amount": c["missed_fraud_amount"], "review_cost_total": c["review_cost_total"]}
