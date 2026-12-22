"""Imbalanced-class metrics, calibration and cost-aware threshold selection."""
from __future__ import annotations

from itertools import pairwise

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score


def ranking_metrics(y_true, scores) -> dict:
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    return {"pr_auc": round(float(average_precision_score(y, s)), 5),
            "roc_auc": round(float(roc_auc_score(y, s)), 5),
            "prevalence": round(float(y.mean()), 6)}


def binary_metrics(y_true, scores, threshold: float) -> dict:
    y = np.asarray(y_true, dtype=int)
    pred = np.asarray(scores, dtype=float) >= threshold
    tp = int(np.sum(pred & (y == 1))); fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1))); tn = int(np.sum(~pred & (y == 0)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    return {"threshold": round(float(threshold), 6), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": round(precision, 5), "recall": round(recall, 5), "f1": round(f1, 5), "fpr": round(fpr, 5)}


def cost_summary(y_true, amounts, scores, threshold: float, review_cost: float = 5.0) -> dict:
    y = np.asarray(y_true, dtype=int); a = np.asarray(amounts, dtype=float); s = np.asarray(scores, dtype=float)
    flagged = s >= threshold
    fn_mask = (~flagged) & (y == 1)
    fp_mask = flagged & (y == 0)
    tp_mask = flagged & (y == 1)
    missed_amount = float(a[fn_mask].sum())
    review_total = float(flagged.sum() * review_cost)
    total = missed_amount + review_total
    return {"threshold": round(float(threshold), 6), "review_cost": float(review_cost), "flagged": int(flagged.sum()),
            "false_positives": int(fp_mask.sum()), "false_negatives": int(fn_mask.sum()), "true_positives": int(tp_mask.sum()),
            "missed_fraud_amount": round(missed_amount, 2), "review_cost_total": round(review_total, 2), "total_cost": round(total, 2)}


def best_cost_threshold(y_true, amounts, scores, review_cost: float = 5.0, n_grid: int | None = None) -> tuple[float, dict]:
    """Exact O(n log n) cost-optimal threshold: sort by score, evaluate every prefix."""
    _ = n_grid  # kept for backwards-compatible callers; grid search is no longer used
    y = np.asarray(y_true, dtype=int); a = np.asarray(amounts, dtype=float); s = np.asarray(scores, dtype=float)
    order = np.argsort(-s, kind="mergesort"); ys = y[order]; aa = a[order]; ss = s[order]
    total_fraud = float(aa[ys == 1].sum())
    fraud_cum = np.cumsum(np.where(ys == 1, aa, 0.0))
    flagged = np.arange(len(y) + 1)
    costs = total_fraud - np.concatenate([[0.0], fraud_cum]) + review_cost * flagged
    best_k = int(np.argmin(costs))
    if best_k == 0:
        threshold = float(ss[0] + 1e-12)
    elif best_k == len(y):
        threshold = 0.0
    else:
        threshold = float(ss[best_k - 1])
    return threshold, cost_summary(y, a, s, threshold, review_cost)

def threshold_for_max_fpr(y_true, scores, max_fpr: float = 0.01) -> float:
    y = np.asarray(y_true, dtype=int); s = np.asarray(scores, dtype=float)
    neg = s[y == 0]
    if len(neg) == 0:
        return 0.5
    # threshold at the (1-max_fpr) quantile of negatives gives FPR <= max_fpr
    return float(np.quantile(neg, 1.0 - max_fpr))


def calibration_metrics(y_true, probs, n_bins: int = 10) -> dict:
    y = np.asarray(y_true, dtype=int); p = np.clip(np.asarray(probs, dtype=float), 1e-7, 1 - 1e-7)
    edges = np.linspace(0, 1, n_bins + 1)
    bins = []
    ece = 0.0
    for lo, hi in pairwise(edges):
        mask = (p >= lo) & (p < hi if hi < 1 else p <= hi)
        n = int(mask.sum())
        if n:
            confidence = float(p[mask].mean()); accuracy = float(y[mask].mean())
            ece += abs(confidence - accuracy) * n / len(y)
            bins.append({"lo": round(float(lo), 2), "hi": round(float(hi), 2), "n": n, "confidence": round(confidence, 4), "accuracy": round(accuracy, 4)})
    return {"brier": round(float(brier_score_loss(y, p)), 6), "log_loss": round(float(log_loss(y, p)), 6),
            "ece_10bin": round(float(ece), 6), "bins": bins}
