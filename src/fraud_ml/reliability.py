"""Bootstrap uncertainty and rolling-origin evaluation helpers."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score

from .metrics import binary_metrics, cost_summary


def stratified_indices(y_true: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Bootstrap within class so rare positives are always represented."""
    y = np.asarray(y_true, dtype=int)
    pos = np.flatnonzero(y == 1); neg = np.flatnonzero(y == 0)
    if len(pos) == 0 or len(neg) == 0:
        return rng.integers(0, len(y), len(y))
    return np.concatenate([rng.choice(pos, len(pos), replace=True), rng.choice(neg, len(neg), replace=True)])


def summarize(values) -> dict:
    v = np.asarray(values, dtype=float)
    return {"mean": round(float(v.mean()), 6), "std": round(float(v.std(ddof=1)), 6),
            "ci_low": round(float(np.percentile(v, 2.5)), 6), "ci_high": round(float(np.percentile(v, 97.5)), 6)}


def bootstrap_metrics(y_true, scores, threshold: float, amounts, review_cost: float = 5.0,
                      n_boot: int = 1000, seed: int = 42) -> dict:
    """Stratified bootstrap CIs for the winner's PR-AUC, precision, recall, cost and flagged rate."""
    y = np.asarray(y_true, dtype=int); s = np.asarray(scores, dtype=float); a = np.asarray(amounts, dtype=float)
    rng = np.random.default_rng(seed)
    draws = {k: [] for k in ("pr_auc", "precision", "recall", "f1", "cost", "flagged_rate")}
    for _ in range(n_boot):
        idx = stratified_indices(y, rng)
        yy = y[idx]; ss = s[idx]; aa = a[idx]
        draws["pr_auc"].append(float(average_precision_score(yy, ss)))
        m = binary_metrics(yy, ss, threshold)
        draws["precision"].append(m["precision"]); draws["recall"].append(m["recall"]); draws["f1"].append(m["f1"])
        c = cost_summary(yy, aa, ss, threshold, review_cost)
        draws["cost"].append(c["total_cost"]); draws["flagged_rate"].append(float(np.mean(ss >= threshold)))
    point = {"pr_auc": float(average_precision_score(y, s)),
             **{k: binary_metrics(y, s, threshold)[k] for k in ("precision", "recall", "f1")},
             "cost": cost_summary(y, a, s, threshold, review_cost)["total_cost"],
             "flagged_rate": float(np.mean(s >= threshold))}
    return {"n_boot": n_boot, "seed": seed, "method": "stratified bootstrap within class, percentile 95% CI",
            "metrics": {k: {"estimate": round(point[k], 6), **summarize(draws[k])} for k in draws}}


def bootstrap_model_comparison(y_true, scores_by_model: dict[str, np.ndarray], reference: str,
                               n_boot: int = 1000, seed: int = 2026) -> dict:
    """Shared-resample bootstrap PR-AUC CIs for every model and paired differences vs reference."""
    y = np.asarray(y_true, dtype=int); names = list(scores_by_model); rng = np.random.default_rng(seed)
    arr = {n: np.asarray(scores_by_model[n], dtype=float) for n in names}
    draws = {n: np.empty(n_boot, dtype=float) for n in names}
    for b in range(n_boot):
        idx = stratified_indices(y, rng); yy = y[idx]
        for n in names:
            draws[n][b] = average_precision_score(yy, arr[n][idx])
    models = {n: {"estimate": round(float(average_precision_score(y, arr[n])), 6), **summarize(draws[n])} for n in names}
    pairwise = {}
    for n in names:
        if n == reference:
            continue
        diff = draws[reference] - draws[n]
        pairwise[n] = {"reference_minus_model": round(float(diff.mean()), 6),
                       "ci_low": round(float(np.percentile(diff, 2.5)), 6), "ci_high": round(float(np.percentile(diff, 97.5)), 6),
                       "probability_reference_higher": round(float(np.mean(diff > 0)), 4)}
    return {"reference": reference, "n_boot": n_boot, "seed": seed,
            "method": "paired stratified bootstrap over test set; shared resamples for all models", "models": models, "pairwise_vs_reference": pairwise}


def fast_best_cost_threshold(y_true, amounts, scores, review_cost: float = 5.0) -> float:
    """O(n log n) cost-optimal threshold for bootstrap threshold resampling."""
    y = np.asarray(y_true, dtype=int); a = np.asarray(amounts, dtype=float); s = np.asarray(scores, dtype=float)
    order = np.argsort(-s, kind="mergesort"); ys = y[order]; aa = a[order]; ss = s[order]
    total_fraud = float(aa[ys == 1].sum())
    fraud_cum = np.cumsum(np.where(ys == 1, aa, 0.0))
    k = np.arange(len(y) + 1)
    costs = total_fraud - np.concatenate([[0.0], fraud_cum]) + review_cost * k
    best_k = int(np.argmin(costs))
    if best_k == 0:
        return float(min(1.0, ss[0] + 1e-9))
    if best_k == len(y):
        return 0.0
    return float(ss[best_k - 1])


def bootstrap_threshold_ci(y_val, amounts_val, scores_val, point_threshold: float, review_cost: float = 5.0,
                           n_boot: int = 1000, seed: int = 77) -> dict:
    """Re-select the cost threshold on each validation bootstrap to show threshold uncertainty."""
    y = np.asarray(y_val, dtype=int); a = np.asarray(amounts_val, dtype=float); s = np.asarray(scores_val, dtype=float)
    rng = np.random.default_rng(seed); values = []
    for _ in range(n_boot):
        idx = stratified_indices(y, rng)
        values.append(fast_best_cost_threshold(y[idx], a[idx], s[idx], review_cost))
    return {"point_threshold": round(float(point_threshold), 6), "n_boot": n_boot, "seed": seed,
            "method": "stratified bootstrap over validation set; threshold re-optimised per resample",
            **summarize(values), "percentile_2_5": round(float(np.percentile(values, 2.5)), 6),
            "percentile_50": round(float(np.percentile(values, 50)), 6), "percentile_97_5": round(float(np.percentile(values, 97.5)), 6)}
