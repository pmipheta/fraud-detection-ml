"""Train baselines, calibrate the best model, choose a cost-aware threshold, evaluate once."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import joblib
import numpy as np
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from fraud_ml.calibrate import fit_calibrators
from fraud_ml.config import ARTIFACTS, MODEL_VERSION, MODELS, RAW_DATA, REPORTS, REVIEW_COST
from fraud_ml.data import FEATURES, add_features, feature_frame, load_creditcard, split_time
from fraud_ml.metrics import (
    best_cost_threshold,
    binary_metrics,
    calibration_metrics,
    cost_summary,
    ranking_metrics,
    threshold_for_max_fpr,
)


def main() -> int:
    started = time.time()
    print("loading data", flush=True)
    df = add_features(load_creditcard(RAW_DATA))
    train, val, test = split_time(df)
    X_train, y_train = feature_frame(train), train["Class"].astype(int).to_numpy()
    X_val, y_val = feature_frame(val), val["Class"].astype(int).to_numpy()
    X_test, y_test = feature_frame(test), test["Class"].astype(int).to_numpy()
    print("rows", len(train), len(val), len(test), "fraud", int(y_train.sum()), int(y_val.sum()), int(y_test.sum()), flush=True)
    models = {
        "logistic_balanced": make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", C=0.1, max_iter=2000)),
        "lightgbm_balanced": LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=40,
                                             subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, class_weight="balanced",
                                             random_state=42, n_jobs=-1, verbosity=-1),
        "xgboost_weighted": XGBClassifier(n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                                           scale_pos_weight=float((y_train == 0).sum() / max(1, (y_train == 1).sum())),
                                           min_child_weight=1, reg_lambda=1.0, tree_method="hist", eval_metric="aucpr",
                                           random_state=42, n_jobs=-1),
        "hist_gradient_boosting": HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40,
                                                                 l2_regularization=1.0, class_weight="balanced", random_state=42),
        "random_forest_balanced": RandomForestClassifier(n_estimators=200, max_depth=16, min_samples_leaf=2, class_weight="balanced_subsample",
                                                          n_jobs=-1, random_state=42),
        "catboost_balanced": CatBoostClassifier(iterations=500, depth=6, learning_rate=0.05, auto_class_weights="Balanced",
                                                 verbose=False, random_seed=42, thread_count=-1),
        "extra_trees_balanced": ExtraTreesClassifier(n_estimators=200, max_depth=16, min_samples_leaf=2, class_weight="balanced_subsample",
                                                     n_jobs=-1, random_state=42),
        "decision_tree_balanced": DecisionTreeClassifier(max_depth=12, min_samples_leaf=2, class_weight="balanced", random_state=42),
        "gaussian_nb": GaussianNB(),
        "sgd_logistic_balanced": make_pipeline(StandardScaler(), SGDClassifier(loss="log_loss", alpha=1e-4, max_iter=2000, tol=1e-4,
                                                                               class_weight="balanced", random_state=42)),
        "lda": LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
    }
    val_metrics = {}
    fitted = {}
    fitted_test = {}
    for name, model in models.items():
        t = time.perf_counter()
        model.fit(X_train, y_train)
        raw_val = model.predict_proba(X_val)[:, 1]
        metrics = ranking_metrics(y_val, raw_val)
        metrics["fit_seconds"] = round(time.perf_counter() - t, 2)
        val_metrics[name] = metrics
        fitted[name] = raw_val
        print(name, metrics, flush=True)
    best_name = max(val_metrics, key=lambda n: val_metrics[n]["pr_auc"])
    best_model = models[best_name]
    raw_val = fitted[best_name]
    print("best validation model:", best_name, flush=True)

    # Calibrate on validation predictions only, choose the best calibrator by validation Brier score.
    calibrators = fit_calibrators(raw_val, y_val)
    chosen_name = calibrators["chosen"]
    calibrator = calibrators[chosen_name]
    calibrated_val = calibrator.predict(raw_val)
    raw_val_cal = calibration_metrics(y_val, raw_val)
    cal_val = calibration_metrics(y_val, calibrated_val)

    # Cost-aware threshold: FN cost = transaction amount, FP/review cost = $5 per flag.
    threshold, val_cost = best_cost_threshold(y_val, val["Amount"].to_numpy(), calibrated_val, review_cost=REVIEW_COST)
    fpr_threshold = threshold_for_max_fpr(y_val, calibrated_val, 0.01)
    print("chosen threshold", threshold, "validation cost", val_cost, "fpr1% threshold", fpr_threshold, flush=True)

    # Single test-set evaluation after all decisions are frozen.
    raw_test = best_model.predict_proba(X_test)[:, 1]
    for name, model in models.items():
        fitted_test[name] = model.predict_proba(X_test)[:, 1]
    calibrated_test = calibrator.predict(raw_test)
    test_ranking = ranking_metrics(y_test, calibrated_test)
    test_at_threshold = binary_metrics(y_test, calibrated_test, threshold)
    test_cost = cost_summary(y_test, test["Amount"].to_numpy(), calibrated_test, threshold, REVIEW_COST)
    test_cal_raw = calibration_metrics(y_test, raw_test)
    test_cal = calibration_metrics(y_test, calibrated_test)
    fpr_metrics = binary_metrics(y_test, calibrated_test, fpr_threshold)
    all_approve_cost = float(test.loc[test["Class"] == 1, "Amount"].sum())
    flag_all_cost = float(len(test) * REVIEW_COST)
    model_comparison_test = {name: ranking_metrics(y_test, fitted_test[name]) for name in models}
    report = {
        "dataset": {"name": "ULB Credit Card Fraud Detection (creditcard.csv)", "rows": len(df), "frauds": int(df.Class.sum()),
                    "features": FEATURES, "split": "chronological 70/15/15, no shuffle"},
        "splits": {"train": {"rows": len(train), "frauds": int(y_train.sum())}, "val": {"rows": len(val), "frauds": int(y_val.sum())},
                   "test": {"rows": len(test), "frauds": int(y_test.sum())}},
        "validation_models": val_metrics, "test_models": model_comparison_test, "model_version": MODEL_VERSION, "best_model": best_name,
        "calibration": {"chosen": chosen_name, "validation_brier": calibrators["validation_brier"], "isotonic_unique": calibrators.get("isotonic_unique"), "validation_raw": raw_val_cal, "validation_calibrated": cal_val,
                        "test_raw": test_cal_raw, "test_calibrated": test_cal},
        "decision": {"review_cost_usd": REVIEW_COST, "cost_based_threshold": threshold, "validation_cost": val_cost,
                     "fpr_1pct_threshold": fpr_threshold, "fpr_1pct_test": fpr_metrics},
        "test": {"ranking": test_ranking, "at_cost_threshold": test_at_threshold, "cost": test_cost,
                 "all_approve_cost": round(all_approve_cost, 2), "flag_all_cost": round(flag_all_cost, 2)},
        "training_seconds": round(time.time() - started, 1),
    }
    MODELS.mkdir(exist_ok=True); REPORTS.mkdir(exist_ok=True)
    artifact_path = MODELS / f"{MODEL_VERSION}.joblib"
    joblib.dump({"model": best_model, "model_name": best_name, "calibrator": calibrator, "calibration_name": chosen_name, "threshold": threshold,
                 "features": FEATURES, "model_version": MODEL_VERSION, "review_cost": REVIEW_COST,
                 "training_summary": {"model": best_name, "threshold": threshold, "review_cost": REVIEW_COST}}, artifact_path)
    (REPORTS / "training_metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(ARTIFACTS / "model_predictions.npz", **{f"val__{name}": prob for name, prob in fitted.items()},
                        **{f"test__{name}": prob for name, prob in fitted_test.items()}, y_val=y_val, y_test=y_test)
    np.savez_compressed(ARTIFACTS / "predictions.npz", y_test=y_test, raw_test=raw_test, calibrated_test=calibrated_test,
                        amounts_test=test["Amount"].to_numpy(), raw_val=raw_val, y_val=y_val, amounts_val=val["Amount"].to_numpy(),
                        calibrated_val=calibrated_val)
    print("artifact", artifact_path, artifact_path.stat().st_size, flush=True)
    print(json.dumps({"best_model": best_name, "calibration": chosen_name, "threshold": threshold,
                      "test_pr_auc": test_ranking["pr_auc"], "test_precision": test_at_threshold["precision"], "test_recall": test_at_threshold["recall"],
                      "test_cost": test_cost["total_cost"], "all_approve_cost": all_approve_cost}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
