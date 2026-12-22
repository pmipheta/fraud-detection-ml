"""External validation on IEEE-CIS: frozen zero-shot, recalibration, and native retraining."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from fraud_ml.calibrate import fit_calibrators
from fraud_ml.config import ARTIFACTS, MODEL_VERSION, MODELS, RAW_DATA, REPORTS, REVIEW_COST
from fraud_ml.data import FEATURES, feature_frame, load_creditcard, split_time
from fraud_ml.metrics import best_cost_threshold, binary_metrics, calibration_metrics, cost_summary, ranking_metrics
from fraud_ml.model_zoo import LABELS, build_models

IEEE = ROOT / "data" / "ieee" / "train_transaction.csv"
CHARTS = REPORTS / "charts"
INK = "#14112b"; MUTED = "#625b80"; GRID = "#e4dff0"; BLUE = "#3b5bff"; ORANGE = "#ff6b35"; GREEN = "#2a9d55"


def style(ax):
    ax.set_facecolor("#fffdf8"); ax.grid(color=GRID, linewidth=0.8, alpha=0.8); ax.set_axisbelow(True)
    for side in ("top", "right"): ax.spines[side].set_visible(False)
    for side in ("left", "bottom"): ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8.5)


def fill_v(df, medians):
    out = df.copy()
    for col in [f"V{i}" for i in range(1, 29)]:
        out[col] = out[col].fillna(float(medians[col]))
    return out


def eval_block(y, amounts, probs, threshold):
    return {"ranking": ranking_metrics(y, probs), "binary": binary_metrics(y, probs, threshold),
            "cost": cost_summary(y, amounts, probs, threshold, REVIEW_COST), "calibration": calibration_metrics(y, probs)}


def main() -> int:
    started = time.time()
    if not IEEE.exists():
        raise FileNotFoundError("run python scripts/download_ieee.py first")
    usecols = ["isFraud", "TransactionDT", "TransactionAmt"] + [f"V{i}" for i in range(1, 29)]
    df = pd.read_csv(IEEE, usecols=usecols).rename(columns={"TransactionDT": "Time", "TransactionAmt": "Amount", "isFraud": "Class"})
    df = df.sort_values("Time", kind="stable").reset_index(drop=True)
    train, val, test = split_time(df, 0.70, 0.15)
    print("IEEE rows", len(df), "frauds", int(df.Class.sum()), "splits", len(train), len(val), len(test), "frauds", int(train.Class.sum()), int(val.Class.sum()), int(test.Class.sum()), flush=True)
    y_train = train["Class"].astype(int).to_numpy(); y_val = val["Class"].astype(int).to_numpy(); y_test = test["Class"].astype(int).to_numpy()
    a_val = val["Amount"].to_numpy(); a_test = test["Amount"].to_numpy()

    # Frozen ULB model zero-shot: use ULB training medians for IEEE missing V values.
    ulb = load_creditcard(RAW_DATA); ulb_train, _, _ = split_time(ulb)
    ulb_medians = ulb_train[[f"V{i}" for i in range(1, 29)]].median()
    bundle = joblib.load(MODELS / f"{MODEL_VERSION}.joblib")
    frozen_model = bundle["model"]; frozen_calibrator = bundle["calibrator"]; frozen_threshold = float(bundle["threshold"])
    X_val_frozen = feature_frame(fill_v(val, ulb_medians)); X_test_frozen = feature_frame(fill_v(test, ulb_medians))
    raw_val_frozen = frozen_model.predict_proba(X_val_frozen)[:, 1]; raw_test_frozen = frozen_model.predict_proba(X_test_frozen)[:, 1]
    val_frozen = frozen_calibrator.predict(raw_val_frozen); test_frozen = frozen_calibrator.predict(raw_test_frozen)
    zero_shot = eval_block(y_test, a_test, test_frozen, frozen_threshold)
    zero_shot["validation"] = eval_block(y_val, a_val, val_frozen, frozen_threshold)
    print("zero shot", zero_shot["ranking"], zero_shot["binary"], flush=True)

    # Recalibrate frozen model on IEEE validation only; then re-select threshold.
    cals = fit_calibrators(raw_val_frozen, y_val); cal_name = cals["chosen"]; calibrator = cals[cal_name]
    recal_val = calibrator.predict(raw_val_frozen); recal_test = calibrator.predict(raw_test_frozen)
    recal_threshold, recal_val_cost = best_cost_threshold(y_val, a_val, recal_val, review_cost=REVIEW_COST)
    recalibrated = {"calibration": cal_name, "threshold": round(float(recal_threshold), 6), "validation_cost": recal_val_cost["total_cost"],
                    "validation": eval_block(y_val, a_val, recal_val, recal_threshold), "test": eval_block(y_test, a_test, recal_test, recal_threshold)}
    print("recalibrated", recalibrated["test"]["ranking"], recalibrated["test"]["binary"], flush=True)

    # Dataset-native retrain of the same top three candidates with the same feature engineering and same hyperparameters.
    ieee_medians = train[[f"V{i}" for i in range(1, 29)]].median()
    X_train_native = feature_frame(fill_v(train, ieee_medians)); X_val_native = feature_frame(fill_v(val, ieee_medians)); X_test_native = feature_frame(fill_v(test, ieee_medians))
    candidates = build_models(y_train)
    native = {}
    fitted = {}
    native_test_probs = {}
    for name in ("random_forest_balanced", "lightgbm_balanced", "catboost_balanced"):
        model = candidates[name]; t = time.perf_counter(); model.fit(X_train_native, y_train); fit_seconds = round(time.perf_counter() - t, 2)
        raw_val = model.predict_proba(X_val_native)[:, 1]; raw_test = model.predict_proba(X_test_native)[:, 1]
        cals_native = fit_calibrators(raw_val, y_val); cal_native = cals_native[cals_native["chosen"]]; calibrator_native = cal_native
        p_val = calibrator_native.predict(raw_val); p_test = calibrator_native.predict(raw_test)
        threshold, val_cost = best_cost_threshold(y_val, a_val, p_val, review_cost=REVIEW_COST)
        native[name] = {"label": LABELS[name], "calibration": cals_native["chosen"], "fit_seconds": fit_seconds, "threshold": round(float(threshold), 6),
                        "validation_cost": val_cost["total_cost"],
                        "validation": eval_block(y_val, a_val, p_val, threshold), "test": eval_block(y_test, a_test, p_test, threshold)}
        fitted[name] = model
        native_test_probs[name] = p_test
        print("native", name, native[name]["test"]["ranking"], native[name]["test"]["binary"], flush=True)
    best_native = max(native, key=lambda n: native[n]["validation"]["ranking"]["pr_auc"])

    # SHAP on best native model, 1,000 deterministic test rows
    shap_report = None
    try:
        import shap
        sample_idx = np.linspace(0, len(X_test_native) - 1, 1000, dtype=int)
        sample = X_test_native.iloc[sample_idx]
        explainer = shap.TreeExplainer(fitted[best_native]); sv = explainer.shap_values(sample)
        if isinstance(sv, list): sv = sv[-1]
        if sv.ndim == 3: sv = sv[:, :, -1]
        importance = np.abs(sv).mean(axis=0); order = np.argsort(importance)[::-1][:18]
        top = [{"feature": FEATURES[i], "mean_abs_shap": round(float(importance[i]), 5)} for i in order]
        shap_report = {"model": best_native, "sample_rows": 1000, "top_features": top}
        (REPORTS / "ieee_external_shap.json").write_text(json.dumps(shap_report, indent=2) + "\n", encoding="utf-8")
        fig, ax = plt.subplots(figsize=(8.5, 6)); fig.patch.set_facecolor("#fffdf8"); style(ax)
        ax.barh([x["feature"] for x in top][::-1], [x["mean_abs_shap"] for x in top][::-1], color=ORANGE, zorder=3)
        ax.set_xlabel("mean |SHAP value|"); ax.set_title("IEEE-CIS external · what drives the native RandomForest?", loc="left", fontsize=12, fontweight="bold", color=INK)
        fig.tight_layout(); fig.savefig(CHARTS / "ieee_external_shap.png", dpi=180); plt.close(fig)
        print("shap top", top[:5], flush=True)
    except Exception as exc:  # noqa: BLE001 - optional SHAP report must not fail the validation run
        print("SHAP failed", type(exc).__name__, str(exc)[:300], flush=True)

    # Save external predictions for reproducibility.
    np.savez_compressed(ARTIFACTS / "ieee_external_predictions.npz", y_val=y_val, y_test=y_test, a_val=a_val, a_test=a_test,
                        frozen_val=val_frozen, frozen_test=test_frozen, recalibrated_val=recal_val, recalibrated_test=recal_test,
                        **{f"native_test__{n}": p for n, p in native_test_probs.items()})

    report = {"dataset": {"name": "IEEE-CIS Fraud Detection — train_transaction", "mirror": "aliceczr/ieee-fraud-detection",
                           "source_file_sha256": "3a5c83ab6b3cc13dcabe5ffa9f522307fd5f7f7b6e6f6a60c32284ca6283d642",
                           "rows": len(df), "frauds": int(df.Class.sum()), "fraud_rate": round(float(df.Class.mean()), 6),
                           "shared_schema": "TransactionDT→Time, TransactionAmt→Amount, V1–V28 shared column names", "time_range_days": round(float((df.Time.max() - df.Time.min()) / 86400), 1)},
              "split": {"protocol": "chronological 70/15/15, no shuffle", "train_rows": len(train), "val_rows": len(val), "test_rows": len(test),
                        "train_frauds": int(y_train.sum()), "val_frauds": int(y_val.sum()), "test_frauds": int(y_test.sum())},
              "imputation": {"frozen_zero_shot": "ULB train medians for IEEE V1–V28 missing values", "native": "IEEE train medians for V1–V28 missing values",
                             "missing_v_fraction": round(float(df[[f"V{i}" for i in range(1, 29)]].isna().mean().mean()), 4)},
              "frozen_zero_shot": zero_shot, "frozen_recalibrated": recalibrated, "native_models": native, "best_native_model": best_native,
              "shap": shap_report, "elapsed_seconds": round(time.time() - started, 1)}
    (REPORTS / "ieee_external_validation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # Charts: PR-AUC validation/test for frozen and native models
    labels = ["ULB frozen zero-shot", "ULB frozen recalibrated"] + [native[n]["label"] for n in native]
    val_vals = [zero_shot["validation"]["ranking"]["pr_auc"], recalibrated["validation"]["ranking"]["pr_auc"]] + [native[n]["validation"]["ranking"]["pr_auc"] for n in native]
    test_vals = [zero_shot["ranking"]["pr_auc"], recalibrated["test"]["ranking"]["pr_auc"]] + [native[n]["test"]["ranking"]["pr_auc"] for n in native]
    x = np.arange(len(labels)); w = .36
    fig, ax = plt.subplots(figsize=(11.5, 5.2)); fig.patch.set_facecolor("#fffdf8"); style(ax)
    ax.bar(x - w / 2, val_vals, w, label="validation PR-AUC", color=BLUE, zorder=3); ax.bar(x + w / 2, test_vals, w, label="test PR-AUC", color=ORANGE, zorder=3)
    for i, (v, t) in enumerate(zip(val_vals, test_vals, strict=True)):
        ax.text(i - w / 2, v + .02, f"{v:.3f}", ha="center", fontsize=8); ax.text(i + w / 2, t + .02, f"{t:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x, labels, rotation=12, ha="right"); ax.set_ylim(0, 1); ax.set_ylabel("PR-AUC"); ax.legend(frameon=False)
    ax.set_title("IEEE-CIS external validation · frozen vs recalibrated vs native", loc="left", fontsize=12, fontweight="bold", color=INK)
    fig.tight_layout(); fig.savefig(CHARTS / "ieee_external_model_comparison.png", dpi=180); plt.close(fig)

    # PR curves: frozen ULB zero-shot vs best IEEE-native model
    fig, ax = plt.subplots(figsize=(7.5, 5.5)); fig.patch.set_facecolor("#fffdf8"); style(ax)
    for label, probs, color in [("ULB frozen zero-shot", test_frozen, MUTED), ("IEEE native " + LABELS[best_native], native_test_probs[best_native], ORANGE)]:
        precision, recall, _ = precision_recall_curve(y_test, probs)
        ax.plot(recall, precision, color=color, linewidth=2, label=label)
    ax.axhline(float(y_test.mean()), color=MUTED, linestyle="--", linewidth=1, label=f"prevalence {y_test.mean():.3f}")
    ax.set_xlabel("recall"); ax.set_ylabel("precision"); ax.set_title("IEEE-CIS test · frozen ULB model vs native retrain", loc="left", fontsize=12, fontweight="bold", color=INK); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(CHARTS / "ieee_external_pr_curve.png", dpi=180); plt.close(fig)

    print("BEST_NATIVE", best_native, "zero-shot", zero_shot["ranking"]["pr_auc"], "native", native[best_native]["test"]["ranking"]["pr_auc"], "elapsed", report["elapsed_seconds"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
