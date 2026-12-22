"""Generate evaluation charts and SHAP / drift reports."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve

from fraud_ml.config import ARTIFACTS, MODEL_VERSION, MODELS, RAW_DATA, REPORTS, REVIEW_COST
from fraud_ml.data import FEATURES, add_features, feature_frame, load_creditcard, split_time
from fraud_ml.drift import psi_report
from fraud_ml.metrics import calibration_metrics, cost_summary

INK = "#14112b"; MUTED = "#625b80"; GRID = "#e4dff0"; BLUE = "#3b5bff"; ORANGE = "#ff6b35"; PINK = "#ff3d9a"
CHARTS = REPORTS / "charts"
CHARTS.mkdir(parents=True, exist_ok=True)


def style(ax):
    ax.set_facecolor("#fffdf8")
    ax.grid(color=GRID, linewidth=0.8, alpha=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8.5)


def main() -> int:
    report = json.loads((REPORTS / "training_metrics.json").read_text(encoding="utf-8"))
    z = np.load(ARTIFACTS / "predictions.npz")
    y_test = z["y_test"]; p_test = z["calibrated_test"]; raw_test = z["raw_test"]
    y_val = z["y_val"]; p_val = z["calibrated_val"]; amounts_val = z["amounts_val"]; amounts_test = z["amounts_test"]
    threshold = report["decision"]["cost_based_threshold"]
    bundle = joblib.load(MODELS / f"{MODEL_VERSION}.joblib")
    model = bundle["model"]

    fig, ax = plt.subplots(figsize=(13.5, 5.6)); fig.patch.set_facecolor("#fffdf8"); style(ax)
    names = list(report["validation_models"])
    label_map = {"logistic_balanced": "Logistic", "lightgbm_balanced": "LightGBM", "xgboost_weighted": "XGBoost",
                 "hist_gradient_boosting": "HistGB", "random_forest_balanced": "RandomForest", "catboost_balanced": "CatBoost",
                 "extra_trees_balanced": "ExtraTrees", "decision_tree_balanced": "DecisionTree", "gaussian_nb": "GaussianNB",
                 "sgd_logistic_balanced": "SGD Logistic", "lda": "LDA"}
    labels = [label_map.get(n, n) for n in names]
    v = [report["validation_models"][n]["pr_auc"] for n in names]; t = [report["test_models"][n]["pr_auc"] for n in names]
    x = np.arange(len(names)); w = 0.36
    ax.bar(x - w / 2, v, w, label="validation PR-AUC", color=BLUE, zorder=3)
    ax.bar(x + w / 2, t, w, label="test PR-AUC", color=ORANGE, zorder=3)
    for i, (vv, tt) in enumerate(zip(v, t, strict=True)):
        ax.text(i - w / 2, vv + 0.012, f"{vv:.3f}", ha="center", fontsize=8.5)
        ax.text(i + w / 2, tt + 0.012, f"{tt:.3f}", ha="center", fontsize=8.5)
    ax.set_xticks(x, labels); ax.set_ylim(0, 1); ax.set_ylabel("PR-AUC")
    ax.set_title("Fraud model comparison · PR-AUC (chronological split)", fontsize=14, fontweight="bold", color=INK)
    ax.legend(frameon=False); fig.tight_layout(); fig.savefig(CHARTS / "model_comparison.png", dpi=180); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8)); fig.patch.set_facecolor("#fffdf8")
    ax = axes[0]; style(ax)
    precision, recall, _ = precision_recall_curve(y_test, p_test)
    best_label = label_map.get(report.get("best_model", "lightgbm_balanced"), report.get("best_model", "best model"))
    ax.plot(recall, precision, color=BLUE, linewidth=2.2, label=f"{best_label} · PR-AUC {report['test']['ranking']['pr_auc']:.3f}")
    at = report["test"]["at_cost_threshold"]
    ax.scatter([at["recall"]], [at["precision"]], color=ORANGE, s=65, zorder=5)
    ax.annotate(f"cost threshold {threshold:.3f}\nprecision {at['precision']:.2f}, recall {at['recall']:.2f}", xy=(at["recall"], at["precision"]), xytext=(0.43, 0.7), arrowprops={"arrowstyle": "->", "color": ORANGE}, fontsize=8.5)
    ax.set_xlabel("recall"); ax.set_ylabel("precision"); ax.set_title("Precision–recall curve · test", loc="left", fontsize=12, fontweight="bold", color=INK)
    ax.legend(frameon=False, fontsize=8.5); ax.set_ylim(0, 1.05)
    ax = axes[1]; style(ax)
    matrix = np.array([[at["tn"], at["fp"]], [at["fn"], at["tp"]]])
    ax.imshow(matrix, cmap="Blues"); ax.grid(False)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{matrix[i,j]:,}", ha="center", va="center", fontsize=16, fontweight="bold", color="white" if matrix[i,j] > matrix.max()/2 else INK)
    ax.set_xticks([0, 1], ["pred approve", "pred flag"]); ax.set_yticks([0, 1], ["actual legit", "actual fraud"])
    ax.set_title("Confusion matrix at cost threshold · test", loc="left", fontsize=12, fontweight="bold", color=INK)
    fig.tight_layout(); fig.savefig(CHARTS / "precision_recall_confusion.png", dpi=180); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.4, 5.4)); fig.patch.set_facecolor("#fffdf8"); style(ax)
    for label, probs, color in [(f"raw {best_label}", raw_test, BLUE), ("Platt calibrated", p_test, ORANGE)]:
        cal = calibration_metrics(y_test, probs)
        bins = [b for b in cal["bins"] if b["n"] >= 5]
        ax.plot([b["confidence"] for b in bins], [b["accuracy"] for b in bins], marker="o", linewidth=2, color=color,
                label=f"{label} · Brier {cal['brier']:.4f} · ECE {cal['ece_10bin']:.4f}")
    ax.plot([0, 1], [0, 1], linestyle="--", color=MUTED, linewidth=1)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xlabel("predicted probability"); ax.set_ylabel("observed fraud rate")
    ax.set_title("Calibration on chronological test set", loc="left", fontsize=12, fontweight="bold", color=INK)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left"); fig.tight_layout(); fig.savefig(CHARTS / "calibration_curve.png", dpi=180); plt.close(fig)

    thresholds = np.unique(np.concatenate([np.linspace(0.0001, 0.5, 500), np.linspace(0.5, 0.999, 100)]))
    val_costs = [cost_summary(y_val, amounts_val, p_val, float(x), REVIEW_COST)["total_cost"] for x in thresholds]
    test_costs = [cost_summary(y_test, amounts_test, p_test, float(x), REVIEW_COST)["total_cost"] for x in thresholds]
    fig, ax = plt.subplots(figsize=(9.4, 5.2)); fig.patch.set_facecolor("#fffdf8"); style(ax)
    ax.plot(thresholds, val_costs, color=BLUE, linewidth=2, label="validation cost")
    ax.plot(thresholds, test_costs, color=ORANGE, linewidth=2, label="test cost (not used to choose)")
    ax.axvline(threshold, color=PINK, linestyle="--", linewidth=1.5)
    ax.text(threshold + 0.01, max(test_costs) * 0.8, f"chosen threshold {threshold:.3f}", color=PINK, fontsize=9, fontweight="bold")
    ax.axhline(report["test"]["all_approve_cost"], color=MUTED, linestyle=":", linewidth=1.2)
    ax.text(0.25, report["test"]["all_approve_cost"] * 0.95, f"approve all · USD {report['test']['all_approve_cost']:,.0f}", color=MUTED, fontsize=8.5)
    ax.set_xlim(0, 0.5); ax.set_ylim(0, max(max(val_costs), max(test_costs), report["test"]["all_approve_cost"]) * 1.15)
    ax.set_xlabel("probability threshold"); ax.set_ylabel("expected cost (USD)"); ax.set_title("Cost-aware threshold selection", loc="left", fontsize=12, fontweight="bold", color=INK)
    ax.legend(frameon=False); fig.tight_layout(); fig.savefig(CHARTS / "cost_threshold.png", dpi=180); plt.close(fig)

    df = add_features(load_creditcard(RAW_DATA)); train_df, _, test_df = split_time(df)
    X_test = feature_frame(test_df)
    sample_idx = np.linspace(0, len(y_test) - 1, min(1000, len(y_test)), dtype=int)
    import shap
    explainer = shap.TreeExplainer(model)
    sample = X_test.iloc[sample_idx]
    shap_values = explainer.shap_values(sample)
    if isinstance(shap_values, list): shap_values = shap_values[-1]
    if shap_values.ndim == 3: shap_values = shap_values[:, :, -1]
    importance = np.abs(shap_values).mean(axis=0)
    order = np.argsort(importance)[::-1][:18]
    top = [{"feature": FEATURES[i], "mean_abs_shap": round(float(importance[i]), 5)} for i in order]
    (REPORTS / "shap_top_features.json").write_text(json.dumps({"sample_rows": len(sample), "top_features": top}, indent=2) + "\n", encoding="utf-8")
    fig, ax = plt.subplots(figsize=(8.5, 6.2)); fig.patch.set_facecolor("#fffdf8"); style(ax)
    ax.barh([x["feature"] for x in top][::-1], [x["mean_abs_shap"] for x in top][::-1], color=[BLUE if x["feature"] in ("amount_log1p", "Amount") else ORANGE for x in top][::-1], zorder=3)
    ax.set_xlabel("mean |SHAP value|"); ax.set_title("What drives fraud predictions? · SHAP top features", loc="left", fontsize=12, fontweight="bold", color=INK)
    fig.tight_layout(); fig.savefig(CHARTS / "shap_top_features.png", dpi=180); plt.close(fig)

    drift = psi_report(feature_frame(train_df), X_test, bins=10)
    (REPORTS / "drift_report.json").write_text(json.dumps(drift, indent=2) + "\n", encoding="utf-8")
    top_drift = sorted(drift["features"], key=lambda x: x["psi"], reverse=True)[:12]
    fig, ax = plt.subplots(figsize=(9, 5)); fig.patch.set_facecolor("#fffdf8"); style(ax)
    ax.barh([x["feature"] for x in top_drift][::-1], [x["psi"] for x in top_drift][::-1], color=[ORANGE if x["psi"] >= 0.2 else BLUE for x in top_drift][::-1], zorder=3)
    ax.axvline(0.2, color=PINK, linestyle="--", linewidth=1.2)
    ax.set_xlabel("PSI (train vs test)"); ax.set_title("Feature drift · train vs chronological test", loc="left", fontsize=12, fontweight="bold", color=INK)
    fig.tight_layout(); fig.savefig(CHARTS / "drift_top_features.png", dpi=180); plt.close(fig)
    print("wrote charts, shap_top_features.json, drift_report.json")
    print("top drift", [(x["feature"], x["psi"]) for x in top_drift[:5]])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
