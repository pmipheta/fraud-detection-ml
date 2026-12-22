"""Per-model comparison graphs: ROC, PR, training time and recall at 1% FPR budget."""
from __future__ import annotations

import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve, roc_curve

from fraud_ml.config import ARTIFACTS, REPORTS
from fraud_ml.metrics import binary_metrics, threshold_for_max_fpr

INK = "#14112b"; MUTED = "#625b80"; GRID = "#e4dff0"; BLUE = "#3b5bff"; ORANGE = "#ff6b35"; CHARTS = REPORTS / "charts"
LABELS = {"logistic_balanced": "Logistic", "lightgbm_balanced": "LightGBM", "xgboost_weighted": "XGBoost",
          "hist_gradient_boosting": "HistGB", "random_forest_balanced": "RandomForest", "catboost_balanced": "CatBoost",
          "extra_trees_balanced": "ExtraTrees", "decision_tree_balanced": "DecisionTree", "gaussian_nb": "GaussianNB",
          "sgd_logistic_balanced": "SGD Logistic", "lda": "LDA"}
COLORS = plt.get_cmap("tab20").colors


def style(ax):
    ax.set_facecolor("#fffdf8"); ax.grid(color=GRID, linewidth=0.8, alpha=0.8); ax.set_axisbelow(True)
    for side in ("top", "right"): ax.spines[side].set_visible(False)
    for side in ("left", "bottom"): ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8.5)


def main() -> int:
    report = json.loads((REPORTS / "training_metrics.json").read_text(encoding="utf-8"))
    z = np.load(ARTIFACTS / "model_predictions.npz")
    y_val = z["y_val"]; y_test = z["y_test"]
    names = list(report["validation_models"])
    labels = [LABELS.get(n, n) for n in names]

    # ROC curves for every model
    fig, ax = plt.subplots(figsize=(9.2, 7.2)); fig.patch.set_facecolor("#fffdf8"); style(ax)
    for i, name in enumerate(names):
        fpr, tpr, _ = roc_curve(y_test, z[f"test__{name}"])
        ax.plot(fpr, tpr, linewidth=1.7, color=COLORS[i % 20], label=f"{labels[i]} · AUC {report['test_models'][name]['roc_auc']:.3f}")
    ax.plot([0, 1], [0, 1], linestyle="--", color=MUTED, linewidth=1)
    ax.set_xlabel("false-positive rate"); ax.set_ylabel("true-positive rate")
    ax.set_title("ROC curves · all 11 models on chronological test", loc="left", fontsize=13, fontweight="bold", color=INK)
    ax.legend(frameon=False, fontsize=8, loc="lower right", ncol=2); fig.tight_layout(); fig.savefig(CHARTS / "roc_curves_all_models.png", dpi=180); plt.close(fig)

    # PR curves for every model
    fig, ax = plt.subplots(figsize=(9.2, 7.2)); fig.patch.set_facecolor("#fffdf8"); style(ax)
    for i, name in enumerate(names):
        precision, recall, _ = precision_recall_curve(y_test, z[f"test__{name}"])
        ax.plot(recall, precision, linewidth=1.7, color=COLORS[i % 20], label=f"{labels[i]} · AP {report['test_models'][name]['pr_auc']:.3f}")
    ax.axhline(float(np.mean(y_test)), linestyle="--", color=MUTED, linewidth=1, label=f"prevalence {np.mean(y_test):.4f}")
    ax.set_xlabel("recall"); ax.set_ylabel("precision")
    ax.set_title("Precision–recall curves · all 11 models on chronological test", loc="left", fontsize=13, fontweight="bold", color=INK)
    ax.legend(frameon=False, fontsize=8, loc="upper right", ncol=2); fig.tight_layout(); fig.savefig(CHARTS / "pr_curves_all_models.png", dpi=180); plt.close(fig)

    # Training time
    fit = [report["validation_models"][n]["fit_seconds"] for n in names]
    order = np.argsort(fit)
    fig, ax = plt.subplots(figsize=(9.4, 6.0)); fig.patch.set_facecolor("#fffdf8"); style(ax)
    ax.barh([labels[i] for i in order], [fit[i] for i in order], color=[COLORS[i % 20] for i in order], zorder=3)
    for i, v in enumerate([fit[i] for i in order]): ax.text(v + 0.3, i, f"{v:.1f}s", va="center", fontsize=8.5)
    ax.set_xlabel("fit time (seconds, single CPU run)"); ax.set_title("Training cost by model", loc="left", fontsize=13, fontweight="bold", color=INK)
    fig.tight_layout(); fig.savefig(CHARTS / "model_training_time.png", dpi=180); plt.close(fig)

    # Recall at 1% FPR budget: threshold selected on validation, evaluated on test
    rows = []
    for name in names:
        threshold = threshold_for_max_fpr(y_val, z[f"val__{name}"], 0.01)
        metrics = binary_metrics(y_test, z[f"test__{name}"], threshold)
        rows.append({"model": name, "label": LABELS.get(name, name),
                     "validation_pr_auc": report["validation_models"][name]["pr_auc"],
                     "validation_roc_auc": report["validation_models"][name]["roc_auc"],
                     "test_pr_auc": report["test_models"][name]["pr_auc"], "test_roc_auc": report["test_models"][name]["roc_auc"],
                     "fit_seconds": report["validation_models"][name]["fit_seconds"],
                     "recall_at_1pct_fpr": metrics["recall"], "precision_at_1pct_fpr": metrics["precision"],
                     "actual_test_fpr": metrics["fpr"], "threshold_1pct_fpr": round(float(threshold), 6)})
    rows.sort(key=lambda row: row["validation_pr_auc"], reverse=True)
    with (REPORTS / "model_comparison.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    recall = [next(r["recall_at_1pct_fpr"] for r in rows if r["model"] == n) for n in names]
    fig, ax = plt.subplots(figsize=(9.4, 6.0)); fig.patch.set_facecolor("#fffdf8"); style(ax)
    ax.barh(labels[::-1], recall[::-1], color=[ORANGE if n == "random_forest_balanced" else BLUE for n in names[::-1]], zorder=3)
    for i, v in enumerate(recall[::-1]): ax.text(v + 0.012, i, f"{v:.3f}", va="center", fontsize=8.5)
    ax.set_xlim(0, 1.05); ax.set_xlabel("test recall at validation-selected 1% FPR budget")
    ax.set_title("Recall at the same 1% FPR budget · all models", loc="left", fontsize=13, fontweight="bold", color=INK)
    fig.tight_layout(); fig.savefig(CHARTS / "model_recall_at_1pct_fpr.png", dpi=180); plt.close(fig)

    # Markdown leaderboard
    lines = ["# Model comparison leaderboard", "", "Chronological 70/15/15 split. Sorted by validation PR-AUC.", "",
             "| Rank | Model | Val PR-AUC | Test PR-AUC | Test ROC-AUC | Fit sec | Recall @1% FPR |",
             "| ---: | --- | ---: | ---: | ---: | ---: | ---: |"]
    for i, r in enumerate(rows, 1):
        lines.append(f"| {i} | {r['label']} | {r['validation_pr_auc']:.4f} | {r['test_pr_auc']:.4f} | {r['test_roc_auc']:.4f} | {r['fit_seconds']:.2f} | {r['recall_at_1pct_fpr']:.3f} |")
    lines += ["", "Winner is selected by validation PR-AUC only. See reports/training_metrics.json for full metrics.",
              "Graphs: charts/model_comparison.png, charts/roc_curves_all_models.png, charts/pr_curves_all_models.png, charts/model_training_time.png, charts/model_recall_at_1pct_fpr.png"]
    (REPORTS / "MODEL_COMPARISON.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote per-model comparison graphs, CSV and MODEL_COMPARISON.md")
    for r in rows[:4]: print(r["label"], r["validation_pr_auc"], r["test_pr_auc"], r["recall_at_1pct_fpr"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
