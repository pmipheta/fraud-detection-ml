"""Create the reliability report and bootstrap confidence-interval charts."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"; CHARTS = REPORTS / "charts"
INK = "#14112b"; MUTED = "#625b80"; GRID = "#e4dff0"; BLUE = "#3b5bff"; ORANGE = "#ff6b35"
LABELS = {"logistic_balanced": "Logistic", "lightgbm_balanced": "LightGBM", "xgboost_weighted": "XGBoost",
          "hist_gradient_boosting": "HistGB", "random_forest_balanced": "RandomForest", "catboost_balanced": "CatBoost",
          "extra_trees_balanced": "ExtraTrees", "decision_tree_balanced": "DecisionTree", "gaussian_nb": "GaussianNB",
          "sgd_logistic_balanced": "SGD Logistic", "lda": "LDA"}


def style(ax):
    ax.set_facecolor("#fffdf8"); ax.grid(color=GRID, linewidth=0.8, alpha=0.8); ax.set_axisbelow(True)
    for side in ("top", "right"): ax.spines[side].set_visible(False)
    for side in ("left", "bottom"): ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8.5)


def pct(x): return f"{x * 100:.3f}%"


def main() -> int:
    b = json.loads((REPORTS / "bootstrap_ci.json").read_text(encoding="utf-8"))
    r = json.loads((REPORTS / "rolling_backtest.json").read_text(encoding="utf-8"))
    models = b["model_pr_auc_bootstrap"]["models"]
    names = sorted(models, key=lambda n: models[n]["estimate"], reverse=True)
    winner = "random_forest_balanced"

    # Forest plot: all-model bootstrap PR-AUC CIs
    fig, ax = plt.subplots(figsize=(9.4, 6.2)); fig.patch.set_facecolor("#fffdf8"); style(ax)
    y = np.arange(len(names))
    for i, name in enumerate(names):
        m = models[name]; color = ORANGE if name == winner else BLUE
        ax.plot([m["ci_low"], m["ci_high"]], [i, i], color=color, linewidth=2.2)
        ax.scatter([m["estimate"]], [i], color=color, s=38, zorder=4)
        ax.text(m["ci_high"] + 0.012, i, f"{m['estimate']:.3f} [{m['ci_low']:.3f}, {m['ci_high']:.3f}]", va="center", fontsize=8)
    ax.set_yticks(y, [LABELS.get(n, n) for n in names]); ax.invert_yaxis(); ax.set_xlim(0, 1.12)
    ax.set_xlabel("test PR-AUC · point estimate with 95% bootstrap CI")
    ax.set_title("How certain is each model? · 1,000 stratified bootstrap resamples", loc="left", fontsize=12, fontweight="bold", color=INK)
    fig.tight_layout(); fig.savefig(CHARTS / "bootstrap_ci_pr_auc.png", dpi=180); plt.close(fig)

    # Winner metrics forest plot
    metrics = b["test_bootstrap"]["metrics"]; keys = ["pr_auc", "precision", "recall", "f1"]
    labels = ["PR-AUC", "Precision", "Recall", "F1"]
    fig, ax = plt.subplots(figsize=(8.2, 4.2)); fig.patch.set_facecolor("#fffdf8"); style(ax)
    for i, key in enumerate(keys):
        m = metrics[key]; ax.plot([m["ci_low"], m["ci_high"]], [i, i], color=ORANGE, linewidth=2.4)
        ax.scatter([m["estimate"]], [i], color=INK, s=42, zorder=4)
        ax.text(m["ci_high"] + 0.02, i, f"{m['estimate']:.3f} [{m['ci_low']:.3f}, {m['ci_high']:.3f}]", va="center", fontsize=8.5)
    ax.set_yticks(range(len(keys)), labels); ax.invert_yaxis(); ax.set_xlim(0, 1.18)
    ax.set_xlabel("metric value · point estimate with 95% bootstrap CI")
    ax.set_title("RandomForest test metrics · 1,000 stratified bootstrap resamples", loc="left", fontsize=12, fontweight="bold", color=INK)
    fig.tight_layout(); fig.savefig(CHARTS / "bootstrap_winner_metrics.png", dpi=180); plt.close(fig)

    lines = ["# Reliability report", "",
             "How sure are we? This report adds uncertainty quantification and rolling-origin validation to the frozen fraud test results.", "",
             "## Bootstrap protocol", "",
             "- 1,000 stratified bootstrap resamples of the chronological test set",
             "- All 52 frauds and 42,670 legitimate transactions are represented in every resample (sample within class with replacement)",
             "- 95% percentile confidence intervals",
             "- Paired comparisons reuse the same resampled rows for every model",
             "- Threshold CI re-optimises the cost threshold on 1,000 stratified validation bootstraps (never on test)", "",
             "## Winner uncertainty · RandomForest on test", "",
             "| Metric | Estimate | Bootstrap mean | Bootstrap std | 95% CI |", "| --- | ---: | ---: | ---: | --- |"]
    for key, label in [("pr_auc", "PR-AUC"), ("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"), ("cost", "Cost (USD)"), ("flagged_rate", "Flagged rate")]:
        m = metrics[key]
        if key == "cost": est, lo, hi = f"{m['estimate']:,.2f}", f"{m['ci_low']:,.2f}", f"{m['ci_high']:,.2f}"
        elif key == "flagged_rate": est, lo, hi = pct(m["estimate"]), pct(m["ci_low"]), pct(m["ci_high"])
        else: est, lo, hi = f"{m['estimate']:.3f}", f"{m['ci_low']:.3f}", f"{m['ci_high']:.3f}"
        lines.append(f"| {label} | **{est}** | {m['mean']:.4f} | {m['std']:.4f} | [{lo}, {hi}] |")
    lines += ["", "The cost CI is wide because a bootstrap resample can miss a high-value fraud transaction. That is real uncertainty, not a bug.", "",
              "### Threshold and flagged-rate uncertainty", "",
              f"- Chosen validation threshold: **{b['threshold_bootstrap']['point_threshold']:.4f}**",
              f"- Validation-bootstrap threshold 95% interval: **[{b['threshold_bootstrap']['ci_low']:.4f}, {b['threshold_bootstrap']['ci_high']:.4f}]**",
              f"- Bootstrap threshold mean ± std: {b['threshold_bootstrap']['mean']:.4f} ± {b['threshold_bootstrap']['std']:.4f}",
              f"- Test flagged-rate 95% CI: **[{pct(metrics['flagged_rate']['ci_low'])}, {pct(metrics['flagged_rate']['ci_high'])}]**",
              "", "The threshold interval is wide and discrete because the validation set has only 56 frauds; threshold selection is one of the least stable parts of the system. Re-select/calibrate thresholds per window rather than treating 0.1715 as universal.", "",
              "## Is RandomForest actually better than LightGBM?", "",
              "Paired bootstrap on the same resampled test rows: PR-AUC difference **RandomForest − LightGBM = +0.0180**, 95% CI **[-0.0051, +0.0456]**, RandomForest higher in **92.0%** of resamples.", "",
              "The CI crosses zero, so **no: the data do not establish that RandomForest is reliably better than LightGBM** on this single test split. It is a reasonable point-estimate winner, not a decisive one.", "",
              "| Competitor | RF − model PR-AUC | 95% CI | Bootstrap probability RF higher |", "| --- | ---: | --- | ---: |"]
    for n in ["lightgbm_balanced", "catboost_balanced", "extra_trees_balanced", "lda", "xgboost_weighted"]:
        p = b["model_pr_auc_bootstrap"]["pairwise_vs_reference"][n]
        lines.append(f"| {LABELS[n]} | {p['reference_minus_model']:+.4f} | [{p['ci_low']:+.4f}, {p['ci_high']:+.4f}] | {p['probability_reference_higher']:.1%} |")
    lines += ["", "These are exploratory paired bootstrap probabilities, not multiple-comparison-corrected p-values.", "",
              "## Bootstrap PR-AUC intervals for every model", "",
              "| Model | Test PR-AUC | 95% CI | Bootstrap std |", "| --- | ---: | --- | ---: |"]
    for n in names:
        m = models[n]; lines.append(f"| {LABELS.get(n, n)} | **{m['estimate']:.3f}** | [{m['ci_low']:.3f}, {m['ci_high']:.3f}] | {m['std']:.3f} |")
    lines += ["", "## Rolling-origin backtest · all 11 models", "",
              "Expanding-window time-series validation: 8 equal chronological blocks. Fold i trains on blocks 0..2+i, validates on block 3+i, and tests on block 4+i. Models and hyperparameters are identical to the main bake-off.", "",
              "| Rank | Model | Mean test PR-AUC | Std | Fold 1 | Fold 2 | Fold 3 | Fold 4 |", "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for rank, n in enumerate(r["summary_ranked_by_mean_test_pr_auc"], 1):
        s = r["summary"][n]; lines.append(f"| {rank} | {s['label']} | **{s['mean_test_pr_auc']:.4f}** | ±{s['std_test_pr_auc']:.4f} | " + " | ".join(f"{v:.4f}" for v in s["test_pr_auc_by_fold"]) + " |")
    lines += ["", f"RandomForest − LightGBM fold differences: {r['rf_vs_lightgbm']['fold_diffs']} → mean **{r['rf_vs_lightgbm']['mean_diff']:+.4f}**, RandomForest wins **{r['rf_vs_lightgbm']['rf_wins']}/{r['rf_vs_lightgbm']['folds']}** folds.", "",
              "**Conclusion:** RandomForest is the point-estimate winner on the original test split, but rolling-origin results put it essentially in a tie with LightGBM. Report both and do not claim a clear winner. The safe production choice would be to keep both as candidates, monitor both, or prefer the cheaper/more stable option after cost sensitivity analysis.", "",
              "## Graphs", "",
              "![Bootstrap PR-AUC confidence intervals](charts/bootstrap_ci_pr_auc.png)", "",
              "![RandomForest metric confidence intervals](charts/bootstrap_winner_metrics.png)", "",
              "![Rolling-origin mean PR-AUC](charts/rolling_backtest_pr_auc.png)", "",
              "![Rolling-origin fold heatmap](charts/rolling_backtest_heatmap.png)", "",
              "## Reproduce", "", "~~~powershell", "python scripts/reliability.py", "python scripts/rolling_backtest.py", "python scripts/reliability_report.py", "~~~"]
    (REPORTS / "RELIABILITY_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote RELIABILITY_REPORT.md and bootstrap charts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
