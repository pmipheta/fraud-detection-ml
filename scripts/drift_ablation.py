"""No-hour-feature ablation and per-fold calibration study for the RandomForest winner."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from fraud_ml.calibrate import fit_calibrators
from fraud_ml.config import RAW_DATA, REPORTS, REVIEW_COST
from fraud_ml.data import FEATURES, add_features, feature_frame, load_creditcard, split_time
from fraud_ml.metrics import best_cost_threshold, binary_metrics, calibration_metrics, cost_summary, ranking_metrics

HOUR_FEATURES = {"hour", "hour_sin", "hour_cos"}
NO_HOUR_FEATURES = [f for f in FEATURES if f not in HOUR_FEATURES]
CHARTS = REPORTS / "charts"
INK = "#14112b"; MUTED = "#625b80"; GRID = "#e4dff0"; BLUE = "#3b5bff"; ORANGE = "#ff6b35"


def style(ax):
    ax.set_facecolor("#fffdf8"); ax.grid(color=GRID, linewidth=0.8, alpha=0.8); ax.set_axisbelow(True)
    for side in ("top", "right"): ax.spines[side].set_visible(False)
    for side in ("left", "bottom"): ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8.5)


def rf():
    return RandomForestClassifier(n_estimators=200, max_depth=16, min_samples_leaf=2,
                                  class_weight="balanced_subsample", n_jobs=-1, random_state=42)


def feature_matrix(df, variant):
    return feature_frame(df)[FEATURES if variant == "full" else NO_HOUR_FEATURES]


def evaluate_variant(train, val, test, variant):
    X_train, y_train = feature_matrix(train, variant), train["Class"].astype(int).to_numpy()
    X_val, y_val = feature_matrix(val, variant), val["Class"].astype(int).to_numpy()
    X_test, y_test = feature_matrix(test, variant), test["Class"].astype(int).to_numpy()
    model = rf(); t = time.perf_counter(); model.fit(X_train, y_train); fit_seconds = round(time.perf_counter() - t, 2)
    raw_val = model.predict_proba(X_val)[:, 1]; raw_test = model.predict_proba(X_test)[:, 1]
    cals = fit_calibrators(raw_val, y_val); chosen = cals["chosen"]; calibrator = cals[chosen]
    val_p = calibrator.predict(raw_val); test_p = calibrator.predict(raw_test)
    threshold, val_cost = best_cost_threshold(y_val, val["Amount"].to_numpy(), val_p, review_cost=REVIEW_COST)
    test_cost = cost_summary(y_test, test["Amount"].to_numpy(), test_p, threshold, REVIEW_COST)
    test_binary = binary_metrics(y_test, test_p, threshold)
    raw_cal = calibration_metrics(y_test, raw_test); cal_cal = calibration_metrics(y_test, test_p)
    return {"variant": variant, "n_features": X_train.shape[1], "fit_seconds": fit_seconds,
            "calibration": chosen, "threshold": round(float(threshold), 6), "validation_cost": val_cost["total_cost"],
            "test_pr_auc": ranking_metrics(y_test, test_p)["pr_auc"], "test_roc_auc": ranking_metrics(y_test, test_p)["roc_auc"],
            "test_precision": test_binary["precision"], "test_recall": test_binary["recall"], "test_f1": test_binary["f1"],
            "test_fpr": test_binary["fpr"], "test_flagged": test_binary["tp"] + test_binary["fp"], "test_cost": test_cost["total_cost"],
            "test_brier_raw": raw_cal["brier"], "test_brier_calibrated": cal_cal["brier"],
            "test_ece_raw": raw_cal["ece_10bin"], "test_ece_calibrated": cal_cal["ece_10bin"],
            "test_logloss_raw": raw_cal["log_loss"], "test_logloss_calibrated": cal_cal["log_loss"]}


def main() -> int:
    started = time.time()
    df = add_features(load_creditcard(RAW_DATA)).sort_values("Time", kind="stable").reset_index(drop=True)
    train, val, test = split_time(df)
    original = {v: evaluate_variant(train, val, test, v) for v in ("full", "no_hour")}
    print("original split", {v: (x["test_pr_auc"], x["test_cost"], x["threshold"]) for v, x in original.items()}, flush=True)

    # same 8-block expanding-window protocol as rolling_backtest.py
    edges = np.linspace(0, len(df), 9, dtype=int)
    blocks = [df.iloc[edges[i]:edges[i + 1]].reset_index(drop=True) for i in range(8)]
    folds = []
    for i in range(4):
        tr = pd.concat(blocks[:3 + i], ignore_index=True); va = blocks[3 + i]; te = blocks[4 + i]
        rows = {"fold": i + 1, "train_frauds": int(tr.Class.sum()), "val_frauds": int(va.Class.sum()), "test_frauds": int(te.Class.sum()), "variants": {}}
        for variant in ("full", "no_hour"):
            rows["variants"][variant] = evaluate_variant(tr, va, te, variant)
            print("fold", i + 1, variant, rows["variants"][variant]["test_pr_auc"], rows["variants"][variant]["test_cost"], rows["variants"][variant]["threshold"], flush=True)
        folds.append(rows)

    summary = {}
    for variant in ("full", "no_hour"):
        vals = np.array([f["variants"][variant]["test_pr_auc"] for f in folds]); costs = np.array([f["variants"][variant]["test_cost"] for f in folds])
        brier_raw = np.array([f["variants"][variant]["test_brier_raw"] for f in folds]); brier_cal = np.array([f["variants"][variant]["test_brier_calibrated"] for f in folds])
        ece_raw = np.array([f["variants"][variant]["test_ece_raw"] for f in folds]); ece_cal = np.array([f["variants"][variant]["test_ece_calibrated"] for f in folds])
        summary[variant] = {"mean_test_pr_auc": round(float(vals.mean()), 6), "std_test_pr_auc": round(float(vals.std(ddof=1)), 6),
                            "mean_test_cost": round(float(costs.mean()), 2), "std_test_cost": round(float(costs.std(ddof=1)), 2),
                            "mean_brier_raw": round(float(brier_raw.mean()), 6), "mean_brier_calibrated": round(float(brier_cal.mean()), 6),
                            "mean_ece_raw": round(float(ece_raw.mean()), 6), "mean_ece_calibrated": round(float(ece_cal.mean()), 6),
                            "test_pr_auc_by_fold": [round(float(v), 6) for v in vals]}
    drift = json.loads((REPORTS / "drift_report.json").read_text(encoding="utf-8"))
    high_full = [f["feature"] for f in drift["features"] if f["status"] == "high"]
    high_no_hour = [f for f in high_full if f not in HOUR_FEATURES]
    result = {"protocol": "chronological 70/15/15 plus same 4-fold expanding-window rolling-origin protocol as rolling_backtest.py",
              "features_full": FEATURES, "features_no_hour": NO_HOUR_FEATURES,
              "original_split": original, "rolling_folds": folds, "rolling_summary": summary,
              "drift": {"high_psi_features_full": high_full, "high_psi_features_no_hour": high_no_hour,
                        "high_count_full": len(high_full), "high_count_no_hour": len(high_no_hour)},
              "elapsed_seconds": round(time.time() - started, 1)}
    (REPORTS / "drift_ablation.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    md = ["# No-hour feature ablation and rolling calibration", "",
          "RandomForest only. Full features include hour, hour_sin and hour_cos; no-hour removes those three. Both use the same chronological split, same hyperparameters and the same 4-fold expanding-window protocol.", "",
          "## Original chronological split", "", "| Variant | Features | Test PR-AUC | Test ROC-AUC | Threshold | Test cost | Precision | Recall |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for v in ("full", "no_hour"):
        x = original[v]; md.append(f"| {v} | {x['n_features']} | {x['test_pr_auc']:.4f} | {x['test_roc_auc']:.4f} | {x['threshold']:.4f} | USD {x['test_cost']:,.2f} | {x['test_precision']:.3f} | {x['test_recall']:.3f} |")
    md += ["", "## Rolling-origin mean ± std", "", "| Variant | Mean test PR-AUC | Std | Mean test cost | Std cost | Brier raw → calibrated | ECE raw → calibrated |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for v in ("full", "no_hour"):
        s = summary[v]; md.append(f"| {v} | {s['mean_test_pr_auc']:.4f} | ±{s['std_test_pr_auc']:.4f} | USD {s['mean_test_cost']:,.2f} | ±{s['std_test_cost']:,.2f} | {s['mean_brier_raw']:.5f} → {s['mean_brier_calibrated']:.5f} | {s['mean_ece_raw']:.5f} → {s['mean_ece_calibrated']:.5f} |")
    md += ["", "## Per-fold calibration (full feature model)", "", "| Fold | Chosen | Threshold | Brier raw → calibrated | ECE raw → calibrated | Test cost |", "| ---: | --- | ---: | --- | --- | ---: |"]
    for f in folds:
        x = f["variants"]["full"]; md.append(f"| {f['fold']} | {x['calibration']} | {x['threshold']:.4f} | {x['test_brier_raw']:.5f} → {x['test_brier_calibrated']:.5f} | {x['test_ece_raw']:.5f} → {x['test_ece_calibrated']:.5f} | USD {x['test_cost']:,.2f} |")
    md += ["", "## Drift interpretation", "",
           f"High-PSI features: full = {len(high_full)} {high_full}; no-hour = {len(high_no_hour)} {high_no_hour}. Removing time-of-day features removes the largest PSI values but several PCA features still drift. See drift_report.json for PSI values.", "",
           "## Charts", "", "![Full vs no-hour ablation](charts/ablation_full_vs_nohour.png)", "", "![Rolling calibration](charts/rolling_calibration_ablation.png)"]
    (REPORTS / "DRIFT_ABLATION.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # Chart: original and rolling PR-AUC + rolling cost
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.4)); fig.patch.set_facecolor("#fffdf8")
    ax = axes[0]; style(ax); vals = [original[v]["test_pr_auc"] for v in ("full", "no_hour")]; ax.bar(["full", "no_hour"], vals, color=[BLUE, ORANGE], zorder=3); ax.set_ylim(0, 1); ax.set_title("Original test PR-AUC", loc="left", fontsize=12, fontweight="bold", color=INK)
    for i, v in enumerate(vals): ax.text(i, v + 0.02, f"{v:.3f}", ha="center")
    ax = axes[1]; style(ax); means = [summary[v]["mean_test_pr_auc"] for v in ("full", "no_hour")]; stds = [summary[v]["std_test_pr_auc"] for v in ("full", "no_hour")]; ax.bar(["full", "no_hour"], means, yerr=stds, color=[BLUE, ORANGE], capsize=4, zorder=3); ax.set_ylim(0, 1); ax.set_title("Rolling mean test PR-AUC ± std", loc="left", fontsize=12, fontweight="bold", color=INK)
    for i, (m, s) in enumerate(zip(means, stds)): ax.text(i, m + s + 0.03, f"{m:.3f}±{s:.3f}", ha="center", fontsize=8.5)
    ax = axes[2]; style(ax); costs = [summary[v]["mean_test_cost"] for v in ("full", "no_hour")]; stds = [summary[v]["std_test_cost"] for v in ("full", "no_hour")]; ax.bar(["full", "no_hour"], costs, yerr=stds, color=[BLUE, ORANGE], capsize=4, zorder=3); ax.set_title("Rolling mean test cost ± std", loc="left", fontsize=12, fontweight="bold", color=INK)
    for i, (m, s) in enumerate(zip(costs, stds)): ax.text(i, m + s + 200, f"{m:,.0f}", ha="center", fontsize=8.5)
    fig.tight_layout(); fig.savefig(CHARTS / "ablation_full_vs_nohour.png", dpi=180); plt.close(fig)

    # Chart: per-fold calibration
    folds_n = [f["fold"] for f in folds]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4)); fig.patch.set_facecolor("#fffdf8")
    for ax, key, title in [(axes[0], "brier", "Brier score"), (axes[1], "ece", "ECE")]:
        style(ax); raw = [f["variants"]["full"][f"test_{key}_raw"] for f in folds]; cal = [f["variants"]["full"][f"test_{key}_calibrated"] for f in folds]
        ax.plot(folds_n, raw, marker="o", color=BLUE, linewidth=2, label="raw")
        ax.plot(folds_n, cal, marker="o", color=ORANGE, linewidth=2, label="per-fold Platt calibration")
        ax.set_xticks(folds_n, [f"fold {i}" for i in folds_n]); ax.set_title(f"Rolling calibration · {title}", loc="left", fontsize=12, fontweight="bold", color=INK); ax.legend(frameon=False, fontsize=8.5)
    fig.tight_layout(); fig.savefig(CHARTS / "rolling_calibration_ablation.png", dpi=180); plt.close(fig)
    print("summary", json.dumps(summary, indent=2), flush=True)
    print("elapsed", result["elapsed_seconds"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
