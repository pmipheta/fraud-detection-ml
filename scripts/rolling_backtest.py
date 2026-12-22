"""Expanding-window rolling-origin backtest across 4 chronological folds and all 11 models."""
from __future__ import annotations

import csv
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

from fraud_ml.config import RAW_DATA, REPORTS
from fraud_ml.data import add_features, feature_frame, load_creditcard
from fraud_ml.metrics import ranking_metrics
from fraud_ml.model_zoo import LABELS, build_models

CHARTS = REPORTS / "charts"; CHARTS.mkdir(exist_ok=True)
INK = "#14112b"; MUTED = "#625b80"; GRID = "#e4dff0"; BLUE = "#3b5bff"; ORANGE = "#ff6b35"


def make_folds(df: pd.DataFrame):
    """8 equal time blocks: fold i trains 0..2+i, validates 3+i, tests 4+i."""
    edges = np.linspace(0, len(df), 9, dtype=int)
    blocks = [df.iloc[edges[i]:edges[i + 1]].reset_index(drop=True) for i in range(8)]
    folds = []
    for i in range(4):
        train = pd.concat(blocks[:3 + i], ignore_index=True)
        val = blocks[3 + i]; test = blocks[4 + i]
        if train["Time"].max() > val["Time"].min() or val["Time"].max() > test["Time"].min():
            raise AssertionError("time ordering leaked across rolling folds")
        folds.append((train, val, test))
    return folds


def main() -> int:
    started = time.time()
    df = add_features(load_creditcard(RAW_DATA)).sort_values("Time", kind="stable").reset_index(drop=True)
    folds = make_folds(df)
    out = {"protocol": "expanding-window rolling origin; 8 equal chronological blocks; fold i trains blocks 0..2+i, validates block 3+i, tests block 4+i",
           "folds": []}
    names = list(build_models(np.array([0, 1])).keys())
    for fold_idx, (train, val, test) in enumerate(folds, 1):
        X_train, y_train = feature_frame(train), train["Class"].astype(int).to_numpy()
        X_val, y_val = feature_frame(val), val["Class"].astype(int).to_numpy()
        X_test, y_test = feature_frame(test), test["Class"].astype(int).to_numpy()
        info = {"fold": fold_idx, "train_rows": len(train), "val_rows": len(val), "test_rows": len(test),
                "train_frauds": int(y_train.sum()), "val_frauds": int(y_val.sum()), "test_frauds": int(y_test.sum()),
                "train_time_hours": [round(float(train.Time.min() / 3600), 2), round(float(train.Time.max() / 3600), 2)],
                "val_time_hours": [round(float(val.Time.min() / 3600), 2), round(float(val.Time.max() / 3600), 2)],
                "test_time_hours": [round(float(test.Time.min() / 3600), 2), round(float(test.Time.max() / 3600), 2)],
                "models": {}}
        print("fold", fold_idx, "rows", len(train), len(val), len(test), "frauds", info["train_frauds"], info["val_frauds"], info["test_frauds"], flush=True)
        models = build_models(y_train)
        for name, model in models.items():
            t = time.perf_counter(); model.fit(X_train, y_train)
            val_pred = model.predict_proba(X_val)[:, 1]; test_pred = model.predict_proba(X_test)[:, 1]
            vm = ranking_metrics(y_val, val_pred); tm = ranking_metrics(y_test, test_pred)
            info["models"][name] = {"val_pr_auc": vm["pr_auc"], "test_pr_auc": tm["pr_auc"],
                                    "val_roc_auc": vm["roc_auc"], "test_roc_auc": tm["roc_auc"],
                                    "fit_seconds": round(time.perf_counter() - t, 2)}
            print(" ", name, "val", vm["pr_auc"], "test", tm["pr_auc"], "sec", info["models"][name]["fit_seconds"], flush=True)
        out["folds"].append(info)
        out["elapsed_seconds"] = round(time.time() - started, 1)
        (REPORTS / "rolling_backtest.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    # summary mean +/- std across folds
    summary = {}
    for name in names:
        test_vals = np.array([f["models"][name]["test_pr_auc"] for f in out["folds"]])
        val_vals = np.array([f["models"][name]["val_pr_auc"] for f in out["folds"]])
        summary[name] = {"label": LABELS.get(name, name),
                         "mean_test_pr_auc": round(float(test_vals.mean()), 6), "std_test_pr_auc": round(float(test_vals.std(ddof=1)), 6),
                         "min_test_pr_auc": round(float(test_vals.min()), 6), "max_test_pr_auc": round(float(test_vals.max()), 6),
                         "mean_val_pr_auc": round(float(val_vals.mean()), 6), "std_val_pr_auc": round(float(val_vals.std(ddof=1)), 6),
                         "test_pr_auc_by_fold": [round(float(v), 6) for v in test_vals],
                         "folds_won_by_test_pr_auc": int(sum(1 for f in out["folds"] if max(f["models"], key=lambda n: f["models"][n]["test_pr_auc"]) == name))}
    ranked = sorted(summary, key=lambda n: summary[n]["mean_test_pr_auc"], reverse=True)
    out["summary_ranked_by_mean_test_pr_auc"] = ranked
    out["summary"] = summary
    rf = np.array(summary["random_forest_balanced"]["test_pr_auc_by_fold"]); lgbm = np.array(summary["lightgbm_balanced"]["test_pr_auc_by_fold"])
    out["rf_vs_lightgbm"] = {"mean_diff": round(float((rf - lgbm).mean()), 6), "rf_wins": int((rf > lgbm).sum()), "folds": len(rf),
                             "fold_diffs": [round(float(x), 6) for x in (rf - lgbm)]}
    out["elapsed_seconds"] = round(time.time() - started, 1)
    (REPORTS / "rolling_backtest.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    # CSV summary
    with (REPORTS / "rolling_backtest.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh); writer.writerow(["rank", "model", "label", "mean_test_pr_auc", "std_test_pr_auc", "min_test_pr_auc", "max_test_pr_auc", "fold1", "fold2", "fold3", "fold4"])
        for rank, name in enumerate(ranked, 1):
            s = summary[name]; writer.writerow([rank, name, s["label"], s["mean_test_pr_auc"], s["std_test_pr_auc"], s["min_test_pr_auc"], s["max_test_pr_auc"], *s["test_pr_auc_by_fold"]])

    # Markdown
    md = ["# Rolling-origin backtest", "", "Expanding-window time-series validation: 8 chronological blocks; fold i trains on blocks 0..2+i, validates on 3+i and tests on 4+i.", "",
          "| Rank | Model | Mean test PR-AUC | Std | Fold 1 | Fold 2 | Fold 3 | Fold 4 |", "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for rank, name in enumerate(ranked, 1):
        s = summary[name]; md.append(f"| {rank} | {s['label']} | **{s['mean_test_pr_auc']:.4f}** | ±{s['std_test_pr_auc']:.4f} | " + " | ".join(f"{v:.4f}" for v in s["test_pr_auc_by_fold"]) + " |")
    md += ["", f"RandomForest minus LightGBM fold differences: {out['rf_vs_lightgbm']['fold_diffs']} → mean {out['rf_vs_lightgbm']['mean_diff']:+.4f}, RF wins {out['rf_vs_lightgbm']['rf_wins']}/{out['rf_vs_lightgbm']['folds']} folds.",
           "", "Fold counts and timing are in rolling_backtest.json."]
    (REPORTS / "ROLLING_BACKTEST.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # Chart 1: mean +/- std bars
    fig, ax = plt.subplots(figsize=(9.5, 6.0)); fig.patch.set_facecolor("#fffdf8"); ax.set_facecolor("#fffdf8")
    ax.grid(color=GRID, linewidth=0.8, alpha=0.8); ax.set_axisbelow(True)
    for side in ("top", "right"): ax.spines[side].set_visible(False)
    means = [summary[n]["mean_test_pr_auc"] for n in ranked]; stds = [summary[n]["std_test_pr_auc"] for n in ranked]
    colors = [ORANGE if n == "random_forest_balanced" else BLUE for n in ranked]
    ax.barh([summary[n]["label"] for n in ranked][::-1], means[::-1], xerr=stds[::-1], color=colors[::-1], capsize=3, zorder=3)
    for i, (m, sd) in enumerate(zip(means[::-1], stds[::-1])): ax.text(m + sd + 0.02, i, f"{m:.3f} ± {sd:.3f}", va="center", fontsize=8)
    ax.set_xlim(0, 1.05); ax.set_xlabel("test PR-AUC across 4 rolling folds · mean ± std")
    ax.set_title("Rolling-origin stability · all 11 models", loc="left", fontsize=13, fontweight="bold", color=INK)
    fig.tight_layout(); fig.savefig(CHARTS / "rolling_backtest_pr_auc.png", dpi=180); plt.close(fig)

    # Chart 2: heatmap model x fold
    matrix = np.array([[summary[n]["test_pr_auc_by_fold"][i] for i in range(4)] for n in ranked])
    fig, ax = plt.subplots(figsize=(7.8, 6.2)); fig.patch.set_facecolor("#fffdf8")
    im = ax.imshow(matrix, aspect="auto", cmap="YlGnBu", vmin=0, vmax=1)
    ax.set_xticks(range(4), [f"fold {i+1}" for i in range(4)]); ax.set_yticks(range(len(ranked)), [summary[n]["label"] for n in ranked])
    for i in range(len(ranked)):
        for j in range(4): ax.text(j, i, f"{matrix[i,j]:.3f}", ha="center", va="center", fontsize=8.5, color="white" if matrix[i,j] > 0.58 else INK)
    ax.set_title("Test PR-AUC by rolling fold", loc="left", fontsize=13, fontweight="bold", color=INK)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04); fig.tight_layout(); fig.savefig(CHARTS / "rolling_backtest_heatmap.png", dpi=180); plt.close(fig)
    print("wrote rolling_backtest.json/csv, ROLLING_BACKTEST.md and two charts", flush=True)
    print("ranked", [(summary[n]["label"], summary[n]["mean_test_pr_auc"], summary[n]["std_test_pr_auc"]) for n in ranked], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
