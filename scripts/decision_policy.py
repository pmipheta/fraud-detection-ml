"""Decision policy stress test: cost sensitivity, alert capacity and bootstrap-robust thresholds."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from fraud_ml.config import ARTIFACTS, REPORTS
from fraud_ml.decision import evaluate_policy, threshold_for_alert_rate
from fraud_ml.metrics import best_cost_threshold
from fraud_ml.reliability import fast_best_cost_threshold, stratified_indices

INK = "#14112b"; MUTED = "#625b80"; GRID = "#e4dff0"; BLUE = "#3b5bff"; ORANGE = "#ff6b35"
CHARTS = REPORTS / "charts"


def style(ax):
    ax.set_facecolor("#fffdf8"); ax.grid(color=GRID, linewidth=0.8, alpha=0.8); ax.set_axisbelow(True)
    for side in ("top", "right"): ax.spines[side].set_visible(False)
    for side in ("left", "bottom"): ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8.5)


def main() -> int:
    report = json.loads((REPORTS / "training_metrics.json").read_text(encoding="utf-8"))
    p = np.load(ARTIFACTS / "predictions.npz")
    y_val = p["y_val"]; y_test = p["y_test"]; s_val = p["calibrated_val"]; s_test = p["calibrated_test"]
    a_val = p["amounts_val"]; a_test = p["amounts_test"]
    point_threshold = report["decision"]["cost_based_threshold"]

    review_costs = [1.0, 2.0, 5.0, 10.0, 25.0, 50.0]
    sensitivity = []
    for rc in review_costs:
        threshold, val_cost = best_cost_threshold(y_val, a_val, s_val, review_cost=rc)
        test = evaluate_policy(y_test, s_test, a_test, threshold, rc)
        sensitivity.append({"review_cost_usd": rc, "threshold": round(float(threshold), 6),
                            "validation_cost": val_cost["total_cost"], "validation_flagged": val_cost["flagged"], **{f"test_{k}": v for k, v in test.items() if k != "threshold"}})
    (REPORTS / "decision_cost_sensitivity.json").write_text(json.dumps(sensitivity, indent=2) + "\n", encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8)); fig.patch.set_facecolor("#fffdf8")
    ax = axes[0]; style(ax)
    ax.plot(review_costs, [x["threshold"] for x in sensitivity], marker="o", color=BLUE, linewidth=2.2)
    ax.set_xscale("log"); ax.set_xlabel("manual review cost (USD)"); ax.set_ylabel("validation-optimal threshold")
    ax.set_title("Threshold vs review cost", loc="left", fontsize=12, fontweight="bold", color=INK)
    ax = axes[1]; style(ax)
    ax.plot(review_costs, [x["test_total_cost"] for x in sensitivity], marker="o", color=ORANGE, linewidth=2.2)
    ax.set_xscale("log"); ax.set_xlabel("manual review cost (USD)"); ax.set_ylabel("test cost (USD)")
    ax.set_title("Test cost vs review cost", loc="left", fontsize=12, fontweight="bold", color=INK)
    fig.tight_layout(); fig.savefig(CHARTS / "decision_cost_sensitivity.png", dpi=180); plt.close(fig)

    capacities = [5, 10, 15, 25, 50, 100, 250, 500]
    capacity_rows = []
    for cap in capacities:
        threshold = threshold_for_alert_rate(s_val, cap)
        test = evaluate_policy(y_test, s_test, a_test, threshold, review_cost=5.0)
        capacity_rows.append({"alerts_per_10k": cap, "threshold": round(float(threshold), 6), **{f"test_{k}": v for k, v in test.items() if k != "threshold"}})
    (REPORTS / "decision_capacity.json").write_text(json.dumps(capacity_rows, indent=2) + "\n", encoding="utf-8")
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8)); fig.patch.set_facecolor("#fffdf8")
    for ax, key, color, title in [(axes[0], "test_recall", ORANGE, "Recall"), (axes[1], "test_precision", BLUE, "Precision")]:
        style(ax); ax.plot(capacities, [x[key] for x in capacity_rows], marker="o", color=color, linewidth=2.2)
        ax.set_xscale("log"); ax.set_xlabel("review capacity · alerts per 10,000 transactions"); ax.set_ylabel(title.lower())
        ax.set_title(f"{title} under review-capacity limits", loc="left", fontsize=12, fontweight="bold", color=INK)
        ax.axvline(11.0, color=MUTED, linestyle="--", linewidth=1)
    fig.tight_layout(); fig.savefig(CHARTS / "decision_review_capacity.png", dpi=180); plt.close(fig)

    rng = np.random.default_rng(77); boot_thresholds = []
    for _ in range(1000):
        idx = stratified_indices(y_val, rng)
        boot_thresholds.append(fast_best_cost_threshold(y_val[idx], a_val[idx], s_val[idx], review_cost=5.0))
    boot_thresholds = np.asarray(boot_thresholds)
    candidate = {"point_optimal": point_threshold,
                 "bootstrap_mean": float(boot_thresholds.mean()),
                 "bootstrap_median": float(np.median(boot_thresholds)),
                 "bootstrap_q75": float(np.percentile(boot_thresholds, 75)),
                 "bootstrap_upper_95": float(np.percentile(boot_thresholds, 97.5)),
                 "bootstrap_lower_95": float(np.percentile(boot_thresholds, 2.5))}
    robust_rows = []
    for name, threshold in candidate.items():
        row = {"policy": name, "threshold": round(float(threshold), 6)}
        row.update({f"test_{k}": v for k, v in evaluate_policy(y_test, s_test, a_test, threshold, review_cost=5.0).items() if k != "threshold"})
        robust_rows.append(row)
    result = {"cost_sensitivity": sensitivity, "review_capacity": capacity_rows,
              "bootstrap_threshold_summary": {"n_boot": 1000, "mean": round(float(boot_thresholds.mean()), 6),
                                               "std": round(float(boot_thresholds.std(ddof=1)), 6),
                                               "ci_low": round(float(np.percentile(boot_thresholds, 2.5)), 6),
                                               "ci_high": round(float(np.percentile(boot_thresholds, 97.5)), 6)},
              "threshold_policy_candidates": robust_rows}
    (REPORTS / "decision_policy.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    lines = ["# Decision policy stress test", "",
             "## Cost sensitivity", "", "| Review cost | Validation-optimal threshold | Test cost | Test recall | Test precision | Flagged |", "| ---: | ---: | ---: | ---: | ---: | ---: |"]
    for x in sensitivity:
        lines.append(f"| USD {x['review_cost_usd']:.0f} | {x['threshold']:.4f} | USD {x['test_total_cost']:,.2f} | {x['test_recall']:.3f} | {x['test_precision']:.3f} | {x['test_flagged']} |")
    lines += ["", "## Review capacity · alerts per 10,000 transactions", "", "| Capacity | Threshold | Test recall | Test precision | Actual flagged rate |", "| ---: | ---: | ---: | ---: | ---: |"]
    for x in capacity_rows:
        lines.append(f"| {x['alerts_per_10k']} | {x['threshold']:.4f} | {x['test_recall']:.3f} | {x['test_precision']:.3f} | {x['test_flagged_rate']:.4%} |")
    lines += ["", "## Bootstrap-robust threshold candidates", "", "| Policy | Threshold | Test cost | Test recall | Test precision | Flagged |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for x in robust_rows:
        lines.append(f"| {x['policy']} | {x['threshold']:.4f} | USD {x['test_total_cost']:,.2f} | {x['test_recall']:.3f} | {x['test_precision']:.3f} | {x['test_flagged']} |")
    lines += ["", f"Validation-bootstrap threshold 95% interval: **[{boot_thresholds.min():.4f}, {boot_thresholds.max():.4f}]** (2.5–97.5 percentile: {np.percentile(boot_thresholds,2.5):.4f}–{np.percentile(boot_thresholds,97.5):.4f}).",
              "", "The threshold is a policy choice, not a natural constant. Use the cost-sensitivity curve and review-capacity curve to pick it; bootstrap mean/upper candidates reduce threshold optimism at the cost of fewer alerts.", "",
              "![Cost sensitivity](charts/decision_cost_sensitivity.png)", "", "![Review capacity](charts/decision_review_capacity.png)"]
    (REPORTS / "DECISION_POLICY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"sensitivity": [(x["review_cost_usd"], x["threshold"], x["test_total_cost"], x["test_recall"]) for x in sensitivity],
                      "bootstrap": result["bootstrap_threshold_summary"],
                      "candidates": [(x["policy"], x["threshold"], x["test_total_cost"], x["test_recall"], x["test_precision"]) for x in robust_rows]}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
