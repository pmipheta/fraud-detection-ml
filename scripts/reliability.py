"""1,000-resample bootstrap reliability report for the frozen fraud test set."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from fraud_ml.config import ARTIFACTS, REPORTS, REVIEW_COST
from fraud_ml.reliability import bootstrap_metrics, bootstrap_model_comparison, bootstrap_threshold_ci


def main() -> int:
    report = json.loads((REPORTS / "training_metrics.json").read_text(encoding="utf-8"))
    z = np.load(ARTIFACTS / "model_predictions.npz")
    p = np.load(ARTIFACTS / "predictions.npz")
    names = list(report["validation_models"]); winner = report["best_model"]
    scores_by_model = {name: z[f"test__{name}"] for name in names}
    print("bootstrap all-model PR-AUC", flush=True)
    model_ci = bootstrap_model_comparison(z["y_test"], scores_by_model, reference=winner, n_boot=1000, seed=2026)
    print("bootstrap winner metrics", flush=True)
    winner_ci = bootstrap_metrics(z["y_test"], p["calibrated_test"], report["decision"]["cost_based_threshold"],
                                   p["amounts_test"], REVIEW_COST, n_boot=1000, seed=42)
    print("bootstrap threshold selection", flush=True)
    threshold_ci = bootstrap_threshold_ci(p["y_val"], p["amounts_val"], p["calibrated_val"], report["decision"]["cost_based_threshold"],
                                           REVIEW_COST, n_boot=1000, seed=77)
    result = {"test_bootstrap": winner_ci, "model_pr_auc_bootstrap": model_ci, "threshold_bootstrap": threshold_ci,
              "notes": ["Test bootstrap is stratified by class so all resamples contain 52 frauds and 42,670 legit transactions.",
                        "Threshold CI re-optimises the cost threshold on each validation bootstrap, not on test.",
                        "Paired comparison uses the same resampled test rows for every model."]}
    (REPORTS / "bootstrap_ci.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"winner_pr_auc": winner_ci["metrics"]["pr_auc"], "threshold": threshold_ci,
                      "rf_minus_lgbm": model_ci["pairwise_vs_reference"]["lightgbm_balanced"]}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
