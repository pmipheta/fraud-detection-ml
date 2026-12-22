"""Build 12 curated real test-split cases for the web Test Lab."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from fraud_ml.config import ARTIFACTS, RAW_DATA, REPORTS, REVIEW_COST
from fraud_ml.data import add_features, load_creditcard, split_time


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    report = json.loads((REPORTS / "training_metrics.json").read_text(encoding="utf-8"))
    threshold = report["decision"]["cost_based_threshold"]
    z = np.load(ARTIFACTS / "predictions.npz")
    y = z["y_test"]; s = z["calibrated_test"]; amounts = z["amounts_test"]
    df = add_features(load_creditcard(RAW_DATA)); _, _, test = split_time(df)
    used = set()

    def choose(key, mask, pick):
        idx = np.flatnonzero(mask & ~np.isin(np.arange(len(y)), list(used)))
        if len(idx) == 0:
            idx = np.flatnonzero(mask)
        if len(idx) == 0:
            raise ValueError(f"no candidate for {key}")
        i = int(pick(idx))
        used.add(i); return i

    def first(i): return i[0]
    def last(i): return i[-1]
    def argmax_s(i): return i[np.argmax(s[i])]
    def argmin_s(i): return i[np.argmin(s[i])]
    def argmax_a(i): return i[np.argmax(amounts[i])]
    def argmin_a(i): return i[np.argmin(amounts[i])]

    specs = [
        ("high_confidence_fraud", "High-confidence fraud", "Known fraud, far above threshold.", y == 1, lambda i: i[np.argmax(s[i])]),
        ("high_value_fraud", "High-value fraud", "Known fraud with a large transaction Amount.", (y == 1) & (amounts >= 100), argmax_a),
        ("mid_risk_fraud", "Mid-risk fraud", "Known fraud with moderate probability.", (y == 1) & (s >= 0.3) & (s < 0.8), argmax_s),
        ("lower_risk_fraud", "Lower-risk fraud", "Known fraud near the lower edge of the review band.", (y == 1) & (s >= 0.3) & (s < 0.8), argmin_s),
        ("missed_fraud", "Missed fraud · false negative", "Known fraud that the frozen model approves.", (y == 1) & (s < threshold), argmax_a),
        ("missed_fraud_low", "Low-score missed fraud", "Known fraud with a very low model score.", (y == 1) & (s < threshold), argmin_s),
        ("false_positive", "False positive", "Legit transaction flagged for review.", (y == 0) & (s >= threshold), argmax_s),
        ("borderline_legit", "Borderline legit", "Legit transaction just below the threshold.", (y == 0) & (s >= 0.05) & (s < threshold), argmax_s),
        ("confident_legit", "Confident legit", "Legit transaction with near-zero probability.", (y == 0) & (s < 1e-6), argmin_s),
        ("high_amount_legit", "High-amount legit", "Legit transaction with very large Amount.", (y == 0) & (amounts >= 500), argmax_a),
        ("zero_amount_fraud", "Zero-amount fraud", "Known fraud with Amount 0.", (y == 1) & (amounts == 0), argmax_s),
        ("zero_amount_legit", "Zero-amount legit", "Legit transaction with Amount 0.", (y == 0) & (amounts == 0), argmin_s),
    ]
    cases = []
    for key, name, description, mask, pick in specs:
        i = choose(key, mask, pick); row = test.iloc[i]
        transaction = {"Time": float(row.Time), "Amount": float(row.Amount)}
        transaction.update({f"V{j}": float(row[f"V{j}"]) for j in range(1, 29)})
        prob = float(s[i]); decision = "review" if prob >= threshold else "approve"
        risk = "high" if prob >= 0.5 else "moderate" if prob >= threshold else "low"
        cases.append({"id": f"TC{len(cases) + 1:02d}", "key": key, "name": name, "description": description,
                      "actual_label": int(y[i]), "actual_label_name": "fraud" if y[i] == 1 else "legit",
                      "reference_probability": round(prob, 6), "expected_decision": decision, "expected_risk_level": risk,
                      "amount": round(float(amounts[i]), 2), "transaction": transaction})
    out = {"model_version": report.get("model_version", "fraud_risk_v2"), "threshold": threshold, "review_cost_usd": REVIEW_COST,
           "source": "ULB credit-card test split (chronological holdout)", "cases": cases}
    (ROOT / "examples" / "test_cases.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("wrote", len(cases), "cases")
    for c in cases: print(c["id"], c["name"], "label", c["actual_label_name"], "p", c["reference_probability"], "decision", c["expected_decision"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
