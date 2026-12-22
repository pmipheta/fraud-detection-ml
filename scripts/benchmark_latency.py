"""Measure calibrated scoring latency for the committed model."""
from __future__ import annotations

import json
import time

import numpy as np

from fraud_ml.config import RAW_DATA, REPORTS
from fraud_ml.data import add_features, load_creditcard, split_time
from fraud_ml.service import FraudScorer


def transaction(row):
    d = {"Time": float(row.Time), "Amount": float(row.Amount)}
    d.update({f"V{i}": float(row[f"V{i}"]) for i in range(1, 29)})
    return d


def main() -> int:
    df = add_features(load_creditcard(RAW_DATA))
    _, _, test = split_time(df)
    scorer = FraudScorer()
    latencies = []
    for i in np.linspace(0, len(test) - 1, 100, dtype=int):
        t = time.perf_counter(); scorer.score([transaction(test.iloc[i])]); latencies.append((time.perf_counter() - t) * 1000)
    batch = [transaction(test.iloc[i]) for i in np.linspace(0, len(test) - 1, 1000, dtype=int)]
    t = time.perf_counter(); scorer.score(batch); batch_ms = (time.perf_counter() - t) * 1000
    report = {"model_version": scorer.model_version, "model_name": scorer.model_name, "single_request_n": 100,
              "p50_ms": round(float(np.percentile(latencies, 50)), 2), "p95_ms": round(float(np.percentile(latencies, 95)), 2),
              "mean_ms": round(float(np.mean(latencies)), 2), "batch_1000_total_ms": round(batch_ms, 1),
              "batch_1000_per_row_ms": round(batch_ms / 1000, 3)}
    REPORTS.joinpath("latency_benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2)); return 0


if __name__ == "__main__":
    raise SystemExit(main())
