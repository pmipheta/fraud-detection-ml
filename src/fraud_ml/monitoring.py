"""Persistent SQLite monitoring store with delayed fraud labels."""
from __future__ import annotations

import json
import os
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np


class MonitoringStore:
    def __init__(self, path: str | Path = ":memory:"):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock, self._conn:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("""
                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    threshold REAL NOT NULL,
                    fraud_probability REAL NOT NULL,
                    decision TEXT NOT NULL,
                    risk_level TEXT NOT NULL,
                    amount REAL NOT NULL,
                    transaction_json TEXT NOT NULL,
                    label INTEGER,
                    label_source TEXT,
                    label_at TEXT
                )
            """)
            self._conn.execute("CREATE INDEX IF NOT EXISTS idx_predictions_created ON predictions(created_at)")

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def log_prediction(self, transaction: dict[str, Any], result: dict[str, Any]) -> int:
        now = datetime.now(UTC).isoformat()
        with self._lock, self._conn:
            cur = self._conn.execute(
                """INSERT INTO predictions(created_at, model_version, threshold, fraud_probability, decision, risk_level,
                                           amount, transaction_json) VALUES(?,?,?,?,?,?,?,?)""",
                (now, result["model_version"], float(result["threshold"]), float(result["fraud_probability"]),
                 result["decision"], result["risk_level"], float(transaction["Amount"]), json.dumps(transaction, separators=(",", ":"))),
            )
            return int(cur.lastrowid)

    def record_label(self, prediction_id: int, label: int, source: str = "analyst") -> dict[str, Any]:
        if label not in (0, 1):
            raise ValueError("label must be 0 or 1")
        now = datetime.now(UTC).isoformat()
        with self._lock, self._conn:
            cur = self._conn.execute("UPDATE predictions SET label=?, label_source=?, label_at=? WHERE id=?",
                                     (int(label), source, now, int(prediction_id)))
            if cur.rowcount == 0:
                raise KeyError(f"prediction {prediction_id} not found")
        return {"prediction_id": int(prediction_id), "label": int(label), "source": source, "label_at": now}

    def _row_to_dict(self, row: sqlite3.Row, include_transaction: bool = False) -> dict[str, Any]:
        out = {"prediction_id": row["id"], "created_at": row["created_at"], "model_version": row["model_version"],
               "threshold": row["threshold"], "fraud_probability": row["fraud_probability"], "decision": row["decision"],
               "risk_level": row["risk_level"], "amount": row["amount"], "label": row["label"],
               "label_source": row["label_source"], "label_at": row["label_at"]}
        if include_transaction:
            out["transaction"] = json.loads(row["transaction_json"])
        return out

    def get_prediction(self, prediction_id: int, include_transaction: bool = False) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM predictions WHERE id=?", (int(prediction_id),)).fetchone()
        return None if row is None else self._row_to_dict(row, include_transaction)

    def recent(self, limit: int = 20) -> list[dict[str, Any]]:
        limit = max(1, min(int(limit), 200))
        with self._lock:
            rows = self._conn.execute("SELECT * FROM predictions ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [self._row_to_dict(row) for row in rows]

    def summary(self) -> dict[str, Any]:
        with self._lock:
            rows = self._conn.execute("SELECT fraud_probability, decision, label FROM predictions ORDER BY id").fetchall()
        n = len(rows)
        if n == 0:
            return {"requests": 0, "flagged": 0, "flagged_rate": 0.0, "mean_score": None, "p95_score": None, "window": 0,
                    "labeled": 0, "labeled_rate": 0.0, "observed_fraud_rate": None, "mean_predicted_labeled": None,
                    "calibration_gap": None, "labeled_precision": None, "labeled_recall": None, "labeled_brier": None}
        scores = np.array([float(r["fraud_probability"]) for r in rows])
        decisions = [r["decision"] for r in rows]
        flagged = sum(d == "review" for d in decisions)
        recent = scores[-2000:]
        labeled = [(float(r["fraud_probability"]), str(r["decision"]), int(r["label"])) for r in rows if r["label"] is not None]
        out = {"requests": n, "flagged": flagged, "flagged_rate": round(flagged / n, 5),
               "mean_score": round(float(np.mean(recent)), 6), "p95_score": round(float(np.percentile(recent, 95)), 6),
               "window": len(recent), "labeled": len(labeled), "labeled_rate": round(len(labeled) / n, 5)}
        if not labeled:
            out.update({"observed_fraud_rate": None, "mean_predicted_labeled": None, "calibration_gap": None,
                        "labeled_precision": None, "labeled_recall": None, "labeled_brier": None})
            return out
        y = np.array([x[2] for x in labeled]); pred = np.array([x[0] for x in labeled]); flag = np.array([x[1] == "review" for x in labeled])
        tp = int(np.sum(flag & (y == 1))); fp = int(np.sum(flag & (y == 0))); fn = int(np.sum(~flag & (y == 1)))
        out.update({"observed_fraud_rate": round(float(y.mean()), 6), "mean_predicted_labeled": round(float(pred.mean()), 6),
                    "calibration_gap": round(float(pred.mean() - y.mean()), 6),
                    "labeled_precision": round(tp / (tp + fp), 6) if tp + fp else None,
                    "labeled_recall": round(tp / (tp + fn), 6) if tp + fn else None,
                    "labeled_brier": round(float(np.mean((pred - y) ** 2)), 6)})
        return out


def create_monitoring_store(target: str | Path | None = None):
    """Choose Postgres for FRAUD_DATABASE_URL, otherwise SQLite."""
    value = str(target or os.getenv("FRAUD_DATABASE_URL") or os.getenv("FRAUD_MONITOR_DB") or ":memory:")
    if value.startswith(("postgres://", "postgresql://")):
        from .monitoring_pg import PostgresMonitoringStore
        return PostgresMonitoringStore(value)
    return MonitoringStore(value)
