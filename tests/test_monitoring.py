"""Persistent monitoring, delayed labels and feedback API tests."""
from __future__ import annotations

from fastapi.testclient import TestClient

from fraud_ml.monitoring import MonitoringStore
from fraud_ml.service import FraudScorer, create_app


def tx(): return {"Time": 1000.0, "Amount": 100.0, **{f"V{i}": 0.0 for i in range(1, 29)}}
def result(): return {"model_version": "fraud_risk_v2", "threshold": 0.171511, "fraud_probability": 0.9, "decision": "review", "risk_level": "high"}


def test_store_persists_predictions_and_labels_across_reopen(tmp_path):
    path = tmp_path / "monitor.sqlite3"
    store = MonitoringStore(path)
    pid = store.log_prediction(tx(), result())
    assert store.summary()["requests"] == 1
    store.close()
    reopened = MonitoringStore(path)
    assert reopened.summary()["requests"] == 1 and reopened.recent()[0]["prediction_id"] == pid
    reopened.record_label(pid, 1, "chargeback")
    summary = reopened.summary()
    assert summary["labeled"] == 1 and summary["observed_fraud_rate"] == 1.0
    assert summary["labeled_recall"] == 1.0 and summary["labeled_precision"] == 1.0
    reopened.close()


def test_store_label_validation_and_missing_prediction(tmp_path):
    store = MonitoringStore(tmp_path / "m.sqlite3")
    pid = store.log_prediction(tx(), result())
    try: store.record_label(pid, 2)
    except ValueError: pass
    else: raise AssertionError("invalid label must raise ValueError")
    try: store.record_label(99999, 1)
    except KeyError: pass
    else: raise AssertionError("missing prediction must raise KeyError")
    store.close()


def test_empty_monitoring_summary_shape():
    summary = MonitoringStore(":memory:").summary()
    assert summary["requests"] == 0 and summary["labeled"] == 0 and summary["mean_score"] is None
    assert summary["flagged_rate"] == 0.0 and summary["labeled_rate"] == 0.0


def test_score_logs_prediction_and_feedback_updates_summary():
    app = create_app(FraudScorer())
    with TestClient(app) as client:
        scored = client.post("/score", json=tx()).json()
        assert scored["prediction_id"] >= 1
        assert client.get("/monitoring/summary").json()["requests"] == 1
        feedback = client.post("/feedback", json={"prediction_id": scored["prediction_id"], "label": 1, "source": "chargeback"})
        assert feedback.status_code == 200 and feedback.json()["label"] == 1
        summary = client.get("/monitoring/summary").json()
        assert summary["labeled"] == 1 and summary["observed_fraud_rate"] == 1.0
        recent = client.get("/monitoring/recent").json()["predictions"]
        assert recent[0]["prediction_id"] == scored["prediction_id"] and recent[0]["label"] == 1
        missing = client.post("/feedback", json={"prediction_id": 99999, "label": 1})
        assert missing.status_code == 404


def test_feedback_validates_label_and_extra_fields():
    app = create_app(FraudScorer())
    with TestClient(app) as client:
        scored = client.post("/score", json=tx()).json()
        assert client.post("/feedback", json={"prediction_id": scored["prediction_id"], "label": 2}).status_code == 422
        assert client.post("/feedback", json={"prediction_id": scored["prediction_id"], "label": 1, "oops": "x"}).status_code == 422


def test_batch_scores_are_each_logged():
    app = create_app(FraudScorer())
    with TestClient(app) as client:
        payload = {"transactions": [tx(), tx()]}
        data = client.post("/batch-score", json=payload).json()
        ids = [p["prediction_id"] for p in data["predictions"]]
        assert all(isinstance(i, int) and i >= 1 for i in ids) and len(set(ids)) == 2
        assert client.get("/monitoring/summary").json()["requests"] == 2


def test_monitoring_dashboard_is_served():
    app = create_app(FraudScorer())
    with TestClient(app) as client:
        page = client.get("/monitoring")
        assert page.status_code == 200 and "text/html" in page.headers["content-type"]
        assert "Operations, not just predictions." in page.text and "/monitoring/summary" in page.text
        assert client.get("/demo").status_code == 200
