"""API contract tests for the fraud scoring service."""
from __future__ import annotations

from fastapi.testclient import TestClient

from fraud_ml.service import FraudScorer, create_app


def transaction(**overrides):
    tx = {"Time": 1000.0, "Amount": 100.0, **{f"V{i}": 0.0 for i in range(1, 29)}}
    tx.update(overrides)
    return tx


def test_health_model_info_score_and_monitoring():
    app = create_app(FraudScorer())
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["status"] == "ok" and health["model_loaded"] is True
        info = client.get("/model-info").json()
        assert info["model_version"] == "fraud_lgbm_v1" and info["calibration"] == "platt"
        assert 0 < info["threshold"] < 1 and info["test_metrics"]["pr_auc"] > 0.5
        response = client.post("/score", json=transaction())
        assert response.status_code == 200
        result = response.json()
        assert 0 <= result["fraud_probability"] <= 1
        assert result["decision"] in {"approve", "review"}
        assert result["model_version"] == "fraud_lgbm_v1"
        assert result["threshold"] == info["threshold"]
        summary = client.get("/monitoring/summary").json()
        assert summary["requests"] == 1


def test_batch_score_and_input_validation():
    app = create_app(FraudScorer())
    with TestClient(app) as client:
        payload = {"transactions": [transaction(), transaction(Amount=250.0, V14=-4.0)]}
        response = client.post("/batch-score", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["count"] == 2 and len(data["predictions"]) == 2
        assert data["flagged"] == sum(p["decision"] == "review" for p in data["predictions"])
        invalid = client.post("/score", json=transaction(Amount=-1))
        assert invalid.status_code == 422
        unknown = client.post("/score", json=transaction(extra_field="nope"))
        assert unknown.status_code == 422


def test_default_app_lifespan_loads_model():
    with TestClient(create_app()) as client:
        health = client.get("/health").json()
        assert health["status"] == "ok" and health["model_loaded"] is True
