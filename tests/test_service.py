"""API contract tests for the fraud scoring service."""
from __future__ import annotations

from fastapi.testclient import TestClient

from fraud_ml.service import FraudScorer, ModelUnavailable, create_app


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
        assert info["model_version"] == "fraud_risk_v2"
        assert info["calibration"] in {"platt", "isotonic"}
        assert 0 < info["threshold"] < 1 and info["test_metrics"]["pr_auc"] > 0.5
        response = client.post("/score", json=transaction())
        assert response.status_code == 200
        result = response.json()
        assert 0 <= result["fraud_probability"] <= 1
        assert result["decision"] in {"approve", "review"}
        assert result["model_version"] == "fraud_risk_v2"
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


def test_root_docs_and_example_score_is_deterministic():
    app = create_app(FraudScorer())
    with TestClient(app) as client:
        root = client.get("/").json()
        assert root["score"] == "/score" and root["health"] == "/health"
        first = client.post("/score", json=transaction(V14=-7.5, Amount=900.0)).json()
        second = client.post("/score", json=transaction(V14=-7.5, Amount=900.0)).json()
        assert first["prediction_id"] != second["prediction_id"]
        assert {k: v for k, v in first.items() if k != "prediction_id"} == {k: v for k, v in second.items() if k != "prediction_id"}


def test_batch_limit_and_empty_batch_are_rejected():
    app = create_app(FraudScorer())
    with TestClient(app) as client:
        assert client.post("/batch-score", json={"transactions": []}).status_code == 422
        too_many = {"transactions": [transaction() for _ in range(1001)]}
        assert client.post("/batch-score", json=too_many).status_code == 422


def test_model_info_threshold_matches_artifact_report():
    import json

    from fraud_ml.config import REPORTS
    report = json.loads((REPORTS / "training_metrics.json").read_text())
    scorer = FraudScorer()
    info = scorer.info()
    assert info["model_version"] == report["model_version"]
    assert info["threshold"] == report["decision"]["cost_based_threshold"]
    assert info["test_metrics"]["pr_auc"] == report["test"]["ranking"]["pr_auc"]
    assert len(info["global_top_features"]) == 10


def test_missing_model_artifact_raises_model_unavailable(tmp_path):
    try:
        FraudScorer(model_path=tmp_path / "missing.joblib")
    except ModelUnavailable as exc:
        assert "not found" in str(exc)
    else:
        raise AssertionError("missing artifact must raise ModelUnavailable")


def test_monitoring_window_and_score_range():
    scorer = FraudScorer()
    result = scorer.score([transaction()])[0]
    assert result["model_version"] == "fraud_risk_v2"
    assert 0 <= result["fraud_probability"] <= 1
    summary = scorer.monitoring()
    assert summary["requests"] == 1 and summary["window"] == 1
    assert summary["mean_score"] == result["fraud_probability"]


def test_model_bundle_metadata_uses_winner_from_validation():
    import json

    from fraud_ml.config import REPORTS
    report = json.loads((REPORTS / "training_metrics.json").read_text())
    scorer = FraudScorer()
    assert scorer.model_name == report["best_model"] == "random_forest_balanced"
    assert len(scorer.features) == len(report["dataset"]["features"]) == 33


def test_demo_page_and_static_assets_are_served():
    app = create_app(FraudScorer())
    with TestClient(app) as client:
        demo = client.get("/demo")
        assert demo.status_code == 200 and "text/html" in demo.headers["content-type"]
        assert "Fraud Lens" in demo.text and "/score" in demo.text
        chart = client.get("/reports/charts/model_comparison.png")
        assert chart.status_code == 200 and chart.headers["content-type"].startswith("image/png")
        example = client.get("/examples/high_risk_transaction.json")
        assert example.status_code == 200 and "V1" in example.text
        root = client.get("/").json()
        assert root["demo"] == "/demo"


def test_report_includes_eleven_model_families():
    import json

    from fraud_ml.config import REPORTS
    report = json.loads((REPORTS / "training_metrics.json").read_text())
    assert len(report["validation_models"]) == 11
    assert len(report["test_models"]) == 11
    assert set(report["validation_models"]) == set(report["test_models"])
    assert "extra_trees_balanced" in report["validation_models"]
    assert "lda" in report["validation_models"]


def test_test_lab_page_and_cases_are_served():
    app = create_app(FraudScorer())
    with TestClient(app) as client:
        page = client.get("/test-lab")
        assert page.status_code == 200 and "text/html" in page.headers["content-type"]
        assert "Twelve real holdouts." in page.text and "/examples/test_cases.json" in page.text
        cases = client.get("/examples/test_cases.json").json()["cases"]
        assert len(cases) == 12 and sum(c["actual_label"] for c in cases) == 7
        assert all("transaction" in c and "expected_decision" in c for c in cases)
