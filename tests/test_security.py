"""Security, API-key, rate-limit and request-hardening tests."""
from __future__ import annotations

from fastapi.testclient import TestClient

from fraud_ml.security import RateLimiter, SecuritySettings
from fraud_ml.service import FraudScorer, create_app


def tx(): return {"Time": 1000.0, "Amount": 100.0, **{f"V{i}": 0.0 for i in range(1, 29)}}
def secured_settings(**kw): return SecuritySettings(api_key="admin-secret", demo_api_key="demo-public", **kw)


def test_api_key_roles_and_demo_key_injection():
    app = create_app(FraudScorer(), settings=secured_settings())
    with TestClient(app) as client:
        assert client.post("/score", json=tx()).status_code == 401
        demo = client.get("/demo").text
        assert "demo-public" in demo and "__FRAUD_DEMO_KEY__" not in demo
        assert client.post("/score", json=tx(), headers={"X-API-Key": "demo-public"}).status_code == 200
        admin = {"X-API-Key": "admin-secret"}
        assert client.post("/score", json=tx(), headers=admin).status_code == 200
        assert client.post("/batch-score", json={"transactions": [tx()]}, headers={"X-API-Key": "demo-public"}).status_code == 401
        assert client.post("/batch-score", json={"transactions": [tx()]}, headers=admin).status_code == 200
        assert client.get("/monitoring/summary", headers={"X-API-Key": "demo-public"}).status_code == 401
        assert client.get("/monitoring/summary", headers=admin).status_code == 200
        assert client.get("/model-info").status_code == 200


def test_feedback_requires_admin_and_bearer_is_accepted():
    app = create_app(FraudScorer(), settings=secured_settings())
    with TestClient(app) as client:
        scored = client.post("/score", json=tx(), headers={"Authorization": "Bearer admin-secret"}).json()
        assert client.post("/feedback", json={"prediction_id": scored["prediction_id"], "label": 1}, headers={"X-API-Key": "demo-public"}).status_code == 401
        assert client.post("/feedback", json={"prediction_id": scored["prediction_id"], "label": 1}, headers={"Authorization": "Bearer admin-secret"}).status_code == 200


def test_rate_limit_returns_429_with_retry_after():
    app = create_app(FraudScorer(), settings=secured_settings(rate_limit_per_minute=2))
    headers = {"X-API-Key": "admin-secret"}
    with TestClient(app) as client:
        assert client.post("/score", json=tx(), headers=headers).status_code == 200
        assert client.post("/score", json=tx(), headers=headers).status_code == 200
        blocked = client.post("/score", json=tx(), headers=headers)
        assert blocked.status_code == 429 and int(blocked.headers["Retry-After"]) >= 1


def test_request_id_security_headers_and_request_size_limit():
    app = create_app(FraudScorer(), settings=SecuritySettings(max_request_bytes=100))
    with TestClient(app) as client:
        ok = client.get("/health", headers={"X-Request-ID": "my-request-id"})
        assert ok.headers["X-Request-ID"] == "my-request-id"
        assert ok.headers["X-Content-Type-Options"] == "nosniff"
        assert ok.headers["Referrer-Policy"] == "no-referrer"
        assert client.post("/score", json=tx()).status_code == 413


def test_cors_allowlist_header_is_emitted():
    app = create_app(FraudScorer(), settings=SecuritySettings(allowed_origins=("https://example.com",)))
    with TestClient(app) as client:
        response = client.get("/health", headers={"Origin": "https://example.com"})
        assert response.headers.get("access-control-allow-origin") == "https://example.com"


def test_rate_limiter_window_resets():
    limiter = RateLimiter(limit=2, window_seconds=60)
    assert limiter.allow("ip")[0] is True and limiter.allow("ip")[0] is True
    allowed, retry = limiter.allow("ip")
    assert allowed is False and retry >= 1
    assert limiter.allow("other-ip")[0] is True


def test_security_settings_from_env(monkeypatch):
    monkeypatch.setenv("FRAUD_API_KEY", "a"); monkeypatch.setenv("FRAUD_DEMO_API_KEY", "d")
    monkeypatch.setenv("FRAUD_RATE_LIMIT_PER_MINUTE", "9"); monkeypatch.setenv("FRAUD_MAX_REQUEST_BYTES", "1234")
    monkeypatch.setenv("FRAUD_ALLOWED_ORIGINS", "https://a.test, https://b.test")
    s = SecuritySettings.from_env()
    assert s.api_key == "a" and s.demo_api_key == "d" and s.rate_limit_per_minute == 9 and s.max_request_bytes == 1234
    assert s.allowed_origins == ("https://a.test", "https://b.test")
    assert s.is_admin("a") and s.is_demo("d") and not s.is_admin("d")
