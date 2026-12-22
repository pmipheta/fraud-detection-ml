"""Versioned FastAPI scoring service for calibrated credit-card fraud detection."""
from __future__ import annotations

import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .config import MODEL_VERSION, MODELS, REPORTS, REVIEW_COST, ROOT
from .data import feature_frame
from .monitoring import MonitoringStore, create_monitoring_store
from .schemas import BatchRequest, BatchResponse, FeedbackRequest, FeedbackResponse, ScoreResponse, Transaction
from .security import RateLimiter, SecuritySettings

logger = logging.getLogger("fraud_ml.access")


class ModelUnavailable(RuntimeError):
    pass


class FraudScorer:
    def __init__(self, model_path: str | Path | None = None, report_path: str | Path | None = None):
        self.model_path = Path(model_path or os.getenv("FRAUD_MODEL_PATH") or MODELS / f"{MODEL_VERSION}.joblib")
        self.report_path = Path(report_path or REPORTS / "training_metrics.json")
        if not self.model_path.exists():
            raise ModelUnavailable(f"model artifact not found: {self.model_path}. Run python scripts/train.py")
        bundle = joblib.load(self.model_path)
        self.model = bundle["model"]
        self.model_name = str(bundle.get("model_name", "lightgbm_balanced"))
        self.calibrator = bundle["calibrator"]
        self.threshold = float(bundle["threshold"])
        self.features = list(bundle["features"])
        self.model_version = str(bundle.get("model_version", MODEL_VERSION))
        self.review_cost = float(bundle.get("review_cost", REVIEW_COST))
        self.training_metrics = json.loads(self.report_path.read_text(encoding="utf-8")) if self.report_path.exists() else {}
        shap_path = REPORTS / "shap_top_features.json"
        self.shap_top = json.loads(shap_path.read_text(encoding="utf-8")) if shap_path.exists() else []
        self.stats = {"requests": 0, "flagged": 0, "scores": []}

    def _score_frame(self, records: list[dict[str, Any]]) -> np.ndarray:
        frame = feature_frame(__import__("pandas").DataFrame(records))
        raw = np.asarray(self.model.predict_proba(frame)[:, 1], dtype=float)
        calibrated = np.clip(np.asarray(self.calibrator.predict(raw), dtype=float), 0.0, 1.0)
        return calibrated

    def score(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        probs = self._score_frame(records)
        predictions = []
        for prob in probs:
            if prob >= 0.5:
                risk = "high"
            elif prob >= self.threshold:
                risk = "moderate"
            else:
                risk = "low"
            predictions.append({"fraud_probability": round(float(prob), 6), "decision": "review" if prob >= self.threshold else "approve",
                                "risk_level": risk, "model_version": self.model_version, "threshold": self.threshold,
                                "review_cost_usd": self.review_cost})
            self.stats["requests"] += 1
            self.stats["flagged"] += int(prob >= self.threshold)
            self.stats["scores"].append(float(prob))
            if len(self.stats["scores"]) > 2000:
                self.stats["scores"] = self.stats["scores"][-2000:]
        return predictions

    def info(self) -> dict[str, Any]:
        metrics = self.training_metrics.get("test", {})
        return {"model_version": self.model_version, "model_type": self.model_name + " + " + str(self.training_metrics.get("calibration", {}).get("chosen", "platt")) + " calibration",
                "features": self.features, "threshold": self.threshold, "review_cost_usd": self.review_cost,
                "calibration": self.training_metrics.get("calibration", {}).get("chosen"),
                "test_metrics": {"pr_auc": metrics.get("ranking", {}).get("pr_auc"), "roc_auc": metrics.get("ranking", {}).get("roc_auc"),
                                 **{k: metrics.get("at_cost_threshold", {}).get(k) for k in ("precision", "recall", "f1", "fpr")}},
                "cost": metrics.get("cost"), "global_top_features": self.shap_top.get("top_features", [])[:10],
                "artifact": str(self.model_path.name), "review_cost_assumption": "Missed fraud loses transaction Amount; every flagged transaction costs a $5 manual review."}

    def monitoring(self) -> dict[str, Any]:
        scores = self.stats["scores"]
        return {"requests": self.stats["requests"], "flagged": self.stats["flagged"],
                "flagged_rate": round(self.stats["flagged"] / max(1, self.stats["requests"]), 5),
                "mean_score": round(float(np.mean(scores)), 6) if scores else None,
                "p95_score": round(float(np.percentile(scores, 95)), 6) if scores else None,
                "window": len(scores)}


def create_app(scorer: FraudScorer | None = None, monitor: MonitoringStore | None = None,
               settings: SecuritySettings | None = None) -> FastAPI:
    active_scorer = scorer
    active_monitor = monitor if monitor is not None else MonitoringStore(":memory:")
    settings = settings or SecuritySettings()
    limiter = RateLimiter(settings.rate_limit_per_minute)

    def client_ip(request: Request) -> str:
        forwarded = request.headers.get("x-forwarded-for") or request.headers.get("x-real-ip")
        if forwarded:
            return forwarded.split(",")[0].strip()
        return request.client.host if request.client else "unknown"

    def presented_key(request: Request) -> str | None:
        key = request.headers.get("x-api-key")
        if key:
            return key.strip()
        auth = request.headers.get("authorization", "")
        if auth.lower().startswith("bearer "):
            return auth[7:].strip()
        return None

    def guard(request: Request, admin: bool = False) -> None:
        if settings.auth_enabled:
            key = presented_key(request)
            allowed_key = settings.is_admin(key) or (not admin and settings.is_demo(key))
            if not allowed_key:
                raise HTTPException(401, "Invalid or missing API key", headers={"WWW-Authenticate": "ApiKey"})
        allowed, retry_after = limiter.allow(client_ip(request))
        if not allowed:
            raise HTTPException(429, "Rate limit exceeded", headers={"Retry-After": str(retry_after)})

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        nonlocal active_scorer
        if active_scorer is None:
            active_scorer = FraudScorer()
        yield

    app = FastAPI(title="Fraud Detection ML", version="1.0.0", lifespan=lifespan,
                  description="Calibrated, cost-aware credit-card fraud scoring service. This is a model demo, not a real financial decision system.")
    if settings.allowed_origins:
        app.add_middleware(CORSMiddleware, allow_origins=list(settings.allowed_origins), allow_credentials=False,
                           allow_methods=["GET", "POST", "OPTIONS"], allow_headers=["Content-Type", "X-API-Key", "Authorization", "X-Request-ID"])

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        started = time.perf_counter()
        length = request.headers.get("content-length")
        if settings.max_request_bytes and length and length.isdigit() and int(length) > settings.max_request_bytes:
            response = JSONResponse(status_code=413, content={"detail": "Request body too large"})
        else:
            response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        logger.info(json.dumps({"event": "request", "request_id": request_id, "method": request.method, "path": request.url.path,
                                "status": response.status_code, "duration_ms": round((time.perf_counter() - started) * 1000, 1)},
                               separators=(",", ":")))
        return response

    static_dir = Path(__file__).resolve().parent / "static"
    if static_dir.exists():
        app.mount("/static", StaticFiles(directory=static_dir), name="static")
    reports_dir = REPORTS
    if reports_dir.exists():
        app.mount("/reports", StaticFiles(directory=reports_dir), name="reports")
    examples_dir = REPORTS.parent / "examples"
    if examples_dir.exists():
        app.mount("/examples", StaticFiles(directory=examples_dir), name="examples")

    @app.get("/demo", include_in_schema=False)
    async def demo():
        html = (static_dir / "index.html").read_text(encoding="utf-8")
        html = html.replace("__FRAUD_DEMO_KEY__", settings.demo_api_key or "")
        return HTMLResponse(html, headers={"Cache-Control": "no-store"})

    @app.get("/test-lab", include_in_schema=False)
    async def test_lab():
        html = (static_dir / "test_lab.html").read_text(encoding="utf-8")
        html = html.replace("__FRAUD_DEMO_KEY__", settings.demo_api_key or "")
        return HTMLResponse(html, headers={"Cache-Control": "no-store"})

    @app.get("/monitoring", include_in_schema=False)
    async def monitoring_page():
        return FileResponse(static_dir / "monitoring.html")

    @app.get("/")
    async def root():
        return {"name": "fraud-detection-ml", "docs": "/docs", "demo": "/demo", "health": "/health", "model_info": "/model-info",
                "score": "/score", "feedback": "/feedback", "monitoring": "/monitoring", "auth": "api_key" if settings.auth_enabled else "disabled"}

    @app.get("/health")
    async def health():
        return {"status": "ok" if active_scorer else "starting", "model_loaded": active_scorer is not None,
                "model_version": active_scorer.model_version if active_scorer else None}

    @app.get("/model-info")
    async def model_info():
        if active_scorer is None:
            raise HTTPException(503, "Model not loaded")
        return active_scorer.info()

    @app.post("/score", response_model=ScoreResponse)
    async def score(transaction: Transaction, request: Request):
        guard(request, admin=False)
        if active_scorer is None:
            raise HTTPException(503, "Model not loaded")
        record = transaction.model_dump()
        result = active_scorer.score([record])[0]
        result["prediction_id"] = active_monitor.log_prediction(record, result)
        return result

    @app.post("/batch-score", response_model=BatchResponse)
    async def batch_score(payload: BatchRequest, request: Request):
        guard(request, admin=True)
        if active_scorer is None:
            raise HTTPException(503, "Model not loaded")
        records = [item.model_dump() for item in payload.transactions]
        predictions = active_scorer.score(records)
        for record, prediction in zip(records, predictions, strict=True):
            prediction["prediction_id"] = active_monitor.log_prediction(record, prediction)
        flagged = sum(p["decision"] == "review" for p in predictions)
        return {"predictions": predictions, "count": len(predictions), "flagged": flagged,
                "flagged_rate": round(flagged / len(predictions), 5), "model_version": active_scorer.model_version}

    @app.post("/feedback", response_model=FeedbackResponse)
    async def feedback(payload: FeedbackRequest, request: Request):
        guard(request, admin=True)
        try:
            return active_monitor.record_label(payload.prediction_id, payload.label, payload.source)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.get("/monitoring/summary")
    async def monitoring(request: Request):
        guard(request, admin=True)
        if active_scorer is None:
            raise HTTPException(503, "Model not loaded")
        return active_monitor.summary()

    @app.get("/monitoring/recent")
    async def monitoring_recent(request: Request, limit: int = 20):
        guard(request, admin=True)
        if active_scorer is None:
            raise HTTPException(503, "Model not loaded")
        return {"predictions": active_monitor.recent(limit)}

    return app


default_db = os.getenv("FRAUD_DATABASE_URL") or os.getenv("FRAUD_MONITOR_DB") or str(ROOT / "data" / "monitoring.sqlite3")
app = create_app(monitor=create_monitoring_store(default_db), settings=SecuritySettings.from_env())
