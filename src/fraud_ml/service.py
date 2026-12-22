"""Versioned FastAPI scoring service for calibrated credit-card fraud detection."""
from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .config import MODEL_VERSION, MODELS, REPORTS, REVIEW_COST, ROOT
from .data import feature_frame
from .monitoring import MonitoringStore
from .schemas import BatchRequest, BatchResponse, FeedbackRequest, FeedbackResponse, ScoreResponse, Transaction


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


def create_app(scorer: FraudScorer | None = None, monitor: MonitoringStore | None = None) -> FastAPI:
    active_scorer = scorer
    active_monitor = monitor if monitor is not None else MonitoringStore(":memory:")

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        nonlocal active_scorer
        if active_scorer is None:
            active_scorer = FraudScorer()
        yield

    app = FastAPI(title="Fraud Detection ML", version="1.0.0", lifespan=lifespan,
                  description="Calibrated, cost-aware credit-card fraud scoring service. This is a model demo, not a real financial decision system.")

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
        return FileResponse(static_dir / "index.html")

    @app.get("/monitoring", include_in_schema=False)
    async def monitoring_page():
        return FileResponse(static_dir / "monitoring.html")

    @app.get("/")
    async def root():
        return {"name": "fraud-detection-ml", "docs": "/docs", "demo": "/demo", "health": "/health", "model_info": "/model-info",
                "score": "/score", "feedback": "/feedback", "monitoring": "/monitoring/summary"}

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
    async def score(transaction: Transaction):
        if active_scorer is None:
            raise HTTPException(503, "Model not loaded")
        record = transaction.model_dump()
        result = active_scorer.score([record])[0]
        result["prediction_id"] = active_monitor.log_prediction(record, result)
        return result

    @app.post("/batch-score", response_model=BatchResponse)
    async def batch_score(payload: BatchRequest):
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
    async def feedback(payload: FeedbackRequest):
        try:
            return active_monitor.record_label(payload.prediction_id, payload.label, payload.source)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.get("/monitoring/summary")
    async def monitoring():
        if active_scorer is None:
            raise HTTPException(503, "Model not loaded")
        return active_monitor.summary()

    @app.get("/monitoring/recent")
    async def monitoring_recent(limit: int = 20):
        if active_scorer is None:
            raise HTTPException(503, "Model not loaded")
        return {"predictions": active_monitor.recent(limit)}

    return app


default_db = os.getenv("FRAUD_MONITOR_DB") or str(ROOT / "data" / "monitoring.sqlite3")
app = create_app(monitor=MonitoringStore(default_db))
