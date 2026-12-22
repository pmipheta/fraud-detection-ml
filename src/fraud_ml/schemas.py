"""Request and response schemas for the fraud scoring API."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Transaction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    Time: float = Field(ge=0)
    V1: float; V2: float; V3: float; V4: float; V5: float; V6: float; V7: float
    V8: float; V9: float; V10: float; V11: float; V12: float; V13: float; V14: float
    V15: float; V16: float; V17: float; V18: float; V19: float; V20: float; V21: float
    V22: float; V23: float; V24: float; V25: float; V26: float; V27: float; V28: float
    Amount: float = Field(ge=0)


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    transactions: list[Transaction] = Field(min_length=1, max_length=1000)


class ScoreResponse(BaseModel):
    fraud_probability: float = Field(ge=0, le=1)
    decision: Literal["approve", "review"]
    risk_level: Literal["low", "moderate", "high"]
    model_version: str
    threshold: float
    review_cost_usd: float
    prediction_id: int | None = None


class FeedbackRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    prediction_id: int = Field(ge=1)
    label: int = Field(ge=0, le=1)
    source: str = Field(default="analyst", min_length=1, max_length=40)


class FeedbackResponse(BaseModel):
    prediction_id: int
    label: int
    source: str
    label_at: str


class BatchResponse(BaseModel):
    predictions: list[ScoreResponse]
    count: int
    flagged: int
    flagged_rate: float
    model_version: str
