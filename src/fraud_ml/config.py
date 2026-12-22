"""Paths and modelling constants."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.getenv("FRAUD_PROJECT_ROOT") or Path(__file__).resolve().parents[2])
RAW_DATA = ROOT / "data" / "raw" / "creditcard.csv"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
ARTIFACTS = ROOT / "artifacts"
MODEL_VERSION = "fraud_risk_v2"
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15
REVIEW_COST = 5.0
RANDOM_STATE = 42
