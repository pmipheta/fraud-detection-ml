"""Data loading and leakage-safe chronological splits."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

PCA_FEATURES = [f"V{i}" for i in range(1, 29)]
BASE_FEATURES = PCA_FEATURES + ["Amount"]
FEATURES = BASE_FEATURES + ["amount_log1p", "hour", "hour_sin", "hour_cos"]


def load_creditcard(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    expected = {"Time", "Amount", "Class", *PCA_FEATURES}
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    if df["Class"].nunique() != 2 or not set(df["Class"].unique()).issubset({0, 1}):
        raise ValueError("Class must be binary 0/1")
    return df.sort_values("Time", kind="stable").reset_index(drop=True)


def split_time(df: pd.DataFrame, train_frac: float = 0.70, val_frac: float = 0.15):
    """Chronological split: train earliest, validation next, test latest. No shuffling."""
    if not 0 < train_frac < 1 or not 0 < val_frac < 1 or train_frac + val_frac >= 1:
        raise ValueError("invalid split fractions")
    ordered = df.sort_values("Time", kind="stable").reset_index(drop=True)
    n = len(ordered)
    cut_train = int(n * train_frac)
    cut_val = int(n * (train_frac + val_frac))
    train = ordered.iloc[:cut_train].reset_index(drop=True)
    val = ordered.iloc[cut_train:cut_val].reset_index(drop=True)
    test = ordered.iloc[cut_val:].reset_index(drop=True)
    if train["Time"].max() > val["Time"].min() or val["Time"].max() > test["Time"].min():
        raise AssertionError("time ordering leaked across splits")
    return train, val, test


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["amount_log1p"] = np.log1p(out["Amount"].clip(lower=0))
    out["hour"] = (out["Time"] // 3600) % 24
    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24.0)
    return out


def feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    return add_features(df)[FEATURES].astype(float)
