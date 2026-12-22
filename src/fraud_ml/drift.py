"""Population stability index for monitoring drift."""
from __future__ import annotations

import numpy as np
import pandas as pd


def population_stability_index(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]
    if len(ref) == 0 or len(cur) == 0:
        return 0.0
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        return 0.0
    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)
    ref_pct = np.clip(ref_counts / max(1, ref_counts.sum()), 1e-6, None)
    cur_pct = np.clip(cur_counts / max(1, cur_counts.sum()), 1e-6, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def psi_report(reference: pd.DataFrame, current: pd.DataFrame, bins: int = 10) -> dict:
    rows = []
    for feature in reference.columns:
        psi = population_stability_index(reference[feature].to_numpy(), current[feature].to_numpy(), bins=bins)
        rows.append({"feature": str(feature), "psi": round(float(psi), 5),
                     "status": "high" if psi >= 0.25 else "moderate" if psi >= 0.1 else "stable"})
    rows.sort(key=lambda row: row["psi"], reverse=True)
    return {"method": "PSI · reference quantile bins", "thresholds": {"moderate": 0.1, "high": 0.25}, "features": rows}
