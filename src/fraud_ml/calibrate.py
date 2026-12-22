"""Probability calibration fitted on the validation split only."""
from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss


class PlattCalibrator:
    def fit(self, probs, y):
        z = np.log(np.clip(probs, 1e-6, 1 - 1e-6) / (1 - np.clip(probs, 1e-6, 1 - 1e-6))).reshape(-1, 1)
        self.model = LogisticRegression(C=1.0).fit(z, np.asarray(y, dtype=int))
        return self

    def predict(self, probs):
        z = np.log(np.clip(probs, 1e-6, 1 - 1e-6) / (1 - np.clip(probs, 1e-6, 1 - 1e-6))).reshape(-1, 1)
        return self.model.predict_proba(z)[:, 1]


class IsotonicCalibrator:
    def fit(self, probs, y):
        self.model = IsotonicRegression(out_of_bounds="clip").fit(np.asarray(probs, dtype=float), np.asarray(y, dtype=int))
        return self

    def predict(self, probs):
        return self.model.predict(np.asarray(probs, dtype=float))


def fit_calibrators(raw_val, y_val) -> dict:
    platt = PlattCalibrator().fit(raw_val, y_val)
    iso = IsotonicCalibrator().fit(raw_val, y_val)
    scores = {"platt": float(brier_score_loss(y_val, platt.predict(raw_val))),
              "isotonic": float(brier_score_loss(y_val, iso.predict(raw_val)))}
    isotonic_unique = len(set(np.round(iso.predict(raw_val), 8)))
    # Isotonic on very few positives creates many tied probabilities and can destroy ranking resolution.
    name = "platt" if isotonic_unique < max(50, int(0.1 * len(y_val))) else min(scores, key=scores.get)
    return {"chosen": name, "platt": platt, "isotonic": iso, "validation_brier": scores, "isotonic_unique": isotonic_unique}
