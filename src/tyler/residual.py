"""Opt-in analog-plus-residual correction, kept outside the frozen matcher.

The residual model is intentionally small and explicit: fit it only on a
calibration/training fold, then apply it to a distinct target fold.  This
keeps the analogue selection mechanism unchanged and makes leakage checks in
LOMO experiments straightforward.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .errors import ConfigurationError, DataError

__all__ = ["RidgeResidualCorrector"]


@dataclass(frozen=True, slots=True)
class RidgeResidualCorrector:
    """Ridge regression of truth-minus-analogue on supplied covariates."""

    coefficients: np.ndarray
    intercept: float
    ridge: float

    @classmethod
    def fit(
        cls,
        features: np.ndarray,
        analogue_prediction: np.ndarray,
        truth: np.ndarray,
        *,
        ridge: float = 1.0,
    ) -> "RidgeResidualCorrector":
        if ridge < 0:
            raise ConfigurationError("ridge must be non-negative")
        x = np.asarray(features, dtype=float)
        pred = np.asarray(analogue_prediction, dtype=float).ravel()
        obs = np.asarray(truth, dtype=float).ravel()
        if x.ndim != 2 or x.shape[0] != pred.size or pred.shape != obs.shape or pred.size == 0:
            raise DataError("features must be (n, p), predictions/truth equal-length and non-empty")
        if not np.isfinite(x).all() or not np.isfinite(pred).all() or not np.isfinite(obs).all():
            raise DataError("residual fit inputs must be finite")
        mean_x = x.mean(axis=0)
        centered = x - mean_x
        residual = obs - pred
        intercept = float(residual.mean())
        beta = np.linalg.solve(
            centered.T @ centered + ridge * np.eye(x.shape[1]),
            centered.T @ (residual - intercept),
        )
        # Store the intercept in the original feature coordinate.
        return cls(beta, float(intercept - mean_x @ beta), float(ridge))

    def predict(self, features: np.ndarray, analogue_prediction: np.ndarray) -> np.ndarray:
        x = np.asarray(features, dtype=float)
        pred = np.asarray(analogue_prediction, dtype=float)
        if x.ndim != 2 or x.shape[1] != self.coefficients.size or x.shape[0] != pred.size:
            raise DataError("features or analogue_prediction has incompatible shape")
        if not np.isfinite(x).all() or not np.isfinite(pred).all():
            raise DataError("residual prediction inputs must be finite")
        return pred + self.intercept + x @ self.coefficients
