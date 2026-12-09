"""Post-hoc split-conformal intervals for opt-in TYLER uncertainty.

This module deliberately consumes held-out calibration residuals rather than
training on the target case.  It is model-agnostic: callers fit it on a
calibration fold's ensemble median errors and apply the resulting symmetric
radius to future point predictions.  It never changes a TYLER projection.

Validity caveat: split-conformal intervals have marginal finite-sample
coverage ``>= 1 - alpha`` only when calibration and test residuals are
exchangeable. Flattening historical years and regions of one held-out model
does not make them exchangeable with future (e.g. cooling-leg) conditions,
so no coverage is *guaranteed* in the LOMO setting; empirical coverage must
be evaluated by regime, model and region.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .errors import ConfigurationError, DataError

__all__ = ["SplitConformalInterval"]


@dataclass(frozen=True, slots=True)
class SplitConformalInterval:
    """Symmetric split-conformal interval fitted from held-out errors.

    ``radius`` may be ``inf`` when the calibration set is too small for the
    requested ``alpha`` (see :meth:`fit`).
    """

    alpha: float
    radius: float
    n_calibration: int

    @classmethod
    def fit(
        cls, prediction: np.ndarray, truth: np.ndarray, *, alpha: float = 0.1
    ) -> "SplitConformalInterval":
        """Fit the finite-sample split-conformal absolute-residual radius.

        The radius is the ``k``-th smallest absolute residual with
        ``k = ceil((n + 1)(1 - alpha))``. When ``k > n`` (too few
        calibration residuals for this ``alpha``, e.g. ``n = 1``,
        ``alpha = 0.1``) the finite-sample split-conformal threshold is
        infinite: the radius is ``inf`` and a :class:`RuntimeWarning` is
        issued. (The previous behaviour clamped ``k`` to ``n`` and returned a
        finite radius without the advertised validity.)
        """
        if not 0.0 < alpha < 1.0:
            raise ConfigurationError("alpha must lie strictly between 0 and 1")
        pred = np.asarray(prediction, dtype=float).ravel()
        obs = np.asarray(truth, dtype=float).ravel()
        if pred.shape != obs.shape or pred.size == 0:
            raise DataError("prediction and truth must be equal-length non-empty arrays")
        valid = np.isfinite(pred) & np.isfinite(obs)
        if not valid.any():
            raise DataError("prediction and truth have no finite common entries")
        scores = np.sort(np.abs(obs[valid] - pred[valid]))
        n = int(scores.size)
        # ceil((n + 1)(1-alpha)) order statistic; rank n + 1 means +inf.
        rank = int(np.ceil((n + 1) * (1.0 - alpha) - 1e-12))
        if rank > n:
            warnings.warn(
                f"split-conformal: n_calibration={n} is too small for "
                f"alpha={alpha} (needs rank {rank} > n); returning an infinite "
                f"radius. At least {int(np.ceil(1.0 / alpha - 1.0 - 1e-12))} "
                "calibration residuals are required for a finite interval.",
                RuntimeWarning,
                stacklevel=2,
            )
            return cls(alpha=float(alpha), radius=float("inf"), n_calibration=n)
        return cls(alpha=float(alpha), radius=float(scores[rank - 1]), n_calibration=n)

    @classmethod
    def fit_multi(
        cls,
        prediction: np.ndarray,
        truth: np.ndarray,
        *,
        alphas: Sequence[float] = (0.1, 0.5),
    ) -> dict[float, "SplitConformalInterval"]:
        """Fit multiple split-conformal intervals across varying alpha levels."""
        return {float(a): cls.fit(prediction, truth, alpha=float(a)) for a in alphas}

    def interval(self, prediction: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return lower and upper intervals around arbitrary future predictions."""
        pred = np.asarray(prediction, dtype=float)
        if not np.isfinite(pred).all():
            raise DataError("prediction must be finite")
        return pred - self.radius, pred + self.radius

    def coverage(self, prediction: np.ndarray, truth: np.ndarray) -> float:
        """Empirical coverage (fraction of truth within prediction +- radius)."""
        pred = np.asarray(prediction, dtype=float)
        obs = np.asarray(truth, dtype=float)
        if pred.shape != obs.shape:
            raise DataError("prediction and truth must have matching shapes")
        lo, hi = self.interval(pred)
        valid = np.isfinite(pred) & np.isfinite(obs)
        if not valid.any():
            return float("nan")
        covered = (obs[valid] >= lo[valid]) & (obs[valid] <= hi[valid])
        return float(np.mean(covered))
