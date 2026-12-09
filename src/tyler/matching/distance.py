"""Temporal weights and vectorized matching distances.

The weight formulas are exact transliterations of the frozen
``src/utils.py::get_temporal_weights``; :func:`weighted_level_distance`
vectorizes ``calculate_weighted_temperature_distance`` over a stack of
candidate windows (one broadcast expression replaces the legacy
per-candidate Python loop).
"""

from __future__ import annotations

import numpy as np

from ..errors import ConfigurationError, DataError

__all__ = [
    "TEMPORAL_WEIGHTINGS",
    "temporal_weights",
    "weighted_level_distance",
    "gradient_distance",
]

TEMPORAL_WEIGHTINGS: tuple[str, ...] = ("uniform", "center", "recent", "early")


def temporal_weights(
    window_size: int,
    target_position: int,
    scheme: str = "center",
    center_weight_strength: float = 2.0,
) -> np.ndarray:
    """Within-window weights for the level term, normalized to sum 1.

    Legacy formulas (``positions = arange(W)``):

    * ``uniform``: 1
    * ``center``: exp(-strength * (positions - target_position)^2 / W)
    * ``recent``: exp(0.5 * positions)
    * ``early``: exp(-0.5 * positions)
    """
    if window_size < 1:
        raise ConfigurationError("window_size must be >= 1")
    if not 0 <= target_position < window_size:
        raise ConfigurationError(
            f"target_position {target_position} out of range for window_size {window_size}"
        )
    if center_weight_strength <= 0:
        raise ConfigurationError("center_weight_strength must be positive")

    positions = np.arange(window_size)
    if scheme == "uniform":
        weights = np.ones(window_size)
    elif scheme == "center":
        weights = np.exp(
            -center_weight_strength * (positions - target_position) ** 2 / window_size
        )
    elif scheme == "recent":
        weights = np.exp(0.5 * positions)
    elif scheme == "early":
        weights = np.exp(-0.5 * positions)
    else:
        raise ConfigurationError(
            f"Unknown temporal weighting {scheme!r}; valid: {TEMPORAL_WEIGHTINGS}"
        )
    return weights / np.sum(weights)


def weighted_level_distance(
    target: np.ndarray, candidates: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    """Temporally weighted L1 distance on raw temperatures.

    Parameters
    ----------
    target
        Target window, shape (W,).
    candidates
        Candidate windows, shape (N, W).
    weights
        Temporal weights, shape (W,), summing to 1.

    Returns
    -------
    Distances, shape (N,): ``sum_j weights[j] * |target[j] - candidates[i, j]|``.
    """
    target = np.asarray(target, dtype=np.float64)
    candidates = np.asarray(candidates, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if target.ndim != 1 or weights.ndim != 1:
        raise DataError("target and weights must be 1-D")
    if candidates.ndim != 2:
        raise DataError(f"candidates must be 2-D, got shape {candidates.shape}")
    if not target.shape[0] == candidates.shape[1] == weights.shape[0]:
        raise DataError(
            f"shape mismatch: target {target.shape}, candidates {candidates.shape}, "
            f"weights {weights.shape}"
        )
    return (np.abs(candidates - target) * weights).sum(axis=1)


def gradient_distance(
    target_coeffs: np.ndarray, candidate_coeffs: np.ndarray
) -> np.ndarray:
    """L2 distance between derivative-spline coefficient vectors.

    Parameters
    ----------
    target_coeffs
        Target gradient coefficients, shape (C,).
    candidate_coeffs
        Candidate gradient coefficients, shape (N, C).

    Returns
    -------
    Distances, shape (N,).
    """
    target_coeffs = np.asarray(target_coeffs, dtype=np.float64)
    candidate_coeffs = np.asarray(candidate_coeffs, dtype=np.float64)
    if target_coeffs.ndim != 1:
        raise DataError("target_coeffs must be 1-D")
    if candidate_coeffs.ndim != 2 or candidate_coeffs.shape[1] != target_coeffs.shape[0]:
        raise DataError(
            f"candidate_coeffs shape {candidate_coeffs.shape} does not match "
            f"target_coeffs shape {target_coeffs.shape}"
        )
    return np.linalg.norm(candidate_coeffs - target_coeffs, axis=1)
