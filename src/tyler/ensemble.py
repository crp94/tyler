"""Candidate sampling for probabilistic (top-k ensemble) emulation.

This module turns per-candidate temperature distances (as produced by the
matcher) into sampling weights and ensemble-member index draws. It operates
on plain arrays so it stays fully decoupled from the matching layer, and it
owns the deterministic per-member RNG spawning used across experiments.

Conventions
-----------
* ``softmax`` weights are ``w_i ∝ exp(-(d_i - d_min) / tau)`` with
  ``tau = temperature``. Subtracting ``d_min`` makes the exponent
  non-positive, so ``exp`` can never overflow. As ``tau -> 0`` the weights
  converge to the pure argmin (candidates tied at ``d_min`` split the mass
  evenly); in practice the off-minimum weights underflow *exactly* to 0.
* ``+inf`` distances mark infeasible candidates and receive zero weight
  under both kernels. ``NaN`` and ``-inf`` are rejected.
* All randomness flows through an explicit :class:`numpy.random.Generator`;
  nothing here touches NumPy's global RNG state.
"""

from __future__ import annotations

import numpy as np

from .errors import ConfigurationError

__all__ = [
    "candidate_weights",
    "effective_sample_size",
    "sample_indices",
    "solve_adaptive_temperature",
    "spawn_rngs",
]

_KERNELS = ("softmax", "uniform")


def _validated_distances(distances: np.ndarray) -> np.ndarray:
    d = np.asarray(distances, dtype=float)
    if d.ndim != 1 or d.size == 0:
        raise ValueError("distances must be a non-empty 1-D array")
    if np.isnan(d).any() or (d == -np.inf).any():
        raise ValueError("distances must not contain NaN or -inf")
    if not np.isfinite(d).any():
        raise ValueError("at least one distance must be finite")
    return d


def effective_sample_size(weights: np.ndarray) -> float:
    """Effective sample size (ESS) of a probability vector: 1 / sum(w_i^2)."""
    w = np.asarray(weights, dtype=float)
    denom = float(np.sum(w ** 2))
    return 1.0 / denom if denom > 0 else 0.0


def solve_adaptive_temperature(
    distances: np.ndarray,
    target_ess: float,
    *,
    tau_bounds: tuple[float, float] = (1e-4, 5.0),
    tol: float = 1e-3,
    max_iter: int = 50,
) -> float:
    """Find softmax temperature tau such that ESS(tau) matches target_ess.

    Monotonic in tau:
    * tau -> 0: ESS -> number of candidates tied at min distance.
    * tau -> inf: ESS -> number of finite candidates (uniform).
    """
    if not (np.isfinite(target_ess) and target_ess > 1.0):
        raise ConfigurationError("target_ess must be a finite number > 1.0")
    d = _validated_distances(distances)
    finite_mask = np.isfinite(d)
    k_finite = int(finite_mask.sum())
    if k_finite <= 1:
        return tau_bounds[0]

    d_min = d[finite_mask].min()
    n_min = int(np.sum(d[finite_mask] == d_min))
    if target_ess <= n_min:
        return tau_bounds[0]
    if target_ess >= k_finite:
        return tau_bounds[1]

    lo, hi = float(tau_bounds[0]), float(tau_bounds[1])

    def ess_for_tau(tau: float) -> float:
        with np.errstate(over="ignore"):
            z = (d - d_min) / tau
        w = np.exp(-z)
        s = w.sum()
        if s == 0 or not np.isfinite(s):
            return float(n_min)
        w_norm = w / s
        return effective_sample_size(w_norm)

    ess_lo = ess_for_tau(lo)
    if ess_lo >= target_ess:
        return lo
    ess_hi = ess_for_tau(hi)
    while ess_hi < target_ess and hi < 100.0:
        hi *= 2.0
        ess_hi = ess_for_tau(hi)
    if ess_hi <= target_ess:
        return hi

    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        ess_mid = ess_for_tau(mid)
        if abs(ess_mid - target_ess) < tol:
            return mid
        if ess_mid < target_ess:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def candidate_weights(
    distances: np.ndarray,
    *,
    kernel: str = "softmax",
    temperature: float = 0.05,
    target_ess: float | None = None,
) -> np.ndarray:
    """Sampling weights over a candidate pool from its distances.

    Parameters
    ----------
    distances
        1-D array of non-negative match distances; ``+inf`` marks an
        infeasible candidate (zero weight under both kernels).
    kernel
        ``"softmax"``: ``w_i ∝ exp(-(d_i - d_min) / temperature)``;
        ``"uniform"``: equal weights over all finite-distance candidates.
    temperature
        Softmax temperature ``tau > 0``. Used when ``target_ess`` is None.
    target_ess
        If provided and ``kernel == 'softmax'``, dynamically solves for the
        temperature ``tau`` yielding this target effective sample size.

    Returns
    -------
    numpy.ndarray
        Weights with the same length as ``distances``, summing to 1.
    """
    if kernel not in _KERNELS:
        raise ConfigurationError(f"kernel must be one of {_KERNELS}, got {kernel!r}")
    d = _validated_distances(distances)
    if kernel == "uniform":
        feasible = np.isfinite(d)
        return feasible / feasible.sum()

    if target_ess is not None:
        tau = solve_adaptive_temperature(d, target_ess)
    else:
        if not (np.isfinite(temperature) and temperature > 0):
            raise ConfigurationError("temperature must be a positive finite number")
        tau = float(temperature)

    d_min = d[np.isfinite(d)].min()
    with np.errstate(over="ignore"):
        z = (d - d_min) / tau
    w = np.exp(-z)
    return w / w.sum()


def sample_indices(
    distances: np.ndarray,
    n_samples: int,
    rng: np.random.Generator,
    *,
    kernel: str = "softmax",
    temperature: float = 0.05,
    target_ess: float | None = None,
) -> np.ndarray:
    """Draw candidate indices with replacement, weighted by distance."""
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a numpy.random.Generator")
    if n_samples < 1:
        raise ConfigurationError("n_samples must be >= 1")
    w = candidate_weights(
        distances, kernel=kernel, temperature=temperature, target_ess=target_ess
    )
    return rng.choice(w.size, size=int(n_samples), replace=True, p=w)


def spawn_rngs(seed: int | np.random.Generator, n: int) -> list[np.random.Generator]:
    """Spawn ``n`` independent, order-stable child generators.

    Uses :class:`numpy.random.SeedSequence` spawning, so child streams are
    statistically independent and indexed deterministically: with an integer
    ``seed`` the call is a pure function, and ``spawn_rngs(seed, 5)[:3]``
    produces byte-identical streams to ``spawn_rngs(seed, 3)`` — member
    streams never depend on how many siblings were requested.

    Passing a :class:`~numpy.random.Generator` instead continues that
    generator's spawn tree, which is *stateful*: successive calls yield new
    (non-repeating) children.
    """
    if n < 0:
        raise ConfigurationError("n must be >= 0")
    if isinstance(seed, np.random.Generator):
        return list(seed.spawn(int(n)))
    seq = np.random.SeedSequence(int(seed))
    return [np.random.default_rng(child) for child in seq.spawn(int(n))]
