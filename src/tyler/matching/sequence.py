"""Sequence-aware candidate selection over per-year match sets (TYLER v2).

The v1.0 emulator picks each year's donor (scenario, year) independently
(per-year argmin / per-year sampling), which is what drives the M2
temporal-consistency costs: free year jumps and scenario switches between
consecutive input years. This module adds a dynamic-programming
alternative (``EmulatorConfig.sequence_matching = "dp"``): given the
per-year top-``M`` candidate sets of one donor model, choose the path
``(c_1, ..., c_T)`` minimizing

    sum_t  d_t(c_t)  +  sum_t  trans(c_{t-1}, c_t)

where ``d_t`` is the ordinary matching distance of
:func:`tyler.matching.matcher.match_window` and the transition cost
between consecutive years is::

    trans(a, b) = switch_penalty                        if scenario(a) != scenario(b)
                = jump_penalty * |year(b) - year(a) - 1| otherwise

i.e. a fixed price per (model, scenario)-curve switch (the donor model is
fixed within a path — matching is per model) and a per-year price for
non-consecutive donor years within the same scenario curve; a perfectly
coherent segment (same scenario, ``year_t+1 = year_t + 1``) is free. With
both penalties 0 the optimal path is exactly the per-year argmin
(:func:`viterbi_path` then reproduces independent matching, ties
included — candidates arrive sorted by ``(distance, scenario, year)`` and
the DP keeps the first minimizer, like ``MatchSet.best``).

Ensemble variant: :func:`sample_paths` draws whole paths from the Gibbs
distribution ``P(path) ∝ exp(-total_cost / tau)`` via forward filtering /
backward sampling in log space — the sequence analogue of the per-year
softmax member draws (``tau -> 0`` concentrates on the Viterbi path).
Costs are *not* rescaled per year: like the per-year sampler, ``tau``
measures distance units (degC-ish).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from ..errors import ConfigurationError, DataError
from .matcher import Candidate, MatchSet

__all__ = ["SequenceProblem", "viterbi_path", "sample_paths", "select_path"]

SEQUENCE_MATCHING_MODES: tuple[str, ...] = ("independent", "dp")


class SequenceProblem:
    """Vectorized view of per-year candidate sets for the sequence DP.

    Built once per (trajectory, donor model); both the deterministic
    Viterbi solve and every sampled member reuse it.
    """

    __slots__ = ("match_sets", "distances", "scenario_codes", "years", "n_steps")

    def __init__(self, match_sets: Sequence[MatchSet]) -> None:
        if not match_sets:
            raise DataError("SequenceProblem requires at least one match set")
        self.match_sets = tuple(match_sets)
        self.n_steps = len(self.match_sets)
        scenario_of: dict[str, int] = {}
        self.distances: list[np.ndarray] = []
        self.scenario_codes: list[np.ndarray] = []
        self.years: list[np.ndarray] = []
        for ms in self.match_sets:
            cands = ms.candidates
            self.distances.append(
                np.fromiter((c.distance for c in cands), np.float64, count=len(cands))
            )
            codes = np.empty(len(cands), dtype=np.int64)
            for i, c in enumerate(cands):
                codes[i] = scenario_of.setdefault(c.scenario, len(scenario_of))
            self.scenario_codes.append(codes)
            self.years.append(
                np.fromiter((c.year for c in cands), np.int64, count=len(cands))
            )

    def transition(
        self, t: int, switch_penalty: float, jump_penalty: float
    ) -> np.ndarray:
        """Transition-cost matrix from step ``t - 1`` to ``t``, shape (M_prev, M_t)."""
        if not 1 <= t < self.n_steps:
            raise DataError(f"transition index {t} out of range")
        same = self.scenario_codes[t - 1][:, None] == self.scenario_codes[t][None, :]
        jump = np.abs(
            self.years[t][None, :] - self.years[t - 1][:, None] - 1
        ).astype(np.float64)
        return np.where(same, jump_penalty * jump, float(switch_penalty))

    def candidates_for(self, path: np.ndarray) -> list[Candidate]:
        """Materialize a path of per-step candidate indices."""
        return [
            self.match_sets[t].candidates[int(i)] for t, i in enumerate(path)
        ]


def _check_penalties(switch_penalty: float, jump_penalty: float) -> None:
    if switch_penalty < 0 or jump_penalty < 0:
        raise ConfigurationError("sequence penalties must be non-negative")


def viterbi_path(
    problem: SequenceProblem,
    *,
    switch_penalty: float,
    jump_penalty: float,
) -> np.ndarray:
    """Minimum-total-cost path, one candidate index per step (int64, (T,)).

    Deterministic: among cost ties the smallest candidate index wins at
    every step (``np.argmin`` first-minimum semantics over candidate sets
    already sorted by ``(distance, scenario, year)``), so zero penalties
    reproduce independent per-year ``best()`` selection exactly.
    """
    _check_penalties(switch_penalty, jump_penalty)
    total = problem.distances[0].copy()
    backptr: list[np.ndarray] = []
    for t in range(1, problem.n_steps):
        step = total[:, None] + problem.transition(t, switch_penalty, jump_penalty)
        best_prev = np.argmin(step, axis=0)
        backptr.append(best_prev)
        total = step[best_prev, np.arange(step.shape[1])] + problem.distances[t]
    path = np.empty(problem.n_steps, dtype=np.int64)
    path[-1] = int(np.argmin(total))
    for t in range(problem.n_steps - 2, -1, -1):
        path[t] = backptr[t][path[t + 1]]
    return path


def _logsumexp(a: np.ndarray, axis: int) -> np.ndarray:
    m = np.max(a, axis=axis, keepdims=True)
    out = m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True))
    return np.squeeze(out, axis=axis)


def _sample_categorical_log(
    log_weights: np.ndarray, rng: np.random.Generator
) -> int:
    """Draw one index from unnormalized log weights."""
    p = np.exp(log_weights - np.max(log_weights))
    p /= p.sum()
    return int(rng.choice(p.size, p=p))


def sample_paths(
    problem: SequenceProblem,
    n_paths: int,
    rngs: Sequence[np.random.Generator],
    *,
    switch_penalty: float,
    jump_penalty: float,
    temperature: float,
) -> np.ndarray:
    """Sample ``n_paths`` paths from the Gibbs path distribution, (n, T).

    Forward filtering / backward sampling on ``exp(-cost / temperature)``
    (log domain). ``rngs`` supplies one independent generator per path —
    the emulator hands each ensemble member its own spawned stream, so
    member ``i`` is byte-stable regardless of ``n_paths``. The forward
    pass is shared by all paths.
    """
    _check_penalties(switch_penalty, jump_penalty)
    if temperature <= 0:
        raise ConfigurationError("temperature must be positive")
    if n_paths < 1:
        raise ConfigurationError("n_paths must be >= 1")
    if len(rngs) != n_paths:
        raise ConfigurationError("rngs must supply one generator per path")
    tau = float(temperature)

    # Forward pass: log_alpha[t][j] = log sum over paths ending in j at t.
    log_alpha: list[np.ndarray] = [-problem.distances[0] / tau]
    transitions: list[np.ndarray] = []
    for t in range(1, problem.n_steps):
        trans = problem.transition(t, switch_penalty, jump_penalty)
        transitions.append(trans)
        log_alpha.append(
            -problem.distances[t] / tau
            + _logsumexp(log_alpha[t - 1][:, None] - trans / tau, axis=0)
        )

    out = np.empty((n_paths, problem.n_steps), dtype=np.int64)
    for p, rng in enumerate(rngs):
        j = _sample_categorical_log(log_alpha[-1], rng)
        out[p, -1] = j
        for t in range(problem.n_steps - 2, -1, -1):
            j = _sample_categorical_log(
                log_alpha[t] - transitions[t][:, out[p, t + 1]] / tau, rng
            )
            out[p, t] = j
    return out


def select_path(
    match_sets: Sequence[MatchSet],
    *,
    switch_penalty: float,
    jump_penalty: float,
) -> list[Candidate]:
    """Convenience one-shot: Viterbi path as a list of Candidates."""
    problem = SequenceProblem(match_sets)
    path = viterbi_path(
        problem, switch_penalty=switch_penalty, jump_penalty=jump_penalty
    )
    return problem.candidates_for(path)
