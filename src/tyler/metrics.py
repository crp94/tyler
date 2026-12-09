"""TYLER's measurement layer: the paper's metrics M1-M5.

All functions are pure (no I/O, no plotting, no global RNG) and operate on
plain NumPy arrays or tidy pandas frames.

Metric groups
-------------
M1  GMT-match fidelity          :func:`gmt_match_metrics`
M2  Temporal consistency        :func:`temporal_consistency_metrics`
M3  Deterministic skill         :func:`indicator_metrics`, :func:`skill_score`
M4  Hysteresis                  :func:`find_peak`, :func:`equal_gmt_pairs`,
                                :func:`branch_pairs`, :func:`smooth_centered`,
                                :func:`hysteresis_delta`, :func:`branch_area`,
                                :func:`path_integral_area` (legacy
                                ``loop_area``), :func:`hysteresis_agreement`,
                                **headline**: :func:`forced_hysteresis_stats`
                                (with explicit null/placebo distributions);
                                :func:`collapse_ratio` (legacy diagnostic)
M5  Probabilistic               :func:`crps_ensemble`, :func:`coverage`,
                                :func:`interval_from_members`,
                                :func:`rank_histogram` (seeded random ties),
                                :func:`spread_error_ratio`,
                                :func:`spread_error_expected`, :func:`crpss`

Global conventions
------------------
* Bias/error direction is always *method minus truth* (matched - input,
  pred - truth, member - obs).
* ``nrmse`` normalizes RMSE by the truth's interannual sample standard
  deviation (``ddof=1``) within the group.
* Scenario entropy is Shannon entropy in bits (base 2).
* Hysteresis delta is ``value(down-leg) - value(up-leg)`` at equal GMT.
  The headline area is :func:`branch_area`, ``∫ (C_down(L) - C_up(L)) dL``
  over the levels crossed on *both* legs (the common GMT support): it is
  invariant to adding a constant to the indicator and zero for a
  memoryless ``C = a T + b``. For a memoryless but *non-linear*
  ``C = f(T)`` the smoothed (map-then-smooth) Δ is **not** zero: the window
  mean of ``f(T)`` carries a Jensen term ``½ f'' Var_window(T)`` that
  differs between the faster-warming up leg and the slower-cooling down
  leg. That "memoryless floor" is estimated per series by
  :func:`memoryless_floor` / :func:`memoryless_floor_stats` (a leg-pooled
  fit ``g(T)`` pushed through the identical pipeline) and reported next
  to Δ as ``Δ - floor``. Positive area = indicator lagging GMT (down
  leg exceeding the up leg at equal GMT). The older whole-path integral
  ``-∮ C dT`` is kept as :func:`path_integral_area` (deprecated alias
  ``loop_area``) for legacy comparison only: on a non-closed path it
  includes the once-traversed tail and depends on the indicator's zero.
* Interval coverage is inclusive at both endpoints.
* Skill scores are ``1 - score/score_ref`` with the **degenerate-reference
  guard** (:data:`SKILL_EPS`, :func:`reference_is_degenerate`): ``nan``
  whenever the reference score is not meaningfully positive relative to
  the scores in play. See below.

Degenerate references
---------------------
Every skill-like metric here divides by a reference score: ``skill_score``
and ``crpss`` by the reference's MSE/CRPS, ``r2`` by the truth's total sum
of squares. When that denominator collapses towards zero — a *numerically
constant* truth series (float32 store values that agree to ~7 digits), or a
reference that reproduces the truth to rounding — the quotient explodes and
the metric stops being a statement about skill: it is a statement about
float noise. Real LOMO grids hit this (e.g. SPI cells with ``r2 = -9e9``).

Such scores are reported as ``nan``, never as a huge finite number and
never as ``±inf``: a missing value is visibly missing, whereas ``-9e9``
silently poisons any mean, median or ranking computed downstream. The test
is relative and unit-free (:func:`reference_is_degenerate`):

    reference <= SKILL_EPS * max(score, reference)

so it fires exactly when the score would exceed ``1 / SKILL_EPS`` in
magnitude. Note it cannot distinguish "the reference is degenerate" from
"the method is catastrophically worse than a healthy reference"; for LOMO
indicator cells the latter cannot occur (method and reference are both
drawn from the same bounded indicator store, so their errors are within a
few orders of magnitude of each other), and either way a score beyond 1e9
is not a physical statement. This subsumes the older exact-zero guard,
which returned ``-inf`` when only the reference was 0.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence

import numpy as np
import pandas as pd

from .errors import ConfigurationError, DataError

__all__ = [
    # guards
    "SKILL_EPS",
    "reference_is_degenerate",
    # M1
    "gmt_match_metrics",
    # M2
    "temporal_consistency_metrics",
    # M3
    "indicator_metrics",
    "skill_score",
    # M4
    "find_peak",
    "equal_gmt_pairs",
    "smooth_centered",
    "branch_pairs",
    "hysteresis_delta",
    "branch_area",
    "branch_area_from_deltas",
    "path_integral_area",
    "loop_area",
    "collapse_ratio",
    "hysteresis_agreement",
    "signed_delta_stats",
    "SIGNED_DELTA_KEYS",
    "MEMORYLESS_FLOOR_DEGREE",
    "memoryless_fit",
    "memoryless_floor",
    "memoryless_floor_stats",
    "FLOOR_DELTA_KEYS",
    "FLOOR_TOL_Z",
    "level_mean_delta_weights",
    "level_mean_delta_se",
    "FORCED_HYST_WINDOW",
    "FORCED_HYST_LEVELS",
    "FORCED_HYST_Z",
    "FORCED_HYST_KEYS",
    "FORCED_HYST_CELL_KEYS",
    "FORCED_HYST_HEADLINE",
    "forced_hysteresis_pairs",
    "forced_hysteresis_cells",
    "forced_hysteresis_summary",
    "forced_hysteresis_stats",
    # M5
    "crps_ensemble",
    "coverage",
    "interval_from_members",
    "rank_histogram",
    "randomized_ranks",
    "spread_error_ratio",
    "spread_error_expected",
    "crpss",
]


def _as_1d(x: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name} must be a non-empty 1-D array")
    return arr


# ---------------------------------------------------------------------------
# Degenerate-reference guard (shared by every skill-like metric)
# ---------------------------------------------------------------------------

#: Relative tolerance below which a skill-score / R^2 denominator counts as
#: numerically zero. A score of ``1 - s / s_ref`` is reported as ``nan``
#: once it would exceed ``1 / SKILL_EPS`` in magnitude (see the module
#: docstring): beyond that it measures float noise in a (near-)constant
#: reference, not skill.
SKILL_EPS: float = 1e-9


def reference_is_degenerate(
    score: float, reference: float, *, eps: float = SKILL_EPS
) -> bool:
    """Is ``reference`` too small to divide ``score`` by meaningfully?

    True when ``reference <= eps * max(score, reference)`` — including the
    exact ``reference == 0`` case (both when ``score`` is 0 and when it is
    not). Scores and references must be non-negative (MSE, CRPS, sums of
    squares). NaN inputs are *not* degenerate: they propagate as NaN
    through the caller's own arithmetic.
    """
    s, r = float(score), float(reference)
    if not (np.isfinite(s) and np.isfinite(r)):
        return False
    return r <= eps * max(s, r)


def _degenerate_mask(
    score: np.ndarray, reference: np.ndarray, *, eps: float = SKILL_EPS
) -> np.ndarray:
    """Vectorized :func:`reference_is_degenerate` (same semantics)."""
    s = np.asarray(score, dtype=float)
    r = np.asarray(reference, dtype=float)
    finite = np.isfinite(s) & np.isfinite(r)
    scale = np.maximum(s, r)
    with np.errstate(invalid="ignore"):
        return finite & (r <= eps * scale)


def _skill(score: float, reference: float, *, eps: float = SKILL_EPS) -> float:
    """``1 - score / reference`` with the degenerate-reference guard."""
    s, r = float(score), float(reference)
    if s < 0 or r < 0:
        raise ValueError("scores must be non-negative")
    if reference_is_degenerate(s, r, eps=eps):
        return float("nan")
    if not (np.isfinite(s) and np.isfinite(r)) or r == 0.0:
        # NaN propagates (Python float NaN / 0.0 would raise ZeroDivisionError:
        # a NaN prediction against a constant truth, e.g. a day-count that is
        # 0 in every year of a country)
        return float("nan")
    return 1.0 - s / r


# ---------------------------------------------------------------------------
# M1 — GMT-match fidelity
# ---------------------------------------------------------------------------


def gmt_match_metrics(
    input_temps: np.ndarray, matched_temps: np.ndarray
) -> dict[str, float]:
    """Fidelity of the matched GMT series to the input trajectory.

    Errors are ``matched - input``; NaNs propagate. Thresholded fractions
    use ``|error| <= threshold`` (inclusive).

    Returns
    -------
    dict
        ``n``, ``mae``, ``rmse``, ``bias``, ``max_abs_error``,
        ``frac_within_0.1``, ``frac_within_0.25``, ``frac_within_0.5``
        (thresholds in degC).
    """
    x = _as_1d(input_temps, "input_temps")
    y = _as_1d(matched_temps, "matched_temps")
    if x.shape != y.shape:
        raise ValueError("input_temps and matched_temps must have equal length")
    err = y - x
    abs_err = np.abs(err)
    return {
        "n": float(x.size),
        "mae": float(abs_err.mean()),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "bias": float(err.mean()),
        "max_abs_error": float(abs_err.max()),
        "frac_within_0.1": float(np.mean(abs_err <= 0.1)),
        "frac_within_0.25": float(np.mean(abs_err <= 0.25)),
        "frac_within_0.5": float(np.mean(abs_err <= 0.5)),
    }


# ---------------------------------------------------------------------------
# M2 — Temporal consistency of the matched sequence
# ---------------------------------------------------------------------------


def temporal_consistency_metrics(
    matched_years: np.ndarray,
    matched_scenarios: Sequence[str] | np.ndarray,
    input_temps: np.ndarray,
) -> dict[str, float]:
    """Temporal-consistency diagnostics of a matched (year, scenario) path.

    All series are aligned per input time step (assumed annual).

    Returns
    -------
    dict
        ``n_steps``; ``mean_abs_year_jump`` / ``max_abs_year_jump`` over
        consecutive steps; ``monotonicity_violation_rate`` — fraction of
        *strictly warming* input steps (``input[i+1] > input[i]``) whose
        matched year decreases (NaN when the input never warms);
        ``scenario_switches_per_decade`` — consecutive scenario changes per
        10 annual steps; ``scenario_entropy_bits`` — Shannon entropy (base
        2) of the matched-scenario distribution. Jump/switch metrics are
        NaN for single-step inputs.
    """
    years = _as_1d(matched_years, "matched_years")
    temps = _as_1d(input_temps, "input_temps")
    scen = np.asarray(matched_scenarios)
    if scen.ndim != 1 or scen.size != years.size or temps.size != years.size:
        raise ValueError(
            "matched_years, matched_scenarios and input_temps must be 1-D "
            "and equally long"
        )
    n = years.size
    dy = np.diff(years)
    warming = np.diff(temps) > 0

    if n < 2:
        mean_jump = max_jump = switch_rate = float("nan")
    else:
        mean_jump = float(np.mean(np.abs(dy)))
        max_jump = float(np.max(np.abs(dy)))
        switch_rate = float(np.mean(scen[1:] != scen[:-1]) * 10.0)

    if warming.any():
        mono_viol = float(np.mean(dy[warming] < 0))
    else:
        mono_viol = float("nan")

    _, counts = np.unique(scen, return_counts=True)
    p = counts / n
    entropy = float(-np.sum(p * np.log2(p)))

    return {
        "n_steps": float(n),
        "mean_abs_year_jump": mean_jump,
        "max_abs_year_jump": max_jump,
        "monotonicity_violation_rate": mono_viol,
        "scenario_switches_per_decade": switch_rate,
        "scenario_entropy_bits": entropy,
    }


# ---------------------------------------------------------------------------
# M3 — Deterministic indicator skill
# ---------------------------------------------------------------------------


def _pairwise_stats(pred: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    err = pred - truth
    n = err.size
    rmse = float(np.sqrt(np.mean(err**2)))
    # R^2's reference is the truth's own total sum of squares; a
    # numerically constant truth makes it degenerate (see SKILL_EPS).
    ss_err = float(np.sum(err**2))
    ss_tot = float(np.sum((truth - truth.mean()) ** 2))
    r2 = _skill(ss_err, ss_tot)

    if n < 2 or pred.std() == 0.0 or truth.std() == 0.0:
        pearson = float("nan")
    else:
        pearson = float(np.corrcoef(pred, truth)[0, 1])

    t_std = float(truth.std(ddof=1)) if n >= 2 else float("nan")
    if not np.isfinite(t_std):
        nrmse = float("nan")
    elif t_std == 0.0:
        nrmse = float("nan") if rmse == 0.0 else float("inf")
    else:
        nrmse = rmse / t_std

    return {
        "n": float(n),
        "rmse": rmse,
        "mae": float(np.mean(np.abs(err))),
        "bias": float(err.mean()),
        "r2": r2,
        "pearson_r": pearson,
        "nrmse": nrmse,
    }


def indicator_metrics(
    pred: pd.DataFrame,
    truth: pd.DataFrame,
    *,
    by: Sequence[str] = ("region", "indicator"),
    value_col: str = "value",
    on: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Per-group deterministic skill of predicted indicator series.

    ``pred`` and ``truth`` are long frames holding one row per
    (region, indicator, year) with the numeric column ``value_col``.
    Rows are aligned with an inner join on ``on`` (default: every column
    the frames share except ``value_col``, i.e. region/indicator/year);
    unmatched rows are silently dropped.

    Returns
    -------
    pandas.DataFrame
        One row per ``by`` group with columns ``n``, ``rmse``, ``mae``,
        ``bias`` (pred - truth), ``r2``, ``pearson_r`` and ``nrmse``
        (RMSE / truth interannual std, ``ddof=1``). Degenerate groups:
        a truth with zero — or merely *numerically* zero, see
        :data:`SKILL_EPS` — variance gives ``r2 = nan`` and
        ``pearson_r = nan``; ``nrmse`` keeps its ``inf`` (``nan`` when RMSE
        is also 0), since an infinity is not a fake number; single-row
        groups give ``nan`` for ``pearson_r`` and ``nrmse``.
    """
    for name, df in (("pred", pred), ("truth", truth)):
        if value_col not in df.columns:
            raise DataError(f"{name} frame has no {value_col!r} column")
    if on is None:
        truth_cols = set(truth.columns)
        on = [c for c in pred.columns if c in truth_cols and c != value_col]
    on = list(on)
    if not on:
        raise ConfigurationError("no join columns: pred and truth share no keys")
    if value_col in on:
        raise ConfigurationError("value_col must not be a join column")

    merged = pred.merge(truth, on=on, suffixes=("_pred", "_truth"))
    if merged.empty:
        raise DataError("pred and truth share no aligned rows")
    missing = [c for c in by if c not in merged.columns]
    if missing:
        raise ConfigurationError(f"grouping columns {missing} not in aligned frame")

    pv, tv = f"{value_col}_pred", f"{value_col}_truth"
    rows = []
    for keys, grp in merged.groupby(list(by), sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        stats = _pairwise_stats(
            grp[pv].to_numpy(dtype=float), grp[tv].to_numpy(dtype=float)
        )
        rows.append({**dict(zip(by, keys)), **stats})
    return pd.DataFrame(rows)


def indicator_error_decomposition(
    pred: pd.DataFrame,
    truth: pd.DataFrame,
    *,
    by: Sequence[str] = ("region", "indicator"),
    value_col: str = "value",
    on: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Signed-error diagnostics complementing :func:`indicator_metrics`.

    Near-zero mean bias can result from cancellation of large positive and
    negative errors.  The returned per-cell quantiles and sign fractions make
    that distinction explicit without changing the core skill metrics.
    """
    if on is None:
        on = [c for c in pred.columns if c in truth.columns and c != value_col]
    merged = pred.merge(truth, on=list(on), suffixes=("_pred", "_truth"))
    if merged.empty:
        raise DataError("pred and truth share no aligned rows")
    pv, tv = f"{value_col}_pred", f"{value_col}_truth"
    rows = []
    for keys, grp in merged.groupby(list(by), sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        error = grp[pv].to_numpy(dtype=float) - grp[tv].to_numpy(dtype=float)
        rows.append({
            **dict(zip(by, keys)),
            "error_p10": float(np.quantile(error, 0.10)),
            "error_p50": float(np.quantile(error, 0.50)),
            "error_p90": float(np.quantile(error, 0.90)),
            "frac_overprediction": float(np.mean(error > 0.0)),
            "frac_underprediction": float(np.mean(error < 0.0)),
        })
    return pd.DataFrame(rows)


def skill_score(mse_method: float, mse_reference: float) -> float:
    """MSE skill score ``1 - mse_method / mse_reference``.

    Positive = better than the reference; 1 = perfect. Degenerate-reference
    guard (:func:`reference_is_degenerate`): ``nan`` when ``mse_reference``
    is not meaningfully positive against ``mse_method`` — which covers both
    MSEs being 0, only the reference being 0, and a reference so small that
    the score would exceed ``1 / SKILL_EPS`` in magnitude.
    """
    return _skill(mse_method, mse_reference)


# ---------------------------------------------------------------------------
# M4 — Hysteresis (overshoot signature)
# ---------------------------------------------------------------------------


def _centered_mean(x: np.ndarray, window: int) -> np.ndarray:
    """Centered moving mean with edge shrinkage (min_periods=1 semantics)."""
    n = x.size
    half = window // 2
    csum = np.concatenate([[0.0], np.cumsum(x)])
    lo = np.maximum(np.arange(n) - half, 0)
    hi = np.minimum(np.arange(n) + half + 1, n)
    return (csum[hi] - csum[lo]) / (hi - lo)


def find_peak(gmt: np.ndarray, *, smooth_window: int = 5) -> int:
    """Robust index of the GMT peak.

    Smooths with a centered ``smooth_window``-year moving mean (shrinking
    at the edges, matching the legacy 5-year convention), then takes the
    argmax of the smoothed series. Ties and multiple peaks resolve to the
    first global maximum of the smoothed series.
    """
    g = _as_1d(gmt, "gmt")
    if not np.isfinite(g).all():
        raise ValueError("gmt must be finite")
    if smooth_window < 1 or smooth_window % 2 == 0:
        raise ConfigurationError("smooth_window must be a positive odd integer")
    return int(np.argmax(_centered_mean(g, int(smooth_window))))


def _first_crossing(segment: np.ndarray, level: float) -> float | None:
    """First fractional index where ``segment`` crosses ``level``.

    Exact touches count as crossings; strict sign changes are linearly
    interpolated. Returns None when the segment never attains the level.
    """
    d = segment - level
    parts = [np.flatnonzero(d == 0.0).astype(float)]
    step = np.flatnonzero(d[:-1] * d[1:] < 0.0)
    if step.size:
        parts.append(step + d[step] / (d[step] - d[step + 1]))
    cands = np.concatenate(parts)
    return float(cands.min()) if cands.size else None


def equal_gmt_pairs(
    gmt: np.ndarray,
    *,
    peak_index: int | None = None,
    levels: np.ndarray | int = 20,
    min_separation: int = 5,
) -> pd.DataFrame:
    """Pair up-leg and down-leg time indices at equal GMT levels.

    The trajectory is split at ``peak_index`` (default:
    :func:`find_peak`) into an up leg ``gmt[:peak+1]`` and a down leg
    ``gmt[peak:]``. For each level crossed on *both* legs the fractional
    (linearly interpolated) index of the **first** crossing on each leg is
    recorded: the first year GMT reaches the level on the way up and the
    first year it falls back through it after the peak. Levels never
    attained on a leg, and pairs closer than ``min_separation`` index
    steps (years), are dropped — near-peak pairs carry no hysteresis
    signal and are noise-dominated.

    Parameters
    ----------
    levels
        Explicit level values, or an int ``k`` for ``k`` evenly spaced
        levels strictly inside the GMT range shared by both legs.

    Returns
    -------
    pandas.DataFrame
        Columns ``level``, ``idx_up``, ``idx_down`` (floats); possibly
        empty (e.g. monotone input) but always well-formed.
    """
    g = _as_1d(gmt, "gmt")
    if g.size < 3:
        raise ValueError("gmt must have at least 3 samples")
    if min_separation < 0:
        raise ConfigurationError("min_separation must be >= 0")
    p = find_peak(g) if peak_index is None else int(peak_index)
    if not 0 <= p < g.size:
        raise ValueError("peak_index out of range")
    up, down = g[: p + 1], g[p:]

    if isinstance(levels, (int, np.integer)):
        if levels < 1:
            raise ConfigurationError("levels must be >= 1")
        lo = max(up.min(), down.min())
        hi = min(up.max(), down.max())
        lvl = np.linspace(lo, hi, int(levels) + 2)[1:-1] if hi > lo else np.empty(0)
    else:
        lvl = np.asarray(levels, dtype=float).ravel()

    rows = []
    for level in lvl:
        idx_up = _first_crossing(up, float(level))
        idx_down = _first_crossing(down, float(level))
        if idx_up is None or idx_down is None:
            continue
        idx_down += p
        if idx_down - idx_up < min_separation:
            continue
        rows.append((float(level), idx_up, idx_down))
    return pd.DataFrame(rows, columns=["level", "idx_up", "idx_down"], dtype=float)


def smooth_centered(x: np.ndarray, window: int, *, axis: int = 0) -> np.ndarray:
    """Centred ``window``-sample moving mean with edge shrinkage.

    Uses ``min_periods=1``
    semantics the window shrinks at the series edges) but is **NaN
    propagating**: an output sample is NaN whenever any input sample inside
    its window is NaN. That makes "the smoothed value is finite" equivalent
    to "every raw year it uses is finite", which is how the M4 block gates
    cells on exactly the years a pairing touches. ``window=1`` returns a
    float copy of ``x``. Works along ``axis`` of an N-D array.
    """
    w = int(window)
    if w < 1:
        raise ConfigurationError("smoothing window must be >= 1")
    arr = np.asarray(x, dtype=float)
    if w == 1:
        return arr.copy()
    arr = np.moveaxis(arr, axis, 0)
    n = arr.shape[0]
    half = w // 2
    bad = ~np.isfinite(arr)
    filled = np.where(bad, 0.0, arr)
    pad = [(1, 0)] + [(0, 0)] * (arr.ndim - 1)
    csum = np.pad(np.cumsum(filled, axis=0), pad)
    cbad = np.pad(np.cumsum(bad, axis=0), pad)
    lo = np.maximum(np.arange(n) - half, 0)
    hi = np.minimum(np.arange(n) + half + 1, n)
    count = (hi - lo).reshape((n,) + (1,) * (arr.ndim - 1)).astype(float)
    out = (csum[hi] - csum[lo]) / count
    out[(cbad[hi] - cbad[lo]) > 0] = np.nan
    return np.moveaxis(out, 0, axis)


def branch_pairs(
    gmt: np.ndarray,
    *,
    levels: np.ndarray | int = 20,
    smooth_window: int = 11,
    peak_index: int | None = None,
) -> pd.DataFrame:
    """Equal-GMT pairs on a **smoothed** GMT series (branch-signature pairing).

    Branch-signature pairing:
    smooth ``gmt`` with a centred ``smooth_window``-year mean
    (:func:`smooth_centered`), split at the smoothed peak (argmax, or
    ``peak_index``) and, per level, take the **last rising** crossing before
    the peak and the **first falling** crossing at/after it, linearly
    interpolated on contiguous segments (``s[i] <= L < s[i+1]`` rising,
    ``s[i] >= L > s[i+1]`` falling). Levels without a crossing on both legs
    are dropped.

    On ssp534 the cooling legs decline by only 0.05-0.53 degC against an
    interannual GMT sd of ~0.13 degC, so the raw first crossings of
    :func:`equal_gmt_pairs` are largely noise-determined; smoothing first
    makes the pairing a property of the forced trajectory.

    ``levels`` is an explicit array or an int ``k`` for ``k`` evenly spaced
    levels strictly inside the smoothed common support
    ``[max(min up, min down), min(max up, max down)]``.

    Returns
    -------
    pandas.DataFrame
        ``level``, ``idx_up``, ``idx_down`` (fractional indices on the
        original time axis); ``attrs`` carries ``smooth_window`` and
        ``peak_index``.
    """
    g = _as_1d(gmt, "gmt")
    if g.size < 3:
        raise ValueError("gmt must have at least 3 samples")
    if not np.isfinite(g).all():
        raise ValueError("gmt must be finite")
    s = smooth_centered(g, int(smooth_window))
    p = int(np.argmax(s)) if peak_index is None else int(peak_index)
    if not 0 <= p < g.size:
        raise ValueError("peak_index out of range")
    up, down = s[: p + 1], s[p:]
    if isinstance(levels, (int, np.integer)):
        if levels < 1:
            raise ConfigurationError("levels must be >= 1")
        lo = max(float(up.min()), float(down.min()))
        hi = min(float(up.max()), float(down.max()))
        lvl = np.linspace(lo, hi, int(levels) + 2)[1:-1] if hi > lo else np.empty(0)
    else:
        lvl = np.asarray(levels, dtype=float).ravel()
    seg = np.arange(s.size - 1)
    rows = []
    for level in lvl:
        rising = np.flatnonzero((s[:-1] <= level) & (s[1:] > level) & (seg < p))
        falling = np.flatnonzero((s[:-1] >= level) & (s[1:] < level) & (seg >= p))
        if not rising.size or not falling.size:
            continue
        i, j = int(rising[-1]), int(falling[0])
        idx_up = i + (level - s[i]) / (s[i + 1] - s[i])
        idx_down = j + (level - s[j]) / (s[j + 1] - s[j])
        rows.append((float(level), float(idx_up), float(idx_down)))
    out = pd.DataFrame(rows, columns=["level", "idx_up", "idx_down"], dtype=float)
    out.attrs["smooth_window"] = int(smooth_window)
    out.attrs["peak_index"] = p
    return out


def hysteresis_delta(
    values: np.ndarray, pairs: pd.DataFrame, *, smooth_window: int = 1
) -> pd.DataFrame:
    """Down-leg minus up-leg indicator values at equal GMT.

    ``values`` is the indicator series on the same time axis as the GMT
    used to build ``pairs`` (from :func:`equal_gmt_pairs` or
    :func:`branch_pairs`); it is linearly interpolated at the fractional
    pair indices. ``smooth_window > 1`` first smooths ``values`` with the
    same centred mean used by :func:`branch_pairs` (pass the pairs'
    ``smooth_window`` so GMT and indicator are treated alike).

    Returns
    -------
    pandas.DataFrame
        ``pairs`` plus ``value_up``, ``value_down`` and
        ``delta = value_down - value_up`` (positive when the indicator
        lags GMT, i.e. runs hotter on the cooling leg).
    """
    v = smooth_centered(_as_1d(values, "values"), int(smooth_window))
    for col in ("level", "idx_up", "idx_down"):
        if col not in pairs.columns:
            raise DataError(f"pairs frame is missing column {col!r}")
    t = np.arange(v.size, dtype=float)
    out = pairs.copy()
    out["value_up"] = np.interp(pairs["idx_up"].to_numpy(dtype=float), t, v)
    out["value_down"] = np.interp(pairs["idx_down"].to_numpy(dtype=float), t, v)
    out["delta"] = out["value_down"] - out["value_up"]
    return out


def branch_area_from_deltas(levels: np.ndarray, delta: np.ndarray) -> np.ndarray | float:
    """Trapezoid ``∫ delta dL`` over an ascending level grid (axis 0).

    ``delta`` is ``(n_levels,)`` or ``(n_levels, n_cells)``. Fewer than two
    levels give NaN (an area needs an interval). NaN deltas propagate.
    """
    lv = np.asarray(levels, dtype=float).ravel()
    d = np.asarray(delta, dtype=float)
    if d.shape[0] != lv.size:
        raise ValueError("delta's first axis must match levels")
    if lv.size < 2:
        return float("nan") if d.ndim == 1 else np.full(d.shape[1:], np.nan)
    order = np.argsort(lv, kind="stable")
    area = np.trapezoid(d[order], x=lv[order], axis=0)
    return float(area) if d.ndim == 1 else area


def branch_area(
    gmt: np.ndarray,
    values: np.ndarray,
    *,
    levels: np.ndarray | int = 101,
    smooth_window: int = 1,
    peak_index: int | None = None,
) -> float:
    """Baseline-invariant hysteresis area ``∫ (C_down(L) - C_up(L)) dL``.

    The integral runs over the **common GMT support** of the two legs (the
    levels crossed on both), using the equal-GMT pairing:

    * ``smooth_window == 1``: legacy raw first crossings
      (:func:`equal_gmt_pairs` with ``min_separation=0``);
    * ``smooth_window > 1``: :func:`branch_pairs` on the smoothed GMT, with
      the indicator smoothed identically.

    Properties (the reasons this replaces the whole-path integral as the
    headline area): adding a constant to ``values`` leaves it unchanged;
    it is exactly 0 for a memoryless affine ``C = a T + b``; for a
    memoryless non-linear ``C = f(T)`` it is 0 up to linear-interpolation
    error only with the raw pairing (``smooth_window == 1``) -- with
    smoothing it carries the Jensen "memoryless floor" quantified by
    :func:`memoryless_floor`; it does not
    include the once-traversed tail of a non-closed path. Positive = the
    indicator lags GMT (down leg higher at equal GMT). NaN when fewer than
    two levels are paired. ``peak_index`` defaults to the argmax of the
    (smoothed, if ``smooth_window > 1``) GMT series.
    """
    g = _as_1d(gmt, "gmt")
    v = _as_1d(values, "values")
    if g.shape != v.shape:
        raise ValueError("gmt and values must have equal length")
    w = int(smooth_window)
    if peak_index is None:
        # Peak of the series as paired (raw argmax for w == 1); not the
        # 5-yr-smoothed find_peak, which misplaces peaks of short series.
        peak_index = int(np.argmax(smooth_centered(g, max(w, 1))))
    if w <= 1:
        pairs = equal_gmt_pairs(g, peak_index=peak_index, levels=levels, min_separation=0)
    else:
        pairs = branch_pairs(g, levels=levels, smooth_window=w, peak_index=peak_index)
    if len(pairs) < 2:
        return float("nan")
    delta = hysteresis_delta(v, pairs, smooth_window=max(w, 1))
    return branch_area_from_deltas(
        delta["level"].to_numpy(dtype=float), delta["delta"].to_numpy(dtype=float)
    )


#: Maximum polynomial degree of the leg-pooled memoryless fit ``g(T)``
#: behind the M4 memoryless floor (see :func:`memoryless_fit`).
MEMORYLESS_FLOOR_DEGREE = 7

#: Minimum finite samples per fitted coefficient of :func:`memoryless_fit`;
#: series with fewer samples are fitted with a lower degree.
_FLOOR_MIN_PER_COEF = 4


def memoryless_fit(
    gmt: np.ndarray,
    values: np.ndarray,
    *,
    degree: int = MEMORYLESS_FLOOR_DEGREE,
    select: str = "bic",
) -> np.ndarray:
    """Leg-pooled memoryless fit ``g(T(t))`` of ``values`` against ``gmt``.

    ``values`` is ``(n_t,)`` or ``(n_t, n_cells)`` on the time axis of
    ``gmt`` (``(n_t,)``, finite). Per column, a least-squares polynomial
    in GMT (Legendre basis on GMT rescaled to ``[-1, 1]``, for
    conditioning) is fitted to **all** finite years at once -- up leg, down
    leg and anything before or after, *pooled* -- so the fit is by
    construction a function of the current year's GMT only and contains no
    memory (a single-valued ``g`` fits the leg average, not the up/down
    offset that is the hysteresis signal). The fitted values replace the
    finite entries; non-finite entries stay NaN, so the fitted series is
    gated by the M4 machinery on exactly the same years as the original.

    Degree (``select="bic"``, default): per column, the degree in
    ``1..degree`` minimising BIC ``n log(RSS/n) + (d+1) log n`` (ties to
    the lower degree). The Jensen floor is ``½ f'' ΔVar_window``, so the
    fit must follow the curvature of the series' GMT response; a fixed
    low degree under-fits sharply curved responses (a censored
    ``max(0, q)`` median: a cubic recovers ~55 % of the exact floor of
    mesmer-x-median HW on CanESM5 x ssp534, BIC 100 %), while a fixed high
    degree over-fits the weather noise of the truth (truth HW floor
    -0.09 at degree 3, -0.19 at 7, -0.45 at 9 on that fold). BIC picks a
    high degree only where the residual is not noise. ``select="fixed"``
    uses ``degree`` for every column. To avoid over-fitting short or gappy
    series the degree is capped so that every coefficient has at least
    ``_FLOOR_MIN_PER_COEF`` (4) finite samples; a column with no finite
    sample stays all-NaN.
    """
    g = _as_1d(gmt, "gmt")
    if not np.isfinite(g).all():
        raise ValueError("gmt must be finite")
    deg = int(degree)
    if deg < 0:
        raise ConfigurationError("degree must be >= 0")
    if select not in ("bic", "fixed"):
        raise ConfigurationError("select must be 'bic' or 'fixed'")
    v = np.asarray(values, dtype=np.float64)
    if v.shape[0] != g.size:
        raise ValueError("values' first axis must match gmt")
    one_d = v.ndim == 1
    v2 = v.reshape(g.size, -1)
    out = np.full(v2.shape, np.nan)
    span = float(g.max() - g.min())
    z = 2.0 * (g - g.min()) / span - 1.0 if span > 0 else np.zeros_like(g)
    basis = np.polynomial.legendre.legvander(z, deg)
    ok = np.isfinite(v2)
    if ok.all():
        groups = [(np.ones(g.size, bool), np.arange(v2.shape[1]))]
    else:
        packed = np.packbits(ok, axis=0).T
        _, first, inverse = np.unique(packed, axis=0, return_index=True, return_inverse=True)
        inverse = np.asarray(inverse).ravel()
        groups = [
            (ok[:, first[k]], np.flatnonzero(inverse == k)) for k in range(first.size)
        ]
    for rows, cols in groups:
        n_f = int(rows.sum())
        if n_f == 0:
            continue
        d_max = 0 if span == 0 else max(0, min(deg, n_f // _FLOOR_MIN_PER_COEF - 1))
        y = v2[np.ix_(rows, cols)]
        if select == "fixed" or d_max <= 1:
            x = basis[rows, : d_max + 1]
            coef, *_ = np.linalg.lstsq(x, y, rcond=None)
            out[np.ix_(rows, cols)] = x @ coef
            continue
        # relative floor on RSS: exact fits at several degrees tie -> lowest
        scale = (y - y.mean(axis=0)) ** 2
        rss_floor = 1e-12 * scale.sum(axis=0) + np.finfo(float).tiny
        best_bic = np.full(y.shape[1], np.inf)
        best = np.zeros_like(y)
        for d in range(1, d_max + 1):
            x = basis[rows, : d + 1]
            coef, *_ = np.linalg.lstsq(x, y, rcond=None)
            fit = x @ coef
            rss = ((y - fit) ** 2).sum(axis=0) + rss_floor
            bic = n_f * np.log(rss / n_f) + (d + 1) * np.log(n_f)
            better = bic < best_bic - 1e-9
            best_bic = np.where(better, bic, best_bic)
            best[:, better] = fit[:, better]
        out[np.ix_(rows, cols)] = best
    return out.reshape(v.shape) if not one_d else out[:, 0]


def level_mean_delta_weights(
    n_t: int, idx_up: np.ndarray, idx_down: np.ndarray, smooth_window: int
) -> np.ndarray:
    """Weights ``a`` with ``level-mean Δ = a @ x`` for a series ``x``.

    The M4 level-mean Δ (centred ``smooth_window`` mean with edge
    shrinkage, linear interpolation at the fractional pair indices,
    down minus up, mean over levels) is linear in the annual series; ``a``
    is that functional, built by pushing the identity through the same
    operators. Valid for series finite at every year the pairing uses.
    """
    n = int(n_t)
    w = int(smooth_window)
    eye = np.eye(n)
    sm = smooth_centered(eye, w, axis=0) if w > 1 else eye

    def _interp(idx: np.ndarray) -> np.ndarray:
        idx = np.asarray(idx, dtype=float)
        base = np.clip(np.floor(idx).astype(int), 0, n - 1)
        frac = idx - base
        nxt = np.minimum(base + 1, n - 1)
        return sm[base] * (1.0 - frac)[:, None] + sm[nxt] * frac[:, None]

    if np.size(idx_up) == 0:
        return np.zeros(n)
    return (_interp(idx_down) - _interp(idx_up)).mean(axis=0)


def level_mean_delta_se(
    values: np.ndarray, weights: np.ndarray, smooth_window: int, *, max_rho: float = 0.95
) -> np.ndarray:
    """Standard error of the level-mean Δ ``weights @ x`` (AR(1)-aware).

    ``values`` is ``(n_t,)`` or ``(n_t, n_cells)``. Per column the
    interannual noise is modelled as AR(1) with sd ``sigma`` and lag-1
    correlation ``rho``, both estimated from the high-pass residual
    ``r = x - MA_w(x)`` (``w = max(smooth_window, 11)``; NaN years
    skipped): ``sigma = sd(r) / sqrt(1 - 1/w)`` (white-noise correction of
    the high-pass variance) and ``rho`` = lag-1 autocorrelation of ``r``,
    clipped to ``[0, max_rho]`` (the high-pass filter biases it low, so
    this is conservative only for white noise; persistent noise is
    partially captured). Then ``Var = sigma² (c_0 + 2 Σ_k rho^k c_k)`` with
    ``c_k = Σ_t a_t a_{t+k}``: the exact variance of the linear
    statistic under that model, so the overlap of the ~20 smoothed,
    serially correlated levels is accounted for (an "effective number of
    levels" in closed form). GMT-driven variability of a non-linear
    response is part of the residual and hence of the noise.
    """
    v = np.asarray(values, dtype=float)
    one_d = v.ndim == 1
    v2 = v.reshape(v.shape[0], -1)
    a = np.asarray(weights, dtype=float).ravel()
    if a.size != v2.shape[0]:
        raise ValueError("weights must match the time axis of values")
    w = max(int(smooth_window), 11)
    resid = v2 - smooth_centered(v2, w, axis=0)
    ok = np.isfinite(resid)
    n = ok.sum(axis=0)
    r = np.where(ok, resid, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = r.sum(axis=0) / n
        rc = np.where(ok, r - mean, 0.0)
        var = (rc**2).sum(axis=0) / (n - 1)
        both = ok[1:] & ok[:-1]
        num = (rc[1:] * rc[:-1] * both).sum(axis=0) / np.maximum(both.sum(axis=0), 1)
        rho = np.clip(num / np.where(var > 0, var, np.nan), 0.0, float(max_rho))
    sigma2 = var / (1.0 - 1.0 / w)
    rho = np.where(np.isfinite(rho), rho, 0.0)
    ck = np.correlate(a, a, mode="full")[a.size - 1:]  # c_0, c_1, ...
    k = np.arange(ck.size)
    with np.errstate(invalid="ignore", over="ignore", under="ignore"):
        factor = ck[0] + 2.0 * (rho[None, :] ** k[1:, None] * ck[1:, None]).sum(axis=0)
    se = np.where(n >= 3, np.sqrt(np.maximum(sigma2 * factor, 0.0)), np.nan)
    return se.reshape(()) if one_d else se


#: Multiplier of :func:`level_mean_delta_se` giving the tolerance of the
#: ``within_memoryless_floor_*`` flag (~95 % two-sided under normality).
FLOOR_TOL_Z = 2.0

#: Keys of :func:`memoryless_floor_stats` (per cell; the ``branch_area_*``
#: keys only when ``levels`` is given).
FLOOR_DELTA_KEYS: tuple[str, ...] = (
    "memoryless_floor_pred",
    "memoryless_floor_truth",
    "delta_excess_pred",
    "delta_excess_truth",
    "memoryless_floor_tol_pred",
    "memoryless_floor_tol_truth",
    "within_memoryless_floor_pred",
    "within_memoryless_floor_truth",
    "excess_signed_amplitude_ratio",
    "excess_level_mean_sign_agreement",
    "excess_delta_pearson_r",
    "branch_area_floor_pred",
    "branch_area_floor_truth",
    "branch_area_excess_pred",
    "branch_area_excess_truth",
)


def memoryless_floor_stats(
    delta_pred: np.ndarray,
    floor_pred: np.ndarray,
    delta_truth: np.ndarray,
    floor_truth: np.ndarray,
    *,
    tol_pred: np.ndarray | float = 0.0,
    tol_truth: np.ndarray | float = 0.0,
    levels: np.ndarray | None = None,
    eps: float = SKILL_EPS,
) -> dict[str, np.ndarray]:
    """Memoryless-floor companions of :func:`signed_delta_stats`.

    ``delta_*`` are the equal-GMT Δ curves of a series and ``floor_*`` the
    Δ curves of its :func:`memoryless_fit` pushed through the *identical*
    pairing/smoothing (all ``(n_levels,)`` or ``(n_levels, n_cells)``).
    Per cell, over levels where all four are finite:

    * ``memoryless_floor_{pred,truth}`` -- level-mean Δ of the fit (the
      Jensen floor a memoryless series with that response would show);
    * ``delta_excess_{pred,truth}`` -- level-mean ``Δ - floor``;
    * ``within_memoryless_floor_{pred,truth}`` -- 1 when ``|mean Δ - floor|
      <= tol``, i.e. ``|delta_excess| <= tol`` (the Δ is not distinguishable
      from the memoryless response's; ``tol`` is the caller's tolerance *of
      the level-mean excess*, e.g. ``2 *`` :func:`level_mean_delta_se`),
      else 0; NaN when undefined. A Δ of the opposite sign to the floor is
      never "within" unless the excess itself is inside ``tol``;
    * ``excess_signed_amplitude_ratio``, ``excess_level_mean_sign_agreement``,
      ``excess_delta_pearson_r`` -- :func:`signed_delta_stats` of the excess
      curves ``Δ - floor`` (pred vs truth);
    * with ``levels``: ``branch_area_floor_*`` and ``branch_area_excess_*``
      (:func:`branch_area_from_deltas` of the floor and excess curves).
    """
    arrs = [np.asarray(a, dtype=float) for a in (delta_pred, floor_pred, delta_truth, floor_truth)]
    if len({a.shape for a in arrs}) != 1:
        raise ValueError("delta and floor arrays must have equal shapes")
    one_d = arrs[0].ndim == 1
    dp, fp, dt, ft = (a[:, None] if one_d else a for a in arrs)
    ok = np.isfinite(dp) & np.isfinite(fp) & np.isfinite(dt) & np.isfinite(ft)
    n = ok.sum(axis=0).astype(float)

    def _mean(a: np.ndarray) -> np.ndarray:
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(ok, a, 0.0).sum(axis=0) / n

    ep = np.where(ok, dp - fp, np.nan)
    et = np.where(ok, dt - ft, np.nan)
    mdp, mfp, mdt, mft = _mean(dp), _mean(fp), _mean(dt), _mean(ft)
    tp = np.broadcast_to(np.asarray(tol_pred, dtype=float), mdp.shape)
    tt = np.broadcast_to(np.asarray(tol_truth, dtype=float), mdt.shape)

    def _within(md, mf, tol):
        fin = np.isfinite(md) & np.isfinite(mf) & np.isfinite(tol)
        with np.errstate(invalid="ignore"):
            return np.where(fin, (np.abs(md - mf) <= tol).astype(float), np.nan)

    st = signed_delta_stats(ep, et, eps=eps)
    out = {
        "memoryless_floor_pred": mfp,
        "memoryless_floor_truth": mft,
        "delta_excess_pred": mdp - mfp,
        "delta_excess_truth": mdt - mft,
        "memoryless_floor_tol_pred": np.array(tp, dtype=float),
        "memoryless_floor_tol_truth": np.array(tt, dtype=float),
        "within_memoryless_floor_pred": _within(mdp, mfp, tp),
        "within_memoryless_floor_truth": _within(mdt, mft, tt),
        "excess_signed_amplitude_ratio": st["signed_amplitude_ratio"],
        "excess_level_mean_sign_agreement": st["level_mean_sign_agreement"],
        "excess_delta_pearson_r": st["delta_pearson_r"],
    }
    if levels is not None:
        lv = np.asarray(levels, dtype=float).ravel()
        for name, a in (("floor_pred", fp), ("floor_truth", ft),
                        ("excess_pred", ep), ("excess_truth", et)):
            out[f"branch_area_{name}"] = np.asarray(branch_area_from_deltas(lv, a), dtype=float)
    if one_d:
        out = {k: np.asarray(v).reshape(()) for k, v in out.items()}
    return out


def memoryless_floor(
    gmt: np.ndarray,
    values: np.ndarray,
    *,
    levels: np.ndarray | int = 20,
    smooth_window: int = 11,
    degree: int = MEMORYLESS_FLOOR_DEGREE,
    select: str = "bic",
    peak_index: int | None = None,
) -> dict[str, float]:
    """M4 memoryless floor of one series (map-then-smooth Jensen term).

    Fits :func:`memoryless_fit` ``g`` to ``values`` vs ``gmt``, runs the
    same pairing as :func:`branch_area` (:func:`branch_pairs` when
    ``smooth_window > 1``, raw :func:`equal_gmt_pairs` otherwise) on both
    ``values`` and ``g(T(t))`` and returns ``mean_delta`` (level-mean Δ),
    ``memoryless_floor`` (level-mean Δ of the fit), ``delta_excess`` (their
    difference), ``delta_excess_se`` (:func:`level_mean_delta_se`),
    ``within_memoryless_floor`` (``|delta_excess| <= FLOOR_TOL_Z * se``),
    ``branch_area``, ``branch_area_floor`` and ``branch_area_excess``. NaN when fewer than one (two for areas) levels
    pair.
    """
    g = _as_1d(gmt, "gmt")
    v = _as_1d(values, "values")
    if g.shape != v.shape:
        raise ValueError("gmt and values must have equal length")
    w = max(int(smooth_window), 1)
    if peak_index is None:
        peak_index = int(np.argmax(smooth_centered(g, w)))
    if w <= 1:
        pairs = equal_gmt_pairs(g, peak_index=peak_index, levels=levels, min_separation=0)
    else:
        pairs = branch_pairs(g, levels=levels, smooth_window=w, peak_index=peak_index)
    keys = ("mean_delta", "memoryless_floor", "delta_excess", "delta_excess_se",
            "within_memoryless_floor",
            "branch_area", "branch_area_floor", "branch_area_excess")
    if pairs.empty:
        return {k: float("nan") for k in keys}
    fit = memoryless_fit(g, v, degree=degree, select=select)
    d = hysteresis_delta(v, pairs, smooth_window=w)["delta"].to_numpy(float)
    f = hysteresis_delta(fit, pairs, smooth_window=w)["delta"].to_numpy(float)
    lv = pairs["level"].to_numpy(float)
    ok = np.isfinite(d) & np.isfinite(f)
    md = float(np.mean(d[ok])) if ok.any() else float("nan")
    mf = float(np.mean(f[ok])) if ok.any() else float("nan")
    if np.isfinite(v).all():
        wts = level_mean_delta_weights(
            g.size, pairs["idx_up"].to_numpy(float), pairs["idx_down"].to_numpy(float), w
        )
        se = float(level_mean_delta_se(v, wts, w))
    else:
        se = float("nan")
    a = float(branch_area_from_deltas(lv, d))
    af = float(branch_area_from_deltas(lv, f))
    return {
        "mean_delta": md,
        "memoryless_floor": mf,
        "delta_excess": md - mf,
        "delta_excess_se": se,
        "within_memoryless_floor": (
            float(abs(md - mf) <= FLOOR_TOL_Z * se) if np.isfinite(se) and np.isfinite(md - mf)
            else float("nan")
        ),
        "branch_area": a,
        "branch_area_floor": af,
        "branch_area_excess": a - af,
    }


def path_integral_area(
    gmt: np.ndarray, values: np.ndarray, *, peak_index: int | None = None
) -> float:
    """Whole-path signed integral ``-∮ C dT`` in (GMT, value) space (legacy).

    Computed by trapezoid as the down-leg integral (taken in increasing-GMT
    order) minus the up-leg integral, split at ``peak_index`` (default:
    :func:`find_peak`). **Not a hysteresis measure on non-closed paths**:
    the once-traversed tail contributes its single-leg integral, so the
    result depends on the indicator's arbitrary zero -- for
    ``T = [0, 1, 2, 1]`` the memoryless ``C = T`` gives -0.5 and
    ``C = T + 10`` gives -10.5. Use :func:`branch_area` as the headline;
    this is retained only for comparison with pre-v1.2 ``loop_area`` numbers.
    """
    g = _as_1d(gmt, "gmt")
    v = _as_1d(values, "values")
    if g.shape != v.shape:
        raise ValueError("gmt and values must have equal length")
    if g.size < 2:
        raise ValueError("need at least 2 samples")
    p = find_peak(g) if peak_index is None else int(peak_index)
    if not 0 <= p < g.size:
        raise ValueError("peak_index out of range")
    up = np.trapezoid(v[: p + 1], x=g[: p + 1])
    down = -np.trapezoid(v[p:], x=g[p:])  # reversed to increasing-GMT order
    return float(down - up)


def loop_area(
    gmt: np.ndarray, values: np.ndarray, *, peak_index: int | None = None
) -> float:
    """Deprecated alias of :func:`path_integral_area` (kept for old scripts).

    Do not use as a headline hysteresis statistic; see
    :func:`branch_area`.
    """
    return path_integral_area(gmt, values, peak_index=peak_index)


def collapse_ratio(delta_method: pd.DataFrame, delta_truth: pd.DataFrame) -> float:
    """Hysteresis-amplitude ratio ``|Δ_method| / |Δ_truth|`` (secondary).

    **Amplitude-only diagnostic with a measured noise floor; never a
    headline.** Aligns the two :func:`hysteresis_delta` frames on ``level``
    (build both from the *same* explicit levels array) and returns the
    ratio of level-mean absolute deltas. Guards: ``nan`` when there are no
    common levels or both amplitudes are 0; ``inf`` when only the truth
    amplitude is 0.

    .. warning::

       It is a ratio of mean *absolute* deltas, so any error that does not
       cancel across levels -- interpolation at the fractional pair
       indices, a matched year rounded to the nearest integer, plain
       interannual variability -- contributes positively to the numerator,
       and a correctly sized loop of the *wrong sign* scores perfectly. A
       method that is hysteresis-blind *by construction* therefore does not
       score 0: on the five ``ssp534`` LOMO folds (``lomo_main_w``, GLOBAL,
       SPEI excluded, raw pairing) the nearest-year (GMT-crossing) baseline
       scores **~0.285** (0.351 per cell) -- that is the measured floor,
       a method-specific null diagnostic, not a universal additive constant.

       Worse, on raw annual GMT it is a *noise-amplitude ratio*: a
       zero-hysteresis emulator (memoryless response + iid noise at the
       truth's interannual sd) scores ~0.97, and across methods it tracks
       the pred/truth interannual-sd ratio (ensemble "washout" is median
       variance reduction). Report it only as ``amplitude_ratio_legacy``.

       The headline hysteresis estimand is :func:`forced_hysteresis_stats`
       (smoothed-GMT pairing, memoryless-floor-corrected signed Δ,
       cross-cell slope / r / detectable-cell sign agreement, scored
       against explicit null distributions).
    """
    for name, df in (("delta_method", delta_method), ("delta_truth", delta_truth)):
        for col in ("level", "delta"):
            if col not in df.columns:
                raise DataError(f"{name} frame is missing column {col!r}")
    merged = delta_method[["level", "delta"]].merge(
        delta_truth[["level", "delta"]], on="level", suffixes=("_method", "_truth")
    )
    if merged.empty:
        return float("nan")
    num = float(np.mean(np.abs(merged["delta_method"].to_numpy(dtype=float))))
    den = float(np.mean(np.abs(merged["delta_truth"].to_numpy(dtype=float))))
    if den == 0.0:
        return float("nan") if num == 0.0 else float("inf")
    return num / den


#: Keys of :func:`signed_delta_stats` (per cell).
SIGNED_DELTA_KEYS: tuple[str, ...] = (
    "n_levels",
    "mean_abs_delta_pred",
    "mean_abs_delta_truth",
    "mean_delta_pred",
    "mean_delta_truth",
    "collapse_ratio",
    "signed_amplitude_ratio",
    "level_mean_sign_agreement",
    "delta_sign_agreement",
    "delta_pearson_r",
    "branch_gap_rmse",
    "delta_bias",
)


def signed_delta_stats(
    delta_pred: np.ndarray, delta_truth: np.ndarray, *, eps: float = SKILL_EPS
) -> dict[str, np.ndarray]:
    """Vectorized signed + amplitude statistics of equal-GMT delta curves.

    ``delta_pred`` / ``delta_truth`` are ``(n_levels,)`` or
    ``(n_levels, n_cells)`` arrays on a shared level grid. Per cell, only
    levels where both deltas are finite enter. Returns arrays of shape
    ``(n_cells,)`` (or 0-d for 1-D input) keyed by :data:`SIGNED_DELTA_KEYS`:

    * ``signed_amplitude_ratio`` -- ``mean Δpred / mean Δtruth``; NaN when
      the truth mean is degenerate (``|mean Δtruth| <= eps * max(|mean
      Δpred|, rms Δtruth)``, which includes exact 0 and heavy cancellation
      to rounding). Ratios of signed means are unstable when true positive
      and negative deltas cancel -- filter on signal strength upstream.
    * ``level_mean_sign_agreement`` -- 1 when ``sign(mean Δpred) ==
      sign(mean Δtruth)``, 0 when opposite, NaN when either mean is exactly
      0 (a zero delta is *not* agreement).
    * ``delta_sign_agreement`` -- per-level sign agreement averaged over
      levels where *both* deltas are non-zero (zeros excluded; NaN when no
      such level).
    * ``delta_pearson_r`` -- Pearson r of Δ over levels (NaN for < 2 levels
      or zero variance).
    * ``branch_gap_rmse`` -- RMS of ``Δpred - Δtruth`` over levels;
      ``delta_bias`` -- its mean.
    * ``collapse_ratio`` -- the amplitude-only secondary diagnostic (see
      :func:`collapse_ratio`).
    """
    dp = np.asarray(delta_pred, dtype=float)
    dt = np.asarray(delta_truth, dtype=float)
    if dp.shape != dt.shape:
        raise ValueError("delta_pred and delta_truth must have equal shapes")
    one_d = dp.ndim == 1
    if one_d:
        dp, dt = dp[:, None], dt[:, None]
    ok = np.isfinite(dp) & np.isfinite(dt)
    n = ok.sum(axis=0).astype(float)
    p = np.where(ok, dp, 0.0)
    t = np.where(ok, dt, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mp = p.sum(axis=0) / n
        mt = t.sum(axis=0) / n
        map_ = np.abs(p).sum(axis=0) / n
        mat = np.abs(t).sum(axis=0) / n
        coll = np.full(n.shape, np.nan)
        pos = mat > 0
        coll[pos] = map_[pos] / mat[pos]
        coll[(mat == 0) & (map_ > 0)] = np.inf

        rms_t = np.sqrt((t**2).sum(axis=0) / n)
        scale = np.maximum(np.abs(mp), rms_t)
        ratio = np.full(n.shape, np.nan)
        good = np.isfinite(mt) & (np.abs(mt) > eps * scale) & (mt != 0)
        ratio[good] = mp[good] / mt[good]

        smp, smt = np.sign(mp), np.sign(mt)
        lm_sign = np.where(
            np.isfinite(mp) & np.isfinite(mt) & (smp != 0) & (smt != 0),
            (smp == smt).astype(float),
            np.nan,
        )

        nz = ok & (dp != 0.0) & (dt != 0.0)
        n_nz = nz.sum(axis=0)
        agree = (nz & (np.sign(p) == np.sign(t))).sum(axis=0)
        sign = np.where(n_nz > 0, agree / np.maximum(n_nz, 1), np.nan)

        pc = np.where(ok, p - mp, 0.0)
        tc = np.where(ok, t - mt, 0.0)
        den = np.sqrt((pc**2).sum(axis=0) * (tc**2).sum(axis=0))
        corr = np.full(n.shape, np.nan)
        cv = (den > 0) & (n >= 2)
        corr[cv] = (pc * tc).sum(axis=0)[cv] / den[cv]

        err = np.where(ok, dp - dt, 0.0)
        gap = np.sqrt((err**2).sum(axis=0) / n)
        bias = err.sum(axis=0) / n
    out = {
        "n_levels": n,
        "mean_abs_delta_pred": map_,
        "mean_abs_delta_truth": mat,
        "mean_delta_pred": mp,
        "mean_delta_truth": mt,
        "collapse_ratio": coll,
        "signed_amplitude_ratio": ratio,
        "level_mean_sign_agreement": lm_sign,
        "delta_sign_agreement": sign,
        "delta_pearson_r": corr,
        "branch_gap_rmse": gap,
        "delta_bias": bias,
    }
    if one_d:
        out = {k: v.reshape(()) for k, v in out.items()}
    return out


def hysteresis_agreement(
    delta_method: pd.DataFrame, delta_truth: pd.DataFrame
) -> dict[str, float]:
    """Signed agreement of two equal-GMT hysteresis curves (headline M4).

    ``collapse_ratio`` measures amplitude only. These signed statistics do
    not accumulate noise the way an absolute amplitude does and tell a real
    loop from a wrong-signed or purely noisy one. Aligned on shared
    ``level`` values; see :func:`signed_delta_stats` for definitions and
    guards. Keys: ``n_levels``, ``sign_agreement`` (per-level, zeros
    excluded), ``level_mean_sign_agreement``, ``delta_pearson_r``,
    ``branch_gap_rmse``, ``delta_rmse`` (legacy alias of
    ``branch_gap_rmse``), ``delta_bias``, ``signed_amplitude_ratio``.
    """
    for name, df in (("delta_method", delta_method), ("delta_truth", delta_truth)):
        if not {"level", "delta"}.issubset(df.columns):
            raise DataError(f"{name} frame must contain 'level' and 'delta'")
    keys = (
        "n_levels", "sign_agreement", "level_mean_sign_agreement",
        "delta_pearson_r", "branch_gap_rmse", "delta_rmse", "delta_bias",
        "signed_amplitude_ratio",
    )
    merged = delta_method[["level", "delta"]].merge(
        delta_truth[["level", "delta"]], on="level", suffixes=("_method", "_truth")
    ).dropna()
    if merged.empty:
        return {key: float("nan") for key in keys}
    st = signed_delta_stats(
        merged["delta_method"].to_numpy(dtype=float),
        merged["delta_truth"].to_numpy(dtype=float),
    )
    return {
        "n_levels": float(st["n_levels"]),
        "sign_agreement": float(st["delta_sign_agreement"]),
        "level_mean_sign_agreement": float(st["level_mean_sign_agreement"]),
        "delta_pearson_r": float(st["delta_pearson_r"]),
        "branch_gap_rmse": float(st["branch_gap_rmse"]),
        "delta_rmse": float(st["branch_gap_rmse"]),
        "delta_bias": float(st["delta_bias"]),
        "signed_amplitude_ratio": float(st["signed_amplitude_ratio"]),
    }


# ---------------------------------------------------------------------------
# M4 headline — forced (floor-corrected, smoothed-pairing) hysteresis
# ---------------------------------------------------------------------------

#: Centred moving-mean window (years) of the headline estimand, applied to
#: the input GMT before pairing AND to every indicator series. One common
#: window: (i) the estimand is then exactly 0 for any affine memoryless
#: response ``a T + b`` (MA commutes with affine maps, so equal smoothed GMT
#: means equal smoothed response) and the memoryless floor only has to
#: remove the curvature (Jensen) term; (ii) 21 yr makes the pairing a
#: property of the *forced* GMT: the ssp534 annual GMT residual sd is
#: ~0.13 degC against cooling legs of 0.05-0.53 degC, and a 21-yr mean cuts
#: the residual to ~0.03-0.04 degC (11 yr: ~0.05), below the 0.15 degC
#: overshoot threshold, which removes the first-crossing selection of
#: El Nino-like up-leg / La Nina-like down-leg years.
FORCED_HYST_WINDOW = 21

#: Number of evenly spaced levels of the headline pairing.
FORCED_HYST_LEVELS = 20

#: A cell's true asymmetry is "detectable" when ``|excess| > z * SE``.
FORCED_HYST_Z = 2.0

#: Minimum valid levels for a cell to be scored.
FORCED_HYST_MIN_LEVELS = 3

#: Relative (to max |series|) resolution guard added to ``z * SE``: an
#: exactly memoryless noise-free series has SE ~ 0 and an excess at float
#: rounding, which must not count as detectable.
FORCED_HYST_REL_RESOLUTION = 1e-5

#: Per-cell keys of :func:`forced_hysteresis_cells`.
FORCED_HYST_CELL_KEYS: tuple[str, ...] = (
    "n_levels",
    "mean_delta_pred",
    "mean_delta_truth",
    "floor_pred",
    "floor_truth",
    "excess_pred",
    "excess_truth",
    "se_pred",
    "se_truth",
    "detectable_truth",
    "amplitude_ratio_legacy",
)

#: Fold-level keys of :func:`forced_hysteresis_stats` (``"fold"`` dict).
FORCED_HYST_KEYS: tuple[str, ...] = (
    "n_pairs",
    "n_cells",
    "slope_origin",
    "slope_ols",
    "intercept_ols",
    "pearson_r",
    "n_detectable_truth",
    "frac_detectable_truth",
    "sign_agreement_detectable",
    "mean_excess_pred",
    "mean_excess_truth",
    "global_excess_pred",
    "global_excess_truth",
    "global_se_pred",
    "global_se_truth",
    "global_diff",
    "global_diff_se",
    "amplitude_ratio_legacy",
)

#: The fold-level statistics the paper headlines (and the nulls are run on).
FORCED_HYST_HEADLINE: tuple[str, ...] = (
    "slope_origin",
    "pearson_r",
    "sign_agreement_detectable",
)


def forced_hysteresis_pairs(
    gmt: np.ndarray,
    *,
    window: int = FORCED_HYST_WINDOW,
    n_levels: int = FORCED_HYST_LEVELS,
    pairing: str = "smoothed",
) -> pd.DataFrame:
    """Equal-GMT pairs of the headline estimand (or the legacy raw pairing).

    ``pairing="smoothed"`` (headline): :func:`branch_pairs` on the
    ``window``-yr centred mean of ``gmt`` (last rising / first falling
    crossing, ``n_levels`` levels inside the smoothed common support).
    ``pairing="raw"`` (legacy, for the placebo / pre-v1.2 comparison):
    first crossings of the *annual* GMT (:func:`equal_gmt_pairs`, peak from
    :func:`find_peak`, ``n_levels`` levels inside the raw common support,
    default ``min_separation``) -- the pairing behind the collapse ratio.
    ``attrs["pairing"]`` records the choice.
    """
    g = _as_1d(gmt, "gmt")
    if pairing == "smoothed":
        pairs = branch_pairs(g, levels=int(n_levels), smooth_window=int(window))
    elif pairing == "raw":
        peak = find_peak(g)
        up, down = g[: peak + 1], g[peak:]
        lo = max(float(up.min()), float(down.min()))
        hi = min(float(up.max()), float(down.max()))
        lvl = np.linspace(lo, hi, int(n_levels) + 2)[1:-1] if hi > lo else np.empty(0)
        pairs = equal_gmt_pairs(g, peak_index=peak, levels=lvl)
        pairs.attrs["peak_index"] = peak
    else:
        raise ConfigurationError("pairing must be 'smoothed' or 'raw'")
    pairs.attrs["pairing"] = pairing
    return pairs


def _pair_rows(values: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """``values[(n_t, C)]`` linearly interpolated at fractional row indices
    (NaN-propagating)."""
    n = values.shape[0]
    base = np.clip(np.floor(idx).astype(int), 0, n - 1)
    frac = idx - base
    nxt = np.minimum(base + 1, n - 1)
    return values[base] * (1.0 - frac)[:, None] + values[nxt] * frac[:, None]


def _column_groups(ok: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Group the columns of a boolean ``(n, C)`` mask by identical pattern.

    Returns ``[(row_mask, column_indices), ...]``.
    """
    if ok.size == 0:
        return []
    if ok.all():
        return [(np.ones(ok.shape[0], bool), np.arange(ok.shape[1]))]
    packed = np.packbits(ok, axis=0).T
    _, first, inverse = np.unique(packed, axis=0, return_index=True, return_inverse=True)
    inverse = np.asarray(inverse).ravel()
    return [(ok[:, first[k]], np.flatnonzero(inverse == k)) for k in range(first.size)]


def forced_hysteresis_cells(
    pred: np.ndarray,
    truth: np.ndarray,
    pairs: pd.DataFrame,
    *,
    window: int = FORCED_HYST_WINDOW,
    pred_fit: np.ndarray | None = None,
    truth_fit: np.ndarray | None = None,
    z: float = FORCED_HYST_Z,
    min_levels: int = FORCED_HYST_MIN_LEVELS,
    rel_resolution: float = FORCED_HYST_REL_RESOLUTION,
) -> dict[str, np.ndarray]:
    """Per-cell floor-corrected level-mean Δ of the headline estimand.

    ``pred`` / ``truth`` (and their memoryless fits, same NaN pattern; see
    :func:`memoryless_fit`) are ``(n_t,)`` or ``(n_t, C)`` on the time axis
    of the GMT that built ``pairs``. Every series is smoothed with the
    centred ``window``-yr mean (:func:`smooth_centered`, NaN-propagating),
    interpolated at the pair indices and differenced (down minus up). Per
    cell only levels where all four Δ are finite enter (NaN-aware over
    levels, so a masked year drops levels, not the whole cell); cells with
    fewer than ``min_levels`` valid levels are NaN. Returns
    :data:`FORCED_HYST_CELL_KEYS`:

    * ``mean_delta_*`` -- level-mean Δ; ``floor_*`` -- level-mean Δ of the
      fit (the Jensen memoryless floor; 0 when no fit is given);
    * ``excess_* = mean_delta_* - floor_*`` -- the floor-corrected signed
      asymmetry, the quantity every headline statistic is built on;
    * ``se_*`` -- AR(1)-aware SE of the level-mean excess
      (:func:`level_mean_delta_se` of the residual about the fit, with the
      weights of the cell's own valid levels);
    * ``detectable_truth`` -- 1 when ``|excess_truth| > z * se_truth +
      rel_resolution * max|truth|``, else 0 (NaN when unscored);
    * ``amplitude_ratio_legacy`` -- ``mean |Δpred| / mean |Δtruth|`` over
      the same levels (the old collapse ratio on this pairing; a
      noise-amplitude ratio, never a headline).
    """
    p = np.asarray(pred, dtype=float)
    t = np.asarray(truth, dtype=float)
    if p.shape != t.shape:
        raise ValueError("pred and truth must have equal shapes")
    one_d = p.ndim == 1
    p2, t2 = p.reshape(p.shape[0], -1), t.reshape(t.shape[0], -1)
    n_t, n_c = p2.shape
    fp2 = np.zeros_like(p2) if pred_fit is None else np.asarray(pred_fit, float).reshape(n_t, -1)
    ft2 = np.zeros_like(t2) if truth_fit is None else np.asarray(truth_fit, float).reshape(n_t, -1)
    w = max(int(window), 1)
    idx_up = pairs["idx_up"].to_numpy(dtype=float)
    idx_down = pairs["idx_down"].to_numpy(dtype=float)
    out = {k: np.full(n_c, np.nan) for k in FORCED_HYST_CELL_KEYS}
    if idx_up.size == 0:
        out["n_levels"] = np.zeros(n_c)
        return {k: v.reshape(()) for k, v in out.items()} if one_d else out

    def _delta(x: np.ndarray) -> np.ndarray:
        xs = smooth_centered(x, w, axis=0) if w > 1 else x
        return _pair_rows(xs, idx_down) - _pair_rows(xs, idx_up)

    dp, dt, dfp, dft = _delta(p2), _delta(t2), _delta(fp2), _delta(ft2)
    ok = np.isfinite(dp) & np.isfinite(dt) & np.isfinite(dfp) & np.isfinite(dft)
    n_lev = ok.sum(axis=0)
    out["n_levels"] = n_lev.astype(float)
    scored = n_lev >= int(min_levels)

    with np.errstate(invalid="ignore", divide="ignore"):
        def _mean(a: np.ndarray) -> np.ndarray:
            return np.where(ok, a, 0.0).sum(axis=0) / n_lev

        mdp, mdt, mfp, mft = _mean(dp), _mean(dt), _mean(dfp), _mean(dft)
        map_ = _mean(np.abs(np.where(ok, dp, 0.0)))
        mat = _mean(np.abs(np.where(ok, dt, 0.0)))
        amp = np.where(mat > 0, map_ / mat, np.nan)
    se_p = np.full(n_c, np.nan)
    se_t = np.full(n_c, np.nan)
    rp, rt = p2 - fp2, t2 - ft2
    for lev_mask, cols in _column_groups(ok):
        cols = cols[scored[cols]]
        if cols.size == 0:
            continue
        wts = level_mean_delta_weights(n_t, idx_up[lev_mask], idx_down[lev_mask], w)
        se_p[cols] = level_mean_delta_se(rp[:, cols], wts, w)
        se_t[cols] = level_mean_delta_se(rt[:, cols], wts, w)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        res_t = float(rel_resolution) * np.nanmax(np.abs(t2), axis=0)
    et = mdt - mft
    with np.errstate(invalid="ignore"):
        det = np.where(
            np.isfinite(et) & np.isfinite(se_t),
            (np.abs(et) > float(z) * se_t + res_t).astype(float),
            np.nan,
        )
    vals = {
        "mean_delta_pred": mdp, "mean_delta_truth": mdt,
        "floor_pred": mfp, "floor_truth": mft,
        "excess_pred": mdp - mfp, "excess_truth": et,
        "se_pred": se_p, "se_truth": se_t,
        "detectable_truth": det, "amplitude_ratio_legacy": amp,
    }
    for k, v in vals.items():
        out[k] = np.where(scored, v, np.nan)
    if one_d:
        return {k: np.asarray(v).reshape(()) for k, v in out.items()}
    return out


def forced_hysteresis_summary(
    excess_pred: np.ndarray,
    excess_truth: np.ndarray,
    detectable_truth: np.ndarray,
) -> dict[str, float]:
    """Cross-cell statistics of per-cell floor-corrected excesses.

    Over cells where both excesses are finite: ``slope_origin`` = ``Σ e_p
    e_t / Σ e_t²`` (regression of predicted on true excess through the
    origin: 1 = the true asymmetry is reproduced at full amplitude, 0 = no
    systematic relation); ``slope_ols`` / ``intercept_ols`` (with an
    intercept); ``pearson_r``; ``n_detectable_truth`` /
    ``frac_detectable_truth`` (cells with ``detectable_truth == 1``);
    ``sign_agreement_detectable`` -- fraction of *detectable* cells whose
    excess signs agree (cells with ``e_p == 0`` excluded; NaN when none);
    ``mean_excess_pred`` / ``mean_excess_truth`` (cross-cell means).
    """
    ep = np.asarray(excess_pred, dtype=float).ravel()
    et = np.asarray(excess_truth, dtype=float).ravel()
    dt = np.asarray(detectable_truth, dtype=float).ravel()
    ok = np.isfinite(ep) & np.isfinite(et)
    ep, et, dt = ep[ok], et[ok], dt[ok]
    n = int(ok.sum())
    nan = float("nan")
    out = {
        "n_cells": float(n), "slope_origin": nan, "slope_ols": nan,
        "intercept_ols": nan, "pearson_r": nan, "n_detectable_truth": nan,
        "frac_detectable_truth": nan, "sign_agreement_detectable": nan,
        "mean_excess_pred": nan, "mean_excess_truth": nan,
    }
    if n == 0:
        return out
    out["mean_excess_pred"] = float(ep.mean())
    out["mean_excess_truth"] = float(et.mean())
    sst = float(et @ et)
    if sst > 0:
        out["slope_origin"] = float(ep @ et) / sst
    tc, pc = et - et.mean(), ep - ep.mean()
    vt, vp = float(tc @ tc), float(pc @ pc)
    if n >= 2 and vt > 0:
        out["slope_ols"] = float(pc @ tc) / vt
        out["intercept_ols"] = float(ep.mean() - out["slope_ols"] * et.mean())
        if vp > 0:
            out["pearson_r"] = float(pc @ tc) / np.sqrt(vt * vp)
    det = dt == 1.0
    out["n_detectable_truth"] = float(det.sum())
    fin = np.isfinite(dt)
    if fin.any():
        out["frac_detectable_truth"] = float(det.sum() / fin.sum())
    sel = det & (ep != 0.0) & (et != 0.0)
    if sel.any():
        out["sign_agreement_detectable"] = float(np.mean(np.sign(ep[sel]) == np.sign(et[sel])))
    return out


def forced_hysteresis_stats(
    gmt: np.ndarray,
    pred: np.ndarray,
    truth: np.ndarray,
    *,
    window: int = FORCED_HYST_WINDOW,
    n_levels: int = FORCED_HYST_LEVELS,
    pairing: str = "smoothed",
    value_window: int | None = None,
    floor: bool = True,
    floor_degree: int = MEMORYLESS_FLOOR_DEGREE,
    z: float = FORCED_HYST_Z,
    min_levels: int = FORCED_HYST_MIN_LEVELS,
    pairs: pd.DataFrame | None = None,
    pred_fit: np.ndarray | None = None,
    truth_fit: np.ndarray | None = None,
) -> dict[str, dict]:
    """Headline M4 estimand: forced, floor-corrected, signed hysteresis.

    **Definition.** For one fold and one indicator, ``pred`` / ``truth``
    are ``(n_t, C)`` (C cells, e.g. regions) on the time axis of the input
    GMT ``gmt``.

    1. Pairs: :func:`forced_hysteresis_pairs` -- by default the last
       rising / first falling crossings of the ``window``-yr (21) centred
       mean of the input GMT at ``n_levels`` (20) levels (:func:`branch_pairs`).
    2. Per cell: every series is smoothed with the same ``window``
       (``value_window`` overrides it, e.g. 1 for the legacy raw pairing),
       Δ = down minus up at each level, and the level-mean Δ is corrected
       by the memoryless floor -- the level-mean Δ of the leg-pooled
       memoryless fit g(T(t)) of *that* series (:func:`memoryless_fit`,
       BIC degree <= ``floor_degree``) pushed through the identical
       pipeline: ``e = mean Δ - floor``. ``SE(e)`` is AR(1)-aware
       (:func:`level_mean_delta_se`). See :func:`forced_hysteresis_cells`.
    3. Fold statistics across cells (:func:`forced_hysteresis_summary`):
       (a) ``slope_origin`` (and ``slope_ols`` / ``intercept_ols``) of
       ``e_pred`` on ``e_truth``; (b) ``pearson_r``; (c)
       ``sign_agreement_detectable`` -- sign agreement over cells whose
       true asymmetry is detectable (``|e_truth| > z SE``); (d)
       ``frac_detectable_truth``; plus cross-cell means.
    4. (e) GLOBAL: the NaN-mean over scored cells of pred and truth is
       pushed through steps 2 (own memoryless fit): ``global_excess_pred``,
       ``global_excess_truth``, their SEs, ``global_diff`` (pred - truth)
       and ``global_diff_se`` (quadrature; pred and truth noise are
       independent in LOMO).

    ``amplitude_ratio_legacy`` (median cell ``mean|Δp| / mean|Δt|`` on
    this pairing) is the old collapse ratio: a noise-amplitude ratio (an
    iid-noise emulator with no hysteresis scores ~1), kept only as a
    labelled legacy diagnostic.

    Precomputed ``pairs`` / fits may be passed to avoid recomputation (the
    null and placebo loops do). Returns ``{"fold": {...}, "cells": {...},
    "pairs": DataFrame}`` with :data:`FORCED_HYST_KEYS` and
    :data:`FORCED_HYST_CELL_KEYS`.
    """
    g = _as_1d(gmt, "gmt")
    p = np.asarray(pred, dtype=float)
    t = np.asarray(truth, dtype=float)
    if p.shape != t.shape or p.shape[0] != g.size:
        raise ValueError("pred/truth must be (n_t[, C]) on the time axis of gmt")
    p2, t2 = p.reshape(g.size, -1), t.reshape(g.size, -1)
    if pairs is None:
        pairs = forced_hysteresis_pairs(g, window=window, n_levels=n_levels, pairing=pairing)
    vw = int(window) if value_window is None else int(value_window)
    if floor:
        if pred_fit is None:
            pred_fit = memoryless_fit(g, p2, degree=floor_degree)
        if truth_fit is None:
            truth_fit = memoryless_fit(g, t2, degree=floor_degree)
    else:
        pred_fit = truth_fit = None
    kw = {"window": vw, "z": z, "min_levels": min_levels}
    cells = forced_hysteresis_cells(
        p2, t2, pairs, pred_fit=pred_fit, truth_fit=truth_fit, **kw
    )
    fold = {k: float("nan") for k in FORCED_HYST_KEYS}
    fold["n_pairs"] = float(len(pairs))
    fold.update(
        forced_hysteresis_summary(
            cells["excess_pred"], cells["excess_truth"], cells["detectable_truth"]
        )
    )
    amp = cells["amplitude_ratio_legacy"]
    if np.isfinite(amp).any():
        fold["amplitude_ratio_legacy"] = float(np.nanmedian(amp))
    scored = np.isfinite(cells["excess_pred"]) & np.isfinite(cells["excess_truth"])
    if scored.any():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            gp = np.nanmean(p2[:, scored], axis=1)
            gt = np.nanmean(t2[:, scored], axis=1)
        gfp = gft = None
        if floor:
            gfp = memoryless_fit(g, gp, degree=floor_degree)
            gft = memoryless_fit(g, gt, degree=floor_degree)
        gc = forced_hysteresis_cells(gp, gt, pairs, pred_fit=gfp, truth_fit=gft, **kw)
        fold["global_excess_pred"] = float(gc["excess_pred"])
        fold["global_excess_truth"] = float(gc["excess_truth"])
        fold["global_se_pred"] = float(gc["se_pred"])
        fold["global_se_truth"] = float(gc["se_truth"])
        fold["global_diff"] = fold["global_excess_pred"] - fold["global_excess_truth"]
        fold["global_diff_se"] = float(np.hypot(gc["se_pred"], gc["se_truth"]))
    return {"fold": fold, "cells": cells, "pairs": pairs}


# ---------------------------------------------------------------------------
# M5 — Probabilistic skill
# ---------------------------------------------------------------------------


def _validated_ensemble(
    members: np.ndarray, obs: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(members, dtype=float)
    y = np.asarray(obs, dtype=float)
    if x.ndim != 2 or x.shape[0] < 1:
        raise ValueError("members must be a (n_members, n) 2-D array")
    if y.ndim != 1 or y.size != x.shape[1]:
        raise ValueError("obs must be 1-D with length matching members' 2nd axis")
    return x, y


def crps_ensemble(members: np.ndarray, obs: np.ndarray) -> np.ndarray:
    """Fair (unbiased) ensemble CRPS per observation.

    Uses the fair estimator (Ferro, 2014):
    ``CRPS = mean_i |x_i - y| - (1 / (2 m (m-1))) * sum_{i != j} |x_i - x_j|``
    with ``m = n_members``. For a single member the spread term is defined
    as 0, so the result equals the absolute error (MAE per point) exactly.

    Returns
    -------
    numpy.ndarray
        CRPS values of shape ``(n,)`` (average for a summary score).
    """
    x, y = _validated_ensemble(members, obs)
    m = x.shape[0]
    term1 = np.abs(x - y[None, :]).mean(axis=0)
    if m == 1:
        return term1
    # sum_{i<j} (x_(j) - x_(i)) via the sorted-coefficient identity.
    xs = np.sort(x, axis=0)
    coef = 2.0 * np.arange(m) - m + 1.0
    pair_sum = (coef[:, None] * xs).sum(axis=0)
    return term1 - pair_sum / (m * (m - 1))


def coverage(lower: np.ndarray, upper: np.ndarray, obs: np.ndarray) -> float:
    """Fraction of observations inside ``[lower, upper]`` (inclusive)."""
    lo = _as_1d(lower, "lower")
    hi = _as_1d(upper, "upper")
    y = _as_1d(obs, "obs")
    if not (lo.shape == hi.shape == y.shape):
        raise ValueError("lower, upper and obs must have equal length")
    return float(np.mean((y >= lo) & (y <= hi)))


def interval_from_members(
    members: np.ndarray, level: float
) -> tuple[np.ndarray, np.ndarray]:
    """Central ``level`` prediction interval from ensemble quantiles.

    Uses the empirical ``alpha/2`` and ``1 - alpha/2`` member quantiles
    (``alpha = 1 - level``; NumPy's default linear interpolation) per time
    step. ``level`` must lie strictly in (0, 1), e.g. 0.9 for a 90 %
    interval.

    Returns
    -------
    (lower, upper)
        Two arrays of shape ``(n,)``.
    """
    if not (np.isfinite(level) and 0.0 < level < 1.0):
        raise ConfigurationError("level must lie strictly between 0 and 1")
    x = np.asarray(members, dtype=float)
    if x.ndim != 2 or x.shape[0] < 1:
        raise ValueError("members must be a (n_members, n) 2-D array")
    alpha = 1.0 - float(level)
    lo, hi = np.quantile(x, [alpha / 2.0, 1.0 - alpha / 2.0], axis=0)
    return lo, hi


def _as_generator(seed: int | np.random.Generator | None) -> np.random.Generator:
    if isinstance(seed, np.random.Generator):
        return seed
    if seed is None:
        raise ConfigurationError(
            "rank tie-breaking needs an explicit seed or numpy Generator"
        )
    return np.random.default_rng(int(seed))


def randomized_ranks(
    members: np.ndarray,
    obs: np.ndarray,
    *,
    seed: int | np.random.Generator = 0,
) -> np.ndarray:
    """Rank of each observation within its ensemble, ties broken at random.

    Rank = ``n_below + U`` with ``U`` uniform on ``{0, ..., n_equal}``
    drawn from an explicit seeded :class:`numpy.random.Generator` (so the
    result is deterministic given ``seed``). This is the standard
    randomized rank-histogram treatment of ties (Hamill 2001): a
    deterministic midpoint piles tied observations into the central bins
    and fakes over-dispersion for discrete/zero-inflated indicators. NaN
    inputs are the caller's business (their rank is meaningless).
    """
    x = np.asarray(members)
    y = np.asarray(obs)
    below = (x < y[None, :]).sum(axis=0)
    equal = (x == y[None, :]).sum(axis=0)
    rng = _as_generator(seed)
    return below + rng.integers(0, equal + 1)


def rank_histogram(
    members: np.ndarray,
    obs: np.ndarray,
    *,
    seed: int | np.random.Generator = 0,
) -> np.ndarray:
    """Rank-histogram counts of the observation within the ensemble.

    Rank = number of members strictly below the observation plus a uniform
    random share of the tied members (:func:`randomized_ranks`, seeded by
    ``seed`` -- deterministic for a given seed). A calibrated ensemble
    yields a flat histogram.

    Returns
    -------
    numpy.ndarray
        Integer counts of shape ``(n_members + 1,)`` summing to ``n``.
    """
    x, y = _validated_ensemble(members, obs)
    ranks = randomized_ranks(x, y, seed=seed)
    return np.bincount(ranks, minlength=x.shape[0] + 1)


def spread_error_expected(n_members: int) -> float:
    """Calibrated expectation of :func:`spread_error_ratio`: ``sqrt(m/(m+1))``.

    For an ``m``-member ensemble exchangeable with the truth, the
    ensemble-mean error variance is ``(1 + 1/m)`` times the member
    variance, so a perfectly calibrated ensemble scores ``sqrt(m/(m+1))``
    (0.816 for m=2, 0.98 for m=25), not 1.
    """
    m = int(n_members)
    if m < 1:
        raise ValueError("n_members must be >= 1")
    return float(np.sqrt(m / (m + 1.0)))


def spread_error_ratio(members: np.ndarray, obs: np.ndarray) -> float:
    """Ratio of mean ensemble spread to ensemble-mean RMSE.

    Spread = sqrt(time-mean of per-step ensemble variance, ``ddof=1``);
    error = RMSE of the ensemble mean against ``obs``. ~1 indicates a
    well-calibrated ensemble (the exact calibrated expectation is
    ``sqrt(m / (m + 1))``, ≈ 1 for realistic ``m``). Guards: ``inf`` when
    the error is 0 but the spread is not, ``nan`` when both are 0.
    Requires at least 2 members.
    """
    x, y = _validated_ensemble(members, obs)
    if x.shape[0] < 2:
        raise ValueError("spread_error_ratio requires at least 2 members")
    spread = float(np.sqrt(np.mean(x.var(axis=0, ddof=1))))
    rmse = float(np.sqrt(np.mean((x.mean(axis=0) - y) ** 2)))
    if rmse == 0.0:
        return float("nan") if spread == 0.0 else float("inf")
    return spread / rmse


def crpss(crps_method: np.ndarray | float, crps_reference: np.ndarray | float) -> float:
    """CRPS skill score ``1 - mean(crps_method) / mean(crps_reference)``.

    Accepts per-point CRPS arrays (means are taken first) or scalar means.
    Positive = better than the reference. Degenerate-reference guard as in
    :func:`skill_score`: ``nan`` when the reference mean is not meaningfully
    positive against the method's.
    """
    m = float(np.mean(np.asarray(crps_method, dtype=float)))
    r = float(np.mean(np.asarray(crps_reference, dtype=float)))
    return _skill(m, r)
