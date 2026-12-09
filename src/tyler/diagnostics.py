"""Additive match-quality diagnostics for TYLER validation reports.

The functions in this module deliberately operate on :class:`MatchSet`
objects rather than changing the emulation result schema.  This keeps the
published v1 result parquet byte-compatible while making candidate coverage,
fallbacks and ambiguity inspectable in separate artifacts.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from .config import EmulatorConfig
from .matching.matcher import MatchSet

__all__ = [
    "MATCH_DIAGNOSTIC_COLUMNS",
    "archive_cooling_support",
    "cooling_donor_share",
    "cooling_leg_mask",
    "donor_slope_lookup",
    "match_diagnostics",
    "running_mean",
    "spliced_series",
]


MATCH_DIAGNOSTIC_COLUMNS: tuple[str, ...] = (
    "model",
    "t_index",
    "year_input",
    "input_temp",
    "candidate_count",
    "pool_count",
    "best_distance",
    "second_distance",
    "distance_margin",
    "best_temperature_error",
    "tolerance_fallback",
    "cooling_candidate_available",
    "best_scenario",
    "best_year",
)


def match_diagnostics(
    match_sets: Mapping[str, Sequence[MatchSet]],
    config: EmulatorConfig,
    *,
    start_year: int,
    input_temperatures: Sequence[float],
    candidate_direction: Callable[[object], float] | None = None,
) -> pd.DataFrame:
    """Summarise candidate ambiguity and cooling-leg availability.

    ``match_sets`` is normally :meth:`TylerEmulator.match_sets`.  Counts are
    after feasibility/year/tolerance filters, exactly the candidates a method
    may select from. ``tolerance_fallback`` flags the documented legacy case
    where no feasible candidate lies within ``max_temperature_distance``.
    """
    values = np.asarray(input_temperatures, dtype=float)
    rows: list[dict[str, object]] = []
    for model, sets in sorted(match_sets.items()):
        if len(sets) != values.size:
            raise ValueError("match_sets and input_temperatures must align")
        for t, candidates in enumerate(sets):
            ordered = candidates.candidates
            best = ordered[0]
            second = ordered[1].distance if len(ordered) > 1 else np.nan
            temp_errors = np.asarray(
                [abs(c.temperature - candidates.target_temperature) for c in ordered],
                dtype=float,
            )
            within = (
                np.ones(temp_errors.shape, dtype=bool)
                if config.max_temperature_distance is None
                else temp_errors <= config.max_temperature_distance
            )
            directions = (
                np.asarray([candidate_direction(c) for c in ordered], dtype=float)
                if candidate_direction is not None
                else np.empty(0, dtype=float)
            )
            # No direction callback means that the match layer alone cannot
            # establish a cooling analogue; report missing rather than infer
            # direction from a level value.
            finite_direction = directions[np.isfinite(directions)]
            cooling_available: bool | float = (
                bool(np.any(finite_direction < 0.0))
                if finite_direction.size
                else np.nan
            )
            rows.append(
                {
                    "model": model,
                    "t_index": int(t),
                    "year_input": int(start_year + t),
                    "input_temp": float(values[t]),
                    "candidate_count": int(len(ordered)),
                    "pool_count": int(min(len(ordered), config.top_k) if config.top_k else len(ordered)),
                    "best_distance": float(best.distance),
                    "second_distance": float(second),
                    "distance_margin": float(second - best.distance) if np.isfinite(second) else np.nan,
                    "best_temperature_error": float(temp_errors[0]),
                    "tolerance_fallback": bool(not within.any()),
                    "cooling_candidate_available": cooling_available,
                    "best_scenario": best.scenario,
                    "best_year": int(best.year),
                }
            )
    return pd.DataFrame(rows, columns=list(MATCH_DIAGNOSTIC_COLUMNS))


# --------------------------------------------------------------------------
# Cooling-leg diagnostics (v1.2 WS1-H; ported from the v1.2 programme probes
# ``leg_test.py``, ``leg_test2.py`` and ``support.py``).
#
# Definitions replicated from the probes:
#   * forced slope = ``np.gradient`` of a 21-year *edge-truncated* running
#     mean of the series;
#   * a "cooling-leg year" of the held-out input is a year at or after the
#     argmax of that smoothed series whose smoothed slope is negative;
#   * a donor year is "on a cooling leg" iff the same slope of the donor's
#     (spliced) series is negative.  Series are 1950+ and spliced exactly as
#     the experiments splice them (SSP5-3.4-OS: ssp585 2015-2039 under
#     ssp534 from 2040; other SSPs: historical + scenario 2015-2100).
# --------------------------------------------------------------------------

_SSP_SCENARIOS = ("ssp119", "ssp126", "ssp245", "ssp370", "ssp534", "ssp585")


def running_mean(x: Sequence[float], window: int = 21) -> np.ndarray:
    """Centred running mean with edge truncation (shrinking window)."""
    x = np.asarray(x, dtype=float)
    n = x.size
    h = window // 2
    c = np.concatenate(([0.0], np.cumsum(x)))
    idx = np.arange(n)
    lo = np.maximum(idx - h, 0)
    hi = np.minimum(idx + h + 1, n)
    return (c[hi] - c[lo]) / (hi - lo)


def cooling_leg_mask(values: Sequence[float], window: int = 21) -> np.ndarray:
    """Boolean mask of cooling-leg years: after the smoothed peak, slope < 0."""
    sm = running_mean(values, window)
    slope = np.gradient(sm)
    peak = int(np.argmax(sm))
    mask = slope < 0.0
    mask[:peak] = False
    return mask


def _series(library, model: str, scenario: str):
    try:
        years, values = library[model].series[scenario]
    except KeyError:
        return None
    return None if np.asarray(years).size == 0 else (np.asarray(years), np.asarray(values, dtype=float))


def spliced_series(
    library, model: str, scenario: str, *, first_year: int = 1950, last_year: int = 2100,
    overshoot_branch_year: int = 2040, overshoot_parent: str = "ssp585",
) -> tuple[np.ndarray, np.ndarray] | None:
    """Historical (>= ``first_year``) + scenario, spliced like the experiments.

    ``ssp534`` branches from ``overshoot_parent`` in 2015..branch-1.
    Returns ``None`` if the model lacks the scenario (or the pieces).
    """
    hist = _series(library, model, "historical")
    own = _series(library, model, scenario)
    if hist is None or own is None:
        return None
    yh, vh = hist
    mh = yh >= first_year
    if scenario == "historical":
        return yh[mh], vh[mh]
    if scenario == "ssp534":
        parent = _series(library, model, overshoot_parent)
        if parent is None:
            return None
        kf = (parent[0] >= 2015) & (parent[0] < overshoot_branch_year)
        ko = (own[0] >= overshoot_branch_year) & (own[0] <= last_year)
        return (
            np.concatenate([yh[mh], parent[0][kf], own[0][ko]]),
            np.concatenate([vh[mh], parent[1][kf], own[1][ko]]),
        )
    ko = (own[0] >= 2015) & (own[0] <= last_year)
    return np.concatenate([yh[mh], own[0][ko]]), np.concatenate([vh[mh], own[1][ko]])


def donor_slope_lookup(
    library, models: Sequence[str] | None = None, window: int = 21,
    scenarios: Sequence[str] = ("historical",) + _SSP_SCENARIOS,
) -> dict[tuple[str, str, int], float]:
    """``(model, scenario, year) -> smoothed forced slope`` on spliced series."""
    lut: dict[tuple[str, str, int], float] = {}
    for model in (models if models is not None else library.model_keys):
        for scenario in scenarios:
            sp = spliced_series(library, model, scenario)
            if sp is None:
                continue
            slope = np.gradient(running_mean(sp[1], window))
            for yr, sl in zip(sp[0], slope):
                lut[(model, scenario, int(yr))] = float(sl)
    return lut


def cooling_donor_share(
    library,
    config: EmulatorConfig,
    *,
    held_out: Sequence[str] | None = None,
    scenario: str = "ssp534",
    seed: int = 0,
    window: int = 21,
) -> dict[str, object]:
    """Share of held-out cooling-leg years whose matched donor year cools.

    For each held-out model with ``scenario`` the spliced input trajectory is
    emulated against every other model (one donor at a time, fixed model
    sampling) and every (donor, cooling-leg input year) match is checked
    against :func:`donor_slope_lookup`.  Returns ``share`` (pooled),
    ``per_fold``, ``n`` (pairs), ``mean_abs_dt`` (mean |matched - input| on
    the cooling leg) and ``n_cooling_years`` per fold.  Deterministic for a
    fixed ``seed`` (and ``top_k=1`` / ``n_samples=1`` configs).
    """
    # imported lazily: emulator imports this module's siblings
    from .emulator import TylerEmulator
    from .io.trajectories import Trajectory

    lut = donor_slope_lookup(library, window=window)
    if held_out is None:
        held_out = [
            m for m in library.model_keys
            if spliced_series(library, m, scenario) is not None
        ]
    per_fold: dict[str, float] = {}
    n_cool: dict[str, int] = {}
    hit = tot = 0
    errs: list[float] = []
    for ho in held_out:
        sp = spliced_series(library, ho, scenario)
        if sp is None:
            raise ValueError(f"{ho} has no {scenario!r} series")
        years, values = sp
        cool = np.flatnonzero(cooling_leg_mask(values, window))
        n_cool[ho] = int(cool.size)
        sub = library.exclude(ho)
        emu = TylerEmulator(sub, config)
        traj = Trajectory(values, start_year=int(years[0]), name=ho)
        fh = ft = 0
        for donor in sorted(sub.model_keys):
            frame = emu.emulate(traj, seed=seed, models=[donor]).frame
            for i in cool:
                row = frame.iloc[int(i)]
                ds = lut.get((row["model"], row["scenario"], int(row["year"])), np.nan)
                ft += 1
                fh += bool(ds < 0.0)
                errs.append(abs(float(row["matched_temp"]) - float(row["input_temp"])))
        per_fold[ho] = fh / ft if ft else float("nan")
        hit += fh
        tot += ft
    return {
        "share": hit / tot if tot else float("nan"),
        "per_fold": per_fold,
        "n": tot,
        "n_cooling_years": n_cool,
        "mean_abs_dt": float(np.mean(errs)) if errs else float("nan"),
    }


def archive_cooling_support(
    library,
    *,
    held_out: Sequence[str] | None = None,
    scenario: str = "ssp534",
    tolerance: float = 0.1,
    level_space: str = "absolute",
    window: int = 21,
) -> dict[str, dict[str, float]]:
    """Archive support for each held-out model's cooling-leg years.

    For every cooling-leg year with level ``L`` counts the donor years (all
    other models, all scenarios, spliced) with ``|level - L| <= tolerance``
    and how many of those lie on a cooling leg.  ``level_space='anomaly'``
    subtracts each model's 1995-2014 historical mean from both sides.
    Per model: ``n_cooling_years``, ``median_any``, ``median_cooling``,
    ``frac_zero_cooling`` (cooling years with no cooling analogue) and
    ``mean_cooling_share``.
    """
    if level_space not in ("absolute", "anomaly"):
        raise ValueError("level_space must be 'absolute' or 'anomaly'")
    models = list(library.model_keys)

    def offset(m: str) -> float:
        if level_space == "absolute":
            return 0.0
        y, v = library[m].series["historical"]
        return float(v[(y >= 1995) & (y <= 2014)].mean())

    offs = {m: offset(m) for m in models}
    donors: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    for m in models:
        entries = []
        for s in ("historical",) + _SSP_SCENARIOS:
            sp = spliced_series(library, m, s)
            if sp is None:
                continue
            slope = np.gradient(running_mean(sp[1], window))
            entries.append((sp[1] - offs[m], slope))
        donors[m] = entries

    if held_out is None:
        held_out = [m for m in models if spliced_series(library, m, scenario) is not None]
    out: dict[str, dict[str, float]] = {}
    for ho in held_out:
        years, values = spliced_series(library, ho, scenario)
        cool = np.flatnonzero(cooling_leg_mask(values, window))
        levels = np.concatenate([e[0] for m in models if m != ho for e in donors[m]])
        slopes = np.concatenate([e[1] for m in models if m != ho for e in donors[m]])
        cooling = slopes < 0.0
        n_any = np.empty(cool.size)
        n_cool = np.empty(cool.size)
        for j, i in enumerate(cool):
            close = np.abs(levels - (values[i] - offs[ho])) <= tolerance
            n_any[j] = close.sum()
            n_cool[j] = (close & cooling).sum()
        out[ho] = {
            "n_cooling_years": int(cool.size),
            "median_any": float(np.median(n_any)) if cool.size else float("nan"),
            "median_cooling": float(np.median(n_cool)) if cool.size else float("nan"),
            "frac_zero_cooling": float(np.mean(n_cool == 0)) if cool.size else float("nan"),
            "mean_cooling_share": float(np.mean(n_cool / np.maximum(n_any, 1))) if cool.size else float("nan"),
        }
    return out
