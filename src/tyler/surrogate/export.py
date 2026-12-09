"""Serialise fits to a GAMS-readable long CSV.

Rows are ``(iso3, indicator, climate_model, form, term, coefficient, knot,
scale, t_min, t_max)``. Inactive terms for the chosen form are simply absent
from the table; GAMS treats them as zero via ``Parameter`` defaults. The
``knot`` column carries each term's primary frozen constant (hinge knot /
center / threshold) and ``scale`` its secondary constant (width / scale /
second knot); both are NaN where unused.

Term taxonomy (all linear-in-coefficients; constants frozen from training-T
statistics and stored per term):

* **polynomial** — ``T^d`` and centered ``Tc^d`` = (T - knot)^d;
* **log** — ``logT`` = log(max(T, 1e-3)), ``T*logT``;
* **exponential** — ``exp_pos/exp_neg/exp_pos_w`` = exp(+/-(T - knot)/scale);
* **Gaussian bumps** — ``rbf_j`` = exp(-(T - knot)^2 / (2 scale^2)),
  Lorentzian ``lor_j`` = 1/(1 + ((T - knot)/scale)^2), asymmetric halves
  ``agl_j``/``agr_j`` = exp(-max(0, -/+(T - knot))^2 / (2 scale^2));
* **logistic steps** — ``sig_j`` (quantile ladder) and ``sigw_j``
  (multi-scale ladder) = 1/(1 + exp(-(T - knot)/scale));
* **softplus hinges** — ``sp_j`` = scale * log(1 + exp((T - knot)/scale));
* **monotone ramps** — ``isp_j`` = min(1, max(0, (T - knot)/scale));
* **Chebyshev** — ``cheb_k`` = T_k(2 (T - knot)/scale - 1) by recurrence;
* **Fourier** — ``four_sinj/cosj`` = sin/cos(pi (T - knot)/scale);
* **Gompertz** — ``gomp_j`` = exp(-exp(min(-(T - knot)/scale, 50))) (overflow clip, as in Python);
* **probit steps** — ``prb_j`` = Phi((T - knot)/scale), GAMS ``errorf``;
* **Ricker wavelets** — ``rick_j`` = (1 - z^2) exp(-z^2/2), z = (T-knot)/scale;
* **sqrt hinges** — ``sqh_j`` = sqrt(max(0, T - knot));
* **Michaelis-Menten** — ``mm_j`` = x/(1+x), x = max(0, (T-knot)/scale);
* **heavy-tail saturations** — ``ht_j`` = x/(1+x^2), same x;
* **bent cables** — ``bcab_j`` = sqr(max(0, min(T-knot+scale, 2 scale)))/(4 scale)
  + max(0, T-knot-scale) (knot = center, scale = half-width w);
* **smooth boxcars** — ``box_j`` = sig((T-a)/s)(1 - sig((T-b)/s)) with the
  two-slot packing a = knot (left edge), b = scale (right edge) and the
  FIXED convention s = (b - a)/4;
* **hinges** — linear ``max(0, T-knot)``, squared ``...^2``, cubed ``...^3``
  (the storage basis of the restricted cubic splines), hinge x adaptation
  ``max(0, T-knot) * T_bar``, hinge x gradient ``max(0, T-knot) * (T - T_lag1)``
  and its direction-split variants ``...*dT_pos`` / ``...*dT_neg``;
* **adaptation** — ``T_bar`` powers and products (30-yr trailing mean state),
  departure hinges ``dep_pos/neg`` = max(0, +/-(T - T_bar)) and their T
  interactions;
* **lags** — ``T_lag{1,2,3,5,10}``, deltas ``dT/dT_lag1/d2T``, direction-split
  delta hinges ``dT*_pos/neg`` over 1/5/10-year horizons, ``T*T_lag1``,
  ``T_lag1^2``, ``T*dT``, squared gradient ``dT^2``, sigmoid-gated rates
  ``sigT*dT`` / ``sigT*dT_neg`` (gate = logistic((T-knot)/scale)), and the
  rate x adaptation product ``dT*T_bar``;
* **memory states** — EWMA levels ``EWMA_50/80/95`` and their departure
  hinges ``dep{50,80,95}_pos/neg``; drawdown ``DDOWN`` = runmax(T) - T with
  hinges ``D_above_d1..d4`` = max(0, DDOWN - knot), rate ``dDDOWN``, depth
  ``DDOWN^2`` and interactions ``T*DDOWN`` / ``DDOWN*dT`` /
  ``dep_pos*DDOWN``; window means ``T_win5/10`` with ``win*_pos/neg``
  hinges; cumulative exceedance ``CE_q25..q90`` (theta stored as the knot)
  with ``T*CE_q50``; cumulative drawdown ``CDD`` with ``T*CDD`` and hinges
  ``CDD_above_c1/c2``; cumulative up-moves ``CUP`` with ``T*CUP``;
  gradient-volatility EWMAs ``TVOL_80/95`` with ``sqrtV_80`` and
  ``T*TVOL_80``; leaky-max drawdowns ``LDD_95/99`` = LMAX - T with
  ``T*LDD_95``; ratchet hinges ``M_above_m1..m3`` = max(0, runmax - knot);
  ``TSP`` (years since peak) and ``DDM_90`` (discounted drawdown memory);
* **tensor hinges** — ``TP_ij`` = max(0, T - knot) * max(0, T_bar - scale)
  and ``TD_ij`` = max(0, T - knot) * max(0, runmax(T) - T - scale).

GAMS tiers (see ``tyler.surrogate.features.FORM_META``):

* **Tier A** — pure closed form in the current temperature: the single
  linear combination below with only ``T_input``.
* **Tier B** — additionally needs lagged temperatures ``T(t-k)``. In a
  time-indexed model take them from the shipped GMT history
  (``initial_history.csv``) before the first period; without it pad with the
  trajectory's FIRST value ``T(t1)`` (the Python convention:
  ``T_lagK(t) = T(t-K)$(ord(t) > K) + T(t1)$(ord(t) <= K)``) -- not with
  the current ``T(t)``, which the pre-v1.2 template did.
* **Tier C** — needs one recursive state equation per state variable
  (one line each; initialise at the first period):

  .. code-block:: text

     TBAR(t)  = sum(tt$(ord(tt) > ord(t)-30 and ord(tt) <= ord(t)), T(tt))
                / min(ord(t), 30);                     * 30-yr trailing mean
     EWMA(t)  = lam*EWMA(t-1) + (1-lam)*T(t);          * lam in {0.5,0.8,0.95}
     RUNMAX(t)= max(RUNMAX(t-1), T(t));                * running maximum
     CE(t)    = CE(t-1) + max(0, T(t) - theta);        * theta = knot('CE_q..')
     CDD(t)   = CDD(t-1) + (RUNMAX(t) - T(t));         * cumulative drawdown
     CUP(t)   = CUP(t-1) + max(0, T(t) - T(t-1));      * cumulative up-moves
     TVOL(t)  = lam*TVOL(t-1)
                + (1-lam)*sqr(T(t) - T(t-1));          * lam in {0.80,0.95}
     LMAX(t)  = max(T(t), mu*LMAX(t-1) + (1-mu)*T(t)); * mu in {0.95,0.99}
     TSP(t)   = (TSP(t-1) + 1)$(T(t) < RUNMAX(t));     * years since peak
     DDM90(t) = 0.9*DDM90(t-1) + (RUNMAX(t) - T(t));   * discounted drawdown

Companion :func:`write_gams_template` emits a ``.gms`` snippet showing how
to load the table and evaluate any fitted form at runtime as ONE sum of
precomputed basis terms.

v1.2 export additions
---------------------
* **Initial states** (:func:`initial_states_frame`,
  :func:`initial_history_frame`, :func:`write_initial_states` ->
  ``initial_states.csv`` / ``initial_history.csv``): every recursive state a
  form needs at ``start_year - 1`` (EWMA / running max / CDD / CUP / TVOL /
  LMAX / TSP / DDM / CE with the fit's own ``theta``), computed over the
  model's 1850-spliced GMT path (the training convention), plus the last
  :data:`N_HISTORY` GMT values. An IAM starting in e.g. 2020 therefore
  initialises exactly as in training. Starting at the path's first year is a
  *cold start* (no files needed; recursions initialise from the first value).
* **Python mirror of the GAMS recursion**: :func:`rollout_states` /
  :func:`evaluate_with_initial_states` step through the periods like the
  generated equations and reproduce the fit's in-sample predictions to
  ~1e-12 for every exportable form (tested for cold, short-history and warm
  starts). Padding rules (identical in Python, template and model): a lag
  before the first available value reads the OLDEST value (``T(t1)`` in a
  cold start), never the current T; ``T_win5/10`` divide by
  ``max(1, min(ord-1, k))`` and equal ``T(t1)`` at the first period.
* **Guards**: inputs must be absolute GMT in degC (10-25; an anomaly such as
  3.0 raises / aborts) and evaluation outside the training range
  ``[t_min, t_max]`` is flagged (Python ``UserWarning``; GAMS ``extrap``
  parameter, ``strict_extrap = 1`` aborts).
* **Smooth tier**: ``coefficients.csv`` carries ``smooth_tier`` (solver
  compatible: no max/min/abs/hinge/indicator kinks), ``gams_tier`` and
  ``gams_exportable`` columns; ``smooth_only=True`` filters. The template
  declares ``smooth_term`` / ``smooth_tier``.
* **GAMS model** (:func:`write_gams_model`): ``Variables``/``Equations`` with
  recursive state equations (``s_EWMA(t) = lam*s_EWMA(t-1) + (1-lam)*X(t)``,
  T_bar, window means, TVOL, lags) and one output equation per smooth-tier
  fit, so the surrogate can sit inside an optimisation with endogenous
  temperature. Non-smooth fits are listed Parameters-only with a comment
  (use the template for them). One climate model per file;
  :func:`gams_lint` is a light syntactic check used by the tests.
* **SDD** (non-causal centred 21-yr window) forms are NOT exportable: the
  initial-state, evaluator and model paths skip/raise explicitly; the CSV
  flags them ``gams_exportable = 0`` and the template aborts if it meets a
  non-zero SDD coefficient.
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from ..errors import ConfigurationError, DataError
from .features import (
    ALL_TERMS,
    BOX_TERMS,
    CE_TERMS,
    CENTERED_DEGREE,
    CHEB_DEGREE,
    EWMA_LAMBDAS,
    EWMA_LEVEL_TERMS,
    FOURIER_TERMS,
    GOMP_TERMS,
    LOR_TERMS,
    POLY_DEGREE,
    PROBIT_TERMS,
    RBF_TERMS,
    RICKER_TERMS,
    SIGW_TERMS,
    SIG_TERMS,
    SP_TERMS,
    WINDOW_LEVEL_TERMS,
    FORM_META,
    FORMS,
    LMAX_MUS,
    NONCAUSAL_INPUTS,
    SMOOTH_TERMS,
    VOL_LAMBDAS,
    DDM_RHO,
    build_path_state_features,
    evaluate,
    required_inputs,
)
from .fit import FitResult, fits_to_dataframe, gmt_paths_to_dict
from .features import cumulative_exceedance
from .features import (  # v1.3 extended library
    EXT_SMOOTH_TERMS,
    EXT_STATE_COLUMNS,
    FORM_LINKS,
    RATE_LAMBDAS,
    SMAX_SCALE,
    predict as _predict_form,
)

#: Plausible range of absolute global-mean surface temperature (degC). A value
#: outside it is almost certainly an anomaly (e.g. 3.0) or a unit mistake.
ABSOLUTE_GMT_RANGE: tuple[float, float] = (10.0, 25.0)
#: GMT values shipped before the first IAM period (covers T_bar's 30-yr
#: window, the 10-yr window mean and the 10-yr lag).
N_HISTORY = 30


#: Plausible range of a GMT *anomaly* (degC relative to a baseline).
DELTA_GMT_RANGE: tuple[float, float] = (-5.0, 10.0)
#: Input kinds accepted by :func:`check_gmt_input`.
GMT_INPUT_KINDS: tuple[str, ...] = ("absolute", "delta")


def check_gmt_input(values, what: str = "T", kind: str = "absolute") -> None:
    """THE single input guard of the export layer (kind-aware).

    ``kind="absolute"`` (default; every default-library fit): values must be
    absolute degC GMT in :data:`ABSOLUTE_GMT_RANGE`. ``kind="delta"``: GMT
    anomalies in :data:`DELTA_GMT_RANGE` (anomaly-in forms ``AN*`` evaluated
    on Ta directly). Integration point for the Delta-T input interface
    (``tyler.anchoring`` ``Trajectory.kind`` / baseline): callers pass the
    trajectory kind here; absolute conversion stays upstream.
    """
    if kind not in GMT_INPUT_KINDS:
        raise ConfigurationError(f"kind must be one of {GMT_INPUT_KINDS}, got {kind!r}")
    arr = np.asarray(values, dtype=float)
    lo, hi = ABSOLUTE_GMT_RANGE if kind == "absolute" else DELTA_GMT_RANGE
    if arr.size and (np.nanmin(arr) < lo or np.nanmax(arr) > hi):
        if kind == "absolute":
            raise ConfigurationError(
                f"{what} must be absolute global-mean temperature in degC "
                f"({lo:g}-{hi:g}); got range [{np.nanmin(arr):.3g}, "
                f"{np.nanmax(arr):.3g}] -- an anomaly or wrong unit?"
            )
        raise ConfigurationError(
            f"{what} must be a GMT anomaly in degC ({lo:g}-{hi:g}); got range "
            f"[{np.nanmin(arr):.3g}, {np.nanmax(arr):.3g}] -- absolute GMT?"
        )


def check_absolute_gmt(values, what: str = "T") -> None:
    """Raise :class:`ConfigurationError` unless all values are absolute degC
    GMT in :data:`ABSOLUTE_GMT_RANGE` (the fits are in absolute GMT).
    Alias of :func:`check_gmt_input` with ``kind="absolute"``."""
    check_gmt_input(values, what, "absolute")


def extrapolation_flags(values, t_min: float, t_max: float) -> np.ndarray:
    """Boolean mask of values outside the training range ``[t_min, t_max]``."""
    arr = np.asarray(values, dtype=float)
    return (arr < float(t_min)) | (arr > float(t_max))


def _select_fits(fits: Sequence[FitResult], smooth_only: bool) -> list[FitResult]:
    if not smooth_only:
        return list(fits)
    return [f for f in fits if FORM_META[f.form].smooth_tier]


def is_gams_exportable(form: str) -> bool:
    """False for forms that read the non-causal ``SDD`` state (21-yr centred
    window): it is not a recursion, so neither the shipped-initial-state
    evaluator nor the GAMS template/model can reproduce it."""
    return not (required_inputs(form) & NONCAUSAL_INPUTS)


def check_gams_exportable(form: str) -> None:
    """Raise :class:`ConfigurationError` for a non-exportable (SDD) form."""
    bad = required_inputs(form) & NONCAUSAL_INPUTS
    if bad:
        raise ConfigurationError(
            f"form {form!r} reads the non-causal state(s) {sorted(bad)} "
            "(centred 21-yr window): it cannot be evaluated from shipped "
            "initial states nor exported to GAMS; use the Python evaluator "
            "on a full trajectory instead"
        )


def write_coefficients_csv(
    fits: Sequence[FitResult],
    path: Path,
    smooth_only: bool = False,
) -> Path:
    """Long coefficient table, schema of :func:`fits_to_dataframe` plus three
    per-form tag columns appended at the end:

    ``smooth_tier``     1 iff the form is solver-compatible (every term C^1 in
                        T and its states: no max/min/abs/hinge/indicator
                        kinks; see ``features.SMOOTH_TERMS``);
    ``gams_tier``       A / B / C (closed form / lags / recursive states);
    ``gams_exportable`` 0 for forms reading the non-causal ``SDD`` state --
                        the GAMS template evaluates their SDD terms as ZERO,
                        so such rows must not be used there (the template
                        aborts if it finds a non-zero SDD coefficient).

    ``smooth_only`` keeps only ``smooth_tier`` fits.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    chosen = _select_fits(fits, smooth_only)
    df = fits_to_dataframe(chosen)
    if len(df):
        meta = df["form"].map(FORM_META)
        df["smooth_tier"] = meta.map(lambda m: int(m.smooth_tier))
        df["gams_tier"] = meta.map(lambda m: m.gams_tier)
        df["gams_exportable"] = df["form"].map(lambda f: int(is_gams_exportable(f)))
        if not df["gams_exportable"].all():
            warnings.warn(
                "coefficients contain SDD (non-causal) forms; flagged "
                "gams_exportable=0 -- not usable in the GAMS template/model",
                UserWarning,
                stacklevel=2,
            )
        ext = df["form"].map(lambda f: FORM_META[f].library != "default")
        if ext.any():
            # v1.3 extended forms (only present when opted in): their terms /
            # links are not in the parameter template surrogate_eval.gms; use
            # the equation-mode export (write_gams_model) for them.
            df["gams_template_ok"] = (~ext).astype(int)
            df["link"] = df["form"].map(lambda f: FORM_META[f].link)
            links = {(f.iso3, f.indicator, f.climate_model): (f.link_lb, f.link_ub) for f in chosen}
            lu = [links[k] for k in zip(df["iso3"], df["indicator"], df["climate_model"])]
            df["link_lb"] = [v[0] for v in lu]
            df["link_ub"] = [v[1] for v in lu]
    else:
        df = df.assign(smooth_tier=[], gams_tier=[], gams_exportable=[])
    df.to_csv(path, index=False)
    return path


def write_validation_report(
    candidate_records: list[dict],
    fits: Sequence[FitResult],
    path: Path,
) -> Path:
    """Write a per-(group, form) record table plus a 'chosen' flag."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(candidate_records)
    chosen = {(f.iso3, f.indicator, f.climate_model): f.form for f in fits}
    if not df.empty:
        df["chosen"] = [
            chosen.get((r["iso3"], r["indicator"], r["climate_model"])) == r["form"]
            for _, r in df.iterrows()
        ]
    df.to_csv(path, index=False)
    return path


# ---------------------------------------------------------------------------
# Initial states and the Python mirror of the GAMS recursion
# ---------------------------------------------------------------------------

#: Recursive (path-dependent) states that need a shipped value at ``t0 - 1``.
#: Derived inputs (``T_bar``, ``T_lag*``, ``T_win*``) come from the shipped
#: GMT history instead.
_REC_PARAM_FREE: tuple[str, ...] = (
    *EWMA_LAMBDAS, "T_runmax", "CDD", "CUP", *VOL_LAMBDAS, *LMAX_MUS, "TSP", "DDM_90",
    *EXT_STATE_COLUMNS,
)
_REC_NAMES = frozenset(_REC_PARAM_FREE)

_STATES_COLUMNS = (
    "iso3", "indicator", "climate_model", "form", "start_year", "ssp",
    "state", "value",
)
_HISTORY_COLUMNS = ("climate_model", "ssp", "start_year", "lag", "year", "T")


def recursive_states_for(form: str) -> tuple[str, ...]:
    """Recursive states (incl. ``CE_q..``) a form needs at ``t0 - 1``; the
    running max is added whenever ``CDD`` / ``TSP`` / ``DDM_90`` / drawdown
    terms recurse on it."""
    req = required_inputs(form)
    out = {n for n in req if n in _REC_NAMES or n in CE_TERMS}
    if "T_runmax_lag1" in req:
        out.add("T_runmax")
    if out & {"CDD", "TSP", "DDM_90"}:
        out.add("T_runmax")
    return tuple(sorted(out))


def _ce_thetas(fit: FitResult, states: Sequence[str]) -> dict[str, float]:
    thetas = {}
    for s in states:
        if s in CE_TERMS:
            if s not in fit.knots or not np.isfinite(fit.knots[s]):
                raise ConfigurationError(
                    f"fit {fit.iso3}/{fit.indicator}/{fit.climate_model}/"
                    f"{fit.form}: CE threshold for {s!r} missing from knots"
                )
            thetas[s] = float(fit.knots[s])
    return thetas


def _history_series(
    paths: Mapping, climate_model: str, start_year: int, ssp: str | None
) -> tuple[str | None, np.ndarray, np.ndarray]:
    """``(ssp, years, values)`` of the model's GMT strictly before
    ``start_year`` (the training convention: the 1850-spliced path). Empty
    arrays (cold start) iff ``start_year`` is at/before the path's first year;
    :class:`DataError` if the path does not reach ``start_year - 1``."""
    keys = sorted(k for k in paths if k[0] == str(climate_model))
    if ssp is not None:
        keys = [k for k in keys if k[1] == str(ssp)]
    if not keys:
        raise DataError(
            f"no GMT path for climate_model={climate_model!r}"
            + (f", ssp={ssp!r}" if ssp is not None else "")
        )
    found = []
    for key in keys:
        years, vals = paths[key]
        years = np.asarray(years, dtype=np.int64)
        vals = np.asarray(vals, dtype=float)
        if years.size == 0:
            continue
        if start_year <= int(years[0]):
            return key[1], years[:0], vals[:0]
        keep = years < int(start_year)
        if int(years[keep][-1]) != start_year - 1:
            continue
        hy, hv = years[keep], vals[keep]
        if not np.all(np.diff(hy) == 1) or np.isnan(hv).any():
            raise DataError(f"GMT path {key} is not consecutive / has NaN before {start_year}")
        found.append((key[1], hy, hv))
    if not found:
        raise DataError(
            f"no GMT path of climate_model={climate_model!r} covers year "
            f"{start_year - 1} (needed to build the states at t0 - 1)"
        )
    if ssp is None and len(found) > 1:
        ref = found[0][2]
        for other, _, hv in found[1:]:
            if hv.shape != ref.shape or not np.allclose(hv, ref, rtol=0, atol=1e-12):
                raise ConfigurationError(
                    f"start_year {start_year} lies in the scenario period and the "
                    f"scenarios' histories differ ({found[0][0]!r} vs {other!r}) for "
                    f"climate_model={climate_model!r}: pass ssp= explicitly"
                )
    return found[0]


def _as_paths(gmt_paths) -> dict:
    return gmt_paths if isinstance(gmt_paths, dict) else gmt_paths_to_dict(gmt_paths)


def initial_history_frame(
    gmt_paths, start_year: int, climate_models: Sequence[str] | None = None,
    *, ssp: str | None = None,
) -> pd.DataFrame:
    """Last :data:`N_HISTORY` GMT values before ``start_year`` per climate
    model: columns ``climate_model, ssp, start_year, lag, year, T`` with
    ``T(lag k) = T(start_year - k)``. Fewer rows (or none) when the model's
    path starts later than ``start_year - N_HISTORY``."""
    paths = _as_paths(gmt_paths)
    models = sorted({k[0] for k in paths}) if climate_models is None else [
        str(m) for m in climate_models
    ]
    rows = []
    for model in models:
        used, hy, hv = _history_series(paths, model, int(start_year), ssp)
        for k in range(1, min(N_HISTORY, hy.size) + 1):
            rows.append(
                (model, used, int(start_year), k, int(hy[-k]), float(hv[-k]))
            )
    return pd.DataFrame(rows, columns=_HISTORY_COLUMNS)


def initial_states_frame(
    fits: Sequence[FitResult], gmt_paths, start_year: int, *, ssp: str | None = None,
) -> pd.DataFrame:
    """Recursive-state values at ``start_year - 1`` for every fit.

    One row per ``(group, form, state)`` with the states the form needs
    (:func:`recursive_states_for`): EWMA / running max / CDD / CUP / TVOL /
    LMAX / TSP / DDM / CE, computed over the model's whole spliced GMT path
    before ``start_year`` (1850 -> ``start_year - 1``, the training
    convention; CE uses the fit's frozen ``theta`` = its knot). A GAMS user
    starting in ``start_year`` therefore sees exactly the states the fit saw.
    ``ssp`` picks the path used when ``start_year`` lies in the scenario
    period (default: the first scenario that covers ``start_year - 1``).
    Starting at (or before) the path's first year is a *cold start*: no rows,
    the recursions initialise from the first value (Python convention).
    Non-exportable (SDD) fits are skipped with a warning.
    """
    paths = _as_paths(gmt_paths)
    cache: dict[str, tuple] = {}
    rows = []
    skipped = []
    for fit in fits:
        if not is_gams_exportable(fit.form):
            skipped.append(fit.form)
            continue
        states = recursive_states_for(fit.form)
        if not states:
            continue
        if fit.climate_model not in cache:
            used, hy, hv = _history_series(paths, fit.climate_model, int(start_year), ssp)
            last = (
                {k: v[-1] for k, v in build_path_state_features(hy, hv).items()}
                if hy.size else {}
            )
            cache[fit.climate_model] = (used, hv, last)
        used, hv, last = cache[fit.climate_model]
        if not last:
            continue  # cold start
        thetas = _ce_thetas(fit, states)
        for s in states:
            val = (
                float(cumulative_exceedance(hv, thetas[s])[-1])
                if s in thetas else float(last[s])
            )
            rows.append(
                (fit.iso3, fit.indicator, fit.climate_model, fit.form,
                 int(start_year), used, s, val)
            )
    if skipped:
        warnings.warn(
            f"initial_states_frame: skipped non-exportable SDD forms {sorted(set(skipped))}",
            UserWarning, stacklevel=2,
        )
    return pd.DataFrame(rows, columns=_STATES_COLUMNS)


def write_initial_states(
    fits: Sequence[FitResult], gmt_paths, start_year: int, out_dir: Path,
    *, ssp: str | None = None,
) -> tuple[Path, Path]:
    """Write ``initial_states.csv`` (:func:`initial_states_frame`) and
    ``initial_history.csv`` (:func:`initial_history_frame`) into ``out_dir``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sp, hp = out / "initial_states.csv", out / "initial_history.csv"
    initial_states_frame(fits, gmt_paths, start_year, ssp=ssp).to_csv(sp, index=False)
    models = sorted({f.climate_model for f in fits})
    initial_history_frame(gmt_paths, start_year, models, ssp=ssp).to_csv(hp, index=False)
    return sp, hp


def _states_dict(initial_states) -> dict[str, float] | None:
    if initial_states is None:
        return None
    if isinstance(initial_states, pd.DataFrame):
        return {str(r.state): float(r.value) for r in initial_states.itertuples()}
    return {str(k): float(v) for k, v in dict(initial_states).items()}


def _history_array(history) -> np.ndarray:
    """Oldest-first GMT history from an array or an ``initial_history`` frame."""
    if history is None:
        return np.zeros(0)
    if isinstance(history, pd.DataFrame):
        return history.sort_values("lag", ascending=False)["T"].to_numpy(dtype=float)
    return np.asarray(history, dtype=float).ravel()


def rollout_states(
    T: Sequence[float],
    needed: Sequence[str],
    initial_states: Mapping[str, float] | None = None,
    history: Sequence[float] | None = None,
    ce_thetas: Mapping[str, float] | None = None,
) -> dict[str, np.ndarray]:
    """Step-by-step mirror of the GAMS state equations.

    ``T`` are the absolute-degC GMT values of the model periods; ``history``
    the shipped values before the first period (oldest first, at most
    :data:`N_HISTORY` are used); ``initial_states`` the recursive states at
    ``t0 - 1`` (:func:`initial_states_frame`). With no history and no states
    (cold start) every recursion initialises from the first value exactly as
    ``features.build_path_state_features`` does. Padding conventions (equal
    to the Python fitter's):

    * ``T_lagK(t) = X[max(t - K, oldest)]`` -- the OLDEST available value
      (``T(t1)`` in a cold start), never the current T;
    * ``T_winK(t)`` = mean of the previous ``min(K, available)`` values; at the
      very first period (nothing before it) it is ``T(t)`` itself (the
      0/0 case, GAMS: ``/ max(1, min(ord-1, K))`` plus ``T(t)$(ord = 1)``);
    * ``T_bar(t)`` = mean of the last ``min(30, available)`` values incl. ``t``.
    """
    T = np.asarray(T, dtype=float)
    hist = _history_array(history)[-N_HISTORY:]
    init = _states_dict(initial_states)
    nh, n = hist.size, T.size
    warm = nh > 0
    if warm and init is None:
        raise ConfigurationError("history given without initial_states")
    if not warm and init:
        raise ConfigurationError("initial_states given without history (cold start has none)")
    thetas = dict(ce_thetas or {})
    needed = set(needed)
    rec = {n_ for n_ in needed if n_ in _REC_NAMES or n_ in CE_TERMS}
    if "T_runmax_lag1" in needed or rec & {"CDD", "TSP", "DDM_90"}:
        rec.add("T_runmax")
    if warm:
        missing = sorted(rec - set(init))
        if missing:
            raise ConfigurationError(f"initial_states lacks {missing}")
    for s in rec:
        if s in CE_TERMS and s not in thetas:
            raise ConfigurationError(f"ce_thetas lacks the threshold for {s!r}")
    X = np.concatenate((hist, T))
    cols = {name: np.empty(n) for name in needed | rec | {"T"}}
    cold_one = {*EWMA_LAMBDAS, *LMAX_MUS, "T_runmax", "SMAX"}  # cold init = first value
    prev: dict[str, float] = {}
    for p in range(n):
        i = nh + p
        tc = X[i]
        tp = X[i - 1] if i >= 1 else tc
        cur: dict[str, float] = {}

        def before(name: str) -> float:
            if p > 0:
                return prev[name]
            if warm:
                return init[name]
            return float(X[0]) if name in cold_one else 0.0

        if "T_runmax" in rec:
            cur["T_runmax"] = max(before("T_runmax"), tc)
        for s in rec:
            if s in EWMA_LAMBDAS:
                lam = EWMA_LAMBDAS[s]
                cur[s] = lam * before(s) + (1.0 - lam) * tc
            elif s in VOL_LAMBDAS:
                lam = VOL_LAMBDAS[s]
                cur[s] = lam * before(s) + (1.0 - lam) * (tc - tp) ** 2
            elif s in LMAX_MUS:
                mu = LMAX_MUS[s]
                cur[s] = max(tc, mu * before(s) + (1.0 - mu) * tc)
            elif s == "CDD":
                cur[s] = before(s) + (cur["T_runmax"] - tc)
            elif s == "CUP":
                cur[s] = before(s) + max(0.0, tc - tp)
            elif s == "TSP":
                cur[s] = 0.0 if tc >= cur["T_runmax"] - 1e-12 else before(s) + 1.0
            elif s == "DDM_90":
                cur[s] = DDM_RHO * before(s) + (cur["T_runmax"] - tc)
            elif s in CE_TERMS:
                cur[s] = (before(s) if (p > 0 or warm) else 0.0) + max(0.0, tc - thetas[s])
            elif s in RATE_LAMBDAS:
                lam = RATE_LAMBDAS[s]
                cur[s] = lam * before(s) + (1.0 - lam) * (tc - tp)
            elif s == "SMAX":
                if p == 0 and not warm:
                    cur[s] = tc
                else:
                    m0 = before(s)
                    cur[s] = m0 + SMAX_SCALE * float(np.logaddexp(0.0, (tc - m0) / SMAX_SCALE))
        cols["T"][p] = tc
        for s, v in cur.items():
            cols[s][p] = v
        if "T_runmax_lag1" in needed:
            cols["T_runmax_lag1"][p] = before("T_runmax")
        if "T_bar" in needed:
            cols["T_bar"][p] = X[max(0, i - 29): i + 1].mean()
        for k in (1, 2, 3, 5, 10):
            if f"T_lag{k}" in needed:
                cols[f"T_lag{k}"][p] = X[max(i - k, 0)]
        for k in (5, 10):
            if f"T_win{k}" in needed:
                cols[f"T_win{k}"][p] = tc if i == 0 else X[max(0, i - k): i].mean()
        prev = cur
    return {name: col for name, col in cols.items() if name in needed or name == "T"}


def evaluate_with_initial_states(
    fit: FitResult,
    T: Sequence[float],
    initial_states=None,
    history=None,
    *,
    warn_extrapolation: bool = True,
) -> np.ndarray:
    """Python reference of the exported GAMS evaluation: ``y_hat`` for a GMT
    path ``T`` (absolute degC, one value per period from the start year on)
    given the shipped ``initial_states`` / ``history`` (dict or the frames of
    :func:`initial_states_frame` / :func:`initial_history_frame`; both omitted
    = cold start at the path's first year).

    Reproduces ``features.evaluate`` on ``build_path_state_features`` of the
    1850-spliced path (the fit's own in-sample predictions) to ~1e-12,
    including the first periods. Raises :class:`ConfigurationError` for
    anomaly-looking inputs (:func:`check_absolute_gmt`) and non-exportable
    (SDD) forms; warns (``UserWarning``) when ``T`` leaves the training range
    ``[t_min, t_max]``.
    """
    check_gams_exportable(fit.form)
    T = np.asarray(T, dtype=float)
    check_absolute_gmt(T, "T")
    hist = _history_array(history)
    check_absolute_gmt(hist, "history")
    if warn_extrapolation and np.isfinite(fit.t_min) and np.isfinite(fit.t_max):
        flags = extrapolation_flags(T, fit.t_min, fit.t_max)
        if flags.any():
            warnings.warn(
                f"{int(flags.sum())} of {T.size} periods have T outside the "
                f"training range [{fit.t_min:.3g}, {fit.t_max:.3g}] "
                f"({fit.iso3}/{fit.indicator}/{fit.climate_model}/{fit.form}): "
                "extrapolation",
                UserWarning, stacklevel=2,
            )
    states = recursive_states_for(fit.form)
    needed = set(required_inputs(fit.form))
    inputs = rollout_states(
        T, needed, initial_states, hist, _ce_thetas(fit, states)
    )
    if FORM_LINKS.get(fit.form, "identity") != "identity":
        return _predict_form(
            fit.form, fit.coefficients, inputs, fit.knots, fit.scales,
            (fit.link_lb, fit.link_ub),
        )
    return evaluate(fit.coefficients, inputs, fit.knots, fit.scales)


GAMS_TEMPLATE = r"""$onText
Surrogate evaluation template.

Load coefficients.csv into 4-D parameters (coef / knot / scale) and evaluate
the indicator as a single linear combination of basis terms. Inactive
(form-excluded) terms default to zero, so the same expression works for
every one of the 256 candidate forms.

Inputs at runtime (provide as scalars or per-time-step parameters):
  T_input          : current-year GMT                        (all forms)
  T_bar_input      : 30-yr trailing mean of GMT              (Tier C: A/B/AK/KA/DEP/TP/RD)
  T_lag1..3_input  : GMT at year t-1 .. t-3                  (Tier B: L/D/LP/DS/X/XD/ACC)
  T_lag5_input     : GMT at year t-5                         (Tier B: LAGP/DH5)
  T_lag10_input    : GMT at year t-10                        (Tier B: LAGP/DH10)
  T_win5/10_input  : mean GMT over years t-5..t-1 / t-10..t-1 (Tier C: LW5/LW10)
  EWMA_xx_input    : EWMA states, lam in {.30,.50,.80,.90,.95,.99} (Tier C: EW*)
  RUNMAX_input     : running max of GMT along the trajectory (Tier C: MSF/DD/TD/RMK)
  RUNMAXL1_input   : running max at year t-1                 (Tier C: MSD1)
  CExx_input       : cumulative exceedance states at theta_q25/50/75/90 (Tier C: CE*)
  CDD_input        : cumulative drawdown sum(RUNMAX - T)     (Tier C: CDD/CDH)
  CUP_input        : cumulative positive increments sum(max(0, dT)) (Tier C: CUP)
  TVOL80/95_input  : gradient-volatility EWMAs, lam in {.80,.95} (Tier C: VOL*)
  LMAX95/99_input  : leaky running max, mu in {.95,.99}      (Tier C: LM*)
  TSP_input        : years since the last running-max peak   (Tier C: TSP)
  DDM90_input      : discounted drawdown memory (rho = 0.9)  (Tier C: DDM)

Tier-B lag inputs in a time-indexed model. Before the first period use the
shipped history (initial_history.csv); only if it is shorter than K pad with
the OLDEST available value (the trajectory's first value T('t1') in a cold
start) -- the Python convention, NOT the current T(t):
  T_lagK(t) = T(t-K)$(ord(t) > K) + T('t1')$(ord(t) <= K);   * cold start

Tier-C state recursions (one line each; initialise at the first period):
  EWMA_xx(t)  = lam*EWMA_xx(t-1) + (1-lam)*T(t);   * lam in {.30,.50,.80,.90,.95,.99}
  RUNMAX(t)   = max(RUNMAX(t-1), T(t));
  RUNMAXL1(t) = RUNMAX(t-1);
  T_win5(t)   = (sum(tt$(ord(tt) >= ord(t)-5  and ord(tt) < ord(t)), T(tt)) + T(t)$(ord(t) = 1))
                / max(1, min(ord(t)-1, 5));      * 0/0 at the first period -> T(t1)
  T_win10(t)  = (sum(tt$(ord(tt) >= ord(t)-10 and ord(tt) < ord(t)), T(tt)) + T(t)$(ord(t) = 1))
                / max(1, min(ord(t)-1, 10));
  (with shipped history the sums run over history + model periods; ord() then
   counts the history periods too)
  CExx(t)     = CExx(t-1) + max(0, T(t) - knot(...,'CE_qxx'));  * xx in {25,50,75,90}
  CDD(t)      = CDD(t-1) + (RUNMAX(t) - T(t));
  CUP(t)      = CUP(t-1) + max(0, T(t) - T(t-1));
  TVOLxx(t)   = lam*TVOLxx(t-1) + (1-lam)*sqr(T(t) - T(t-1));   * lam in {.80,.95}
  LMAXxx(t)   = max(T(t), mu*LMAXxx(t-1) + (1-mu)*T(t));        * mu in {.95,.99}
  TSP(t)      = (TSP(t-1) + 1)$(T(t) < RUNMAX(t));
  DDM90(t)    = 0.9*DDM90(t-1) + (RUNMAX(t) - T(t));
$offText

Sets
    iso3                "ISO-3 country codes"
    indicator           "climate-extreme indicator labels"
    climate_model       "climate model id (matches surrogate fit)"
    term / {term_set} /
    knot_linear(term)   "linear hinges max(0, T - k)"
    knot_squared(term)  "squared hinges max(0, T - k)^2"
    knot_cubed(term)    "cubed hinges max(0, T - k)^3 (RCS storage basis)"
    knot_tbar(term)     "hinge x adaptation max(0, T - k) * T_bar"
    centered(term)      "centered powers (T - c)^d"
    rbf(term)           "Gaussian bumps exp(-(T-c)^2 / (2 s^2))"
    lork(term)          "Lorentzian bumps 1/(1 + ((T-c)/s)^2)"
    aglk(term)          "left half-Gaussians exp(-max(0, c-T)^2/(2 s^2))"
    agrk(term)          "right half-Gaussians exp(-max(0, T-c)^2/(2 s^2))"
    sigk(term)          "logistic steps 1/(1 + exp(-(T-c)/s))"
    sigw(term)          "multi-scale logistic ladder (same formula, per-term s)"
    spk(term)           "softplus hinges s * log(1 + exp((T-c)/s))"
    ispk(term)          "monotone ramps min(1, max(0, (T-c)/s))"
    four_sin(term)      "Fourier sine features sin(pi (T-a)/s)"
    four_cos(term)      "Fourier cosine features cos(pi (T-a)/s)"
    gompk(term)         "Gompertz saturations exp(-exp(-(T-c)/s))"
    prbk(term)          "probit steps errorf((T-c)/s)"
    rickk(term)         "Ricker wavelets (1-z^2) exp(-z^2/2), z=(T-c)/s"
    sqhk(term)          "sqrt hinges sqrt(max(0, T-k))"
    mmk(term)           "Michaelis-Menten x/(1+x), x=max(0,(T-c)/s)"
    htk(term)           "heavy-tail saturations x/(1+x^2), x=max(0,(T-c)/s)"
    bcabk(term)         "bent cables (quadratic joint between two lines)"
    boxk(term)          "smooth boxcars sig((T-a)/s)(1-sig((T-b)/s)), s=(b-a)/4"
    ddk(term)           "drawdown hinges max(0, RUNMAX - T - d)"
    rmka(term)          "ratchet hinges max(0, RUNMAX - k)"
    cddk(term)          "cumulative-drawdown hinges max(0, CDD - c)"
    tpk(term)           "tensor hinges max(0, T-k) * max(0, T_bar-m)"
    tdk(term)           "tensor hinges max(0, T-k) * max(0, DDOWN-d)"
    ;
knot_linear(term)  = yes$(sameas(term,'T_above_k1') or sameas(term,'T_above_k2') or sameas(term,'T_above_k3')
                   or sameas(term,'T_above_k4') or sameas(term,'T_above_k5') or sameas(term,'T_above_k6')
                   or sameas(term,'T_above_k7') or sameas(term,'T_above_k8') or sameas(term,'T_above_k9')
                   or sameas(term,'T_above_k10') or sameas(term,'T_above_k11') or sameas(term,'T_above_k12'));
knot_squared(term) = yes$(sameas(term,'T_above_k1^2') or sameas(term,'T_above_k2^2') or sameas(term,'T_above_k3^2')
                   or sameas(term,'T_above_k4^2') or sameas(term,'T_above_k5^2') or sameas(term,'T_above_k6^2')
                   or sameas(term,'T_above_k7^2') or sameas(term,'T_above_k8^2'));
knot_cubed(term)   = yes$(sameas(term,'T_above_k1^3') or sameas(term,'T_above_k2^3') or sameas(term,'T_above_k3^3')
                   or sameas(term,'T_above_k4^3') or sameas(term,'T_above_k5^3') or sameas(term,'T_above_k6^3')
                   or sameas(term,'T_above_k7^3') or sameas(term,'T_above_k8^3') or sameas(term,'T_above_k9^3')
                   or sameas(term,'T_above_k10^3'));
knot_tbar(term)    = yes$(sameas(term,'T_above_k1*T_bar') or sameas(term,'T_above_k2*T_bar')
                       or sameas(term,'T_above_k3*T_bar'));
rbf(term)      = yes$(sameas(term,'rbf_1') or sameas(term,'rbf_2') or sameas(term,'rbf_3')
                   or sameas(term,'rbf_4') or sameas(term,'rbf_5') or sameas(term,'rbf_6')
                   or sameas(term,'rbf_7') or sameas(term,'rbf_8') or sameas(term,'rbf_9'));
lork(term)     = yes$(sameas(term,'lor_1') or sameas(term,'lor_2') or sameas(term,'lor_3')
                   or sameas(term,'lor_4') or sameas(term,'lor_5') or sameas(term,'lor_6')
                   or sameas(term,'lor_7'));
aglk(term)     = yes$(sameas(term,'agl_1') or sameas(term,'agl_2') or sameas(term,'agl_3'));
agrk(term)     = yes$(sameas(term,'agr_1') or sameas(term,'agr_2') or sameas(term,'agr_3'));
sigk(term)     = yes$(sameas(term,'sig_1') or sameas(term,'sig_2') or sameas(term,'sig_3')
                   or sameas(term,'sig_4') or sameas(term,'sig_5') or sameas(term,'sig_6')
                   or sameas(term,'sig_7'));
sigw(term)     = yes$(sameas(term,'sigw_1') or sameas(term,'sigw_2') or sameas(term,'sigw_3')
                   or sameas(term,'sigw_4') or sameas(term,'sigw_5'));
spk(term)      = yes$(sameas(term,'sp_1') or sameas(term,'sp_2') or sameas(term,'sp_3')
                   or sameas(term,'sp_4') or sameas(term,'sp_5') or sameas(term,'sp_6')
                   or sameas(term,'sp_7'));
ispk(term)     = yes$(sameas(term,'isp_1') or sameas(term,'isp_2') or sameas(term,'isp_3')
                   or sameas(term,'isp_4') or sameas(term,'isp_5') or sameas(term,'isp_6'));
four_sin(term) = yes$(sameas(term,'four_sin1') or sameas(term,'four_sin2') or sameas(term,'four_sin3'));
four_cos(term) = yes$(sameas(term,'four_cos1') or sameas(term,'four_cos2') or sameas(term,'four_cos3'));
gompk(term)    = yes$(sameas(term,'gomp_1') or sameas(term,'gomp_2') or sameas(term,'gomp_3')
                   or sameas(term,'gomp_4') or sameas(term,'gomp_5'));
prbk(term)     = yes$(sameas(term,'prb_1') or sameas(term,'prb_2') or sameas(term,'prb_3')
                   or sameas(term,'prb_4') or sameas(term,'prb_5'));
rickk(term)    = yes$(sameas(term,'rick_1') or sameas(term,'rick_2') or sameas(term,'rick_3')
                   or sameas(term,'rick_4') or sameas(term,'rick_5'));
sqhk(term)     = yes$(sameas(term,'sqh_1') or sameas(term,'sqh_2') or sameas(term,'sqh_3')
                   or sameas(term,'sqh_4') or sameas(term,'sqh_5'));
mmk(term)      = yes$(sameas(term,'mm_1') or sameas(term,'mm_2') or sameas(term,'mm_3')
                   or sameas(term,'mm_4') or sameas(term,'mm_5'));
htk(term)      = yes$(sameas(term,'ht_1') or sameas(term,'ht_2') or sameas(term,'ht_3')
                   or sameas(term,'ht_4') or sameas(term,'ht_5'));
bcabk(term)    = yes$(sameas(term,'bcab_1') or sameas(term,'bcab_2') or sameas(term,'bcab_3')
                   or sameas(term,'bcab_4') or sameas(term,'bcab_5'));
boxk(term)     = yes$(sameas(term,'box_1') or sameas(term,'box_2') or sameas(term,'box_3')
                   or sameas(term,'box_4'));
ddk(term)      = yes$(sameas(term,'D_above_d1') or sameas(term,'D_above_d2') or sameas(term,'D_above_d3')
                   or sameas(term,'D_above_d4'));
rmka(term)     = yes$(sameas(term,'M_above_m1') or sameas(term,'M_above_m2') or sameas(term,'M_above_m3'));
cddk(term)     = yes$(sameas(term,'CDD_above_c1') or sameas(term,'CDD_above_c2'));
tpk(term)      = yes$(sameas(term,'TP_11') or sameas(term,'TP_12') or sameas(term,'TP_21')
                   or sameas(term,'TP_22'));
tdk(term)      = yes$(sameas(term,'TD_11') or sameas(term,'TD_12') or sameas(term,'TD_21')
                   or sameas(term,'TD_22'));

Set smooth_term(term) "smooth-tier terms (C^1, no max/min/abs/hinge kinks)" / {smooth_set} /;

Parameters
    coef(iso3, indicator, climate_model, term)
    smooth_tier(iso3, indicator, climate_model)  "1 = chosen form is smooth tier (coefficients.csv smooth_tier)"
    knot(iso3, indicator, climate_model, term)   "primary frozen constant (knot/center/threshold)"
    scale(iso3, indicator, climate_model, term)  "secondary frozen constant (scale/width/2nd knot)"
    t_min(iso3, indicator, climate_model)
    t_max(iso3, indicator, climate_model)
    ;

* Load from coefficients.csv via csv2gdx / gdxxrw (per your toolchain).
* coef defaults to 0 -> inactive terms drop out automatically.

* Placeholder inputs: ABSOLUTE degC (the fits are in absolute GMT, 10-25 degC;
* an anomaly such as 3.0 aborts below). Replace with your model's values.
Scalar T_input        / 16.0 /;
Scalar T_bar_input    / 15.5 /;
Scalar T_lag1_input   / 15.95 /;
Scalar T_lag2_input   / 15.9 /;
Scalar T_lag3_input   / 15.85 /;
Scalar T_lag5_input   / 15.75 /;
Scalar T_lag10_input  / 15.5 /;
Scalar T_win5_input   / 15.9 /;
Scalar T_win10_input  / 15.75 /;
Scalar EWMA_30_input  / 15.97 /;
Scalar EWMA_50_input  / 15.95 /;
Scalar EWMA_80_input  / 15.8 /;
Scalar EWMA_90_input  / 15.7 /;
Scalar EWMA_95_input  / 15.6 /;
Scalar EWMA_99_input  / 15.5 /;
Scalar RUNMAX_input   / 16.0 /;
Scalar RUNMAXL1_input / 15.95 /;
Scalar CE25_input     / 20.0 /;
Scalar CE50_input     / 12.0 /;
Scalar CE75_input     / 4.0 /;
Scalar CE90_input     / 1.5 /;
Scalar CDD_input      / 6.0 /;
Scalar CUP_input      / 4.5 /;
Scalar TVOL80_input   / 0.04 /;
Scalar TVOL95_input   / 0.02 /;
Scalar LMAX95_input   / 16.0 /;
Scalar LMAX99_input   / 16.05 /;
Scalar TSP_input      / 12 /;
Scalar DDM90_input    / 1.4 /;
$if not set strict_extrap $set strict_extrap 0
Scalar strict_extrap  "1 = abort when T_input leaves [t_min, t_max], 0 = warn (gams --strict_extrap=1)" / %strict_extrap% /;

Parameter y_hat(iso3, indicator, climate_model);

alias(iso3, i); alias(indicator, j); alias(climate_model, m);

* --- safe scale ---------------------------------------------------------------
* `coef` defaulting to 0 is enough to drop an inactive term from a SUM, but the
* expression below still EVALUATES every family for every record, and `scale`
* sits in a denominator throughout (RBF widths, logistic slopes, Chebyshev
* spans, softplus/bent-cable/boxcar edges, exp rates). An inactive term's
* `scale` also defaults to 0, so every exported record used to hit a
* division by zero -- GAMS raises or yields UNDF, and the whole evaluation is
* lost even though the offending terms carry a zero coefficient.
*
* `scl` is `scale` with a default of 1 for absent terms: those terms then
* evaluate to a finite number which the zero coefficient multiplies away.
* Active terms are untouched (a fitted scale is never 0 -- see
* tyler.surrogate.export.write_coefficients_csv).
Parameter scl(iso3, indicator, climate_model, term) "scale, defaulting to 1";
scl(i, j, m, term) = 1;
scl(i, j, m, term)$(scale(i, j, m, term) <> 0) = scale(i, j, m, term);

* --- guards (v1.2) ---------------------------------------------------------------
* (1) absolute-degC guard: every temperature-like input must lie in 10-25 degC.
abort$(min(T_input, T_bar_input, T_lag1_input, T_lag2_input, T_lag3_input, T_lag5_input,
           T_lag10_input, T_win5_input, T_win10_input, EWMA_30_input, EWMA_50_input,
           EWMA_80_input, EWMA_90_input, EWMA_95_input, EWMA_99_input, RUNMAX_input,
           RUNMAXL1_input, LMAX95_input, LMAX99_input) < 10
       or max(T_input, T_bar_input, T_lag1_input, T_lag2_input, T_lag3_input, T_lag5_input,
           T_lag10_input, T_win5_input, T_win10_input, EWMA_30_input, EWMA_50_input,
           EWMA_80_input, EWMA_90_input, EWMA_95_input, EWMA_99_input, RUNMAX_input,
           RUNMAXL1_input, LMAX95_input, LMAX99_input) > 25)
      "temperature inputs must be ABSOLUTE degC (10-25); anomaly or wrong unit?";
* (2) extrapolation flag: T_input outside the group's training range [t_min, t_max].
Parameter extrap(iso3, indicator, climate_model) "1 if T_input is outside the training range";
extrap(i, j, m)$(t_max(i, j, m) > t_min(i, j, m)) = 1$(T_input < t_min(i, j, m) or T_input > t_max(i, j, m));
Scalar n_extrap "number of groups evaluated outside their training range";
n_extrap = sum((i, j, m), extrap(i, j, m));
abort$(strict_extrap and n_extrap > 0) "T_input outside the training range of a fitted group";
display n_extrap;
* (3) SDD forms (non-causal centred-window state) cannot be evaluated here.
abort$(sum((i, j, m), abs(coef(i, j, m, 'SDDOWN')) + abs(coef(i, j, m, 'T*SDDOWN'))
                     + abs(coef(i, j, m, 'SD_above_d1')) + abs(coef(i, j, m, 'SD_above_d2'))) > 0)
      "coefficients contain SDD forms (gams_exportable = 0): not supported";

y_hat(i, j, m) =
        coef(i, j, m, 'intercept')
* --- polynomial in T ---------------------------------------------------------
      + coef(i, j, m, 'T')           * T_input
      + coef(i, j, m, 'T^2')         * power(T_input, 2)
      + coef(i, j, m, 'T^3')         * power(T_input, 3)
      + coef(i, j, m, 'T^4')         * power(T_input, 4)
      + coef(i, j, m, 'T^5')         * power(T_input, 5)
      + coef(i, j, m, 'Tc')          * (T_input - knot(i, j, m, 'Tc'))
      + coef(i, j, m, 'Tc^2')        * power(T_input - knot(i, j, m, 'Tc^2'), 2)
      + coef(i, j, m, 'Tc^3')        * power(T_input - knot(i, j, m, 'Tc^3'), 3)
      + coef(i, j, m, 'Tc^4')        * power(T_input - knot(i, j, m, 'Tc^4'), 4)
      + coef(i, j, m, 'Tc^5')        * power(T_input - knot(i, j, m, 'Tc^5'), 5)
      + coef(i, j, m, 'cheb_1')      * ((2*(T_input - knot(i, j, m, 'cheb_1'))/scl(i, j, m, 'cheb_1') - 1))
      + coef(i, j, m, 'cheb_2')      * (2*sqr((2*(T_input - knot(i, j, m, 'cheb_2'))/scl(i, j, m, 'cheb_2') - 1)) - 1)
      + coef(i, j, m, 'cheb_3')      * (4*power((2*(T_input - knot(i, j, m, 'cheb_3'))/scl(i, j, m, 'cheb_3') - 1),3) - 3*(2*(T_input - knot(i, j, m, 'cheb_3'))/scl(i, j, m, 'cheb_3') - 1))
      + coef(i, j, m, 'cheb_4')      * (8*power((2*(T_input - knot(i, j, m, 'cheb_4'))/scl(i, j, m, 'cheb_4') - 1),4) - 8*sqr((2*(T_input - knot(i, j, m, 'cheb_4'))/scl(i, j, m, 'cheb_4') - 1)) + 1)
      + coef(i, j, m, 'cheb_5')      * (16*power((2*(T_input - knot(i, j, m, 'cheb_5'))/scl(i, j, m, 'cheb_5') - 1),5) - 20*power((2*(T_input - knot(i, j, m, 'cheb_5'))/scl(i, j, m, 'cheb_5') - 1),3) + 5*(2*(T_input - knot(i, j, m, 'cheb_5'))/scl(i, j, m, 'cheb_5') - 1))
      + coef(i, j, m, 'cheb_6')      * (32*power((2*(T_input - knot(i, j, m, 'cheb_6'))/scl(i, j, m, 'cheb_6') - 1),6) - 48*power((2*(T_input - knot(i, j, m, 'cheb_6'))/scl(i, j, m, 'cheb_6') - 1),4) + 18*sqr((2*(T_input - knot(i, j, m, 'cheb_6'))/scl(i, j, m, 'cheb_6') - 1)) - 1)
      + coef(i, j, m, 'cheb_7')      * (64*power((2*(T_input - knot(i, j, m, 'cheb_7'))/scl(i, j, m, 'cheb_7') - 1),7) - 112*power((2*(T_input - knot(i, j, m, 'cheb_7'))/scl(i, j, m, 'cheb_7') - 1),5) + 56*power((2*(T_input - knot(i, j, m, 'cheb_7'))/scl(i, j, m, 'cheb_7') - 1),3) - 7*(2*(T_input - knot(i, j, m, 'cheb_7'))/scl(i, j, m, 'cheb_7') - 1))
* --- memoryless flexible bases ----------------------------------------------
      + coef(i, j, m, 'logT')        * log(max(T_input, 1e-3))
      + coef(i, j, m, 'T*logT')      * T_input * log(max(T_input, 1e-3))
      + coef(i, j, m, 'exp_pos')     * exp( (T_input - knot(i, j, m, 'exp_pos'))   / scl(i, j, m, 'exp_pos'))
      + coef(i, j, m, 'exp_neg')     * exp(-(T_input - knot(i, j, m, 'exp_neg'))   / scl(i, j, m, 'exp_neg'))
      + coef(i, j, m, 'exp_pos_w')   * exp( (T_input - knot(i, j, m, 'exp_pos_w')) / scl(i, j, m, 'exp_pos_w'))
      + sum(rbf,      coef(i, j, m, rbf)
                      * exp(-sqr(T_input - knot(i, j, m, rbf)) / (2 * sqr(scl(i, j, m, rbf)))))
      + sum(lork,     coef(i, j, m, lork)
                      / (1 + sqr((T_input - knot(i, j, m, lork)) / scl(i, j, m, lork))))
      + sum(aglk,     coef(i, j, m, aglk)
                      * exp(-sqr(max(0, knot(i, j, m, aglk) - T_input) / scl(i, j, m, aglk)) / 2))
      + sum(agrk,     coef(i, j, m, agrk)
                      * exp(-sqr(max(0, T_input - knot(i, j, m, agrk)) / scl(i, j, m, agrk)) / 2))
      + sum(sigk,     coef(i, j, m, sigk)
                      / (1 + exp(-(T_input - knot(i, j, m, sigk)) / scl(i, j, m, sigk))))
      + sum(sigw,     coef(i, j, m, sigw)
                      / (1 + exp(-(T_input - knot(i, j, m, sigw)) / scl(i, j, m, sigw))))
      + sum(spk,      coef(i, j, m, spk) * scl(i, j, m, spk)
                      * log(1 + exp((T_input - knot(i, j, m, spk)) / scl(i, j, m, spk))))
      + sum(ispk,     coef(i, j, m, ispk)
                      * min(1, max(0, (T_input - knot(i, j, m, ispk)) / scl(i, j, m, ispk))))
      + sum(four_sin, coef(i, j, m, four_sin)
                      * sin(pi * (T_input - knot(i, j, m, four_sin)) / scl(i, j, m, four_sin)))
      + sum(four_cos, coef(i, j, m, four_cos)
                      * cos(pi * (T_input - knot(i, j, m, four_cos)) / scl(i, j, m, four_cos)))
      + sum(gompk,    coef(i, j, m, gompk)
                      * exp(-exp(min(-(T_input - knot(i, j, m, gompk)) / scl(i, j, m, gompk), 50))))
      + sum(prbk,     coef(i, j, m, prbk)
                      * errorf((T_input - knot(i, j, m, prbk)) / scl(i, j, m, prbk)))
      + sum(rickk,    coef(i, j, m, rickk)
                      * (1 - sqr((T_input - knot(i, j, m, rickk)) / scl(i, j, m, rickk)))
                      * exp(-sqr((T_input - knot(i, j, m, rickk)) / scl(i, j, m, rickk)) / 2))
      + sum(sqhk,     coef(i, j, m, sqhk)
                      * sqrt(max(0, T_input - knot(i, j, m, sqhk))))
      + sum(mmk,      coef(i, j, m, mmk)
                      * max(0, (T_input - knot(i, j, m, mmk)) / scl(i, j, m, mmk))
                      / (1 + max(0, (T_input - knot(i, j, m, mmk)) / scl(i, j, m, mmk))))
      + sum(htk,      coef(i, j, m, htk)
                      * max(0, (T_input - knot(i, j, m, htk)) / scl(i, j, m, htk))
                      / (1 + sqr(max(0, (T_input - knot(i, j, m, htk)) / scl(i, j, m, htk)))))
      + sum(bcabk,    coef(i, j, m, bcabk)
                      * (sqr(max(0, min(T_input - knot(i, j, m, bcabk) + scl(i, j, m, bcabk),
                                        2 * scl(i, j, m, bcabk)))) / (4 * scl(i, j, m, bcabk))
                         + max(0, T_input - knot(i, j, m, bcabk) - scl(i, j, m, bcabk))))
      + sum(boxk,     coef(i, j, m, boxk)
                      / (1 + exp(-(T_input - knot(i, j, m, boxk))
                                 / ((scl(i, j, m, boxk) - knot(i, j, m, boxk)) / 4)))
                      * (1 - 1 / (1 + exp(-(T_input - scl(i, j, m, boxk))
                                          / ((scl(i, j, m, boxk) - knot(i, j, m, boxk)) / 4)))))
* --- adaptation (T_bar state) -------------------------------------------------
      + coef(i, j, m, 'T_bar')       * T_bar_input
      + coef(i, j, m, 'T_bar^2')     * power(T_bar_input, 2)
      + coef(i, j, m, 'T*T_bar')     * T_input * T_bar_input
      + coef(i, j, m, 'T*T_bar^2')   * T_input * power(T_bar_input, 2)
      + coef(i, j, m, 'T^2*T_bar')   * power(T_input, 2) * T_bar_input
      + coef(i, j, m, 'T^3*T_bar')   * power(T_input, 3) * T_bar_input
      + coef(i, j, m, 'T^4*T_bar')   * power(T_input, 4) * T_bar_input
      + coef(i, j, m, 'dep_pos')     * max(0, T_input - T_bar_input)
      + coef(i, j, m, 'dep_neg')     * max(0, T_bar_input - T_input)
      + coef(i, j, m, 'T*dep_pos')   * T_input * max(0, T_input - T_bar_input)
      + coef(i, j, m, 'T*dep_neg')   * T_input * max(0, T_bar_input - T_input)
* --- hinges in T ---------------------------------------------------------------
      + sum(knot_linear,  coef(i, j, m, knot_linear)
                          * max(0, T_input - knot(i, j, m, knot_linear)))
      + sum(knot_squared, coef(i, j, m, knot_squared)
                          * power(max(0, T_input - knot(i, j, m, knot_squared)), 2))
      + sum(knot_cubed,   coef(i, j, m, knot_cubed)
                          * power(max(0, T_input - knot(i, j, m, knot_cubed)), 3))
      + sum(knot_tbar,    coef(i, j, m, knot_tbar)
                          * max(0, T_input - knot(i, j, m, knot_tbar)) * T_bar_input)
      + coef(i, j, m, 'T_above_k1*dT')
                          * max(0, T_input - knot(i, j, m, 'T_above_k1*dT'))
                          * (T_input - T_lag1_input)
      + coef(i, j, m, 'T_above_k1*dT_pos')
                          * max(0, T_input - knot(i, j, m, 'T_above_k1*dT_pos'))
                          * max(0, T_input - T_lag1_input)
      + coef(i, j, m, 'T_above_k1*dT_neg')
                          * max(0, T_input - knot(i, j, m, 'T_above_k1*dT_neg'))
                          * max(0, T_lag1_input - T_input)
* --- lags (Tier B) ---------------------------------------------------------------
      + coef(i, j, m, 'T_lag1')      * T_lag1_input
      + coef(i, j, m, 'T_lag2')      * T_lag2_input
      + coef(i, j, m, 'T_lag3')      * T_lag3_input
      + coef(i, j, m, 'T_lag5')      * T_lag5_input
      + coef(i, j, m, 'T_lag10')     * T_lag10_input
      + coef(i, j, m, 'dT')          * (T_input - T_lag1_input)
      + coef(i, j, m, 'dT_lag1')     * (T_lag1_input - T_lag2_input)
      + coef(i, j, m, 'd2T')         * (T_input - 2*T_lag1_input + T_lag2_input)
      + coef(i, j, m, 'dT_pos')      * max(0, T_input - T_lag1_input)
      + coef(i, j, m, 'dT_neg')      * max(0, T_lag1_input - T_input)
      + coef(i, j, m, 'dT3_pos')     * max(0, T_input - T_lag3_input)
      + coef(i, j, m, 'dT3_neg')     * max(0, T_lag3_input - T_input)
      + coef(i, j, m, 'dT5_pos')     * max(0, T_input - T_lag5_input)
      + coef(i, j, m, 'dT5_neg')     * max(0, T_lag5_input - T_input)
      + coef(i, j, m, 'dT10_pos')    * max(0, T_input - T_lag10_input)
      + coef(i, j, m, 'dT10_neg')    * max(0, T_lag10_input - T_input)
      + coef(i, j, m, 'T*T_lag1')    * T_input * T_lag1_input
      + coef(i, j, m, 'T_lag1^2')    * power(T_lag1_input, 2)
      + coef(i, j, m, 'T*dT')        * T_input * (T_input - T_lag1_input)
      + coef(i, j, m, 'dT^2')        * sqr(T_input - T_lag1_input)
      + coef(i, j, m, 'sigT*dT')     * (T_input - T_lag1_input)
                                     / (1 + exp(-(T_input - knot(i, j, m, 'sigT*dT'))
                                                / scl(i, j, m, 'sigT*dT')))
      + coef(i, j, m, 'sigT*dT_neg') * max(0, T_lag1_input - T_input)
                                     / (1 + exp(-(T_input - knot(i, j, m, 'sigT*dT_neg'))
                                                / scl(i, j, m, 'sigT*dT_neg')))
      + coef(i, j, m, 'dT*T_bar')    * (T_input - T_lag1_input) * T_bar_input
* --- memory states (Tier C) --------------------------------------------------------
      + coef(i, j, m, 'EWMA_30')     * EWMA_30_input
      + coef(i, j, m, 'dep30_pos')   * max(0, T_input - EWMA_30_input)
      + coef(i, j, m, 'dep30_neg')   * max(0, EWMA_30_input - T_input)
      + coef(i, j, m, 'EWMA_50')     * EWMA_50_input
      + coef(i, j, m, 'dep50_pos')   * max(0, T_input - EWMA_50_input)
      + coef(i, j, m, 'dep50_neg')   * max(0, EWMA_50_input - T_input)
      + coef(i, j, m, 'EWMA_80')     * EWMA_80_input
      + coef(i, j, m, 'dep80_pos')   * max(0, T_input - EWMA_80_input)
      + coef(i, j, m, 'dep80_neg')   * max(0, EWMA_80_input - T_input)
      + coef(i, j, m, 'EWMA_90')     * EWMA_90_input
      + coef(i, j, m, 'dep90_pos')   * max(0, T_input - EWMA_90_input)
      + coef(i, j, m, 'dep90_neg')   * max(0, EWMA_90_input - T_input)
      + coef(i, j, m, 'EWMA_95')     * EWMA_95_input
      + coef(i, j, m, 'dep95_pos')   * max(0, T_input - EWMA_95_input)
      + coef(i, j, m, 'dep95_neg')   * max(0, EWMA_95_input - T_input)
      + coef(i, j, m, 'EWMA_99')     * EWMA_99_input
      + coef(i, j, m, 'dep99_pos')   * max(0, T_input - EWMA_99_input)
      + coef(i, j, m, 'dep99_neg')   * max(0, EWMA_99_input - T_input)
      + coef(i, j, m, 'T*EWMA_80')   * T_input * EWMA_80_input
      + coef(i, j, m, 'T_win5')      * T_win5_input
      + coef(i, j, m, 'win5_pos')    * max(0, T_input - T_win5_input)
      + coef(i, j, m, 'win5_neg')    * max(0, T_win5_input - T_input)
      + coef(i, j, m, 'T_win10')     * T_win10_input
      + coef(i, j, m, 'win10_pos')   * max(0, T_input - T_win10_input)
      + coef(i, j, m, 'win10_neg')   * max(0, T_win10_input - T_input)
      + coef(i, j, m, 'DDOWN')       * (RUNMAX_input - T_input)
      + coef(i, j, m, 'T*DDOWN')     * T_input * (RUNMAX_input - T_input)
      + coef(i, j, m, 'DDOWN^2')     * sqr(RUNMAX_input - T_input)
      + coef(i, j, m, 'dDDOWN')      * ((RUNMAX_input - T_input) - (RUNMAXL1_input - T_lag1_input))
      + coef(i, j, m, 'DDOWN*dT')    * (RUNMAX_input - T_input) * (T_input - T_lag1_input)
      + sum(ddk, coef(i, j, m, ddk)
                 * max(0, RUNMAX_input - T_input - knot(i, j, m, ddk)))
      + coef(i, j, m, 'CE_q25')      * CE25_input
      + coef(i, j, m, 'CE_q50')      * CE50_input
      + coef(i, j, m, 'CE_q75')      * CE75_input
      + coef(i, j, m, 'CE_q90')      * CE90_input
      + coef(i, j, m, 'T*CE_q50')    * T_input * CE50_input
      + coef(i, j, m, 'CDD')         * CDD_input
      + coef(i, j, m, 'T*CDD')       * T_input * CDD_input
      + sum(cddk, coef(i, j, m, cddk)
                  * max(0, CDD_input - knot(i, j, m, cddk)))
      + coef(i, j, m, 'CUP')         * CUP_input
      + coef(i, j, m, 'T*CUP')       * T_input * CUP_input
      + coef(i, j, m, 'TVOL_80')     * TVOL80_input
      + coef(i, j, m, 'TVOL_95')     * TVOL95_input
      + coef(i, j, m, 'sqrtV_80')    * sqrt(TVOL80_input)
      + coef(i, j, m, 'T*TVOL_80')   * T_input * TVOL80_input
      + coef(i, j, m, 'LDD_95')      * (LMAX95_input - T_input)
      + coef(i, j, m, 'LDD_99')      * (LMAX99_input - T_input)
      + coef(i, j, m, 'T*LDD_95')    * T_input * (LMAX95_input - T_input)
      + sum(rmka, coef(i, j, m, rmka)
                  * max(0, RUNMAX_input - knot(i, j, m, rmka)))
      + coef(i, j, m, 'TSP')         * TSP_input
      + coef(i, j, m, 'DDM_90')      * DDM90_input
      + coef(i, j, m, 'dep_pos*DDOWN')
                                     * max(0, T_input - T_bar_input)
                                     * (RUNMAX_input - T_input)
* --- tensor hinges -------------------------------------------------------------------
      + sum(tpk, coef(i, j, m, tpk)
                 * max(0, T_input - knot(i, j, m, tpk))
                 * max(0, T_bar_input - scl(i, j, m, tpk)))
      + sum(tdk, coef(i, j, m, tdk)
                 * max(0, T_input - knot(i, j, m, tdk))
                 * max(0, RUNMAX_input - T_input - scl(i, j, m, tdk)));
"""


def write_gams_template(path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    term_set = ", ".join(f"'{t}'" for t in ALL_TERMS)
    smooth_set = ", ".join(f"'{t}'" for t in ALL_TERMS if t in SMOOTH_TERMS)
    path.write_text(
        GAMS_TEMPLATE.replace("{term_set}", term_set).replace("{smooth_set}", smooth_set)
    )
    return path


# ---------------------------------------------------------------------------
# GAMS equation-mode model (smooth tier)
# ---------------------------------------------------------------------------

#: Input columns that equation mode can express as GAMS state equations.
_SMOOTH_STATE_INPUTS = frozenset(
    {"T_bar", "T_win5", "T_win10", *(f"T_lag{k}" for k in (1, 2, 3, 5, 10)),
     *EWMA_LAMBDAS, *VOL_LAMBDAS, *EXT_STATE_COLUMNS}
)


def _chebyshev_poly(x: str, k: int) -> str:
    from numpy.polynomial import chebyshev as _cheb

    coefs = _cheb.cheb2poly([0] * k + [1])
    parts = []
    for d, c in enumerate(coefs):
        c = int(round(c))
        if c == 0:
            continue
        mon = "1" if d == 0 else (x if d == 1 else f"power({x},{d})")
        parts.append(f"({c})*{mon}")
    return "(" + " + ".join(parts) + ")"


def smooth_term_gams(
    term: str,
    S: Callable[[str], str],
    K: Callable[[str], str],
    SC: Callable[[str], str],
) -> str:
    """GAMS expression of one :data:`~tyler.surrogate.features.SMOOTH_TERMS`
    basis column. ``S(name)`` returns the GAMS reference of an input
    (``'T'``, ``'T_bar'``, ``'T_lag1'``, ``'EWMA_80'`` ...); ``K(term)`` /
    ``SC(term)`` those of the term's frozen knot / scale. Raises
    :class:`ConfigurationError` for a term outside the smooth tier."""
    T = S("T")
    k = lambda: K(term)  # noqa: E731
    s = lambda: SC(term)  # noqa: E731
    z = lambda: f"(({T}-{k()})/{s()})"  # noqa: E731
    if term in POLY_DEGREE:
        d = POLY_DEGREE[term]
        return T if d == 1 else f"power({T},{d})"
    if term in CENTERED_DEGREE:
        d = CENTERED_DEGREE[term]
        return f"({T}-{k()})" if d == 1 else f"power({T}-{k()},{d})"
    if term in CHEB_DEGREE:
        return _chebyshev_poly(f"(2*({T}-{k()})/{s()}-1)", CHEB_DEGREE[term])
    if term == "logT":
        return f"log({T})"
    if term == "T*logT":
        return f"{T}*log({T})"
    if term in ("exp_pos", "exp_pos_w"):
        return f"exp({z()})"
    if term == "exp_neg":
        return f"exp(-{z()})"
    if term in RBF_TERMS:
        return f"exp(-0.5*sqr({z()}))"
    if term in LOR_TERMS:
        return f"(1/(1+sqr({z()})))"
    if term in SIG_TERMS or term in SIGW_TERMS:
        return f"(1/(1+exp(-{z()})))"
    if term in SP_TERMS:
        return f"({s()}*log(1+exp({z()})))"
    if term in FOURIER_TERMS:
        fn = "sin" if "sin" in term else "cos"
        return f"{fn}(pi*{z()})"
    if term in GOMP_TERMS:
        # no min() clip here: equation-mode terms must be smooth (GAMS rejects min/max in an
        # NLP, error $61). The Python clip at 50 only acts where exp(-exp(50)) == 0.0 in double
        # precision, so the unclipped expression is numerically identical.
        return f"exp(-exp(-{z()}))"
    if term in PROBIT_TERMS:
        return f"errorf({z()})"
    if term in RICKER_TERMS:
        return f"((1-sqr({z()}))*exp(-0.5*sqr({z()})))"
    if term in BOX_TERMS:
        w = f"(({s()}-{k()})/4)"
        return (
            f"((1/(1+exp(-({T}-{k()})/{w})))"
            f"*(1-1/(1+exp(-({T}-{s()})/{w}))))"
        )
    tb = lambda: S("T_bar")  # noqa: E731
    l1 = lambda: S("T_lag1")  # noqa: E731
    simple = {
        "T_bar": lambda: tb(),
        "T_bar^2": lambda: f"sqr({tb()})",
        "T*T_bar": lambda: f"{T}*{tb()}",
        "T*T_bar^2": lambda: f"{T}*sqr({tb()})",
        "T^2*T_bar": lambda: f"sqr({T})*{tb()}",
        "T^3*T_bar": lambda: f"power({T},3)*{tb()}",
        "T^4*T_bar": lambda: f"power({T},4)*{tb()}",
        "dT": lambda: f"({T}-{l1()})",
        "dT_lag1": lambda: f"({l1()}-{S('T_lag2')})",
        "d2T": lambda: f"({T}-2*{l1()}+{S('T_lag2')})",
        "T*T_lag1": lambda: f"{T}*{l1()}",
        "T_lag1^2": lambda: f"sqr({l1()})",
        "T*dT": lambda: f"{T}*({T}-{l1()})",
        "dT^2": lambda: f"sqr({T}-{l1()})",
        "sigT*dT": lambda: f"((1/(1+exp(-{z()})))*({T}-{l1()}))",
        "dT*T_bar": lambda: f"(({T}-{l1()})*{tb()})",
        "T*EWMA_80": lambda: f"{T}*{S('EWMA_80')}",
        "T*TVOL_80": lambda: f"{T}*{S('TVOL_80')}",
    }
    if term in simple:
        return simple[term]()
    if term in ("T_lag1", "T_lag2", "T_lag3", "T_lag5", "T_lag10"):
        return S(term)
    if term in EWMA_LEVEL_TERMS or term in WINDOW_LEVEL_TERMS or term in (
        "TVOL_80", "TVOL_95",
    ):
        return S(term)
    if term in EXT_SMOOTH_TERMS:
        return _ext_term_gams(term, S, k, s)
    raise ConfigurationError(
        f"term {term!r} is not smooth tier: no GAMS equation-mode expression"
    )


def _ext_term_gams(term: str, S, k, s) -> str:
    """GAMS expressions of the v1.3 extended (smooth) terms."""
    T = S("T")
    if term in ("spdep_pos", "spdep_neg", "spdep80_pos", "spdep80_neg"):
        ref = S("T_bar" if term.startswith("spdep_") else "EWMA_80")
        sign = "" if term.endswith("_pos") else "-"
        return f"({s()}*log(1+exp({sign}({T}-{ref})/{s()})))"
    if term in ("spdT_pos", "spdT_neg"):
        sign = "" if term.endswith("_pos") else "-"
        return f"({s()}*log(1+exp({sign}({T}-{S('T_lag1')})/{s()})))"
    sdn = f"({S('SMAX')}-{T})"
    ta = f"({T}-{k()})" if term.startswith("Ta") else ""
    table = {
        "SDN": lambda: sdn,
        "T*SDN": lambda: f"{T}*{sdn}",
        "SDN^2": lambda: f"sqr{sdn}",
        "RATE_80": lambda: S("RATE_80"),
        "RATE_90": lambda: S("RATE_90"),
        "T*RATE_80": lambda: f"{T}*{S('RATE_80')}",
        "T*RATE_90": lambda: f"{T}*{S('RATE_90')}",
        "T_bar*RATE_80": lambda: f"{S('T_bar')}*{S('RATE_80')}",
        "Ta": lambda: ta,
        "Ta^2": lambda: f"sqr{ta}",
        "Ta^3": lambda: f"power{ta[:-1]},3)",
        "Ta*RATE_80": lambda: f"{ta}*{S('RATE_80')}",
    }
    if term in table:
        return table[term]()
    raise ConfigurationError(f"no GAMS expression for extended term {term!r}")


_GAMS_KEYWORDS = frozenset(
    """sum prod smin smax ord card max min abs sqr sqrt power exp log log10 sin
    cos tan errorf mod round floor ceil sign sameas yes no and or not xor eps
    inf na undf pi abort display solve using option loop if else then elseif
    endif endloop while repeat until for do to by in ne eq lt gt le ge""".split()
)
_DECL_RE = re.compile(
    r"^\s*(?:(?:positive|negative|binary|integer|free)\s+)?"
    r"(sets?|parameters?|scalars?|variables?|equations?|alias|models?)\b",
    re.IGNORECASE,
)


#: GAMS rejects source lines longer than this (error 98).
GAMS_MAX_LINE = 80000


def _split_top(text: str) -> list[str]:
    depth, cur, out = 0, "", []
    for ch in text:
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(cur)
            cur = ""
        else:
            cur += ch
    out.append(cur)
    return out


def _expand_labels(block: str) -> set[str]:
    labels: set[str] = set()
    for tok in re.findall(r"'[^'\n]*'|[^\s,]+", block):
        tok = tok.strip("'")
        m = re.fullmatch(r"([A-Za-z_]+)(\d+)\*([A-Za-z_]+)(\d+)", tok)
        if m and m.group(1) == m.group(3):
            labels.update(f"{m.group(1)}{i}".lower() for i in range(int(m.group(2)), int(m.group(4)) + 1))
        elif tok:
            labels.add(tok.lower())
    return labels


def gams_lint(text: str) -> list[str]:
    """Light syntactic check of a ``.gms`` text; returns a list of problems.

    Checks: lines longer than :data:`GAMS_MAX_LINE`; statements terminated by
    ``;`` (also: two equation definitions in one statement); balanced
    parentheses; every identifier is declared (``Set`` / ``Parameter`` /
    ``Scalar`` / ``Variable`` / ``Equation`` / ``Alias`` / ``Model``), a GAMS
    function/keyword or an attribute; arity of declared symbols at their uses;
    quoted set elements used in statements exist in some ``Set`` data; every
    declared equation is defined (``name(..).. lhs =e= rhs``) and, when a
    ``Model`` is declared, listed in it. Not a GAMS parser -- it exists because
    GAMS is usually not installed where the export is tested.
    """
    problems: list[str] = []
    for n, ln in enumerate(text.splitlines(), 1):
        if len(ln) > GAMS_MAX_LINE:
            problems.append(f"line {n} has {len(ln)} chars (> {GAMS_MAX_LINE})")
    text = re.sub(r"(?is)^\s*\$ontext.*?^\s*\$offtext[^\n]*$", "", text, flags=re.M)
    lines = []
    for ln in text.splitlines():
        if ln.startswith("*") or ln.lstrip().startswith("$"):
            continue
        lines.append(re.sub(r"\"[^\"\n]*\"", " ", ln))
    body = "\n".join(lines)
    stmts = body.split(";")
    if stmts[-1].strip():
        problems.append(f"unterminated final statement: {stmts[-1].strip()[:60]!r}")
    stmts = stmts[:-1]
    declared: set[str] = set()
    arity: dict[str, int] = {}
    equations: set[str] = set()
    labels: set[str] = set()
    model_members: set[str] = set()
    have_model = False
    defined: set[str] = set()
    uses: list[tuple[str, str]] = []
    used_labels: list[tuple[str, str]] = []
    arity_uses: list[tuple[str, int, str]] = []
    ident = re.compile(r"[A-Za-z_]\w*")
    for st in stmts:
        head = " ".join(st.split())[:50]
        if st.count("(") != st.count(")"):
            problems.append(f"unbalanced parentheses in: {head!r}")
        m = _DECL_RE.match(st)
        if m:
            kind = m.group(1).lower()
            rest = st[m.end():]
            if kind == "alias":
                for name in ident.findall(rest):
                    declared.add(name)
                    arity[name] = 0
                continue
            blocks = re.findall(r"/([^/]*)/", rest)
            rest = re.sub(r"/[^/]*/", " ", rest)
            if kind.startswith("set"):
                for blk in blocks:
                    labels |= _expand_labels(blk)
            if kind.startswith("model"):
                have_model = True
                for blk in blocks:
                    for name in ident.findall(blk):
                        uses.append((name, head))
                        model_members.add(name.lower())
            rest = re.sub(r"'[^'\n]*'", " ", rest)
            for it in _split_top(rest.replace("\n", ",")):
                names = ident.findall(it)
                if not names:
                    continue
                declared.add(names[0])
                dm = re.search(r"\((.*)\)", it)
                arity[names[0]] = len(_split_top(dm.group(1))) if dm else 0
                if kind.startswith("equation"):
                    equations.add(names[0].lower())
                for dom in names[1:]:
                    uses.append((dom, head))
            continue
        if st.count("..") > 1:
            problems.append(f"missing ';' between equation definitions near: {head!r}")
        dm = re.match(r"\s*([A-Za-z_]\w*)\s*\(", st)
        if dm and dm.group(1).lower() in equations:
            if ".." in st:
                defined.add(dm.group(1).lower())
                if not re.search(r"=[egnxcb]=", st):
                    problems.append(f"equation {dm.group(1)} lacks =e=/=l=/=g= : {head!r}")
            else:
                problems.append(f"equation {dm.group(1)} lacks '..' : {head!r}")
        for lab in re.findall(r"'([^'\n]*)'", st):
            used_labels.append((lab, head))
        st = re.sub(r"'[^'\n]*'", " ", st)
        for am in re.finditer(r"(?<![\w.])([A-Za-z_]\w*)(?:\.[A-Za-z_]\w*)?\s*\(", st):
            nm = am.group(1)
            j, depth = am.end(), 1
            while j < len(st) and depth:
                depth += (st[j] == "(") - (st[j] == ")")
                j += 1
            arity_uses.append((nm, len(_split_top(st[am.end(): j - 1])), head))
        clean = re.sub(r"=[a-zA-Z]=", " ", st)
        clean = re.sub(r"\.\.", " ", clean)
        clean = re.sub(r"\.\s*[A-Za-z_]\w*", " ", clean)
        clean = re.sub(r"(?<![\w.])\d+(?:\.\d*)?(?:[eE][+-]?\d+)?", " ", clean)
        for name in ident.findall(clean):
            uses.append((name, head))
    known_l = {k.lower() for k in declared | _GAMS_KEYWORDS}
    seen = set()
    for name, head in uses:
        if name.lower() not in known_l and (name, head) not in seen:
            seen.add((name, head))
            problems.append(f"undeclared symbol {name!r} in: {head!r}")
    arity_l = {k.lower(): v for k, v in arity.items()}
    for nm, n_args, head in arity_uses:
        want = arity_l.get(nm.lower())
        if want is not None and want != n_args:
            problems.append(f"{nm} used with {n_args} indices, declared with {want}: {head!r}")
    for lab, head in used_labels:
        if lab.lower() not in labels:
            problems.append(f"unknown set element '{lab}' in: {head!r}")
    for eq in sorted(equations - defined):
        problems.append(f"equation {eq} declared but not defined")
    if have_model:
        for eq in sorted(defined - model_members):
            problems.append(f"equation {eq} defined but not in any Model")
    return problems


def _fnum(x: float) -> str:
    return repr(float(x))


def _gams_data(pairs: Sequence[tuple[str, float]]) -> str:
    return ", ".join(f"{k} {_fnum(v)}" for k, v in pairs)


def _emit_state_equations(state_vars, nh: int, last_state: Mapping, first: int, w, add_eq) -> None:
    """State equations of the equation-mode models (one per state input):
    EWMA / TVOL / RATE recursions, T_bar, window means, lags and the soft
    running max. Warm start (``nh`` > 0): recursive states are fixed at
    ``ord(te) = nh`` to their shipped value; cold start: initialised from
    ``X`` at the first period (the Python convention)."""
    for name in state_vars:
        v = f"s_{name}(te)"
        if name in EWMA_LAMBDAS or name in VOL_LAMBDAS:
            lam = EWMA_LAMBDAS.get(name, VOL_LAMBDAS.get(name))
            new = "X(te)" if name in EWMA_LAMBDAS else "sqr(X(te)-X(te-1))"
            if nh:
                w(f"{v[:-4]}.fx(te)$(ord(te) = nh) = {_fnum(last_state[name])};")
            else:
                add_eq(f"eq_s_{name}_0", "ord(te) = 1", v,
                       "X(te)" if name in EWMA_LAMBDAS else "0")
            add_eq(f"eq_s_{name}", f"ord(te) > {first}", v,
                   f"{_fnum(lam)}*s_{name}(te-1) + (1-{_fnum(lam)})*{new}")
        elif name in RATE_LAMBDAS:  # v1.3: EWMA-smoothed gradient
            lam = RATE_LAMBDAS[name]
            if nh:
                w(f"{v[:-4]}.fx(te)$(ord(te) = nh) = {_fnum(last_state[name])};")
            else:
                add_eq(f"eq_s_{name}_0", "ord(te) = 1", v, "0")
            add_eq(f"eq_s_{name}", f"ord(te) > {first}", v,
                   f"{_fnum(lam)}*s_{name}(te-1) + (1-{_fnum(lam)})*(X(te)-X(te-1))")
        elif name == "SMAX":  # v1.3: soft running max (softplus recursion)
            sc = _fnum(SMAX_SCALE)
            if nh:
                w(f"{v[:-4]}.fx(te)$(ord(te) = nh) = {_fnum(last_state[name])};")
            else:
                add_eq(f"eq_s_{name}_0", "ord(te) = 1", v, "X(te)")
            add_eq(f"eq_s_{name}", f"ord(te) > {first}", v,
                   f"s_SMAX(te-1) + {sc}*log(1+exp((X(te)-s_SMAX(te-1))/{sc}))")
        elif name == "T_bar":
            add_eq("eq_s_T_bar", f"ord(te) > nh", v,
                   "sum(te2$(ord(te2) > ord(te)-30 and ord(te2) <= ord(te)), "
                   "X(te2)) / min(ord(te), 30)")
        elif name in ("T_win5", "T_win10"):
            kk = int(name[5:])
            add_eq(f"eq_s_{name}", "ord(te) > nh", v,
                   f"(sum(te2$(ord(te2) >= ord(te)-{kk} and ord(te2) < ord(te)), X(te2))"
                   f" + X(te)$(ord(te) = 1)) / max(1, min(ord(te)-1, {kk}))")
        else:  # T_lagK
            kk = int(name[5:])
            rhs = (f"X(te-{kk})" if nh >= kk else
                   f"(X(te-{kk})$(ord(te) > {kk}) + X('e1')$(ord(te) <= {kk}))")
            add_eq(f"eq_s_{name}", "ord(te) > nh", v, rhs)


def link_gams(link: str, eta: str, lb: float, ub: float) -> str:
    """GAMS expression of :func:`tyler.surrogate.features.link_inverse`."""
    if link == "identity":
        return eta
    if link == "logistic":
        return f"{_fnum(lb)} + ({_fnum(ub - lb)})/(1+exp(-({eta})))"
    if link == "cloglog":
        return f"{_fnum(lb)} + ({_fnum(ub - lb)})*(1-exp(-exp({eta})))"
    if link == "log":
        return f"{_fnum(lb)} + exp({eta})"
    raise ConfigurationError(f"unknown link {link!r}")


def write_gams_model(
    fits: Sequence[FitResult],
    path: Path,
    gmt_paths,
    start_year: int,
    n_periods: int | None = None,
    *,
    climate_model: str | None = None,
    ssp: str | None = None,
    bound_to_training: bool = False,
) -> Path:
    """Write a self-contained GAMS *equation-mode* surrogate for one climate
    model: ``Variables`` ``X(te)`` (GMT), one state variable per state input
    and ``y_<fit>(te)``, with recursive ``Equations``, so the surrogate can sit
    inside an optimisation (temperature endogenous).

    * Time set ``te`` = ``nh`` shipped history periods (GMT fixed) followed by
      ``n_periods`` model periods starting in ``start_year``. Lags read the
      history (``X(te-K)``); with fewer than K history periods they pad with
      the OLDEST value ``X('e1')`` (Python convention; in a cold start
      ``T(t1)``). State recursions start from the shipped ``t0 - 1`` values
      (fixed variables at ``ord(te) = nh``); in a cold start the first period
      initialises from ``X`` exactly like ``build_path_state_features``.
      ``T_win5/10`` divide by ``max(1, min(ord-1, k))`` and add ``X(t)`` at
      ``ord = 1`` (fixes the 0/0 of the first period).
    * Only **smooth-tier** fits (:data:`FORM_META` ``smooth_tier``) get
      equations. Other exportable fits are listed with their coefficients /
      knots / scales as ``Parameter`` data only (commented; evaluate them
      with the template ``surrogate_eval.gms``). SDD (non-causal) fits are
      skipped with a warning and a comment.
    * ``<stem>_checks.inc`` (written next to the model) holds the post-solve
      guards: abort on GMT outside absolute degC [10, 25], extrapolation
      flags against ``[t_min, t_max]`` (set ``strict_extrap = 1`` to abort).

    ``bound_to_training=True`` bounds X to the intersection of the fits'
    training ranges ``[max t_min, min t_max]`` (intersected with 10-25 degC)
    so an optimisation cannot silently extrapolate; by default X is only
    bounded to the absolute-degC range and extrapolation is flagged after the
    solve (``extrap``). ``strict_extrap`` is switched on with
    ``--strict_extrap=1`` on the gams command line (or ``$set strict_extrap 1``
    before the include).

    All fits must share one climate model (pass ``climate_model`` to select).
    Returns the model path.
    """
    path = Path(path)
    fits = list(fits)
    models = sorted({f.climate_model for f in fits})
    if climate_model is not None:
        fits = [f for f in fits if f.climate_model == str(climate_model)]
        models = [str(climate_model)]
    if len(models) != 1 or not fits:
        raise ConfigurationError(
            "write_gams_model needs fits of exactly one climate model "
            f"(got {models}); pass climate_model="
        )
    model = models[0]
    skipped = [f for f in fits if not is_gams_exportable(f.form)]
    if skipped:
        warnings.warn(
            f"write_gams_model: skipping non-exportable SDD forms "
            f"{sorted({f.form for f in skipped})}",
            UserWarning, stacklevel=2,
        )
    fits = [f for f in fits if is_gams_exportable(f.form)]
    if not fits:
        raise ConfigurationError("no exportable fits")
    paths = _as_paths(gmt_paths)
    used_ssp, hy, hv = _history_series(paths, model, int(start_year), ssp)
    nh = int(min(N_HISTORY, hy.size))
    hist_ship = hv[hv.size - nh:] if nh else hv[:0]
    check_absolute_gmt(hist_ship, "history")
    if n_periods is None:
        n_periods = 81
        for (m_, s_), (yy, _) in sorted(paths.items()):
            if m_ == model and (ssp is None or s_ == ssp) and yy.size and yy[-1] >= start_year:
                n_periods = int(yy[-1] - start_year + 1)
                break
    n_periods = int(n_periods)
    M = nh + n_periods
    last_state = (
        {k: float(v[-1]) for k, v in build_path_state_features(hy, hv).items()}
        if hy.size else {}
    )

    smooth = [f for f in fits if FORM_META[f.form].smooth_tier]
    fid = {id(f): f"f{i + 1}" for i, f in enumerate(fits)}
    need: set[str] = set()
    for f in smooth:
        need |= set(required_inputs(f.form)) - {"T"}
    bad = need - _SMOOTH_STATE_INPUTS
    if bad:  # pragma: no cover - guarded by SMOOTH_TERMS
        raise ConfigurationError(f"smooth forms need unsupported inputs {sorted(bad)}")

    def sref(name: str) -> str:
        return "X(te)" if name == "T" else f"s_{name}(te)"

    out: list[str] = []
    w = out.append
    w("$onText")
    w("TYLER surrogate -- GAMS equation-mode model (generated; do not edit).")
    w(f"climate model {model}; first model period {start_year}; {n_periods} periods;")
    w(f"{nh} shipped GMT history periods (path ssp={used_ssp}); absolute degC.")
    w("")
    w("Variables X(te) = GMT, s_<state>(te) = recursive state, y_<fit>(te) = indicator.")
    w("Fix X over the model periods to evaluate (solve ... using cns), or leave it")
    w("free/bounded inside an optimisation. Include <stem>_checks.inc AFTER the solve.")
    if skipped:
        w("Skipped (non-causal SDD, not exportable): "
          + ", ".join(sorted({f"{f.iso3}/{f.indicator}/{f.form}" for f in skipped})[:20]))
    w("$offText")
    w("")
    w(f"Scalar nh \"shipped history periods\" / {nh} /;")
    w(f"Scalar start_year \"first model period\" / {int(start_year)} /;")
    w("")
    w(f"Set te \"history then model periods\" / e1*e{M} /;")
    w("Alias (te, te2);")
    w("Set f \"fits\" /")
    for f in fits:  # one element per line (GAMS line-length limit)
        w(f"    {fid[id(f)]} \"{f.iso3} {f.indicator} {f.climate_model} {f.form}\"")
    w("/;")
    terms = sorted({t for f in fits for t in f.coefficients})
    w("Set tm \"terms\" / " + ", ".join(f"'{t}'" for t in terms) + " /;")
    w("")

    def param(name: str, dom: str, pairs: list[tuple[str, float]], text: str) -> None:
        if pairs:
            w(f"Parameter {name}({dom}) \"{text}\" /")
            for k, v in pairs:  # one pair per line: GAMS rejects lines > 80,000 chars
                w(f"    {k} {_fnum(v)}")
            w("/;")
        else:
            w(f"Parameter {name}({dom}) \"{text}\";")

    param("coef", "f, tm",
          [(f"{fid[id(f)]}.'{t}'", c) for f in fits for t, c in f.coefficients.items()],
          "coefficients")
    param("knot", "f, tm",
          [(f"{fid[id(f)]}.'{t}'", v) for f in fits for t, v in f.knots.items()
           if np.isfinite(v)], "primary frozen constants")
    param("scl", "f, tm",
          [(f"{fid[id(f)]}.'{t}'", v) for f in fits for t, v in f.scales.items()
           if np.isfinite(v)], "secondary frozen constants")
    param("tlo", "f", [(fid[id(f)], f.t_min) for f in fits if np.isfinite(f.t_min)],
          "training T minimum")
    param("thi", "f", [(fid[id(f)], f.t_max) for f in fits if np.isfinite(f.t_max)],
          "training T maximum")
    param("smooth_flag", "f",
          [(fid[id(f)], float(FORM_META[f.form].smooth_tier)) for f in fits],
          "1 = smooth tier (equations below), 0 = Parameters only")
    if nh:
        param("Thist", "te", [(f"e{i + 1}", float(v)) for i, v in enumerate(hist_ship)],
              "shipped GMT history, oldest first (e1 = start_year - nh)")
    w("Parameter yr(te) \"calendar year\";")
    w("yr(te) = start_year - nh + ord(te) - 1;")
    w("")

    state_vars = sorted(need)
    w("Variables")
    w("    X(te) \"GMT, absolute degC\"")
    for name in state_vars:
        w(f"    s_{name}(te) \"state {name}\"")
    for f in smooth:
        w(f"    y_{fid[id(f)]}(te) \"indicator of fit {fid[id(f)]}\"")
    w("    ;")
    w("")
    if nh:
        w("X.fx(te)$(ord(te) <= nh) = Thist(te);")
    lo_b, hi_b = ABSOLUTE_GMT_RANGE
    if bound_to_training:
        lo_t = max(f.t_min for f in fits if np.isfinite(f.t_min))
        hi_t = min(f.t_max for f in fits if np.isfinite(f.t_max))
        if not lo_t < hi_t:
            raise ConfigurationError(
                f"training ranges of the fits do not overlap ([{lo_t:.3f}, {hi_t:.3f}])"
            )
        lo_b, hi_b = max(lo_b, lo_t), min(hi_b, hi_t)
        w(f"* X bounded to the common training range [{lo_b:.6g}, {hi_b:.6g}]")
    w(f"X.lo(te)$(ord(te) > nh) = {_fnum(lo_b)};")
    w(f"X.up(te)$(ord(te) > nh) = {_fnum(hi_b)};")
    start_level = float(hist_ship[-1]) if nh else float((hy[-1] if hy.size else 15.0))
    w(f"X.l(te)$(ord(te) > nh) = {_fnum(start_level)};")
    first = max(nh, 1)
    eq_names: list[str] = []
    eq_lines: list[str] = []

    def add_eq(name: str, cond: str, lhs: str, rhs: str) -> None:
        eq_names.append(name)
        eq_lines.append(f"{name}(te)$({cond}).. {lhs} =e= {rhs};")

    _emit_state_equations(state_vars, nh, last_state, first, w, add_eq)

    for f in smooth:
        i = fid[id(f)]
        tms = [t for t, c in f.coefficients.items() if t != "intercept" and c != 0.0]
        terms_gams = [
            f"coef('{i}','{t}')*"
            + smooth_term_gams(
                t, sref, lambda tt, i=i: f"knot('{i}','{tt}')",
                lambda tt, i=i: f"scl('{i}','{tt}')",
            )
            for t in tms
        ]
        rhs = f"coef('{i}','intercept')" + "".join(f"\n        + {t}" for t in terms_gams)
        link = FORM_LINKS.get(f.form, "identity")
        if link != "identity":  # v1.3 link forms: y = h(eta)
            rhs = link_gams(link, rhs, f.link_lb, f.link_ub)
        add_eq(f"eq_y_{i}", "ord(te) > nh", f"y_{i}(te)", rhs)

    if eq_names:
        w("")
        w("Equations")
        for n in eq_names:
            w(f"    {n}(te)")
        w("    ;")
        w("")
        out.extend(eq_lines)
        w("")
        w("Model surrogate_embed \"surrogate state and output equations\" /")
        w("    " + ",\n    ".join(eq_names))
        w("/;")
    else:
        w("")
        w("* no smooth-tier fits: Parameters only")
    w("")
    for f in fits:
        if not FORM_META[f.form].smooth_tier:
            nonsm = sorted(t for t in f.coefficients if t != "intercept" and t not in SMOOTH_TERMS)
            w(f"* {fid[id(f)]} ({f.iso3} {f.indicator} {f.form}): non-smooth tier "
              f"(kinked terms {nonsm[:6]}{'...' if len(nonsm) > 6 else ''}) -- "
              "Parameters only, no equations; evaluate with surrogate_eval.gms.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(out) + "\n")

    chk = [
        "$onText",
        "Post-solve guards for the equation-mode surrogate (include after solve).",
        "$offText",
        "$if not set strict_extrap $set strict_extrap 0",
        "Scalar strict_extrap \"1 = abort on extrapolation, 0 = warn\" / %strict_extrap% /;",
        "Parameter extrap(f, te) \"1 if X is outside the training range of fit f\";",
        "abort$(smin(te$(ord(te) > nh), X.l(te)) < 10 or smax(te$(ord(te) > nh), X.l(te)) > 25)"
        " \"GMT outside absolute degC range 10-25: anomaly input or wrong unit?\";",
        "extrap(f, te)$(ord(te) > nh and thi(f) > tlo(f)) = "
        "1$(X.l(te) < tlo(f) or X.l(te) > thi(f));",
        "Scalar n_extrap \"number of (fit, period) pairs outside [t_min, t_max]\";",
        "n_extrap = sum((f, te), extrap(f, te));",
        "abort$(strict_extrap and n_extrap > 0) \"GMT outside the training range of a fit\";",
        "display n_extrap, extrap;",
    ]
    path.with_name(path.stem + "_checks.inc").write_text("\n".join(chk) + "\n")
    return path


