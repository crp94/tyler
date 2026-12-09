"""Per-(iso3, indicator, climate_model) surrogate fitting.

Fits candidate forms from :mod:`tyler.surrogate.features` by ridge
regression on standardised columns, transforms coefficients back to raw
term space, evaluates hold-out R² on a designated scenario, runs an
optional monotonicity gate, and selects the lowest-parameter form within
``delta_r2`` of the best.

.. warning:: **Changed default vs the legacy package.**
   :func:`fit_dataset` now holds out ``ssp370`` by default (the legacy
   ``src/surrogate/fit.py`` defaulted to ``ssp245``). ``ssp370`` is present
   for all 10 models in the country-level GDL CSV, whereas ``ssp245`` (and
   ``ssp119``) are partially missing, silently dropping groups. The legacy
   CLI runner already used ``ssp370``; the library default now agrees with
   it. Pass ``holdout_scenario`` explicitly to reproduce legacy behaviour.

Callers may restrict the candidate pool with the ``forms`` allowlist
(e.g. ``forms=("P1", "P2", "P3")`` for the memoryless-polynomial B5
baseline); unknown form names raise
:class:`tyler.errors.ConfigurationError`. ``None`` means the full
259-form library (see :func:`tyler.surrogate.features.library_summary`).

Row weights and CV groups (synthetic augmentation support)
----------------------------------------------------------
If the dataset carries a ``weight`` column, ridge fits are weighted
(``RidgeCV.fit(..., sample_weight=w)``) and the LOSO selection score is a
weight-pooled R² — used by the E4e augmentation experiment to keep
synthetic distilled rows at parity with real rows (e.g. total synthetic
weight == total real weight). The held-out scenario R² stays unweighted.
If a ``cv_group`` column is present, leave-one-group-out selection folds
use it instead of ``ssp`` (synthetic scenarios are bucketed into a few
fold groups to bound CV cost).

Selection protocols (v1.2)
--------------------------
``selection="loso"`` (**default**, ``cv_folds == 0``)
    Honest selection: forms are ranked by internal leave-one-group-out CV
    **within the training scenarios** (groups = ``cv_group`` if present,
    else ``ssp``; score ``r2_select``); the held-out scenario is used purely
    for reporting (``r2_holdout``). Raises :class:`ConfigurationError` when
    no grouping column exists or fewer than two training groups remain.
``selection="leaky_diagnostic"`` (``cv_folds == 0``)
    The pre-v1.2 default, kept ONLY as a named diagnostic: forms are ranked
    by their R² on the held-out scenario itself -- *selection on the test
    set*, which flatters large libraries. Never use it for headline numbers.
``cv_folds > 0``
    CV over the combined dataset (no held-out scenario). ``cv_scheme``
    picks the folds: ``"loso"`` (default; scenario / ``cv_group`` groups --
    a *generalisation* number), ``"decade"`` (decade-blocked folds over
    ``year // 10``; also generalisation-flavoured) or
    ``"kfold_interpolation"`` (the pre-v1.2 shuffled KFold over pooled rows:
    neighbouring, autocorrelated years land on both sides of every split, so
    it measures *interpolation* only and is labelled as such).

``cv_select=True`` (deprecated) is an alias for ``selection="loso"``;
``cv_select=False`` no longer means "select on the holdout" -- it is ignored
with a :class:`DeprecationWarning`.

Ridge penalty (v1.2)
--------------------
``alpha_selection="grouped"`` (default) chooses the ridge alpha *inside
every fit* by grouped CV over the fit's own training rows -- scenario
groups when there are at least two, else decade blocks, else contiguous row
blocks -- instead of sklearn's efficient leave-one-ROW-out (``RidgeCV(cv=None)``),
which on autocorrelated annual rows leaks neighbouring years into every
validation point and under-penalises. ``alpha_selection="loo_rows"``
restores the legacy behaviour.

Reported metrics
----------------
Every summary carries RMSE and the **decadal R²** (R² of 10-yr block means,
blocks = (scenario, year // 10)) next to R². Hold-out R² is computed about
the hold-out's own mean: one 61-yr scenario has ~3.6x less variance than the
pooled training rows, so an "R² 0.80 -> 0.07" drop mostly reflects the
denominator, while hold-out RMSE stays close to in-sample RMSE. Read R²
together with RMSE. For like-for-like comparisons with ``r2_train`` /
``r2_select`` (both pooled over the training scenarios) every summary also
carries ``r2_holdout_traindenom`` = 1 - MSE_holdout / Var(training rows)
(:func:`r2_common_denominator`); compare R² values only on a common
denominator.

Path-state inputs
-----------------
The parameter-free state columns (EWMA_*, T_runmax, SDD, ...) come from the
data layer. The cumulative-exceedance columns (CE_q..) embed a
training-frozen threshold, so they are built here per fit group (theta from
the training rows in holdout mode, from all rows in CV mode) -- **over the
same 1850-spliced GMT path** as every other state (``gmt_paths``; attached
by :func:`tyler.surrogate.data_sources.load_gdl_dataset` as
``df.attrs["gmt_paths"]``). Only when no path is known for a (model,
scenario) -- synthetic trajectories, hand-built frames -- does CE fall back
to accumulating over the rows present (``UserWarning`` per (model,
scenario)). The final fit uses constants from all its training rows;
**every CV fold** (inner LOSO selection folds and ``cv_folds > 0`` folds)
re-derives the CE thetas and drawdown deltas from the fold's own training
rows (:class:`FoldPathConstants`), so a fold's held-out scenario never
leaks into its features. (The inner ridge-alpha CV inside one fit reuses
that fit's constants.)

Derivatives
-----------
:func:`_derivative_wrt_t` with ``path=(years, gmt), at_year=t`` is the
*total* response dy_s/dT_t (states endogenous): analytic state tangents
along the 1850-spliced path times row-wise input partials (chain rule).
Called with a T grid only, it is the *partial* dy/dT with every state held
exogenous (:func:`_partial_derivative_wrt_t`, the monotonicity-gate
convention). :func:`total_derivative` is the brute-force reference: a
central difference of the full recursive model (features rebuilt for
T_t +/- eps).
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold, KFold

from ..errors import ConfigurationError
from .features import (
    AGL_TERMS,
    AGR_TERMS,
    BCAB_TERMS,
    BOX_TERMS,
    CDD_KNOT_TERMS,
    CE_QUANTILES,
    CENTERED_DEGREE,
    CHEB_DEGREE,
    DRAWDOWN_KNOT_TERMS,
    EWMA_DEP_TERMS,
    FORM_META,
    FORMS,
    FOURIER_TERMS,
    GOMP_TERMS,
    HT_TERMS,
    ISP_TERMS,
    KNOT_TERMS,
    LOG_FLOOR,
    LOR_TERMS,
    MM_TERMS,
    OPTIONAL_INPUT_COLUMNS,
    PROBIT_TERMS,
    RBF_TERMS,
    RCS_FORMS,
    RICKER_TERMS,
    RUNMAX_KNOT_TERMS,
    SIG_TERMS,
    SIGW_TERMS,
    SP_TERMS,
    SQRTH_TERMS,
    TD_TERMS,
    TP_TERMS,
    SDD_KNOT_TERMS,
    WINDOW_DEP_TERMS,
    _lookup_knot,
    _lookup_scale,
    _stable_sigmoid,
    chebyshev_u,
    build_path_state_features,
    compute_form_constants,
    cumulative_exceedance,
    default_drawdown_knots,
    design_matrix,
    evaluate,
    n_params,
    path_state_tangents,
    rcs_fit_design,
    required_inputs,
)
from .features import (  # v1.3 extended library
    ALL_FORMS,
    EXT_TERMS,
    FORM_LINKS,
    LIBRARIES,
    ext_term_partial,
    library_forms,
    link_inverse,
    link_derivative,
    link_transform,
    predict as _predict_form,
)

logger = logging.getLogger(__name__)

# Indicators we *expect* to be monotone increasing in T. Used by the
# monotonicity gate; absent indicators get no gate.
# Note: WD (Wet Days) is intentionally excluded from global monotone constraints
# because precipitation trends exhibit regional dipoles (drying in Mediterranean/
# subtropics vs wetting in high latitudes).
# Derived from the indicator-set metadata (IndicatorSpec.monotone) of the
# legacy nine (TM, HW increasing); indicators of other sets are looked up by
# name too and stay unconstrained unless their spec declares a direction.
from ..indicator_sets import INDICATOR_SETS as _SETS, LEGACY_GDL9 as _LEGACY  # noqa: E402

MONOTONE_INDICATORS: dict[str, str] = {
    s.key: s.monotone for s in _LEGACY.specs if s.monotone
}
for _set in _SETS.values():  # other sets: only names not already defined by the legacy set
    for _s in _set.specs:
        if _s.monotone and _s.key not in MONOTONE_INDICATORS:
            MONOTONE_INDICATORS[_s.key] = _s.monotone

RIDGE_ALPHAS = (1e-6, 1e-4, 1e-2, 1.0, 10.0, 100.0)

_EXT_TERM_NAMES: frozenset[str] = frozenset(EXT_TERMS)

#: ``indicator -> (lower, upper)`` registry bounds (None = unbounded side),
#: legacy-nine specs first (as MONOTONE_INDICATORS), then every other set.
INDICATOR_BOUNDS: dict[str, tuple[float | None, float | None]] = {
    s.key: (s.lower, s.upper) for s in _LEGACY.specs
}
for _set in _SETS.values():
    for _s in _set.specs:
        INDICATOR_BOUNDS.setdefault(_s.key, (_s.lower, _s.upper))


def link_bounds(form: str, indicator: str | None) -> tuple[float, float] | None:
    """``(lb, ub)`` of a link form for ``indicator`` from the registry bounds,
    or ``None`` when the form does not apply: logistic / cloglog need both
    bounds finite (bounded counts, e.g. ``kind = count_days`` 0-366); the
    log link needs a finite lower bound (positive, skewed indicators).
    Identity forms always apply (returns ``(nan, nan)``)."""
    link = FORM_LINKS.get(form, "identity")
    if link == "identity":
        return (float("nan"), float("nan"))
    lo, hi = INDICATOR_BOUNDS.get(str(indicator), (None, None))
    if link in ("logistic", "cloglog"):
        if lo is None or hi is None or not hi > lo:
            return None
        return (float(lo), float(hi))
    if link == "log":
        return None if lo is None else (float(lo), float("nan"))
    return None

# Names of optional input columns the fitter knows about (from features).
LAG_COLUMNS = ("T_lag1", "T_lag2", "T_lag3")

#: Default hold-out scenario (see the module docstring for why ssp370).
DEFAULT_HOLDOUT_SCENARIO = "ssp370"

#: Form-selection protocols for ``cv_folds == 0`` (see module docstring).
SELECTION_MODES: tuple[str, ...] = ("loso", "leaky_diagnostic")
DEFAULT_SELECTION = "loso"
#: CV fold schemes for ``cv_folds > 0``; only the first two are
#: generalisation numbers, ``kfold_interpolation`` is interpolation-only.
CV_SCHEMES: tuple[str, ...] = ("loso", "decade", "kfold_interpolation")
DEFAULT_CV_SCHEME = "loso"
#: Ridge-alpha selection inside each fit.
ALPHA_SELECTION_MODES: tuple[str, ...] = ("grouped", "loo_rows")
DEFAULT_ALPHA_SELECTION = "grouped"
#: Folds used for the inner grouped alpha CV.
ALPHA_CV_FOLDS = 5


@dataclass
class FitResult:
    iso3: str
    indicator: str
    climate_model: str
    form: str
    coefficients: dict[str, float]
    knots: dict[str, float]
    r2_train: float
    r2_holdout: float
    rmse_holdout: float
    n_train: int
    n_holdout: int
    t_min: float
    t_max: float
    monotone_ok: bool
    scales: dict[str, float] = field(default_factory=dict)
    r2_select: float = float("nan")
    rmse_train: float = float("nan")
    r2_holdout_decadal: float = float("nan")
    rmse_select: float = float("nan")
    r2_select_decadal: float = float("nan")
    alpha: float = float("nan")
    r2_holdout_traindenom: float = float("nan")
    #: Protocol labels: ``selection`` in {"loso", "leaky_diagnostic", "cv"};
    #: ``cv_scheme`` in CV_SCHEMES (CV mode) or "holdout".
    selection: str = ""
    cv_scheme: str = ""
    #: v1.3 link forms: inverse link, registry bounds and NLS status
    #: (identity forms: "identity", NaN, NaN, "").
    link: str = "identity"
    link_lb: float = float("nan")
    link_ub: float = float("nan")
    fit_status: str = ""

    @property
    def bounds(self) -> tuple[float, float]:
        return (self.link_lb, self.link_ub)

    def predict(self, inputs: dict[str, np.ndarray]) -> np.ndarray:
        """Predictions on an inputs dict (link applied for link forms)."""
        return _predict_any(
            self.form, self.coefficients, inputs, self.knots, self.scales, self.bounds
        )

    def to_long_rows(self) -> list[dict]:
        rows = []
        for term, coef in self.coefficients.items():
            rows.append(
                {
                    "iso3": self.iso3,
                    "indicator": self.indicator,
                    "climate_model": self.climate_model,
                    "form": self.form,
                    "term": term,
                    "coefficient": float(coef),
                    "knot": float(self.knots[term]) if term in self.knots else np.nan,
                    "scale": float(self.scales[term]) if term in self.scales else np.nan,
                    "t_min": self.t_min,
                    "t_max": self.t_max,
                }
            )
        return rows


@dataclass
class CandidateFit:
    form: str
    coefficients: dict[str, float]
    knots: dict[str, float]
    r2_train: float
    r2_holdout: float
    rmse_holdout: float
    monotone_ok: bool
    scales: dict[str, float] = field(default_factory=dict)
    r2_select: float = float("nan")
    rmse_train: float = float("nan")
    r2_holdout_decadal: float = float("nan")
    rmse_select: float = float("nan")
    r2_select_decadal: float = float("nan")
    alpha: float = float("nan")
    r2_holdout_traindenom: float = float("nan")
    link: str = "identity"
    link_lb: float = float("nan")
    link_ub: float = float("nan")
    fit_status: str = ""


@dataclass(frozen=True)
class RowMeta:
    """Per-row grouping metadata carried alongside the input arrays.

    ``groups``: fold labels for scenario-grouped CV (``cv_group`` or
    ``ssp``); ``years``: calendar years (decade blocks); ``scen``:
    trajectory labels (``ssp``) so decadal block means never mix scenarios.
    Any field may be ``None``.
    """

    groups: np.ndarray | None = None
    years: np.ndarray | None = None
    scen: np.ndarray | None = None

    def take(self, idx) -> "RowMeta":
        def _t(a):
            return None if a is None else np.asarray(a)[idx]

        return RowMeta(_t(self.groups), _t(self.years), _t(self.scen))

    @classmethod
    def from_frame(cls, df: pd.DataFrame) -> "RowMeta":
        fold_col = "cv_group" if "cv_group" in df.columns else (
            "ssp" if "ssp" in df.columns else None
        )
        return cls(
            groups=None if fold_col is None else df[fold_col].to_numpy(),
            years=df["year"].to_numpy() if "year" in df.columns else None,
            scen=df["ssp"].to_numpy() if "ssp" in df.columns else None,
        )


def _resolve_forms(
    forms: Sequence[str] | None, library: str = "default"
) -> tuple[str, ...]:
    """Validate a forms allowlist; ``None`` = every form of ``library``
    (``default``: the frozen 259-form pool; ``extended`` adds the opt-in
    v1.3 forms; ``extended_only``; ``smooth``: the smooth tier of ``default``). Allowlists may name any known form."""
    if library not in LIBRARIES:
        raise ConfigurationError(f"library must be one of {LIBRARIES}, got {library!r}")
    if forms is None:
        return tuple(FORMS.keys()) if library == "default" else library_forms(library)
    unknown = [f for f in forms if f not in FORMS and f not in ALL_FORMS]
    if unknown:
        raise ConfigurationError(
            f"Unknown surrogate form(s) {unknown!r}; known forms: {sorted(ALL_FORMS)}"
        )
    return tuple(forms)


def _build_inputs(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Pull all available input columns out of a row-frame as numpy arrays."""
    out: dict[str, np.ndarray] = {"T": df["T"].to_numpy(dtype=float)}
    for col in OPTIONAL_INPUT_COLUMNS:
        if col in df.columns:
            out[col] = df[col].to_numpy(dtype=float)
    if "year" in df.columns:
        # read only by the frozen anomaly reference of the v1.3 ``Ta`` terms
        # (features.anomaly_reference); no basis column uses it
        out["year"] = df["year"].to_numpy(dtype=float)
    return out


def _form_inputs_available(form: str, inputs: dict[str, np.ndarray]) -> bool:
    return required_inputs(form) <= set(inputs)


#: ``{(climate_model, ssp): (years, T)}`` -- 1850-spliced GMT paths.
GmtPaths = dict[tuple[str, str], tuple[np.ndarray, np.ndarray]]


def gmt_paths_to_dict(gmt_paths: pd.DataFrame | None) -> GmtPaths:
    """Long ``(climate_model, ssp, year, T)`` table -> per-path arrays."""
    if gmt_paths is None or len(gmt_paths) == 0:
        return {}
    out: GmtPaths = {}
    for (model, ssp), grp in gmt_paths.groupby(["climate_model", "ssp"], sort=False):
        grp = grp.sort_values("year")
        out[(str(model), str(ssp))] = (
            grp["year"].to_numpy(dtype=np.int64),
            grp["T"].to_numpy(dtype=float),
        )
    return out


def _ce_column(
    df: pd.DataFrame,
    theta: float,
    paths: GmtPaths | None = None,
    warn: bool = False,
) -> np.ndarray:
    """Cumulative exceedance per scenario trajectory.

    With a known 1850-spliced path for the row's (model, scenario), CE
    accumulates over that whole path (the convention of every other state,
    :func:`tyler.surrogate.features.build_path_state_features`) and is read
    off at the row years. Otherwise it falls back to accumulating over the
    rows present, ordered by year (pre-v1.2 convention); with ``warn=True``
    a :class:`UserWarning` names each (model, scenario) that fell back.
    """
    out = np.full(len(df), np.nan)
    paths = paths or {}
    years_all = df["year"].to_numpy()
    t_all = df["T"].to_numpy(dtype=float)
    models = (
        df["climate_model"].astype(str).to_numpy()
        if "climate_model" in df.columns
        else np.full(len(df), "")
    )
    keys = pd.Series(list(zip(models, df["ssp"].astype(str).to_numpy())))
    for key, idx in keys.groupby(keys, sort=False).indices.items():
        idx = np.asarray(idx)
        path = paths.get(key)
        if path is not None:
            p_years, p_t = path
            pos = years_all[idx] - p_years[0]
            if (
                pos.min() >= 0
                and pos.max() < p_years.size
                and np.all(p_years[pos] == years_all[idx])
            ):
                out[idx] = cumulative_exceedance(p_t, theta)[pos]
                continue
        if warn:
            warnings.warn(
                f"CE states for (model, scenario) {key} accumulate over the "
                "rows present, not the 1850-spliced GMT path (no matching path "
                "given): they differ from the training/deployment convention",
                UserWarning,
                stacklevel=3,
            )
        order = np.argsort(years_all[idx], kind="stable")
        out[idx[order]] = cumulative_exceedance(t_all[idx[order]], theta)
    return out


def _has_duplicate_years(df: pd.DataFrame) -> bool:
    """True when some (climate_model, ssp) trajectory repeats a year.

    Cumulative exceedance is a recursion along a trajectory; with repeated
    years (hand-built frames, pooled countries) there is no trajectory order,
    so CE columns are not built and CE forms drop out as unavailable
    (logged) instead of accumulating over an arbitrary row order.
    """
    if len(df) == 0 or not {"ssp", "year"} <= set(df.columns):
        return False
    keys = [c for c in ("climate_model", "ssp", "year") if c in df.columns]
    dup = bool(df.duplicated(subset=keys).any())
    if dup:
        logger.info(
            "CE states not built: some (model, scenario) trajectory repeats a "
            "year, so there is no recursion order"
        )
    return dup


def _augment_path_columns(
    train_df: pd.DataFrame,
    holdout_df: pd.DataFrame,
    paths: GmtPaths | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    """Add CE_* columns (train-frozen theta) and collect group-frozen constants.

    Returns copies of the frames plus the ``path_constants`` dict handed to
    :func:`compute_form_constants` (CE thetas + drawdown-hinge deltas). CE
    columns require ``ssp``/``year`` trajectory structure; frames without
    it are returned unchanged (CE forms then simply drop out as
    unavailable). ``paths`` supplies the 1850-spliced GMT histories.
    """
    path_constants: dict[str, float] = {}
    t_train = train_df["T"].to_numpy(dtype=float)

    if _ce_buildable(train_df, holdout_df):
        train_df = train_df.copy()
        holdout_df = holdout_df.copy()
        for i, (term, theta) in enumerate(_ce_thetas(t_train).items()):
            path_constants[term] = theta
            train_df[term] = _ce_column(train_df, theta, paths, warn=i == 0)
            if len(holdout_df):
                holdout_df[term] = _ce_column(holdout_df, theta, paths, warn=i == 0)
            else:
                holdout_df[term] = np.zeros(0)

    if "T_runmax" in train_df.columns:
        path_constants.update(
            default_drawdown_knots(
                {"T": t_train, "T_runmax": train_df["T_runmax"].to_numpy(dtype=float)}
            )
        )
    return train_df, holdout_df, path_constants


def _ce_buildable(train_df: pd.DataFrame, holdout_df: pd.DataFrame) -> bool:
    return (
        {"ssp", "year"} <= set(train_df.columns)
        and not _has_duplicate_years(train_df)
        and not _has_duplicate_years(holdout_df)
    )


def _ce_thetas(t_train: np.ndarray) -> dict[str, float]:
    """CE thresholds = quantiles of the training temperatures."""
    return {term: float(np.quantile(t_train, q)) for term, q in CE_QUANTILES.items()}


class FoldPathConstants:
    """Per-fold re-derivation of the training-frozen *path* constants.

    The CE thresholds (training-T quantiles) and drawdown-hinge deltas are
    computed from the training rows. Inside a CV fold (inner LOSO selection
    folds, ``cv_folds > 0`` folds) they must come from the fold's own
    training rows only -- otherwise the fold's held-out scenario leaks into
    its features through theta. Calling the object with a fold's training
    row indices returns ``(ce_columns, path_constants)``: CE columns for ALL
    rows (over the same 1850-spliced paths) at the fold's thetas, and the
    constants dict for :func:`compute_form_constants`. Results are cached
    per fold.
    """

    def __init__(self, frame: pd.DataFrame, paths: GmtPaths | None = None):
        self._frame = frame.reset_index(drop=True)
        self._paths = paths
        self._t = self._frame["T"].to_numpy(dtype=float)
        self._runmax = (
            self._frame["T_runmax"].to_numpy(dtype=float)
            if "T_runmax" in self._frame.columns
            else None
        )
        self._ce = _ce_buildable(self._frame, self._frame.iloc[0:0])
        self._cache: dict[bytes, tuple[dict, dict]] = {}

    def __call__(self, tr_idx) -> tuple[dict[str, np.ndarray], dict[str, float]]:
        mask = np.zeros(len(self._t), dtype=bool)
        mask[np.asarray(tr_idx)] = True
        key = np.packbits(mask).tobytes()
        if key in self._cache:
            return self._cache[key]
        t_tr = self._t[mask]
        consts: dict[str, float] = {}
        cols: dict[str, np.ndarray] = {}
        if self._ce:
            for term, theta in _ce_thetas(t_tr).items():
                consts[term] = theta
                cols[term] = _ce_column(self._frame, theta, self._paths)
        if self._runmax is not None:
            consts.update(
                default_drawdown_knots({"T": t_tr, "T_runmax": self._runmax[mask]})
            )
        self._cache[key] = (cols, consts)
        return cols, consts


def _fold_inputs(
    inputs: dict[str, np.ndarray],
    tr_idx,
    path_constants: dict[str, float] | None,
    fold_constants: "FoldPathConstants | None",
) -> tuple[dict[str, np.ndarray], dict[str, float] | None]:
    """Inputs (CE columns re-thresholded) + path constants for one fold."""
    if fold_constants is None:
        return inputs, path_constants
    cols, consts = fold_constants(tr_idx)
    merged = dict(inputs)
    for name, col in cols.items():
        if name in merged:  # never make a CE form available that was not
            merged[name] = col
    return merged, consts


def _alpha_cv_splits(
    n: int, meta: RowMeta | None
) -> list[tuple[np.ndarray, np.ndarray]] | None:
    """Grouped folds for the inner ridge-alpha CV.

    Scenario groups when >= 2 exist; else decade blocks (``year // 10``)
    when >= 2 exist; else contiguous (unshuffled) row blocks. ``None`` when
    there are too few rows for any split.
    """
    idx = np.arange(n)
    if meta is not None:
        for labels in (
            meta.groups,
            None if meta.years is None else np.asarray(meta.years) // 10,
        ):
            if labels is None:
                continue
            uniq = np.unique(labels)
            if uniq.size >= 2:
                k = min(ALPHA_CV_FOLDS, uniq.size)
                return list(GroupKFold(n_splits=k).split(idx, groups=labels))
    if n >= 2 * ALPHA_CV_FOLDS:
        return list(KFold(n_splits=ALPHA_CV_FOLDS, shuffle=False).split(idx))
    return None


def _ridge_solve(
    X: np.ndarray, y: np.ndarray, w: np.ndarray | None, alphas: Sequence[float]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Closed-form (weighted) ridge with intercept for several alphas at once.

    Minimises ``sum w (y - b0 - X b)^2 + alpha ||b||^2`` (sklearn's Ridge
    objective). Returns ``(coefs[n_alpha, p], intercepts[n_alpha], x_mean)``.
    """
    w_arr = np.ones(len(y)) if w is None else np.asarray(w, dtype=float)
    sw = w_arr.sum()
    x_mean = (w_arr[:, None] * X).sum(axis=0) / sw
    y_mean = float((w_arr * y).sum() / sw)
    rw = np.sqrt(w_arr)
    Xc = (X - x_mean) * rw[:, None]
    yc = (y - y_mean) * rw
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    uty = U.T @ yc
    coefs = np.empty((len(alphas), X.shape[1]))
    for i, a in enumerate(alphas):
        d = S / (S * S + a)
        coefs[i] = Vt.T @ (d * uty)
    intercepts = y_mean - coefs @ x_mean
    return coefs, intercepts, x_mean


def _ridge_fit_grouped(
    Xs: np.ndarray,
    y: np.ndarray,
    sample_weight: np.ndarray | None,
    meta: RowMeta | None,
    alpha_selection: str = DEFAULT_ALPHA_SELECTION,
) -> tuple[np.ndarray, float, float]:
    """Ridge on standardised columns; alpha by grouped CV (or legacy LOO).

    Returns ``(coef, intercept, alpha)``.
    """
    if alpha_selection == "loo_rows":
        model = RidgeCV(alphas=RIDGE_ALPHAS, fit_intercept=True)
        model.fit(Xs, y, sample_weight=sample_weight)
        return model.coef_, float(model.intercept_), float(model.alpha_)
    if alpha_selection != "grouped":
        raise ConfigurationError(
            f"alpha_selection must be one of {ALPHA_SELECTION_MODES}, "
            f"got {alpha_selection!r}"
        )
    splits = _alpha_cv_splits(len(y), meta)
    alphas = RIDGE_ALPHAS
    best = len(alphas) // 2
    if splits:
        sse = np.zeros(len(alphas))
        w_all = None if sample_weight is None else np.asarray(sample_weight, float)
        for tr, te in splits:
            w_tr = None if w_all is None else w_all[tr]
            coefs, icpts, _ = _ridge_solve(Xs[tr], y[tr], w_tr, alphas)
            pred = Xs[te] @ coefs.T + icpts  # (n_te, n_alpha)
            resid2 = (y[te, None] - pred) ** 2
            if w_all is not None:
                resid2 = resid2 * w_all[te, None]
            sse += resid2.sum(axis=0)
        if np.all(np.isfinite(sse)):
            best = int(np.argmin(sse))
    coefs, icpts, _ = _ridge_solve(Xs, y, sample_weight, (alphas[best],))
    return coefs[0], float(icpts[0]), float(alphas[best])


def _fit_one_form(
    form: str,
    inputs_train: dict[str, np.ndarray],
    y_train: np.ndarray,
    knots: dict[str, float] | list[float] | None,
    scales: dict[str, float] | None = None,
    sample_weight: np.ndarray | None = None,
    meta: RowMeta | None = None,
    alpha_selection: str = DEFAULT_ALPHA_SELECTION,
    return_alpha: bool = False,
):
    """Ridge-fit in standardised space, return raw-space coefficients + train R².

    RCS forms are fitted in the constrained Harrell basis (natural-spline
    boundary conditions) and expanded back to cubed-hinge coefficients.
    When ``sample_weight`` is given the ridge fit and the reported train R²
    are weighted. The ridge alpha is chosen by grouped CV over the training
    rows (``meta``; see :func:`_ridge_fit_grouped`). With
    ``return_alpha=True`` returns ``(coefs, r2_train, alpha)``.
    """
    expand = None
    if form in RCS_FORMS:
        X, term_names, expand = rcs_fit_design(form, inputs_train, knots)
    else:
        X, term_names = design_matrix(form, inputs_train, knots, scales)
    if X.shape[1] == 0:
        raise ValueError("Empty design matrix")

    means = X.mean(axis=0)
    stds = X.std(axis=0)
    stds = np.where(stds == 0, 1.0, stds)
    Xs = (X - means) / stds

    coef_s, intercept_s, alpha = _ridge_fit_grouped(
        Xs, y_train, sample_weight, meta, alpha_selection
    )

    raw_coefs = coef_s / stds
    raw_intercept = intercept_s - float(np.sum(coef_s * means / stds))

    if expand is not None:
        coefs = expand(raw_intercept, raw_coefs)
    else:
        coefs = {"intercept": float(raw_intercept)}
        for name, c in zip(term_names, raw_coefs):
            coefs[name] = float(c)

    knot_dict = knots if isinstance(knots, dict) else _list_knot_dict(form, knots)
    y_pred_train = evaluate(coefs, inputs_train, knot_dict, scales)
    r2_train = _r2(y_train, y_pred_train, sample_weight)
    if return_alpha:
        return coefs, r2_train, alpha
    return coefs, r2_train


#: NLS settings of the link forms: box bound on the standardised slope /
#: intercept parameters and the evaluation budget per parameter.
NLS_BOUND = 30.0
NLS_NFEV_PER_PARAM = 200
#: Fit statuses of link (NLS) forms; identity forms report "".
NLS_STATUSES: tuple[str, ...] = ("converged", "max_nfev", "init_only")


def _fit_one_link_form(
    form: str,
    inputs_train: dict[str, np.ndarray],
    y_train: np.ndarray,
    knots: dict[str, float],
    scales: dict[str, float] | None,
    bounds: tuple[float, float],
    sample_weight: np.ndarray | None = None,
) -> tuple[dict[str, float], float, str]:
    """Bounded nonlinear least squares for a link form.

    ``y = link_inverse(eta)``, ``eta = b0 + X b`` on standardised columns.
    Start: ridge (alpha 1e-4) on the linearised target
    (:func:`tyler.surrogate.features.link_transform`, the logit/cloglog/log
    trick); then :func:`scipy.optimize.least_squares` (TRF, analytic
    Jacobian, box bounds +-:data:`NLS_BOUND` on the standardised
    parameters). Returns ``(raw coefficients on the eta scale, r2_train,
    status)``; status ``converged`` / ``max_nfev`` / ``init_only`` (the NLS
    failed or did not improve on the linearised start, which is kept).
    """
    from scipy.optimize import least_squares

    link = FORM_LINKS[form]
    lb, ub = bounds
    X, term_names = design_matrix(form, inputs_train, knots, scales)
    means = X.mean(axis=0)
    stds = X.std(axis=0)
    stds = np.where(stds == 0, 1.0, stds)
    Xs = (X - means) / stds
    w = None if sample_weight is None else np.asarray(sample_weight, float)
    z = link_transform(link, y_train, lb, ub)
    coefs0, icpt0, _ = _ridge_solve(Xs, z, w, (1e-4,))
    theta0 = np.clip(np.r_[icpt0[0], coefs0[0]], -2 * NLS_BOUND, 2 * NLS_BOUND)
    lo = np.r_[-2 * NLS_BOUND, np.full(Xs.shape[1], -NLS_BOUND)]
    hi = -lo
    theta0 = np.clip(theta0, lo + 1e-9, hi - 1e-9)
    rw = np.ones(len(y_train)) if w is None else np.sqrt(w)
    A = np.column_stack([np.ones(len(y_train)), Xs])

    def resid(th):
        return rw * (link_inverse(link, A @ th, lb, ub) - y_train)

    def jac(th):
        return (rw * link_derivative(link, A @ th, lb, ub))[:, None] * A

    sse0 = float(np.sum(resid(theta0) ** 2))
    status = "init_only"
    theta = theta0
    try:
        res = least_squares(
            resid, theta0, jac=jac, bounds=(lo, hi), method="trf",
            max_nfev=NLS_NFEV_PER_PARAM * A.shape[1], x_scale="jac",
        )
        sse1 = float(np.sum(res.fun ** 2))
        if np.all(np.isfinite(res.x)) and np.isfinite(sse1) and sse1 <= sse0:
            theta = res.x
            status = "converged" if res.status > 0 else "max_nfev"
    except (ValueError, np.linalg.LinAlgError, FloatingPointError):
        pass
    raw = theta[1:] / stds
    coefs = {"intercept": float(theta[0] - np.sum(theta[1:] * means / stds))}
    for name, c in zip(term_names, raw):
        coefs[name] = float(c)
    pred = _predict_form(form, coefs, inputs_train, knots, scales, bounds)
    return coefs, _r2(y_train, pred, sample_weight), status


def _fit_any(
    form: str,
    inputs_train: dict[str, np.ndarray],
    y_train: np.ndarray,
    knots,
    scales,
    sample_weight=None,
    meta: RowMeta | None = None,
    alpha_selection: str = DEFAULT_ALPHA_SELECTION,
    bounds: tuple[float, float] | None = None,
) -> tuple[dict[str, float], float, float, str]:
    """``(coefs, r2_train, alpha, fit_status)`` of any form: identity forms
    go through :func:`_fit_one_form` unchanged (status ""), link forms
    through :func:`_fit_one_link_form` (alpha NaN)."""
    if FORM_LINKS.get(form, "identity") == "identity":
        coefs, r2, alpha = _fit_one_form(
            form, inputs_train, y_train, knots, scales, sample_weight, meta,
            alpha_selection, return_alpha=True,
        )
        return coefs, r2, alpha, ""
    if bounds is None:
        raise ValueError(f"link form {form!r} needs indicator bounds")
    coefs, r2, status = _fit_one_link_form(
        form, inputs_train, y_train, knots, scales, bounds, sample_weight
    )
    return coefs, r2, float("nan"), status


def _predict_any(form, coefs, inputs, knots, scales, bounds=None) -> np.ndarray:
    """Predictions of any form (identity: exactly :func:`evaluate`)."""
    if FORM_LINKS.get(form, "identity") == "identity":
        return evaluate(coefs, inputs, knots, scales)
    return _predict_form(form, coefs, inputs, knots, scales, bounds)


def _list_knot_dict(form: str, knots: list[float] | None) -> dict[str, float]:
    """Legacy positional knot list -> per-term dict for the form's knot terms."""
    if not knots:
        return {}
    out = {}
    for term in FORMS[form]:
        if term in KNOT_TERMS:
            idx = int(term.split("k")[-1][0]) - 1
            if idx < len(knots):
                out[term] = float(knots[idx])
    return out


def _r2(
    y_true: np.ndarray, y_pred: np.ndarray, weight: np.ndarray | None = None
) -> float:
    if weight is None:
        ss_res = float(np.sum((y_true - y_pred) ** 2))
        ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    else:
        w_mean = float(np.average(y_true, weights=weight))
        ss_res = float(np.sum(weight * (y_true - y_pred) ** 2))
        ss_tot = float(np.sum(weight * (y_true - w_mean) ** 2))
    if ss_tot == 0:
        return float("nan")
    return 1.0 - ss_res / ss_tot


def r2_common_denominator(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_ref: np.ndarray,
    weight_ref: np.ndarray | None = None,
) -> float:
    """``1 - MSE(y_true, y_pred) / Var(y_ref)``: an R² whose denominator is
    the variance of a *reference* sample (the pooled training rows).

    ``r2_train`` and the LOSO ``r2_select`` are pooled over several
    scenarios; the plain hold-out R² divides by the variance of ONE
    scenario, which is several times smaller. Comparing them mixes
    denominators (the deep dive's "R² collapse"). With ``y_ref`` = the
    training targets this hold-out score is on the same scale as
    ``r2_train``/``r2_select`` and moves one-for-one with the hold-out MSE.
    """
    y_ref = np.asarray(y_ref, dtype=float)
    if y_ref.size == 0 or len(y_true) == 0:
        return float("nan")
    if weight_ref is None:
        var_ref = float(np.mean((y_ref - y_ref.mean()) ** 2))
    else:
        w = np.asarray(weight_ref, dtype=float)
        mu = float(np.average(y_ref, weights=w))
        var_ref = float(np.average((y_ref - mu) ** 2, weights=w))
    if var_ref == 0:
        return float("nan")
    mse = float(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2))
    return 1.0 - mse / var_ref


def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def decadal_r2(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    years: np.ndarray | None,
    scen: np.ndarray | None = None,
) -> float:
    """R² of 10-yr block means (blocks = (scenario, year // 10)).

    Filters interannual noise that no GMT-driven surrogate can predict, so it
    measures the forced-response fit. NaN with fewer than two blocks or
    without years.
    """
    if years is None or len(y_true) == 0:
        return float("nan")
    dec = np.asarray(years) // 10
    key = dec.astype(str) if scen is None else (
        pd.Series(np.asarray(scen)).astype(str).to_numpy() + "|" + dec.astype(str)
    )
    frame = pd.DataFrame({"k": key, "y": y_true, "p": y_pred})
    blocks = frame.groupby("k", sort=False)[["y", "p"]].mean()
    if len(blocks) < 2:
        return float("nan")
    return _r2(blocks["y"].to_numpy(), blocks["p"].to_numpy())


def _monotone_ok(
    coefs: dict[str, float],
    knots: dict[str, float],
    direction: str,
    t_min: float,
    t_max: float,
    buffer: float = 1.5,
    n_grid: int = 100,
    scales: dict[str, float] | None = None,
) -> bool:
    """Check that ``dy/dT`` has the required sign on [t_min - 0.5, t_max + buffer]."""
    lo, hi = t_min - 0.5, t_max + buffer
    grid = np.linspace(lo, hi, n_grid)
    # Gate convention: partial dy/dT on a T grid (states on the warming
    # diagonal); the path-based total derivative needs a trajectory.
    dy = _partial_derivative_wrt_t(coefs, knots, grid, scales=scales)
    if direction == "increasing":
        return bool(np.all(dy >= -1e-9))
    if direction == "decreasing":
        return bool(np.all(dy <= 1e-9))
    return True


def _input_partials(
    coefs: dict[str, float],
    feats: dict[str, np.ndarray],
    knots: dict[str, float] | None,
    scales: dict[str, float] | None,
    rel_step: float = 1e-6,
) -> dict[str, np.ndarray]:
    """Row-wise partials dy_s/dx_{k,s} of the (pointwise) surrogate map.

    :func:`tyler.surrogate.features.evaluate` is a function of each row's
    inputs only, so perturbing one input column changes only its own rows;
    a central difference per column gives every partial at once. Every
    column is perturbed (columns the coefficients do not read get exactly
    zero), so no term-to-input bookkeeping can drop a channel.
    """
    out: dict[str, np.ndarray] = {}
    for name in feats:
        base = np.asarray(feats[name], dtype=float)
        h = rel_step * np.maximum(1.0, np.abs(base))
        up = dict(feats)
        dn = dict(feats)
        up[name] = base + h
        dn[name] = base - h
        out[name] = (
            evaluate(coefs, up, knots or None, scales or None)
            - evaluate(coefs, dn, knots or None, scales or None)
        ) / (2.0 * h)
    return out


def _total_derivative_on_path(
    coefs: dict[str, float],
    knots: dict[str, float] | None,
    scales: dict[str, float] | None,
    path: tuple[np.ndarray, np.ndarray],
    at_year: int,
    history: tuple[np.ndarray, np.ndarray] | None,
    t_bar_window: int,
) -> np.ndarray:
    """Chain rule ``sum_k (dy_s/dx_k,s) (dx_k,s/dT_t)`` along a GMT path."""
    years, values = path
    knots = knots or {}
    ce_thetas = {t: float(knots[t]) for t in CE_QUANTILES if t in knots}
    feats = build_path_state_features(
        years, values, history, t_bar_window=t_bar_window, ce_thetas=ce_thetas
    )
    tangents = path_state_tangents(
        years, values, at_year, history,
        t_bar_window=t_bar_window, ce_thetas=ce_thetas,
    )
    partials = _input_partials(coefs, feats, knots, scales)
    total = np.zeros(np.asarray(years).size)
    for name, dy_dx in partials.items():
        total += dy_dx * tangents[name]
    return total


def _derivative_wrt_t(
    coefs: dict[str, float],
    knots: dict[str, float],
    t: np.ndarray | None = None,
    t_bar: float | None = None,
    scales: dict[str, float] | None = None,
    exog: dict[str, float | np.ndarray] | None = None,
    *,
    path: tuple[np.ndarray, np.ndarray] | None = None,
    at_year: int | None = None,
    history: tuple[np.ndarray, np.ndarray] | None = None,
    t_bar_window: int = 30,
) -> np.ndarray:
    """dy/dT: the **total** derivative along a path, or the partial on a grid.

    **Total (states endogenous)** -- pass ``path=(years, gmt)`` and
    ``at_year``: returns ``dy_s/dT_{at_year}`` for every path year ``s``,
    with the perturbation propagated through every recursive state (lags,
    T_bar, EWMA, running max, CE, CDD, ...) by the chain rule
    ``sum_k dy_s/dx_k,s * dx_k,s/dT_t``: analytic state tangents
    (:func:`tyler.surrogate.features.path_state_tangents`, same 1850-history
    convention as training via ``history``) times row-wise input partials.
    CE thresholds come from the ``CE_q..`` knots. This is the derivative an
    optimiser (IAM/GAMS) sees when the states are model variables; it is
    cross-checked against a finite difference of the full recursive model,
    :func:`total_derivative`.

    **Partial (states exogenous)** -- pass a grid ``t`` (no ``path``): the
    analytic monotonicity-gate convention below.
"""
    if path is not None:
        if at_year is None:
            raise ValueError("_derivative_wrt_t: total mode needs at_year")
        return _total_derivative_on_path(
            coefs, knots, scales, path, int(at_year), history, t_bar_window
        )
    if t is None:
        raise ValueError("_derivative_wrt_t: pass a T grid `t` or a `path`")
    return _partial_derivative_wrt_t(coefs, knots, t, t_bar, scales, exog)


def _partial_derivative_wrt_t(
    coefs: dict[str, float],
    knots: dict[str, float],
    t: np.ndarray,
    t_bar: float | None = None,
    scales: dict[str, float] | None = None,
    exog: dict[str, float | np.ndarray] | None = None,
) -> np.ndarray:
    """Analytical *partial* derivative dy/dT at points ``t``.

    (For the total response through the recursive states use
    :func:`_derivative_wrt_t` with a ``path``.)

    Convention (matches the numerical crosscheck in the tests): history is
    **exogenous** — lagged temperatures and precomputed state inputs
    (T_bar, EWMA_*, T_runmax, CE_*) are held fixed while the current T
    moves. Pure state-level terms therefore contribute zero; terms where
    the current T appears directly (products, departure/drawdown hinges)
    contribute their T-partials.

    ``exog`` optionally supplies the fixed exogenous values (keys are input
    names, e.g. ``T_lag1``, ``EWMA_80``, ``T_runmax``); ``t_bar`` supplies
    T_bar. When an exogenous value is *not* provided (as in the
    monotonicity gate, which only has a T grid), the gate convention is:

    * smooth T_bar products use the diagonal ``T_bar = T`` (as before);
    * hinge indicators resolve on the **warming path** (T >= T_bar,
      T >= T_lag*, EWMA <= T): "up-leg" hinges are active (indicator 1),
      "down-leg" hinges inactive (0). This makes the gate check
      monotonicity along a warming trajectory — the regime that matters
      for the monotone indicators (TM/HW/WD, all "increasing");
    * drawdown terms use the up-leg state D = 0 (runmax = T).
    """
    diag = t_bar is None
    tb = t if diag else np.broadcast_to(np.asarray(t_bar, dtype=float), t.shape)
    exog = exog or {}

    def _ex(name: str) -> np.ndarray | None:
        if name in exog:
            return np.broadcast_to(np.asarray(exog[name], dtype=float), t.shape)
        return None

    dy = np.zeros_like(t, dtype=float)
    ext_exog = None
    for term, coef in coefs.items():
        if coef == 0.0 or term == "intercept":
            continue
        if term in _EXT_TERM_NAMES:
            if ext_exog is None:  # gate convention: states on the warming diagonal
                ext_exog = {
                    "T_bar": tb,
                    "EWMA_80": t if _ex("EWMA_80") is None else _ex("EWMA_80"),
                    "T_lag1": t if _ex("T_lag1") is None else _ex("T_lag1"),
                    "SMAX": t if _ex("SMAX") is None else _ex("SMAX"),
                    "RATE_80": np.zeros_like(t) if _ex("RATE_80") is None else _ex("RATE_80"),
                    "RATE_90": np.zeros_like(t) if _ex("RATE_90") is None else _ex("RATE_90"),
                }
            dy += coef * ext_term_partial(term, t, knots, scales, ext_exog)
            continue
        if term == "T":
            dy += coef
        elif term == "T^2":
            dy += coef * 2.0 * t
        elif term == "T^3":
            dy += coef * 3.0 * t ** 2
        elif term == "T^4":
            dy += coef * 4.0 * t ** 3
        elif term == "T^5":
            dy += coef * 5.0 * t ** 4
        elif term in CENTERED_DEGREE:
            d = CENTERED_DEGREE[term]
            dy += coef * d * (t - _lookup_knot(term, knots)) ** (d - 1)
        elif term in CHEB_DEGREE:
            b = _lookup_scale(term, scales)
            x = 2.0 * (t - _lookup_knot(term, knots)) / b - 1.0
            k = CHEB_DEGREE[term]
            dy += coef * k * chebyshev_u(x, k - 1) * (2.0 / b)
        elif term == "logT":
            dy += coef * np.where(t > LOG_FLOOR, 1.0 / np.maximum(t, LOG_FLOOR), 0.0)
        elif term == "T*logT":
            dy += coef * np.where(
                t > LOG_FLOOR, np.log(np.maximum(t, LOG_FLOOR)) + 1.0, 0.0
            )
        elif term in ("exp_pos", "exp_pos_w"):
            s = _lookup_scale(term, scales)
            dy += coef * np.exp((t - _lookup_knot(term, knots)) / s) / s
        elif term == "exp_neg":
            s = _lookup_scale(term, scales)
            dy += -coef * np.exp(-(t - _lookup_knot(term, knots)) / s) / s
        elif term in RBF_TERMS:
            s = _lookup_scale(term, scales)
            z = (t - _lookup_knot(term, knots)) / s
            dy += coef * np.exp(-0.5 * z * z) * (-z / s)
        elif term in LOR_TERMS:
            s = _lookup_scale(term, scales)
            z = (t - _lookup_knot(term, knots)) / s
            dy += coef * (-2.0 * z / s) / (1.0 + z * z) ** 2
        elif term in AGL_TERMS:
            s = _lookup_scale(term, scales)
            z = np.maximum(0.0, _lookup_knot(term, knots) - t) / s
            dy += coef * np.exp(-0.5 * z * z) * (z / s)
        elif term in AGR_TERMS:
            s = _lookup_scale(term, scales)
            z = np.maximum(0.0, t - _lookup_knot(term, knots)) / s
            dy += coef * np.exp(-0.5 * z * z) * (-z / s)
        elif term in SIG_TERMS or term in SIGW_TERMS:
            s = _lookup_scale(term, scales)
            sig = _stable_sigmoid((t - _lookup_knot(term, knots)) / s)
            dy += coef * sig * (1.0 - sig) / s
        elif term in SP_TERMS:
            s = _lookup_scale(term, scales)
            dy += coef * _stable_sigmoid((t - _lookup_knot(term, knots)) / s)
        elif term in ISP_TERMS:
            s = _lookup_scale(term, scales)
            ramp = (t - _lookup_knot(term, knots)) / s
            dy += coef * ((ramp > 0.0) & (ramp < 1.0)).astype(float) / s
        elif term in FOURIER_TERMS:
            s = _lookup_scale(term, scales)
            arg = np.pi * (t - _lookup_knot(term, knots)) / s
            if "sin" in term:
                dy += coef * (np.pi / s) * np.cos(arg)
            else:
                dy += -coef * (np.pi / s) * np.sin(arg)
        elif term in GOMP_TERMS:
            s = _lookup_scale(term, scales)
            z = (t - _lookup_knot(term, knots)) / s
            ez = np.exp(np.minimum(-z, 50.0))
            dy += coef * ez * np.exp(-ez) / s
        elif term in PROBIT_TERMS:
            s = _lookup_scale(term, scales)
            z = (t - _lookup_knot(term, knots)) / s
            dy += coef * np.exp(-0.5 * z * z) / (s * np.sqrt(2.0 * np.pi))
        elif term in RICKER_TERMS:
            s = _lookup_scale(term, scales)
            z = (t - _lookup_knot(term, knots)) / s
            dy += coef * z * (z * z - 3.0) * np.exp(-0.5 * z * z) / s
        elif term in SQRTH_TERMS:
            h = np.maximum(0.0, t - _lookup_knot(term, knots))
            safe = np.where(h > 0.0, h, 1.0)
            dy += coef * np.where(h > 0.0, 0.5 / np.sqrt(safe), 0.0)
        elif term in MM_TERMS:
            s = _lookup_scale(term, scales)
            c = _lookup_knot(term, knots)
            x = np.maximum(0.0, (t - c) / s)
            dy += coef * np.where(t > c, 1.0 / (s * (1.0 + x) ** 2), 0.0)
        elif term in HT_TERMS:
            s = _lookup_scale(term, scales)
            c = _lookup_knot(term, knots)
            x = np.maximum(0.0, (t - c) / s)
            dy += coef * np.where(
                t > c, (1.0 - x * x) / (s * (1.0 + x * x) ** 2), 0.0
            )
        elif term in BCAB_TERMS:
            w = _lookup_scale(term, scales)
            u = t - _lookup_knot(term, knots)
            dy += coef * np.clip((u + w) / (2.0 * w), 0.0, 1.0)
        elif term in BOX_TERMS:
            a = _lookup_knot(term, knots)
            b = _lookup_scale(term, scales)
            s = (b - a) / 4.0
            sa = _stable_sigmoid((t - a) / s)
            sb = _stable_sigmoid((t - b) / s)
            dy += coef * (sa * (1.0 - sa) * (1.0 - sb) - sa * sb * (1.0 - sb)) / s
        elif term in (
            "T_bar", "T_bar^2",
            "T_lag1", "T_lag2", "T_lag3", "T_lag5", "T_lag10",
            "dT_lag1", "T_lag1^2",
            "EWMA_30", "EWMA_50", "EWMA_80", "EWMA_90", "EWMA_95", "EWMA_99",
            "T_win5", "T_win10",
            "CE_q25", "CE_q50", "CE_q75", "CE_q90",
            "CDD", "CUP", "TVOL_80", "TVOL_95", "sqrtV_80", "TSP", "DDM_90",
            *CDD_KNOT_TERMS,
        ):
            pass  # exogenous state / lag levels: constant w.r.t. current T
        elif term in ("dT", "d2T"):
            dy += coef  # d(T - ...)/dT = 1 with lags fixed
        elif term == "T*T_bar":
            dy += coef * tb
        elif term == "T*T_bar^2":
            dy += coef * tb ** 2
        elif term == "T^2*T_bar":
            dy += coef * 2.0 * t * tb
        elif term == "T^3*T_bar":
            dy += coef * 3.0 * (t ** 2) * tb
        elif term == "T^4*T_bar":
            dy += coef * 4.0 * (t ** 3) * tb
        elif term == "T*T_lag1":
            tl = _ex("T_lag1")
            dy += coef * (t if tl is None else tl)
        elif term == "T*dT":
            tl = _ex("T_lag1")
            dy += coef * (t if tl is None else 2.0 * t - tl)
        elif term == "dT^2":
            tl = _ex("T_lag1")
            # gate mode: warming diagonal has dT -> 0, so d(dT^2)/dT = 0
            dy += coef * (0.0 if tl is None else 2.0 * (t - tl))
        elif term == "sigT*dT":
            s = _lookup_scale(term, scales)
            g = _stable_sigmoid((t - _lookup_knot(term, knots)) / s)
            tl = _ex("T_lag1")
            dT_val = np.zeros_like(t) if tl is None else (t - tl)
            dy += coef * (g + g * (1.0 - g) / s * dT_val)
        elif term == "sigT*dT_neg":
            tl = _ex("T_lag1")
            if tl is not None:  # gate mode: cooling hinge inactive on warming path
                s = _lookup_scale(term, scales)
                g = _stable_sigmoid((t - _lookup_knot(term, knots)) / s)
                dy += coef * (
                    g * (1.0 - g) / s * np.maximum(0.0, tl - t)
                    - g * (t < tl).astype(float)
                )
        elif term == "dT*T_bar":
            dy += coef * tb  # d/dT [(T - T_lag1) T_bar] = T_bar, lags fixed
        elif term in ("dT_pos", "dT3_pos", "dT5_pos", "dT10_pos"):
            lag_name = {
                "dT_pos": "T_lag1", "dT3_pos": "T_lag3",
                "dT5_pos": "T_lag5", "dT10_pos": "T_lag10",
            }[term]
            tl = _ex(lag_name)
            dy += coef * (1.0 if tl is None else (t > tl).astype(float))
        elif term in ("dT_neg", "dT3_neg", "dT5_neg", "dT10_neg"):
            lag_name = {
                "dT_neg": "T_lag1", "dT3_neg": "T_lag3",
                "dT5_neg": "T_lag5", "dT10_neg": "T_lag10",
            }[term]
            tl = _ex(lag_name)
            dy += coef * (0.0 if tl is None else -(t < tl).astype(float))
        elif term == "dep_pos":
            dy += coef * (1.0 if diag else (t > tb).astype(float))
        elif term == "dep_neg":
            dy += coef * (0.0 if diag else -(t < tb).astype(float))
        elif term == "T*dep_pos":
            if diag:
                dy += coef * t  # hinge value 0 on the diagonal, up-leg indicator 1
            else:
                dy += coef * (np.maximum(0.0, t - tb) + t * (t > tb).astype(float))
        elif term == "T*dep_neg":
            if not diag:
                dy += coef * (np.maximum(0.0, tb - t) - t * (tb > t).astype(float))
        elif term in EWMA_DEP_TERMS:
            state = _ex("EWMA_" + term[3:5])
            if term.endswith("_pos"):
                dy += coef * (1.0 if state is None else (t > state).astype(float))
            else:
                dy += coef * (0.0 if state is None else -(t < state).astype(float))
        elif term == "T*EWMA_80":
            ew = _ex("EWMA_80")
            dy += coef * (t if ew is None else ew)  # diagonal EWMA = T in gate mode
        elif term in WINDOW_DEP_TERMS:
            state = _ex("T_win" + term[3:].split("_")[0])
            if term.endswith("_pos"):
                dy += coef * (1.0 if state is None else (t > state).astype(float))
            else:
                dy += coef * (0.0 if state is None else -(t < state).astype(float))
        elif term == "DDOWN":
            dy += -coef  # D = runmax - T, runmax exogenous
        elif term == "dDDOWN":
            dy += -coef  # dD = (M - T) - (M_l - T_l): only the -T part moves
        elif term == "DDOWN^2":
            m = _ex("T_runmax")
            mm = t if m is None else m  # up-leg state: runmax = T
            dy += coef * (-2.0) * (mm - t)
        elif term == "T*DDOWN":
            m = _ex("T_runmax")
            mm = t if m is None else m
            dy += coef * (mm - 2.0 * t)
        elif term == "DDOWN*dT":
            m = _ex("T_runmax")
            tl = _ex("T_lag1")
            mm = t if m is None else m
            dT_val = np.zeros_like(t) if tl is None else (t - tl)
            # d/dT [(M - T)(T - Tl)] = (M - T) - (T - Tl), M and Tl exogenous
            dy += coef * ((mm - t) - dT_val)
        elif term in DRAWDOWN_KNOT_TERMS:
            m = _ex("T_runmax")
            mm = t if m is None else m
            d = mm - t
            dy += -coef * (d > _lookup_knot(term, knots)).astype(float)
        elif term == "T*CE_q50":
            ce = _ex("CE_q50")
            # gate mode: CE unknown -> start-of-trajectory state CE = 0
            dy += coef * (0.0 if ce is None else ce)
        elif term == "T*CDD":
            st = _ex("CDD")
            dy += coef * (0.0 if st is None else st)
        elif term == "T*CUP":
            st = _ex("CUP")
            dy += coef * (0.0 if st is None else st)
        elif term == "T*TVOL_80":
            st = _ex("TVOL_80")
            dy += coef * (0.0 if st is None else st)
        elif term in ("LDD_95", "LDD_99"):
            dy += -coef  # LDD = LMAX - T, leaky max exogenous
        elif term == "T*LDD_95":
            m = _ex("LMAX_95")
            mm = t if m is None else m  # up-leg state: leaky max = T
            dy += coef * (mm - 2.0 * t)
        elif term in RUNMAX_KNOT_TERMS:
            m = _ex("T_runmax")
            if m is None:  # gate mode: runmax rides the warming diagonal
                dy += coef * (t > _lookup_knot(term, knots)).astype(float)
            # exogenous runmax: the ratchet hinge is constant w.r.t. T
        elif term == "dep_pos*DDOWN":
            m = _ex("T_runmax")
            mm = t if m is None else m
            ind = np.ones_like(t) if diag else (t > tb).astype(float)
            hinge = np.zeros_like(t) if diag else np.maximum(0.0, t - tb)
            dy += coef * (ind * (mm - t) - hinge)
        elif term == "SDDOWN" or term in SDD_KNOT_TERMS:
            pass  # smoothed-drawdown state: exogenous level
        elif term == "T*SDDOWN":
            st = _ex("SDD")
            dy += coef * (0.0 if st is None else st)  # gate mode: SDD = 0 (up-leg)
        elif term in TP_TERMS:
            k = _lookup_knot(term, knots)
            m = _lookup_scale(term, scales)
            dy += coef * (t > k).astype(float) * np.maximum(0.0, tb - m)
        elif term in TD_TERMS:
            k = _lookup_knot(term, knots)
            dlt = _lookup_scale(term, scales)
            m = _ex("T_runmax")
            mm = t if m is None else m
            d = mm - t
            dy += coef * (
                (t > k).astype(float) * np.maximum(0.0, d - dlt)
                - np.maximum(0.0, t - k) * (d > dlt).astype(float)
            )
        elif term in KNOT_TERMS:
            k = _lookup_knot(term, knots)
            hinge = np.maximum(0.0, t - k)
            ind = (t > k).astype(float)
            if term.endswith("^3"):
                dy += coef * 3.0 * hinge ** 2
            elif term.endswith("^2"):
                dy += coef * 2.0 * hinge
            elif term.endswith("*T_bar"):
                dy += coef * ind * tb
            elif term.endswith("*dT_pos"):
                tl = _ex("T_lag1")
                if tl is None:
                    dy += coef * hinge  # warming diagonal: dT_pos ~ dT
                else:
                    dy += coef * (
                        ind * np.maximum(0.0, t - tl) + hinge * (t > tl).astype(float)
                    )
            elif term.endswith("*dT_neg"):
                tl = _ex("T_lag1")
                if tl is not None:  # warming diagonal: cooling hinge inactive
                    dy += coef * (
                        ind * np.maximum(0.0, tl - t) - hinge * (t < tl).astype(float)
                    )
            elif term.endswith("*dT"):
                tl = _ex("T_lag1")
                if tl is None:
                    dy += coef * hinge  # warming diagonal: dT -> 0, d(dT)/dT = 1
                else:
                    dy += coef * (ind * (t - tl) + hinge)
            else:
                dy += coef * ind
    return dy


def total_derivative(
    coefs: dict[str, float],
    knots: dict[str, float] | None,
    scales: dict[str, float] | None,
    gmt_years: np.ndarray,
    gmt_values: np.ndarray,
    at_year: int,
    history: tuple[np.ndarray, np.ndarray] | None = None,
    t_bar_window: int = 30,
    eps: float = 1e-3,
) -> np.ndarray:
    """Total derivative dy_s / dT_t of a GMT perturbation at ``at_year``.

    Unlike :func:`_derivative_wrt_t` (states exogenous), the perturbation is
    propagated through **every** recursive state (lags, T_bar, EWMA, running
    max, CE, CDD, ...) by rebuilding the features with
    :func:`tyler.surrogate.features.build_path_state_features` -- the same
    1850-history convention as training -- for ``T_t +/- eps`` and taking a
    central difference. Returns an array aligned with ``gmt_years``: zero
    before ``at_year`` for causal forms, the impact response from
    ``at_year`` on (for the non-causal ``SDD`` state, also up to 10 years
    earlier). CE thresholds come from the ``CE_q..`` knots in ``knots``.
    Exact (up to round-off) for forms linear in T and the states; for
    hinged/maxed states it is a one-sided-insensitive central difference.
    """
    years = np.asarray(gmt_years, dtype=np.int64)
    base = np.asarray(gmt_values, dtype=float)
    pos = np.flatnonzero(years == int(at_year))
    if pos.size != 1:
        raise ValueError(f"at_year {at_year} not in gmt_years")
    knots = knots or {}
    ce_thetas = {t: float(knots[t]) for t in CE_QUANTILES if t in knots}

    def _y(vals: np.ndarray) -> np.ndarray:
        feats = build_path_state_features(
            years, vals, history, t_bar_window=t_bar_window, ce_thetas=ce_thetas
        )
        return evaluate(coefs, feats, knots or None, scales or None)

    up = base.copy()
    up[pos[0]] += eps
    dn = base.copy()
    dn[pos[0]] -= eps
    return (_y(up) - _y(dn)) / (2.0 * eps)


def cv_score_form(
    form: str,
    inputs: dict[str, np.ndarray],
    y: np.ndarray,
    n_folds: int,
    seed: int = 42,
    path_constants: dict[str, float] | None = None,
    sample_weight: np.ndarray | None = None,
    groups: np.ndarray | None = None,
    meta: RowMeta | None = None,
    alpha_selection: str = DEFAULT_ALPHA_SELECTION,
    return_decadal: bool = False,
    interpolation_only: bool = False,
    fold_constants: FoldPathConstants | None = None,
    bounds: tuple[float, float] | None = None,
):
    """k-fold CV R² for ``form`` over ``inputs``/``y``. Returns (cv_r2, cv_rmse).

    ``groups`` (per-row fold labels: scenarios / ``cv_group`` for LOSO,
    ``year // 10`` for decade blocks) keeps every row of a group in the same
    fold -- a generalisation score. A shuffled KFold over pooled rows
    (autocorrelated neighbouring years straddle every split, so the score
    measures **interpolation** only) is used only on explicit request,
    ``interpolation_only=True``; without groups and without that flag the
    call raises :class:`ConfigurationError` so no "generalisation" number can
    silently come from shuffled folds.

    ``meta`` drives the inner grouped alpha CV and the decadal R²; with
    ``return_decadal=True`` the return is ``(cv_r2, cv_rmse, cv_r2_decadal)``.
    """
    n = len(y)
    nan_out = (float("nan"),) * (3 if return_decadal else 2)
    if n < n_folds:
        return nan_out
    if groups is not None:
        n_groups = len(np.unique(groups))
        if n_groups < 2:
            return nan_out
        splitter = GroupKFold(n_splits=min(n_folds, n_groups))
        splits = splitter.split(np.arange(n), groups=groups)
    elif interpolation_only:
        splitter = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
        splits = splitter.split(np.arange(n))
    else:
        raise ConfigurationError(
            "cv_score_form: pass grouped fold labels (scenario / cv_group / "
            "year // 10) for a generalisation score; shuffled row KFold is "
            "interpolation-only and needs interpolation_only=True"
        )
    y_pred = np.full(n, np.nan)
    for tr_idx, te_idx in splits:
        f_inputs, f_pc = _fold_inputs(inputs, tr_idx, path_constants, fold_constants)
        in_tr = {k: v[tr_idx] for k, v in f_inputs.items()}
        in_te = {k: v[te_idx] for k, v in f_inputs.items()}
        w_tr = None if sample_weight is None else sample_weight[tr_idx]
        m_tr = None if meta is None else meta.take(tr_idx)
        try:
            knots, scales = compute_form_constants(form, in_tr, f_pc)
            coefs = _fit_any(
                form, in_tr, y[tr_idx], knots, scales, w_tr, m_tr, alpha_selection,
                bounds,
            )[0]
        except (ValueError, np.linalg.LinAlgError):
            continue
        y_pred[te_idx] = _predict_any(form, coefs, in_te, knots, scales, bounds)
    mask = ~np.isnan(y_pred)
    if mask.sum() < 0.5 * n:
        return nan_out
    w_mask = None if sample_weight is None else sample_weight[mask]
    r2 = _r2(y[mask], y_pred[mask], w_mask)
    rmse = _rmse(y[mask], y_pred[mask])
    if not return_decadal:
        return r2, rmse
    dec = float("nan")
    if meta is not None and meta.years is not None:
        dec = decadal_r2(
            y[mask], y_pred[mask], np.asarray(meta.years)[mask],
            None if meta.scen is None else np.asarray(meta.scen)[mask],
        )
    return r2, rmse, dec


def _loso_score_form(
    form: str,
    inputs: dict[str, np.ndarray],
    y: np.ndarray,
    groups: np.ndarray,
    path_constants: dict[str, float] | None = None,
    sample_weight: np.ndarray | None = None,
    meta: RowMeta | None = None,
    alpha_selection: str = DEFAULT_ALPHA_SELECTION,
    return_all: bool = False,
    fold_constants: FoldPathConstants | None = None,
    bounds: tuple[float, float] | None = None,
):
    """Leave-one-group-out CV R² within the training rows (pooled preds).

    Groups default to scenarios (``ssp``); with a ``cv_group`` column they
    may bucket several synthetic scenarios into one fold. Falls back to
    NaN when fewer than two groups are present. When ``sample_weight`` is
    given, fold fits and the pooled R² are weighted (keeps synthetic rows
    at their configured parity with real rows during selection). With
    ``return_all=True`` returns ``(r2, rmse, decadal_r2)``.
    """
    nan_out = (float("nan"),) * 3 if return_all else float("nan")
    labels = np.unique(groups)
    if len(labels) < 2:
        return nan_out
    y_pred = np.full(len(y), np.nan)
    for label in labels:
        te = groups == label
        tr = ~te
        f_inputs, f_pc = _fold_inputs(
            inputs, np.flatnonzero(tr), path_constants, fold_constants
        )
        in_tr = {k: v[tr] for k, v in f_inputs.items()}
        in_te = {k: v[te] for k, v in f_inputs.items()}
        w_tr = None if sample_weight is None else sample_weight[tr]
        m_tr = None if meta is None else meta.take(tr)
        try:
            knots, scales = compute_form_constants(form, in_tr, f_pc)
            coefs = _fit_any(
                form, in_tr, y[tr], knots, scales, w_tr, m_tr, alpha_selection, bounds,
            )[0]
        except (ValueError, np.linalg.LinAlgError):
            continue
        y_pred[te] = _predict_any(form, coefs, in_te, knots, scales, bounds)
    mask = ~np.isnan(y_pred)
    if mask.sum() < 0.5 * len(y):
        return nan_out
    w_mask = None if sample_weight is None else sample_weight[mask]
    r2 = _r2(y[mask], y_pred[mask], w_mask)
    if not return_all:
        return r2
    dec = float("nan")
    if meta is not None and meta.years is not None:
        dec = decadal_r2(
            y[mask], y_pred[mask], np.asarray(meta.years)[mask],
            None if meta.scen is None else np.asarray(meta.scen)[mask],
        )
    return r2, _rmse(y[mask], y_pred[mask]), dec


def fit_all_forms_cv(
    inputs: dict[str, np.ndarray],
    y: np.ndarray,
    indicator: str | None = None,
    forms: Sequence[str] | None = None,
    n_folds: int = 10,
    path_constants: dict[str, float] | None = None,
    sample_weight: np.ndarray | None = None,
    groups: np.ndarray | None = None,
    meta: RowMeta | None = None,
    alpha_selection: str = DEFAULT_ALPHA_SELECTION,
    interpolation_only: bool = False,
    fold_constants: FoldPathConstants | None = None,
) -> list[CandidateFit]:
    """CV-based candidate fits.

    For each form in the allowlist (default: the whole library): the CV R²
    (folds from ``groups``; see :func:`cv_score_form`) is recorded in
    ``r2_holdout`` (with RMSE and decadal R²), then the coefficients are
    refit on the **full** dataset. Monotonicity is evaluated on the final
    full-data fit.

    ``sample_weight`` and ``groups`` are honoured throughout. The ``cv_folds >
    0`` caller used to read neither, so an augmented dataset fitted with
    ``--cv-folds N`` silently gave its synthetic rows weight 1.0 and let rows
    from one source straddle a fold boundary.

    Without ``groups`` the call raises unless ``interpolation_only=True``
    (the labelled ``cv_scheme="kfold_interpolation"`` diagnostic).
    """
    forms = _resolve_forms(forms)
    t = inputs["T"]
    t_min, t_max = float(np.min(t)), float(np.max(t))
    direction = MONOTONE_INDICATORS.get(indicator or "")

    candidates: list[CandidateFit] = []
    for form in forms:
        if not _form_inputs_available(form, inputs):
            continue
        bnds = link_bounds(form, indicator)
        if bnds is None:  # link form not applicable to this indicator
            continue

        cv_r2, cv_rmse, cv_dec = cv_score_form(
            form,
            inputs,
            y,
            n_folds=n_folds,
            path_constants=path_constants,
            sample_weight=sample_weight,
            groups=groups,
            meta=meta,
            alpha_selection=alpha_selection,
            return_decadal=True,
            interpolation_only=interpolation_only,
            fold_constants=fold_constants,
            bounds=bnds,
        )
        if np.isnan(cv_r2):
            continue

        # Refit on the full dataset to get final coefficients
        try:
            knots, scales = compute_form_constants(form, inputs, path_constants)
            coefs, r2_train, alpha, status = _fit_any(
                form, inputs, y, knots, scales, sample_weight, meta,
                alpha_selection, bnds,
            )
        except (ValueError, np.linalg.LinAlgError):
            continue

        mono = True
        if direction is not None:
            mono = _monotone_ok(coefs, knots, direction, t_min, t_max, scales=scales)

        candidates.append(
            CandidateFit(
                form=form,
                coefficients=coefs,
                knots=knots,
                scales=scales,
                r2_train=r2_train,
                r2_holdout=cv_r2,
                rmse_holdout=cv_rmse,
                monotone_ok=mono,
                rmse_train=_rmse(y, _predict_any(form, coefs, inputs, knots, scales, bnds)),
                r2_holdout_decadal=cv_dec,
                alpha=alpha,
                # pooled CV R² already divides by the pooled-data variance
                r2_holdout_traindenom=cv_r2,
                link=FORM_LINKS.get(form, "identity"),
                link_lb=bnds[0],
                link_ub=bnds[1],
                fit_status=status,
            )
        )
    return candidates


def fit_all_forms(
    inputs_train: dict[str, np.ndarray],
    y_train: np.ndarray,
    inputs_holdout: dict[str, np.ndarray],
    y_holdout: np.ndarray,
    indicator: str | None = None,
    forms: Sequence[str] | None = None,
    path_constants: dict[str, float] | None = None,
    select_groups: np.ndarray | None = None,
    sample_weight: np.ndarray | None = None,
    meta_train: RowMeta | None = None,
    meta_holdout: RowMeta | None = None,
    alpha_selection: str = DEFAULT_ALPHA_SELECTION,
    fold_constants: FoldPathConstants | None = None,
) -> list[CandidateFit]:
    """Fit every allowlisted form for which the required inputs are present.

    When ``select_groups`` (per-training-row fold labels) is given, each
    candidate also carries ``r2_select`` (plus ``rmse_select`` and
    ``r2_select_decadal``) -- the internal leave-one-group-out CV scores
    used by the honest selection protocol. ``sample_weight`` weights the
    fits and the selection score; the holdout metrics stay unweighted.
    ``meta_train`` drives the grouped ridge-alpha CV; ``meta_holdout`` the
    hold-out decadal R².
    """
    forms = _resolve_forms(forms)
    t_train = inputs_train["T"]
    t_min, t_max = float(np.min(t_train)), float(np.max(t_train))
    direction = MONOTONE_INDICATORS.get(indicator or "")
    if meta_train is None and select_groups is not None:
        meta_train = RowMeta(groups=select_groups)

    candidates: list[CandidateFit] = []
    for form in forms:
        if not _form_inputs_available(form, inputs_train):
            continue
        if not _form_inputs_available(form, inputs_holdout):
            continue
        bnds = link_bounds(form, indicator)
        if bnds is None:  # link form not applicable to this indicator
            continue

        try:
            knots, scales = compute_form_constants(form, inputs_train, path_constants)
            coefs, r2_train, alpha, status = _fit_any(
                form, inputs_train, y_train, knots, scales, sample_weight,
                meta_train, alpha_selection, bnds,
            )
        except (ValueError, np.linalg.LinAlgError):
            continue

        y_hat_h = _predict_any(form, coefs, inputs_holdout, knots, scales, bnds)
        r2_h = _r2(y_holdout, y_hat_h)
        rmse_h = _rmse(y_holdout, y_hat_h)
        # Unweighted on both sides: the hold-out MSE is unweighted (hold-out
        # rows carry no weights), so the training variance is too.
        r2_h_common = r2_common_denominator(y_holdout, y_hat_h, y_train)
        dec_h = float("nan")
        if meta_holdout is not None:
            dec_h = decadal_r2(y_holdout, y_hat_h, meta_holdout.years, meta_holdout.scen)

        r2_sel = rmse_sel = dec_sel = float("nan")
        if select_groups is not None:
            r2_sel, rmse_sel, dec_sel = _loso_score_form(
                form, inputs_train, y_train, select_groups, path_constants,
                sample_weight, meta_train, alpha_selection, return_all=True,
                fold_constants=fold_constants, bounds=bnds,
            )

        mono = True
        if direction is not None:
            mono = _monotone_ok(coefs, knots, direction, t_min, t_max, scales=scales)

        candidates.append(
            CandidateFit(
                form=form,
                coefficients=coefs,
                knots=knots,
                scales=scales,
                r2_train=r2_train,
                r2_holdout=r2_h,
                rmse_holdout=rmse_h,
                monotone_ok=mono,
                r2_select=r2_sel,
                rmse_train=_rmse(
                    y_train, _predict_any(form, coefs, inputs_train, knots, scales, bnds)
                ),
                r2_holdout_decadal=dec_h,
                rmse_select=rmse_sel,
                r2_select_decadal=dec_sel,
                alpha=alpha,
                r2_holdout_traindenom=r2_h_common,
                link=FORM_LINKS.get(form, "identity"),
                link_lb=bnds[0],
                link_ub=bnds[1],
                fit_status=status,
            )
        )

    return candidates


def select_form(
    candidates: Sequence[CandidateFit],
    delta_r2: float = 0.01,
    enforce_monotone: bool = True,
    r2_floor: float = 0.0,
    by: str = "r2_holdout",
) -> CandidateFit | None:
    """Lowest-parameter form whose score is within ``delta_r2`` of the best.

    ``by`` names the CandidateFit attribute used as the selection score
    (``r2_select`` for honest internal-CV selection -- the v1.2 default
    protocol -- ``r2_holdout`` for CV mode and the leaky diagnostic).
    Candidates scoring below ``r2_floor`` are dropped first -- these are
    pathological extrapolations (predicting worse than the mean). If every
    candidate falls below the floor, falls back to the lowest-parameter form
    regardless (P1 in practice) so the indicator still has a surrogate, just
    a flagged-bad one.
    """
    if not candidates:
        return None

    pool = list(candidates)
    if enforce_monotone:
        mono_pool = [c for c in pool if c.monotone_ok]
        if mono_pool:
            pool = mono_pool

    def score(c: CandidateFit) -> float:
        return getattr(c, by)

    valid = [c for c in pool if not np.isnan(score(c))]
    if not valid:
        return None

    above_floor = [c for c in valid if score(c) >= r2_floor]
    if above_floor:
        valid = above_floor
        best = max(score(c) for c in valid)
        eligible = [c for c in valid if score(c) >= best - delta_r2]
    else:
        # All forms extrapolate badly. Pick the lowest-param one — the
        # surrogate is "bad but bounded" instead of "bad and explosive".
        eligible = valid

    eligible.sort(key=lambda c: (n_params(c.form), -score(c)))
    return eligible[0] if eligible else None


def _resolve_selection(selection: str | None, cv_select: bool | None) -> str:
    """Map the (selection, deprecated cv_select) pair to a selection mode."""
    if cv_select is not None:
        if cv_select:
            if selection not in (None, "loso"):
                raise ConfigurationError(
                    "cv_select=True conflicts with selection="
                    f"{selection!r}; cv_select is a deprecated alias for 'loso'"
                )
            return "loso"
        warnings.warn(
            "cv_select=False no longer selects forms on the held-out scenario; "
            "honest LOSO selection is the default. Pass "
            "selection='leaky_diagnostic' to reproduce the legacy (test-set "
            "selection) protocol as a diagnostic.",
            DeprecationWarning,
            stacklevel=3,
        )
    sel = DEFAULT_SELECTION if selection is None else str(selection)
    if sel not in SELECTION_MODES:
        raise ConfigurationError(
            f"selection must be one of {SELECTION_MODES}, got {sel!r}"
        )
    return sel


def _cv_groups(df: pd.DataFrame, cv_scheme: str) -> np.ndarray | None:
    """Fold labels for the ``cv_folds > 0`` mode."""
    if cv_scheme == "loso":
        col = "cv_group" if "cv_group" in df.columns else "ssp"
        return df[col].to_numpy()
    if cv_scheme == "decade":
        if "year" not in df.columns:
            raise ConfigurationError("cv_scheme='decade' needs a 'year' column")
        return (df["year"].to_numpy() // 10).astype(np.int64)
    if cv_scheme == "kfold_interpolation":
        return None
    raise ConfigurationError(f"cv_scheme must be one of {CV_SCHEMES}, got {cv_scheme!r}")


def _fit_group_with_candidates(
    iso3: str,
    indicator: str,
    climate_model: str,
    train_df: pd.DataFrame,
    holdout_df: pd.DataFrame,
    delta_r2: float,
    enforce_monotone: bool,
    forms: Sequence[str] | None,
    r2_floor: float = 0.0,
    cv_folds: int = 0,
    cv_select: bool | None = None,
    selection: str | None = None,
    cv_scheme: str = DEFAULT_CV_SCHEME,
    alpha_selection: str = DEFAULT_ALPHA_SELECTION,
    paths: GmtPaths | None = None,
    arms: "Mapping[str, tuple[Sequence[str] | None, str]] | None" = None,
) -> tuple[FitResult | None, list[dict]]:
    """Worker for one (iso3, indicator, model) group used by ``fit_dataset``.

    ``arms`` (see :func:`fit_dataset_arms`): when given, every candidate of
    the pool is fitted ONCE and each arm ``name -> (forms subset, selection)``
    is a re-selection among its subset; the first return value is then a
    ``{arm: FitResult | None}`` dict instead of one record.

    If ``cv_folds > 0``, selects via CV over the *combined* train+holdout
    rows (folds per ``cv_scheme``; the held-out scenario is treated as
    ordinary data). Otherwise selects by internal leave-one-scenario-out CV
    within the training scenarios (``selection="loso"``, default) or, as a
    named diagnostic only, on the held-out scenario itself
    (``selection="leaky_diagnostic"``).
    """
    sel_mode = _resolve_selection(selection, cv_select) if cv_folds <= 0 else "cv"
    if cv_folds > 0:
        full_df = pd.concat([train_df, holdout_df], ignore_index=True)
        if len(full_df) < max(10, cv_folds):
            return None, []
        full_df, _, path_constants = _augment_path_columns(
            full_df, full_df.iloc[0:0], paths
        )
        inputs_full = _build_inputs(full_df)
        y_full = full_df["value"].to_numpy(dtype=float)
        meta_full = RowMeta.from_frame(full_df)
        cands = fit_all_forms_cv(
            inputs=inputs_full,
            y=y_full,
            indicator=indicator,
            forms=forms,
            n_folds=cv_folds,
            path_constants=path_constants,
            sample_weight=(
                full_df["weight"].to_numpy(dtype=float)
                if "weight" in full_df.columns
                else None
            ),
            groups=_cv_groups(full_df, cv_scheme),
            meta=meta_full,
            alpha_selection=alpha_selection,
            interpolation_only=cv_scheme == "kfold_interpolation",
            fold_constants=FoldPathConstants(full_df, paths),
        )
        n_train_eff = len(full_df)
        n_holdout_eff = 0
        t_train = inputs_full["T"]
        select_by = "r2_holdout"
        scheme_label = cv_scheme
    else:
        if len(train_df) < 10 or len(holdout_df) < 1:
            return None, []
        train_df, holdout_df, path_constants = _augment_path_columns(
            train_df, holdout_df, paths
        )
        inputs_train = _build_inputs(train_df)
        inputs_holdout = _build_inputs(holdout_df)
        y_train = train_df["value"].to_numpy(dtype=float)
        y_holdout = holdout_df["value"].to_numpy(dtype=float)
        sample_weight = (
            train_df["weight"].to_numpy(dtype=float)
            if "weight" in train_df.columns
            else None
        )
        meta_train = RowMeta.from_frame(train_df)
        select_groups = meta_train.groups if sel_mode == "loso" else None
        if sel_mode == "loso" and select_groups is None:
            raise ConfigurationError(
                "Honest leave-one-scenario-out selection (the default) needs a "
                "grouping column ('ssp' or 'cv_group'); pass "
                "selection='leaky_diagnostic' only for the legacy diagnostic."
            )
        cands = fit_all_forms(
            inputs_train=inputs_train,
            y_train=y_train,
            inputs_holdout=inputs_holdout,
            y_holdout=y_holdout,
            indicator=indicator,
            forms=forms,
            path_constants=path_constants,
            select_groups=select_groups,
            sample_weight=sample_weight,
            meta_train=meta_train,
            meta_holdout=RowMeta.from_frame(holdout_df),
            alpha_selection=alpha_selection,
            fold_constants=FoldPathConstants(train_df, paths),
        )
        n_train_eff = len(train_df)
        n_holdout_eff = len(holdout_df)
        t_train = inputs_train["T"]
        select_by = "r2_select" if sel_mode == "loso" else "r2_holdout"
        scheme_label = "holdout"
    cand_rows = [
        {
            "iso3": iso3,
            "indicator": indicator,
            "climate_model": climate_model,
            "form": c.form,
            "n_params": n_params(c.form),
            "r2_train": c.r2_train,
            "rmse_train": c.rmse_train,
            "r2_holdout": c.r2_holdout,
            "rmse_holdout": c.rmse_holdout,
            "r2_holdout_decadal": c.r2_holdout_decadal,
            "r2_holdout_traindenom": c.r2_holdout_traindenom,
            "r2_select": c.r2_select,
            "rmse_select": c.rmse_select,
            "r2_select_decadal": c.r2_select_decadal,
            "alpha": c.alpha,
            "monotone_ok": c.monotone_ok,
            "selection": sel_mode,
            "cv_scheme": scheme_label,
            # link-form columns appear only when a link (NLS) form was fitted,
            # so default-library reports keep their exact schema
            **(
                {"link": c.link, "fit_status": c.fit_status}
                if c.link != "identity" else {}
            ),
        }
        for c in cands
    ]

    def record(chosen: CandidateFit, label: str) -> FitResult:
        return _fit_record(
            iso3, indicator, climate_model, chosen, n_train_eff, n_holdout_eff,
            t_train, label, scheme_label,
        )

    if arms is not None:
        out: dict[str, FitResult | None] = {}
        for arm, (arm_forms, arm_sel) in arms.items():
            keep = None if arm_forms is None else set(arm_forms)
            pool = [c for c in cands if keep is None or c.form in keep]
            if arm_sel == "leaky":
                if sel_mode == "cv":
                    raise ConfigurationError("leaky arms need the held-out-scenario mode")
                by, label = "r2_holdout", "leaky_diagnostic"
            elif arm_sel == "honest":
                by, label = select_by, sel_mode
            else:
                raise ConfigurationError(f"arm selection must be honest|leaky, got {arm_sel!r}")
            chosen = select_form(
                pool, delta_r2=delta_r2, enforce_monotone=enforce_monotone,
                r2_floor=r2_floor, by=by,
            )
            out[arm] = None if chosen is None else record(chosen, label)
        return out, cand_rows

    chosen = select_form(
        cands,
        delta_r2=delta_r2,
        enforce_monotone=enforce_monotone,
        r2_floor=r2_floor,
        by=select_by,
    )
    if chosen is None:
        return None, cand_rows
    return record(chosen, sel_mode), cand_rows


def _fit_record(
    iso3: str,
    indicator: str,
    climate_model: str,
    chosen: CandidateFit,
    n_train_eff: int,
    n_holdout_eff: int,
    t_train: np.ndarray,
    sel_mode: str,
    scheme_label: str,
) -> FitResult:
    """The :class:`FitResult` of a selected candidate."""
    return FitResult(
        iso3=iso3,
        indicator=indicator,
        climate_model=climate_model,
        form=chosen.form,
        coefficients=chosen.coefficients,
        knots=chosen.knots,
        scales=chosen.scales,
        r2_train=chosen.r2_train,
        r2_holdout=chosen.r2_holdout,
        rmse_holdout=chosen.rmse_holdout,
        r2_select=chosen.r2_select,
        n_train=n_train_eff,
        n_holdout=n_holdout_eff,
        t_min=float(np.min(t_train)),
        t_max=float(np.max(t_train)),
        monotone_ok=chosen.monotone_ok,
        rmse_train=chosen.rmse_train,
        r2_holdout_decadal=chosen.r2_holdout_decadal,
        rmse_select=chosen.rmse_select,
        r2_select_decadal=chosen.r2_select_decadal,
        alpha=chosen.alpha,
        r2_holdout_traindenom=chosen.r2_holdout_traindenom,
        selection=sel_mode,
        cv_scheme=scheme_label,
        link=chosen.link,
        link_lb=chosen.link_lb,
        link_ub=chosen.link_ub,
        fit_status=chosen.fit_status,
    )


def fit_group(
    iso3: str,
    indicator: str,
    climate_model: str,
    train_df: pd.DataFrame,
    holdout_df: pd.DataFrame,
    delta_r2: float = 0.01,
    enforce_monotone: bool = True,
    forms: Sequence[str] | None = None,
    selection: str | None = None,
    gmt_paths: pd.DataFrame | GmtPaths | None = None,
) -> FitResult | None:
    """Convenience wrapper around :func:`_fit_group_with_candidates`.

    ``gmt_paths`` (long ``(climate_model, ssp, year, T)`` table or the dict
    of :func:`gmt_paths_to_dict`; default: ``train_df.attrs["gmt_paths"]``)
    gives the 1850-spliced paths CE accumulates over; without a matching
    path CE falls back to the rows present and a ``UserWarning`` names each
    such (model, scenario).
    """
    if gmt_paths is None:
        gmt_paths = train_df.attrs.get("gmt_paths")
    paths = gmt_paths if isinstance(gmt_paths, dict) else gmt_paths_to_dict(gmt_paths)
    record, _ = _fit_group_with_candidates(
        iso3, indicator, climate_model, train_df, holdout_df,
        delta_r2, enforce_monotone, forms, selection=selection, paths=paths,
    )
    return record


def fit_dataset(
    df: pd.DataFrame,
    holdout_scenario: str = DEFAULT_HOLDOUT_SCENARIO,
    delta_r2: float = 0.01,
    enforce_monotone: bool = True,
    forms: Sequence[str] | None = None,
    indicators: Iterable[str] | None = None,
    countries: Iterable[str] | None = None,
    models: Iterable[str] | None = None,
    progress: bool = False,
    n_jobs: int = 1,
    r2_floor: float = 0.0,
    cv_folds: int = 0,
    cv_select: bool | None = None,
    selection: str | None = None,
    cv_scheme: str = DEFAULT_CV_SCHEME,
    alpha_selection: str = DEFAULT_ALPHA_SELECTION,
    gmt_paths: pd.DataFrame | None = None,
    library: str = "default",
    _arms: "Mapping[str, tuple[Sequence[str] | None, str]] | None" = None,
) -> tuple[list[FitResult], list[dict]]:
    """Fit every (iso3, indicator, climate_model) group present in ``df``.

    ``df`` must have columns: ``iso3, climate_model, ssp, year, T, value, indicator``
    and optionally ``T_bar``, ``T_lag1..3``, ``T_lag5``, ``T_lag10``,
    ``EWMA_*``, ``T_runmax``, ``SDD`` ... (forms whose inputs are absent are
    skipped). ``CE_q..`` are derived internally per group over the
    1850-spliced ``gmt_paths`` (default: ``df.attrs["gmt_paths"]`` as
    attached by :func:`tyler.surrogate.data_sources.load_gdl_dataset`).
    Rows with a NaN target or NaN ``T`` (QC-masked blocks, see
    :class:`tyler.io.gdl.IndicatorStore` ``qc_zero_blocks``) are dropped
    (logged).

    .. note:: ``holdout_scenario`` defaults to ``"ssp370"``. This is a
       **changed default**: the legacy library used ``ssp245``, which is
       partially missing from the country GDL CSV and silently dropped
       groups. Pass ``holdout_scenario="ssp245"`` for legacy behaviour.

    ``forms`` restricts the candidate library to an allowlist of form
    names (e.g. ``("P1", "P2", "P3")``); unknown names raise
    :class:`tyler.errors.ConfigurationError`.

    ``selection`` (``cv_folds == 0``): ``"loso"`` (default, honest
    leave-one-scenario-out selection within the training scenarios; needs a
    ``ssp``/``cv_group`` column and >= 2 training groups, else raises) or
    ``"leaky_diagnostic"`` (select on the held-out scenario -- diagnostic
    only). ``cv_select`` is a deprecated alias (see module docstring).
    ``cv_scheme`` (``cv_folds > 0``): ``"loso"`` (default), ``"decade"``,
    or ``"kfold_interpolation"``. ``alpha_selection``: ``"grouped"``
    (default) or ``"loo_rows"`` (legacy).

    Optional dataset columns: ``weight`` (per-row sample weight for the
    ridge fits and the LOSO selection score) and ``cv_group`` (fold label
    overriding ``ssp`` for the LOSO folds) — see the module docstring.

    ``library`` (v1.3) picks the candidate pool when ``forms is None``:
    ``"default"`` (the frozen 259-form library -- unchanged behaviour),
    ``"extended"`` (default + the opt-in smooth / link families of
    :data:`tyler.surrogate.features.EXTENDED_FORMS`) or ``"extended_only"``.
    """
    _resolve_forms(forms, library)  # fail fast on unknown names, before grouping
    if forms is None and library != "default":
        forms = _resolve_forms(None, library)
    if cv_select and cv_folds > 0:
        raise ConfigurationError("cv_select and cv_folds > 0 are mutually exclusive")
    if selection is not None and cv_folds > 0:
        raise ConfigurationError(
            "selection applies to the held-out-scenario mode (cv_folds == 0); "
            "use cv_scheme for cv_folds > 0"
        )
    if alpha_selection not in ALPHA_SELECTION_MODES:
        raise ConfigurationError(
            f"alpha_selection must be one of {ALPHA_SELECTION_MODES}, "
            f"got {alpha_selection!r}"
        )
    if cv_folds > 0 and cv_scheme not in CV_SCHEMES:
        raise ConfigurationError(
            f"cv_scheme must be one of {CV_SCHEMES}, got {cv_scheme!r}"
        )
    sel_mode = _resolve_selection(selection, cv_select) if cv_folds <= 0 else "cv"

    if sel_mode == "loso" and not ({"ssp", "cv_group"} & set(df.columns)):
        raise ConfigurationError(
            "Honest leave-one-scenario-out form selection (the default) needs "
            "a grouping column ('ssp' or 'cv_group') in the dataset. Pass "
            "selection='leaky_diagnostic' only for the legacy diagnostic that "
            "selects on the held-out scenario."
        )
    required = {"iso3", "climate_model", "ssp", "year", "T", "value", "indicator"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"fit_dataset: missing columns {sorted(missing)}")

    if gmt_paths is None:
        gmt_paths = df.attrs.get("gmt_paths")
    paths_all = gmt_paths_to_dict(gmt_paths)
    if df.attrs:
        # A DataFrame-valued attr makes every later pd.concat of slices
        # (CV mode, joblib pickling) compare attrs and raise; the paths are
        # now held in `paths_all`.
        df = df.copy(deep=False)
        df.attrs = {}

    # QC-NaN rows: IndicatorStore(qc_zero_blocks=True) (WS1-B) turns
    # zero-filled (model, scenario, year, indicator) blocks into NaN; such
    # rows -- and rows without a GMT value -- are not data and never reach a
    # fit, a CV fold or a reported metric.
    bad = df["value"].isna() | df["T"].isna()
    n_nan = int(bad.sum())
    if n_nan:
        logger.info("fit_dataset: dropping %d QC-NaN rows (target or T)", n_nan)
        df = df[~bad]

    if indicators is not None:
        df = df[df["indicator"].isin(set(indicators))]
    if countries is not None:
        df = df[df["iso3"].isin(set(countries))]
    if models is not None:
        df = df[df["climate_model"].isin(set(models))]

    if sel_mode == "loso":
        fold_col = "cv_group" if "cv_group" in df.columns else "ssp"
        train_rows = df[df["ssp"] != holdout_scenario]
        n_groups = train_rows[fold_col].nunique()
        if len(train_rows) and n_groups < 2:
            raise ConfigurationError(
                f"Honest LOSO selection needs >= 2 training groups in "
                f"{fold_col!r} after holding out {holdout_scenario!r}; found "
                f"{n_groups}. Add training scenarios, or pass "
                "selection='leaky_diagnostic' (diagnostic only)."
            )

    if paths_all:
        present = set(
            zip(df["climate_model"].astype(str), df["ssp"].astype(str))
        )
        n_missing = len(present - set(paths_all))
        if n_missing:
            logger.info(
                "fit_dataset: %d (model, scenario) trajectories have no "
                "1850-spliced GMT path; their CE states accumulate over the "
                "rows present", n_missing,
            )

    groups = df.groupby(["iso3", "indicator", "climate_model"], sort=False)
    total = groups.ngroups

    jobs: list[tuple[tuple[str, str, str], pd.DataFrame, pd.DataFrame]] = []
    for (iso3, indicator, climate_model), grp in groups:
        if cv_folds > 0:
            # All rows go into "train"; holdout slot is empty.
            train = grp
            holdout = grp.iloc[0:0]
            if len(train) < max(10, cv_folds):
                continue
        else:
            train = grp[grp["ssp"] != holdout_scenario]
            holdout = grp[grp["ssp"] == holdout_scenario]
            if len(train) < 10 or len(holdout) == 0:
                continue
        jobs.append(((iso3, indicator, climate_model), train, holdout))

    if progress:
        print(
            f"  Fitting {len(jobs)}/{total} groups (n_jobs={n_jobs}, "
            f"selection={sel_mode}, "
            f"cv_scheme={cv_scheme if cv_folds > 0 else 'holdout'}, "
            f"alpha={alpha_selection})"
        )

    def _paths_for(model: str) -> GmtPaths:
        return {k: v for k, v in paths_all.items() if k[0] == str(model)}

    kwargs = dict(
        r2_floor=r2_floor,
        cv_folds=cv_folds,
        selection=None if cv_folds > 0 else sel_mode,
        cv_scheme=cv_scheme,
        alpha_selection=alpha_selection,
    )
    if _arms is not None:
        kwargs["arms"] = _arms
    if n_jobs == 1 or len(jobs) < 2:
        results = [
            _fit_group_with_candidates(
                key[0], key[1], key[2], train, holdout, delta_r2, enforce_monotone,
                forms, paths=_paths_for(key[2]), **kwargs,
            )
            for key, train, holdout in jobs
        ]
    else:
        from joblib import Parallel, delayed

        results = Parallel(n_jobs=n_jobs, verbose=10 if progress else 0)(
            delayed(_fit_group_with_candidates)(
                key[0], key[1], key[2], train, holdout, delta_r2, enforce_monotone,
                forms, paths=_paths_for(key[2]), **kwargs,
            )
            for key, train, holdout in jobs
        )

    if _arms is not None:
        by_arm: dict[str, list[FitResult]] = {arm: [] for arm in _arms}
        candidate_records = []
        for per_arm, cand_rows in results:
            candidate_records.extend(cand_rows)
            for arm, rec in (per_arm or {}).items():
                if rec is not None:
                    by_arm[arm].append(rec)
        return by_arm, candidate_records  # type: ignore[return-value]

    fits: list[FitResult] = []
    candidate_records: list[dict] = []
    for fit_record, cand_rows in results:
        candidate_records.extend(cand_rows)
        if fit_record is not None:
            fits.append(fit_record)
    if len(fits) < len(jobs):
        logger.warning(
            "fit_dataset: %d of %d groups produced no fit (e.g. fewer than two "
            "training scenarios for LOSO selection)", len(jobs) - len(fits), len(jobs),
        )

    return fits, candidate_records


#: Selection labels of :func:`fit_dataset_arms`.
ARM_SELECTIONS: tuple[str, ...] = ("honest", "leaky")


def arm_pool(arms: Mapping[str, tuple[Sequence[str] | None, str]],
             library: str = "default") -> tuple[str, ...]:
    """Candidate pool of a set of arms: the union of their form subsets in
    library order (an arm with ``forms=None`` contributes the whole
    ``library``)."""
    order = library_forms("extended")
    wanted: set[str] = set()
    for forms, _sel in arms.values():
        wanted |= set(_resolve_forms(None, library) if forms is None else _resolve_forms(forms))
    return tuple(f for f in order if f in wanted)


def fit_dataset_arms(
    df: pd.DataFrame,
    arms: Mapping[str, tuple[Sequence[str] | None, str]],
    *,
    library: str = "default",
    **kwargs,
) -> tuple[dict[str, list[FitResult]], list[dict]]:
    """Several form-library tiers x selection protocols from ONE candidate pass.

    ``arms`` maps an arm name to ``(forms, selection)``: ``forms`` is the
    tier's allowlist (``None`` = the whole ``library``) and ``selection`` is
    ``"honest"`` (the protocol's honest score: LOSO within the training
    scenarios in held-out-scenario mode, the CV score with ``cv_folds > 0``)
    or ``"leaky"`` (rank by the held-out-scenario score -- selection on the
    test set; diagnostic only, held-out-scenario mode only).

    Every candidate of the union pool (:func:`arm_pool`) is fitted once per
    group; each arm then runs :func:`select_form` on its own subset. Because
    candidate fits are independent of each other (per-form constants, ridge
    alpha and LOSO scores), this is exactly the fit
    ``fit_dataset(df, forms=<subset>, selection=...)`` would return, at the
    cost of the largest tier alone (``tests/test_surrogate_arms.py`` checks
    the equivalence). ``kwargs`` are those of :func:`fit_dataset` (no
    ``forms`` / ``selection``). Returns ``({arm: [FitResult]}, candidate
    rows of the whole pool)``.
    """
    for bad in ("forms", "selection", "cv_select"):
        if bad in kwargs:
            raise ConfigurationError(f"fit_dataset_arms: {bad!r} is set per arm")
    for arm, (_forms, sel) in arms.items():
        if sel not in ARM_SELECTIONS:
            raise ConfigurationError(f"arm {arm!r}: selection must be one of {ARM_SELECTIONS}")
        if sel == "leaky" and int(kwargs.get("cv_folds", 0)) > 0:
            raise ConfigurationError(f"arm {arm!r}: leaky selection needs cv_folds == 0")
    pool = arm_pool(arms, library)
    return fit_dataset(df, forms=pool, _arms=dict(arms), **kwargs)


def fits_to_dataframe(fits: Sequence[FitResult]) -> pd.DataFrame:
    """Long-format coefficient table (one row per term, suitable for GAMS)."""
    rows = []
    for fit in fits:
        rows.extend(fit.to_long_rows())
    return pd.DataFrame(rows)


#: Metric columns of :func:`fits_summary` (R² always next to RMSE and the
#: decadal R²; see the module docstring for why).
SUMMARY_METRICS: tuple[str, ...] = (
    "r2_train", "rmse_train",
    "r2_holdout", "rmse_holdout", "r2_holdout_decadal", "r2_holdout_traindenom",
    "r2_select", "rmse_select", "r2_select_decadal",
)


def fits_summary(fits: Sequence[FitResult]) -> pd.DataFrame:
    """One row per fit: chosen form, R² with RMSE and decadal R², range.

    ``link`` / ``fit_status`` columns are appended only when some fit uses a
    link (NLS) form (the default library never does)."""
    out = pd.DataFrame(
        [
            {
                "iso3": f.iso3,
                "indicator": f.indicator,
                "climate_model": f.climate_model,
                "form": f.form,
                "n_params": n_params(f.form),
                "smooth_tier": FORM_META[f.form].smooth_tier,
                **{m: getattr(f, m) for m in SUMMARY_METRICS},
                "alpha": f.alpha,
                "selection": f.selection,
                "cv_scheme": f.cv_scheme,
                "n_train": f.n_train,
                "n_holdout": f.n_holdout,
                "t_min": f.t_min,
                "t_max": f.t_max,
                "monotone_ok": f.monotone_ok,
            }
            for f in fits
        ]
    )
    if any(f.link != "identity" for f in fits):
        out["link"] = [f.link for f in fits]
        out["fit_status"] = [f.fit_status for f in fits]
    return out


def metrics_overview(summary: pd.DataFrame) -> pd.DataFrame:
    """Median of every metric in a :func:`fits_summary` frame per indicator
    -- R², RMSE and decadal R² side by side -- plus an ``ALL`` row that pools
    only the unit-free R² columns (RMSEs of different indicators have
    different units, so their pooled median is NaN by design)."""
    cols = [c for c in SUMMARY_METRICS if c in summary.columns]
    if summary.empty or not cols:
        return pd.DataFrame(columns=["indicator", *cols])
    per = summary.groupby("indicator")[cols].median()
    per.loc["ALL"] = [
        float(summary[c].median()) if c.startswith("r2") else float("nan")
        for c in cols
    ]
    return per.reset_index()
