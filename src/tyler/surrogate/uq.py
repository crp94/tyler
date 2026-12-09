"""Uncertainty-aware surrogates (v1.3, opt-in via ``FitArgs.uq``).

Modes (combinable; ``"none"`` is the default and writes nothing extra):

``per_model``
    The per-(country, indicator, climate model) fits of the default pipeline
    exported with an explicit model dimension (GAMS set ``m``) -- the
    ensemble *is* the uncertainty. No extra fitting.
``mean_cov``
    One COMMON form per (country, indicator) (:func:`choose_common_forms`),
    frozen constants from the pooled training rows of all models, refitted
    per model by the same ridge (grouped-CV alpha). Exported: the
    multi-model mean coefficients, a coefficient covariance and a residual
    variance, so the predictive variance at basis vector ``b(T, states)`` is
    the quadratic form ``b' C b + sigma2_res``. Components:

    * ``cov_between`` -- sample covariance (ddof = 1) of the per-model
      coefficient vectors (structural / between-model);
    * ``cov_fit`` -- mean over models of the ridge posterior
      ``Sigma_m = s2_m (Xs'Xs + a I)^-1 Xs'Xs (Xs'Xs + a I)^-1`` mapped to raw
      coefficient space (``s2_m`` = residual variance with the ridge
      effective degrees of freedom; standardised centred design, intercept
      variance ``s2_m / n``, independent of the slopes);
    * ``cov_total = cov_between + cov_fit``. Documented approximation: the
      sample covariance of fitted coefficients already contains fit noise,
      so the sum is mildly conservative; annual residuals are
      autocorrelated, so ``Sigma_m`` alone would be optimistic.
    * ``sigma2_res`` -- mean residual variance over models (internal
      variability around each model's own fit).

``quantile``
    Linear quantile regression of the SAME common form (same frozen
    constants) on the pooled multi-model training rows, for the quantile
    levels ``q`` (default 0.05 / 0.5 / 0.95). Solved exactly as a linear
    programme (:func:`quantreg_lp`; ``scipy.optimize.linprog`` / HiGHS --
    statsmodels' ``QuantReg`` is used instead when importable). Non-crossing
    is checked on the training rows and on a warming ramp; crossing sets are
    REPAIRED by the location-shift construction (median-fit slopes, each
    quantile's intercept = median-fit intercept + the empirical q-quantile
    of the median-fit residuals), which cannot cross; ``repaired`` records
    it.

Common forms must be identity-link, GAMS-exportable (causal), not RCS and
built only from dataset columns (no cumulative-exceedance states, whose
thresholds are per fit); with ``smooth_only=True`` (default) also smooth
tier, so every UQ export has a GAMS equation-mode (NLP) expression.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from ..errors import ConfigurationError
from .features import (
    FORM_META,
    NONCAUSAL_INPUTS,
    RCS_FORMS,
    build_path_state_features,
    compute_form_constants,
    design_matrix,
    form_terms,
    n_params,
    required_inputs,
)
from .fit import (
    FitResult,
    RowMeta,
    _build_inputs,
    _fit_one_form,
)

UQ_MODES: tuple[str, ...] = ("none", "per_model", "mean_cov", "quantile")
DEFAULT_QUANTILES: tuple[float, ...] = (0.05, 0.5, 0.95)
#: Fallback common forms (first admissible wins).
FALLBACK_FORMS: tuple[str, ...] = ("P2", "P1")


def parse_uq(uq) -> tuple[str, ...]:
    """Normalise ``FitArgs.uq`` (a mode, a comma-separated string or a list)
    to a tuple of modes without ``none``; unknown modes raise."""
    if uq is None:
        return ()
    items = [uq] if isinstance(uq, str) else list(uq)
    modes: list[str] = []
    for item in items:
        for part in str(item).split(","):
            part = part.strip()
            if not part:
                continue
            if part not in UQ_MODES:
                raise ConfigurationError(f"uq mode must be in {UQ_MODES}, got {part!r}")
            if part != "none" and part not in modes:
                modes.append(part)
    return tuple(modes)


def admissible_common_form(form: str, columns: Iterable[str], smooth_only: bool = True) -> bool:
    """Whether ``form`` can be a UQ common form (see module docstring)."""
    meta = FORM_META.get(form)
    if meta is None or meta.link != "identity" or form in RCS_FORMS:
        return False
    req = required_inputs(form)
    if req & NONCAUSAL_INPUTS:
        return False
    if not req <= set(columns):
        return False
    return bool(meta.smooth_tier) or not smooth_only


def choose_common_forms(
    fits: Sequence[FitResult],
    candidates: Sequence[Mapping] | None,
    columns: Iterable[str],
    *,
    smooth_only: bool = True,
    delta_r2: float = 0.01,
    override: str | None = None,
) -> dict[tuple[str, str], str]:
    """One common form per (iso3, indicator).

    With ``candidates`` (the per-(group, form) records of
    :func:`tyler.surrogate.fit.fit_dataset`): among admissible forms scored
    for EVERY model of the group, the fewest-parameter form whose mean
    ``r2_select`` across models is within ``delta_r2`` of the best (the
    selection rule of the per-model fits, applied to the ensemble). Without
    candidates: the most frequently chosen admissible per-model form. Falls
    back to :data:`FALLBACK_FORMS`. ``override`` forces one form for all.
    """
    columns = set(columns)
    groups = sorted({(f.iso3, f.indicator) for f in fits})
    if override is not None:
        if not admissible_common_form(override, columns, smooth_only):
            raise ConfigurationError(f"uq_form {override!r} is not an admissible common form")
        return {g: override for g in groups}
    fallback = next((f for f in FALLBACK_FORMS if admissible_common_form(f, columns, smooth_only)), "P1")
    out: dict[tuple[str, str], str] = {}
    cand = pd.DataFrame(list(candidates)) if candidates else pd.DataFrame()
    score_col = None
    if not cand.empty:
        score_col = "r2_select" if cand.get("r2_select") is not None and cand["r2_select"].notna().any() else "r2_holdout"
    for g in groups:
        models = {f.climate_model for f in fits if (f.iso3, f.indicator) == g}
        chosen = None
        if score_col is not None:
            sub = cand[(cand["iso3"] == g[0]) & (cand["indicator"] == g[1])]
            sub = sub[sub["form"].map(lambda f: admissible_common_form(f, columns, smooth_only))]
            if len(sub):
                agg = sub.groupby("form").agg(
                    score=(score_col, "mean"), n_models=("climate_model", "nunique")
                )
                agg = agg[(agg["n_models"] >= len(models)) & agg["score"].notna()]
                if len(agg):
                    best = agg["score"].max()
                    elig = agg[agg["score"] >= best - delta_r2].copy()
                    elig["np"] = [n_params(f) for f in elig.index]
                    elig = elig.sort_values(["np", "score"], ascending=[True, False])
                    chosen = str(elig.index[0])
        if chosen is None:
            picks = [f.form for f in fits if (f.iso3, f.indicator) == g
                     and admissible_common_form(f.form, columns, smooth_only)]
            if picks:
                counts = pd.Series(picks).value_counts()
                top = counts[counts == counts.max()].index
                chosen = sorted(top, key=lambda f: (n_params(f), f))[0]
        out[g] = chosen or fallback
    return out


# ---------------------------------------------------------------------------
# mean_cov
# ---------------------------------------------------------------------------

def basis_matrix(form, inputs, knots, scales) -> np.ndarray:
    """``(n, P)`` basis in storage order ``("intercept", *terms)``."""
    X, _ = design_matrix(form, inputs, knots, scales)
    return np.column_stack([np.ones(X.shape[0]), X])


def ridge_posterior_cov(
    form: str,
    inputs: dict[str, np.ndarray],
    y: np.ndarray,
    knots: dict[str, float],
    scales: dict[str, float],
    alpha: float,
    coefs: dict[str, float],
) -> tuple[np.ndarray, float]:
    """``(Sigma, s2)``: ridge posterior covariance of the raw coefficients
    (storage order ``("intercept", *terms)``) and the residual variance.

    In the standardised centred space of :func:`tyler.surrogate.fit._fit_one_form`
    ``Cov(beta_s) = s2 A^-1 Xs'Xs A^-1`` with ``A = Xs'Xs + alpha I``,
    ``Var(b0_s) = s2 / n`` (independent; the columns are centred) and
    ``s2 = SSR / (n - df)``, ``df = 1 + tr(Xs A^-1 Xs')``. The raw map
    ``beta = beta_s / sd``, ``b0 = b0_s - sum(beta_s mean / sd)`` is linear.
    """
    X, terms = design_matrix(form, inputs, knots, scales)
    n, p = X.shape
    means = X.mean(axis=0)
    stds = X.std(axis=0)
    stds = np.where(stds == 0, 1.0, stds)
    Xs = (X - means) / stds
    G = Xs.T @ Xs
    Ainv = np.linalg.pinv(G + float(alpha) * np.eye(p))
    beta = np.array([coefs.get(t, 0.0) for t in terms])
    pred = coefs.get("intercept", 0.0) + X @ beta
    ssr = float(np.sum((y - pred) ** 2))
    df = 1.0 + float(np.trace(Ainv @ G))
    s2 = ssr / max(n - df, 1.0)
    cov_s = np.zeros((p + 1, p + 1))
    cov_s[0, 0] = s2 / n
    cov_s[1:, 1:] = s2 * Ainv @ G @ Ainv
    L = np.zeros((p + 1, p + 1))
    L[0, 0] = 1.0
    L[0, 1:] = -means / stds
    L[1:, 1:] = np.diag(1.0 / stds)
    return L @ cov_s @ L.T, s2


@dataclass
class MultiModelFit:
    """Per-model refits of one common form (``mean_cov`` mode)."""

    iso3: str
    indicator: str
    form: str
    knots: dict[str, float]
    scales: dict[str, float]
    models: list[str]
    coefs: np.ndarray  # (M, P), storage order self.terms
    cov_fit_members: np.ndarray  # (M, P, P)
    sigma2: np.ndarray  # (M,)
    n_rows: np.ndarray  # (M,)
    alpha: np.ndarray  # (M,)
    t_min: float
    t_max: float
    terms: tuple[str, ...] = field(default_factory=tuple)

    @property
    def mean(self) -> np.ndarray:
        return self.coefs.mean(axis=0)

    @property
    def cov_between(self) -> np.ndarray:
        if self.coefs.shape[0] < 2:
            return np.zeros((self.coefs.shape[1],) * 2)
        return np.cov(self.coefs, rowvar=False, ddof=1).reshape((self.coefs.shape[1],) * 2)

    @property
    def cov_fit(self) -> np.ndarray:
        return self.cov_fit_members.mean(axis=0)

    @property
    def cov_total(self) -> np.ndarray:
        c = self.cov_between + self.cov_fit
        return 0.5 * (c + c.T)

    @property
    def sigma2_res(self) -> float:
        return float(np.mean(self.sigma2))

    def coef_dict(self, vec: np.ndarray) -> dict[str, float]:
        return {t: float(v) for t, v in zip(self.terms, vec)}

    def basis(self, inputs: dict[str, np.ndarray]) -> np.ndarray:
        return basis_matrix(self.form, inputs, self.knots, self.scales)

    def predict_members(self, inputs) -> np.ndarray:
        return self.coefs @ self.basis(inputs).T  # (M, n)

    def predict_mean_var(self, inputs) -> dict[str, np.ndarray]:
        """Mean prediction and variance components at every row."""
        B = self.basis(inputs)
        quad = lambda C: np.einsum("ij,jk,ik->i", B, C, B)  # noqa: E731
        vb, vf = quad(self.cov_between), quad(self.cov_fit)
        vr = np.full(B.shape[0], self.sigma2_res)
        return {"mean": B @ self.mean, "var_between": vb, "var_fit": vf,
                "var_res": vr, "var_total": vb + vf + vr}


def _train_rows(dataset: pd.DataFrame, holdout_scenario: str | None) -> pd.DataFrame:
    if holdout_scenario is None:
        return dataset
    return dataset[dataset["ssp"] != holdout_scenario]


def fit_multi_model(
    dataset: pd.DataFrame,
    forms_map: Mapping[tuple[str, str], str],
    *,
    holdout_scenario: str | None = None,
    models: Sequence[str] | None = None,
    min_rows: int = 10,
) -> list[MultiModelFit]:
    """Refit the common form of every (iso3, indicator) per climate model.

    Constants are frozen from the pooled training rows of ``models`` (all
    models by default; pass the donors for a LOMO evaluation)."""
    train = _train_rows(dataset, holdout_scenario)
    if models is not None:
        train = train[train["climate_model"].isin(set(models))]
    out: list[MultiModelFit] = []
    for (iso3, ind), rows in train.groupby(["iso3", "indicator"], sort=True):
        form = forms_map.get((str(iso3), str(ind)))
        if form is None:
            continue
        rows = rows.sort_values(["climate_model", "ssp", "year"])
        pooled = _build_inputs(rows)
        knots, scales = compute_form_constants(form, pooled)
        terms = ("intercept", *form_terms(form))
        coefs, covs, s2s, ns, alphas, mods = [], [], [], [], [], []
        for model, rm in rows.groupby("climate_model", sort=True):
            if len(rm) < min_rows:
                continue
            inp = _build_inputs(rm)
            y = rm["value"].to_numpy(dtype=float)
            try:
                c, _, a = _fit_one_form(
                    form, inp, y, knots, scales, None, RowMeta.from_frame(rm),
                    return_alpha=True,
                )
                cov, s2 = ridge_posterior_cov(form, inp, y, knots, scales, a, c)
            except (ValueError, np.linalg.LinAlgError):
                continue
            coefs.append([c.get(t, 0.0) for t in terms])
            covs.append(cov)
            s2s.append(s2)
            ns.append(len(rm))
            alphas.append(a)
            mods.append(str(model))
        if not mods:
            continue
        out.append(MultiModelFit(
            iso3=str(iso3), indicator=str(ind), form=form, knots=knots, scales=scales,
            models=mods, coefs=np.asarray(coefs), cov_fit_members=np.asarray(covs),
            sigma2=np.asarray(s2s), n_rows=np.asarray(ns), alpha=np.asarray(alphas),
            t_min=float(rows["T"].min()), t_max=float(rows["T"].max()), terms=terms,
        ))
    return out


# ---------------------------------------------------------------------------
# quantile
# ---------------------------------------------------------------------------

def quantreg_lp(X: np.ndarray, y: np.ndarray, q: float) -> np.ndarray:
    """Exact linear quantile regression ``argmin sum rho_q(y - X b)``.

    statsmodels ``QuantReg`` when importable; otherwise the standard LP
    ``min q 1'u+ + (1-q) 1'u-  s.t.  X b + u+ - u- = y,  u+-, >= 0`` solved
    with ``scipy.optimize.linprog`` (HiGHS). ``X`` should carry its own
    intercept column; columns are standardised internally for conditioning.
    """
    if not 0.0 < q < 1.0:
        raise ValueError("q must lie in (0, 1)")
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    n, p = X.shape
    sd = X.std(axis=0)
    mu = X.mean(axis=0)
    const = sd == 0
    sd = np.where(const, 1.0, sd)
    mu = np.where(const, 0.0, mu)
    Z = (X - mu) / sd
    Z[:, const] = 1.0
    try:  # pragma: no cover - statsmodels is optional
        from statsmodels.regression.quantile_regression import QuantReg

        bz = np.asarray(QuantReg(y, Z).fit(q=q).params, dtype=float)
    except ImportError:
        from scipy.optimize import linprog
        from scipy.sparse import eye, hstack, csr_matrix

        c = np.r_[np.zeros(p), np.full(n, q), np.full(n, 1.0 - q)]
        A = hstack([csr_matrix(Z), eye(n), -eye(n)], format="csr")
        bounds = [(None, None)] * p + [(0, None)] * (2 * n)
        res = linprog(c, A_eq=A, b_eq=y, bounds=bounds, method="highs")
        if res.status != 0:
            raise np.linalg.LinAlgError(f"quantile LP failed: {res.message}")
        bz = res.x[:p]
    # back to the raw columns: Z b = sum_j (x_j - mu_j)/sd_j b_j (+ const cols)
    b = np.where(const, 0.0, bz / sd)
    shift = float(np.sum(np.where(const, 0.0, bz * mu / sd)))
    ci = np.flatnonzero(const)
    if ci.size:
        b[ci[0]] = float(np.sum(bz[const])) - shift
    else:  # no constant column: absorb into the first column is impossible
        if abs(shift) > 0:
            raise ValueError("quantreg_lp needs an intercept column in X")
    return b


def _ramp_inputs(t_min: float, t_max: float, n: int = 200) -> dict[str, np.ndarray]:
    years = np.arange(n)
    T = np.linspace(t_min - 0.5, t_max + 1.5, n)
    feats = build_path_state_features(years, T)
    feats["year"] = years.astype(float)
    return feats


@dataclass
class QuantileFit:
    """Quantile-regression coefficients of one common form (pooled models)."""

    iso3: str
    indicator: str
    form: str
    knots: dict[str, float]
    scales: dict[str, float]
    quantiles: tuple[float, ...]
    coefs: np.ndarray  # (Q, P)
    terms: tuple[str, ...]
    models: list[str]
    n_rows: int
    t_min: float
    t_max: float
    crossing_rate: float = 0.0  # before repair (training rows + ramp)
    repaired: bool = False

    def predict(self, inputs) -> np.ndarray:
        """``(Q, n)`` quantile predictions."""
        B = basis_matrix(self.form, inputs, self.knots, self.scales)
        return self.coefs @ B.T

    def coef_dict(self, i: int) -> dict[str, float]:
        return {t: float(v) for t, v in zip(self.terms, self.coefs[i])}


def crossing_rate(pred: np.ndarray) -> float:
    """Share of columns where the (Q, n) predictions are not non-decreasing
    in q (tolerance 1e-9)."""
    if pred.shape[0] < 2:
        return 0.0
    return float(np.mean(np.any(np.diff(pred, axis=0) < -1e-9, axis=0)))


def fit_quantile(
    dataset: pd.DataFrame,
    forms_map: Mapping[tuple[str, str], str],
    quantiles: Sequence[float] = DEFAULT_QUANTILES,
    *,
    holdout_scenario: str | None = None,
    models: Sequence[str] | None = None,
    repair: bool = True,
) -> list[QuantileFit]:
    """Pooled multi-model quantile regression of each group's common form."""
    qs = tuple(sorted(float(q) for q in quantiles))
    if not qs or any(not 0 < q < 1 for q in qs):
        raise ConfigurationError(f"quantiles must lie in (0, 1), got {quantiles!r}")
    train = _train_rows(dataset, holdout_scenario)
    if models is not None:
        train = train[train["climate_model"].isin(set(models))]
    out: list[QuantileFit] = []
    for (iso3, ind), rows in train.groupby(["iso3", "indicator"], sort=True):
        form = forms_map.get((str(iso3), str(ind)))
        if form is None or len(rows) < 10:
            continue
        rows = rows.sort_values(["climate_model", "ssp", "year"])
        inp = _build_inputs(rows)
        knots, scales = compute_form_constants(form, inp)
        B = basis_matrix(form, inp, knots, scales)
        y = rows["value"].to_numpy(dtype=float)
        try:
            coefs = np.vstack([quantreg_lp(B, y, q) for q in qs])
        except (ValueError, np.linalg.LinAlgError):
            continue
        t_min, t_max = float(rows["T"].min()), float(rows["T"].max())
        ramp = basis_matrix(form, _ramp_inputs(t_min, t_max), knots, scales)
        pred_all = np.hstack([coefs @ B.T, coefs @ ramp.T])
        rate = crossing_rate(pred_all)
        repaired = False
        if rate > 0 and repair:
            med = int(np.argmin(np.abs(np.asarray(qs) - 0.5)))
            base = coefs[med].copy()
            resid = y - B @ base
            fixed = np.repeat(base[None, :], len(qs), axis=0)
            for i, q in enumerate(qs):
                fixed[i, 0] = base[0] + float(np.quantile(resid, q))
            coefs, repaired = fixed, True
        out.append(QuantileFit(
            iso3=str(iso3), indicator=str(ind), form=form, knots=knots, scales=scales,
            quantiles=qs, coefs=coefs, terms=("intercept", *form_terms(form)),
            models=sorted(rows["climate_model"].astype(str).unique()),
            n_rows=int(len(rows)), t_min=t_min, t_max=t_max,
            crossing_rate=rate, repaired=repaired,
        ))
    return out


# ---------------------------------------------------------------------------
# Evaluation helpers (coverage on held-out models)
# ---------------------------------------------------------------------------

def coverage(lower: np.ndarray, upper: np.ndarray, obs: np.ndarray) -> float:
    """Share of finite ``obs`` inside ``[lower, upper]``."""
    lower, upper, obs = (np.asarray(a, dtype=float) for a in (lower, upper, obs))
    ok = np.isfinite(lower) & np.isfinite(upper) & np.isfinite(obs)
    if not ok.any():
        return float("nan")
    return float(np.mean((obs[ok] >= lower[ok]) & (obs[ok] <= upper[ok])))


def gaussian_z(level: float) -> float:
    """Two-sided normal quantile for a central ``level`` band (0.9 -> 1.645)."""
    from scipy.stats import norm

    return float(norm.ppf(0.5 + level / 2.0))
