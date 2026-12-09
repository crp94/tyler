"""Extended surrogate metrics and the LOMO-style multi-model protocol (v1.3).

Opt-in (``FitArgs.extended_metrics`` / ``FitArgs.lomo``); computed *after*
fitting from the fits and the dataset, so the default outputs of
:func:`tyler.surrogate.runner.run_fit` are unchanged.

Metrics (per fit and per held-out model)
----------------------------------------
``rmse``                  root-mean-square error on the evaluated rows.
``sigma_internal``        internal-variability scale of the TRUTH: SD of the
                          high-pass residual ``y - smooth21(y)`` (centred
                          21-yr mean with edge shrinkage, per scenario
                          trajectory; :data:`HIGHPASS_WINDOW`).
``nrmse``                 ``rmse / sigma_internal`` -- noise-normalised: ~1
                          means the surrogate errs by about one year of
                          weather noise; no GMT-driven surrogate can go far
                          below ~1 on annual values.
``rmse_decadal``          RMSE of (scenario, decade) block means (forced
                          response, interannual noise mostly averaged out).
``r2``                    R² about the evaluated rows' own mean.
``extrap_share``          fraction of evaluated rows with T outside the fit's
                          training range ``[t_min, t_max]``.
``mono_violation_rate``   on a slow warming ramp T in [t_min - 0.5, t_max +
                          1.5] (states built along the ramp): fraction of
                          steps whose change has the wrong sign for indicators
                          the registry declares monotone (NaN otherwise).
``bound_violation_rate``  fraction of ramp points outside the registry bounds
                          ``[lower, upper]`` (NaN when unbounded).

Forced hysteresis (:func:`tyler.metrics.forced_hysteresis_stats`, the M4
estimand: floor-corrected, signed level-mean branch difference) is evaluated
per (indicator, model) across countries on OVERSHOOT holdouts (``ssp534`` by
default) -- within-model when the holdout scenario is the overshoot, and in
the LOMO protocol on the held-out model's overshoot run.

Protocols
---------
``lomo`` (primary for multi-model surrogates)
    For each (country, indicator) and each model ``m``: the prediction is
    the mean of the DONOR models' surrogates (every model except ``m``)
    evaluated on ``m``'s own GMT path and states; scored against ``m``'s
    truth on every scenario row (``scope="all"``) and on the holdout
    scenario only (``scope="holdout_scenario"``). No information about ``m``
    enters the prediction -- the like-for-like comparison with TYLER's LOMO.
    ``anomaly=True`` additionally scores the baseline-invariant ``AN*``
    forms in anomaly mode (donor ``y - intercept`` on ``m``'s Ta plus ``m``'s
    own baseline-period mean; documented "anomaly in, anomaly out").
``within_model_holdout`` (secondary, labelled as such)
    The per-model fit scored on its own model's held-out scenario (the
    pre-v1.3 headline; same model's noise realisation and climatology, so
    not like-for-like with TYLER's LOMO).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from .features import (
    ANOMALY_REF_YEARS,
    CE_QUANTILES,
    FORM_META,
    build_path_state_features,
)
from .fit import (
    INDICATOR_BOUNDS,
    MONOTONE_INDICATORS,
    FitResult,
    _build_inputs,
    _ce_column,
    _predict_any,
    gmt_paths_to_dict,
)

#: Centred window (years) of the high-pass filter defining sigma_internal.
HIGHPASS_WINDOW = 21
#: Default overshoot scenario for the forced-hysteresis estimand.
OVERSHOOT_SCENARIO = "ssp534"
#: Ramp (years) of the T-grid checks.
RAMP_YEARS = 300

METRIC_COLUMNS: tuple[str, ...] = (
    "n", "rmse", "sigma_internal", "nrmse", "rmse_decadal", "r2", "extrap_share",
)


def rows_inputs(fit: FitResult, rows: pd.DataFrame, paths=None) -> dict[str, np.ndarray]:
    """Input dict of ``rows`` for ``fit``: dataset columns plus the fit's CE
    states (its frozen thetas, accumulated over the 1850-spliced paths)."""
    inputs = _build_inputs(rows)
    for term in CE_QUANTILES:
        if term in fit.knots and np.isfinite(fit.knots[term]):
            inputs[term] = _ce_column(rows, float(fit.knots[term]), paths)
    return inputs


def predict_rows(fit: FitResult, rows: pd.DataFrame, paths=None) -> np.ndarray:
    """Predictions of ``fit`` on dataset rows (link applied)."""
    return _predict_any(
        fit.form, fit.coefficients, rows_inputs(fit, rows, paths),
        fit.knots, fit.scales, fit.bounds,
    )


def highpass_sigma(y: np.ndarray, scen: np.ndarray, years: np.ndarray,
                   window: int = HIGHPASS_WINDOW) -> float:
    """SD of ``y - centred_mean_window(y)`` pooled over scenario trajectories."""
    frame = pd.DataFrame({"y": y, "s": np.asarray(scen).astype(str), "yr": years})
    res = []
    for _, g in frame.sort_values(["s", "yr"]).groupby("s", sort=False):
        v = g["y"].to_numpy(dtype=float)
        if v.size < 3:
            continue
        smooth = (
            pd.Series(v).rolling(window, center=True, min_periods=1).mean().to_numpy()
        )
        res.append(v - smooth)
    if not res:
        return float("nan")
    r = np.concatenate(res)
    return float(np.std(r, ddof=1)) if r.size > 1 else float("nan")


def score_rows(y, pred, scen, years, t=None, t_min=np.nan, t_max=np.nan) -> dict[str, float]:
    """:data:`METRIC_COLUMNS` for one evaluated set of rows."""
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)
    ok = np.isfinite(y) & np.isfinite(pred)
    y, pred = y[ok], pred[ok]
    scen = np.asarray(scen)[ok]
    years = np.asarray(years)[ok]
    n = int(y.size)
    if n == 0:
        return {k: (0 if k == "n" else float("nan")) for k in METRIC_COLUMNS}
    rmse = float(np.sqrt(np.mean((y - pred) ** 2)))
    sig = highpass_sigma(y, scen, years)
    key = pd.Series(scen).astype(str).to_numpy() + "|" + (years // 10).astype(str)
    blk = pd.DataFrame({"k": key, "y": y, "p": pred}).groupby("k")[["y", "p"]].mean()
    rmse_dec = float(np.sqrt(np.mean((blk["y"] - blk["p"]) ** 2)))
    ss = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - float(np.sum((y - pred) ** 2)) / ss if ss > 0 else float("nan")
    extrap = float("nan")
    if t is not None and np.isfinite(t_min) and np.isfinite(t_max):
        tt = np.asarray(t, dtype=float)[ok]
        extrap = float(np.mean((tt < t_min) | (tt > t_max)))
    return {
        "n": n, "rmse": rmse, "sigma_internal": sig,
        "nrmse": rmse / sig if sig and np.isfinite(sig) and sig > 0 else float("nan"),
        "rmse_decadal": rmse_dec, "r2": r2, "extrap_share": extrap,
    }


def ramp_checks(fit: FitResult, n_years: int = RAMP_YEARS) -> dict[str, float]:
    """Monotonicity- and bound-violation rates on a slow warming ramp.

    The ramp runs linearly from ``t_min - 0.5`` to ``t_max + 1.5`` over
    ``n_years`` years (about 0.01-0.03 degC/yr), with every state built along
    it (cold start), so path-aware forms are checked on a quasi-equilibrium
    warming trajectory, the regime of the monotonicity gate.
    """
    lo, hi = fit.t_min - 0.5, fit.t_max + 1.5
    years = np.arange(n_years)
    T = np.linspace(lo, hi, n_years)
    thetas = {t: float(fit.knots[t]) for t in CE_QUANTILES if t in fit.knots}
    feats = build_path_state_features(years, T, ce_thetas=thetas)
    feats["year"] = years.astype(float)
    y = _predict_any(fit.form, fit.coefficients, feats, fit.knots, fit.scales, fit.bounds)
    direction = MONOTONE_INDICATORS.get(fit.indicator)
    mono = float("nan")
    if direction is not None:
        d = np.diff(y)
        bad = d < -1e-9 if direction == "increasing" else d > 1e-9
        mono = float(np.mean(bad))
    lower, upper = INDICATOR_BOUNDS.get(fit.indicator, (None, None))
    bound = float("nan")
    if lower is not None or upper is not None:
        tol = 1e-9
        out = np.zeros(y.size, dtype=bool)
        if lower is not None:
            out |= y < lower - tol
        if upper is not None:
            out |= y > upper + tol
        bound = float(np.mean(out))
    return {"mono_violation_rate": mono, "bound_violation_rate": bound}


def _groups(dataset: pd.DataFrame, fits: Sequence[FitResult]):
    keyed = {(f.iso3, f.indicator, f.climate_model): f for f in fits}
    for key, rows in dataset.groupby(["iso3", "indicator", "climate_model"], sort=False):
        f = keyed.get(tuple(str(k) for k in key))
        if f is not None:
            yield f, rows.sort_values(["ssp", "year"])


def within_model_metrics(
    fits: Sequence[FitResult],
    dataset: pd.DataFrame,
    holdout_scenario: str,
    gmt_paths=None,
) -> pd.DataFrame:
    """Secondary protocol: each fit on its own model's held-out scenario
    (``protocol = "within_model_holdout (secondary)"``) plus the T-ramp
    checks. One row per fit."""
    paths = _paths(dataset, gmt_paths)
    out = []
    for f, rows in _groups(dataset, fits):
        h = rows[rows["ssp"] == holdout_scenario]
        rec = {
            "iso3": f.iso3, "indicator": f.indicator, "climate_model": f.climate_model,
            "form": f.form, "protocol": "within_model_holdout (secondary)",
            "scope": holdout_scenario,
            "smooth_tier": bool(FORM_META[f.form].smooth_tier),
            "link": f.link, "fit_status": f.fit_status,
        }
        if len(h):
            pred = predict_rows(f, h, paths)
            rec.update(score_rows(h["value"].to_numpy(), pred, h["ssp"].to_numpy(),
                                  h["year"].to_numpy(), h["T"].to_numpy(), f.t_min, f.t_max))
        else:
            rec.update({k: float("nan") for k in METRIC_COLUMNS})
        rec.update(ramp_checks(f))
        out.append(rec)
    return pd.DataFrame(out)


def _paths(dataset: pd.DataFrame, gmt_paths):
    if gmt_paths is None:
        gmt_paths = dataset.attrs.get("gmt_paths")
    return gmt_paths if isinstance(gmt_paths, dict) else gmt_paths_to_dict(gmt_paths)


def _anomaly_offset(rows: pd.DataFrame) -> tuple[float, float]:
    """``(T_ref, y_ref)`` of a model's own baseline period (its hist rows in
    :data:`ANOMALY_REF_YEARS`); NaN when absent."""
    yr = rows["year"].to_numpy()
    sel = (yr >= ANOMALY_REF_YEARS[0]) & (yr <= ANOMALY_REF_YEARS[1])
    if sel.sum() < 5:
        return float("nan"), float("nan")
    return float(rows["T"].to_numpy()[sel].mean()), float(rows["value"].to_numpy()[sel].mean())


def lomo_predictions(
    fits: Sequence[FitResult],
    dataset: pd.DataFrame,
    gmt_paths=None,
    *,
    anomaly: bool = False,
) -> pd.DataFrame:
    """Donor-mean predictions for every held-out model (see module docstring).

    Columns: ``iso3, indicator, heldout_model, ssp, year, T, value, pred,
    n_donors, extrap_share_donors`` (+ ``pred_anomaly`` with ``anomaly``).
    """
    paths = _paths(dataset, gmt_paths)
    by_group: dict[tuple[str, str], dict[str, FitResult]] = {}
    for f in fits:
        by_group.setdefault((f.iso3, f.indicator), {})[f.climate_model] = f
    frames = []
    for (iso3, ind), rows_g in dataset.groupby(["iso3", "indicator"], sort=False):
        fm = by_group.get((str(iso3), str(ind)))
        if not fm or len(fm) < 2:
            continue
        for model, rows in rows_g.groupby("climate_model", sort=False):
            donors = [f for m, f in fm.items() if m != str(model)]
            if not donors:
                continue
            rows = rows.sort_values(["ssp", "year"])
            preds = np.vstack([predict_rows(d, rows, paths) for d in donors])
            t = rows["T"].to_numpy(dtype=float)
            ext = np.mean(
                [((t < d.t_min) | (t > d.t_max)) for d in donors], axis=0
            )
            frame = pd.DataFrame({
                "iso3": str(iso3), "indicator": str(ind), "heldout_model": str(model),
                "ssp": rows["ssp"].to_numpy(), "year": rows["year"].to_numpy(),
                "T": t, "value": rows["value"].to_numpy(dtype=float),
                "pred": preds.mean(axis=0), "n_donors": len(donors),
                "extrap_share_donors": ext,
            })
            if anomaly:
                t_ref, y_ref = _anomaly_offset(rows)
                an = []
                for d in donors:
                    if FORM_META[d.form].tag != "anomaly" or not np.isfinite(t_ref):
                        continue
                    # donor anomaly response on m's anomaly: shift m's T so that
                    # m's baseline maps onto the donor's frozen T_ref
                    shift = float(d.knots.get("Ta", np.nan)) - t_ref
                    shifted = rows.assign(T=t + shift)
                    eta = predict_rows(d, shifted, paths)
                    an.append(eta - d.coefficients.get("intercept", 0.0) + y_ref)
                frame["pred_anomaly"] = np.mean(an, axis=0) if an else np.nan
            frames.append(frame)
    if not frames:
        return pd.DataFrame(columns=[
            "iso3", "indicator", "heldout_model", "ssp", "year", "T", "value",
            "pred", "n_donors", "extrap_share_donors",
        ])
    return pd.concat(frames, ignore_index=True)


def lomo_metrics(pred: pd.DataFrame, holdout_scenario: str, pred_col: str = "pred") -> pd.DataFrame:
    """Score :func:`lomo_predictions` per (iso3, indicator, heldout_model)
    on ``scope = all`` (every scenario row, hist included) and
    ``scope = <holdout_scenario>``. ``extrap_share`` = share of (row, donor)
    pairs outside the donor's training range."""
    out = []
    for (iso3, ind, m), g in pred.groupby(["iso3", "indicator", "heldout_model"], sort=False):
        for scope, sub in (("all", g), (holdout_scenario, g[g["ssp"] == holdout_scenario])):
            if not len(sub) or pred_col not in sub:
                continue
            rec = {"iso3": iso3, "indicator": ind, "heldout_model": m,
                   "protocol": "lomo", "scope": scope, "prediction": pred_col}
            rec.update(score_rows(sub["value"].to_numpy(), sub[pred_col].to_numpy(),
                                  sub["ssp"].to_numpy(), sub["year"].to_numpy()))
            rec["extrap_share"] = float(sub["extrap_share_donors"].mean())
            out.append(rec)
    return pd.DataFrame(out)


def forced_hysteresis_table(
    frame: pd.DataFrame,
    model_col: str,
    pred_col: str = "pred",
    scenario: str = OVERSHOOT_SCENARIO,
    protocol: str = "lomo",
) -> pd.DataFrame:
    """M4 forced-hysteresis estimand per (indicator, model) on the overshoot
    scenario, cells = countries (:func:`tyler.metrics.forced_hysteresis_stats`;
    returns its fold keys). Groups with < 2 countries or no overshoot rows are
    skipped."""
    from ..metrics import forced_hysteresis_stats

    sub = frame[frame["ssp"] == scenario]
    out = []
    for (ind, m), g in sub.groupby(["indicator", model_col], sort=False):
        piv_t = g.pivot_table(index="year", columns="iso3", values="value")
        piv_p = g.pivot_table(index="year", columns="iso3", values=pred_col)
        gmt = g.groupby("year")["T"].mean().reindex(piv_t.index).to_numpy()
        if piv_t.shape[1] < 2 or piv_t.shape[0] < 30:
            continue
        try:
            res = forced_hysteresis_stats(gmt, piv_p.to_numpy(), piv_t.to_numpy())
        except Exception as exc:  # noqa: BLE001 - report the group, don't crash
            out.append({"indicator": ind, "model": m, "protocol": protocol,
                        "error": str(exc)[:200]})
            continue
        out.append({"indicator": ind, "model": m, "protocol": protocol,
                    "n_countries": int(piv_t.shape[1]), **res["fold"]})
    return pd.DataFrame(out)


def within_model_predictions(
    fits: Sequence[FitResult], dataset: pd.DataFrame, scenario: str, gmt_paths=None,
) -> pd.DataFrame:
    """Long predictions of each fit on its own model's ``scenario`` rows (for
    the within-model forced-hysteresis table)."""
    paths = _paths(dataset, gmt_paths)
    frames = []
    for f, rows in _groups(dataset, fits):
        h = rows[rows["ssp"] == scenario]
        if not len(h):
            continue
        frames.append(pd.DataFrame({
            "iso3": f.iso3, "indicator": f.indicator, "climate_model": f.climate_model,
            "ssp": scenario, "year": h["year"].to_numpy(), "T": h["T"].to_numpy(),
            "value": h["value"].to_numpy(dtype=float), "pred": predict_rows(f, h, paths),
        }))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def overview(metrics: pd.DataFrame, by: Sequence[str] = ("protocol", "scope", "indicator")) -> pd.DataFrame:
    """Median of the numeric metric columns per ``by`` group."""
    if metrics.empty:
        return metrics
    cols = [c for c in (*METRIC_COLUMNS, "mono_violation_rate", "bound_violation_rate")
            if c in metrics.columns and c != "n"]
    keys = [k for k in by if k in metrics.columns]
    return metrics.groupby(keys)[cols].median().reset_index()


# ---------------------------------------------------------------------------
# path-based prediction (LOMO folds on a GMT trajectory, ΔT re-anchoring)
# ---------------------------------------------------------------------------

#: Pre-industrial reference period of the ΔT input (TYLER paper convention:
#: warming vs each model's own 1850-1900 mean).
DELTA_REF_PERIOD: tuple[int, int] = (1850, 1900)


def baseline_gmt(years: np.ndarray, values: np.ndarray,
                 period: tuple[int, int] = DELTA_REF_PERIOD) -> float:
    """Mean GMT over ``period`` (NaN when no finite value falls in it)."""
    years = np.asarray(years)
    v = np.asarray(values, dtype=float)
    sel = (years >= period[0]) & (years <= period[1]) & np.isfinite(v)
    return float(v[sel].mean()) if sel.any() else float("nan")


class PathInputs:
    """Every surrogate input along ONE GMT trajectory (+ optional level shift).

    The trajectory ``(years, T)`` is spliced onto ``history`` exactly like
    the training rows (:func:`tyler.surrogate.features.build_path_state_features`,
    1850-spliced paths), after adding ``shift`` (degC) to both. ``shift = 0``
    reproduces the dataset columns of the same path; a per-donor ``shift``
    implements the ΔT per-donor input (the held-out model's warming re-based
    onto the donor's own pre-industrial level, every state rebuilt on the
    shifted path, as TYLER's per-donor anchor does for its matching).
    Cumulative-exceedance columns depend on each fit's frozen thresholds and
    are added per fit by :meth:`for_fit`.
    """

    def __init__(self, years, T, history=None, *, shift: float = 0.0,
                 t_bar_window: int = 30) -> None:
        from .features import splice_history

        self.years = np.asarray(years, dtype=np.int64)
        t = np.asarray(T, dtype=float) + float(shift)
        hist = None
        if history is not None:
            hy = np.asarray(history[0], dtype=np.int64)
            hv = np.asarray(history[1], dtype=float)
            ok = np.isfinite(hv)
            hy, hv = hy[ok], hv[ok]
            if hy.size > 1 and not np.all(np.diff(hy) == 1):
                # interior gaps (a QC-dropped GMT year, e.g. EC-Earth3 1927): linear in time,
                # the same convention as the held-out-model input splice
                full_y = np.arange(hy[0], hy[-1] + 1)
                hv = np.interp(full_y, hy, hv)
                hy = full_y
            hist = (hy, hv + float(shift))
        self.base = build_path_state_features(self.years, t, hist, t_bar_window=t_bar_window)
        self.base["year"] = self.years.astype(float)
        _, self._full, self._n_prefix = splice_history(self.years, t, hist)

    def for_fit(self, fit: FitResult) -> dict[str, np.ndarray]:
        from .features import cumulative_exceedance

        thetas = {t: float(fit.knots[t]) for t in CE_QUANTILES
                  if t in fit.knots and np.isfinite(fit.knots[t])}
        if not thetas:
            return self.base
        out = dict(self.base)
        for name, theta in thetas.items():
            out[name] = cumulative_exceedance(self._full, theta)[self._n_prefix:]
        return out

    def predict(self, fit: FitResult) -> np.ndarray:
        return _predict_any(fit.form, fit.coefficients, self.for_fit(fit),
                            fit.knots, fit.scales, fit.bounds)


def donor_mean_on_path(
    donors: Sequence[FitResult],
    years,
    T,
    history=None,
    *,
    input_kind: str = "absolute",
    target_baseline: float = float("nan"),
    donor_baselines: dict[str, float] | None = None,
    cache: dict | None = None,
) -> np.ndarray:
    """LOMO donor-mean prediction of one (country, indicator) on a trajectory.

    ``input_kind="absolute"``: every donor surrogate sees the held-out
    model's absolute GMT. ``"delta"`` (per-donor anchor): donor ``d`` sees
    ``T - target_baseline + donor_baselines[d]`` (its own 1850-1900 level
    plus the held-out model's warming). ``cache`` (dict) memoizes the
    :class:`PathInputs` per shift across countries / indicators.
    """
    if input_kind not in ("absolute", "delta"):
        raise ValueError(f"input_kind must be absolute|delta, got {input_kind!r}")
    cache = {} if cache is None else cache
    preds = []
    for d in donors:
        shift = 0.0
        if input_kind == "delta":
            shift = float((donor_baselines or {})[d.climate_model]) - float(target_baseline)
        key = round(shift, 12)
        pi = cache.get(key)
        if pi is None:
            pi = cache[key] = PathInputs(years, T, history, shift=shift)
        preds.append(pi.predict(d))
    return np.mean(np.vstack(preds), axis=0) if preds else np.full(np.size(years), np.nan)
