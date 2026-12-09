"""CSV and GAMS writers of the UQ modes (v1.3; see :mod:`tyler.surrogate.uq`
and ``docs/surrogate_uq.md``).

All GAMS files here are *equation-mode* models in the style of
:func:`tyler.surrogate.export.write_gams_model`, generalised to many
"units" (one fitted form each) that share one GMT path ``X(te)`` and one set
of state equations:

* ``B(u, tm, te)`` -- basis values of unit ``u`` (``B(u,'intercept',te) = 1``),
  one defining equation per (unit, term) from
  :func:`tyler.surrogate.export.smooth_term_gams`;
* ``Y(u, k, te) = h(sum(tm, coef(u, k, tm) * B(u, tm, te)))`` -- one output per
  coefficient set ``k`` (the inverse link ``h`` is the identity for every UQ
  common form; per-model link fits use ``lb``/``ub``).

Unit layouts per mode:

``per_model`` -> ``surrogate_ensemble.gms``: unit = per-model fit, ``k = 'pt'``;
sets ``g`` (country.indicator) and ``m`` (climate model) with the map
``um(u, g, m)``; ensemble mean ``YMEAN(g, te)`` and the robust epigraph
``YHI(g, te) >= Y(u, 'pt', te)`` for every member (minimise / constrain
``YHI`` for a worst-case-over-models formulation; or loop over ``m`` fixing
the other members' outputs -- see the file header).
``mean_cov`` -> ``surrogate_meancov.gms`` (unit = (country, indicator), ``k =
'mean'``) + ``surrogate_meancov_var.inc``: ``V(u, te) = sig2(u) + sum((tm,
tm2), cv(u, tm, tm2) B(u, tm, te) B(u, tm2, te))`` -- the predictive variance
as a quadratic form, ready for a chance constraint
``Y(u,'mean',te) + z * sqrt(V(u,te)) =l= cap``.
``quantile`` -> ``surrogate_quantile.gms``: unit = (country, indicator), ``k``
= the quantile labels (``q05``, ``q50``, ``q95``).

Only smooth-tier units get equations (UQ common forms are smooth by
default); other per-model fits are listed as comments. The shipped history
of the shared GMT path is the mean of the included models' 1850-spliced
paths before ``start_year`` (documented approximation: each model was
trained on its own path), or a cold start when ``start_year`` is the path's
first year.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from ..errors import ConfigurationError, DataError
from .export import (
    ABSOLUTE_GMT_RANGE,
    N_HISTORY,
    _SMOOTH_STATE_INPUTS,
    _as_paths,
    _emit_state_equations,
    _fnum,
    _history_series,
    check_absolute_gmt,
    is_gams_exportable,
    smooth_term_gams,
)
from .features import FORM_META, build_path_state_features, required_inputs
from .fit import FitResult, fits_to_dataframe
from .uq import MultiModelFit, QuantileFit


def _q_label(q: float) -> str:
    return "q" + f"{100 * q:g}".replace(".", "p").zfill(2)


# ---------------------------------------------------------------------------
# CSV exports
# ---------------------------------------------------------------------------

def per_model_frame(fits: Sequence[FitResult]) -> pd.DataFrame:
    """Coefficient table with an explicit model dimension ``m`` (first key)."""
    df = fits_to_dataframe(fits)
    if df.empty:
        return df
    df.insert(0, "m", df["climate_model"])
    df["smooth_tier"] = df["form"].map(lambda f: int(FORM_META[f].smooth_tier))
    df["gams_exportable"] = df["form"].map(lambda f: int(is_gams_exportable(f)))
    links = {(f.iso3, f.indicator, f.climate_model): f for f in fits}
    df["link"] = [links[k].link for k in zip(df["iso3"], df["indicator"], df["climate_model"])]
    return df


def mean_cov_frames(mm: Sequence[MultiModelFit]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """``(coef_mean, coef_cov, coef_members)`` tables of the mean_cov mode."""
    mean_rows, cov_rows, mem_rows = [], [], []
    for u in mm:
        cb, cf, ct = u.cov_between, u.cov_fit, u.cov_total
        for j, t in enumerate(u.terms):
            mean_rows.append({
                "iso3": u.iso3, "indicator": u.indicator, "form": u.form, "term": t,
                "coefficient": float(u.mean[j]),
                "knot": float(u.knots.get(t, np.nan)), "scale": float(u.scales.get(t, np.nan)),
                "t_min": u.t_min, "t_max": u.t_max, "n_models": len(u.models),
                "sigma2_res": u.sigma2_res,
            })
            for i, t2 in enumerate(u.terms):
                cov_rows.append({
                    "iso3": u.iso3, "indicator": u.indicator, "form": u.form,
                    "term_i": t, "term_j": t2, "cov_between": float(cb[j, i]),
                    "cov_fit": float(cf[j, i]), "cov_total": float(ct[j, i]),
                })
        for mi, m in enumerate(u.models):
            for j, t in enumerate(u.terms):
                mem_rows.append({
                    "iso3": u.iso3, "indicator": u.indicator, "form": u.form, "m": m,
                    "term": t, "coefficient": float(u.coefs[mi, j]),
                    "sigma2": float(u.sigma2[mi]), "alpha": float(u.alpha[mi]),
                })
    return pd.DataFrame(mean_rows), pd.DataFrame(cov_rows), pd.DataFrame(mem_rows)


def quantile_frame(qf: Sequence[QuantileFit]) -> pd.DataFrame:
    rows = []
    for u in qf:
        for i, q in enumerate(u.quantiles):
            for j, t in enumerate(u.terms):
                rows.append({
                    "iso3": u.iso3, "indicator": u.indicator, "form": u.form,
                    "q": q, "q_label": _q_label(q), "term": t,
                    "coefficient": float(u.coefs[i, j]),
                    "knot": float(u.knots.get(t, np.nan)),
                    "scale": float(u.scales.get(t, np.nan)),
                    "t_min": u.t_min, "t_max": u.t_max,
                    "crossing_rate_before_repair": u.crossing_rate,
                    "repaired": int(u.repaired), "n_rows": u.n_rows,
                })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Generic multi-unit equation-mode GAMS writer
# ---------------------------------------------------------------------------

@dataclass
class GamsUnit:
    """One fitted form in a multi-unit GAMS model."""

    uid: str
    label: str
    form: str
    knots: Mapping[str, float]
    scales: Mapping[str, float]
    coefsets: dict[str, dict[str, float]]  # k label -> {term: coef}
    t_min: float = float("nan")
    t_max: float = float("nan")
    link: str = "identity"
    lb: float = float("nan")
    ub: float = float("nan")
    group: str = ""
    member: str = ""
    extra: dict = field(default_factory=dict)


def shared_history(gmt_paths, models: Sequence[str], start_year: int, ssp: str | None):
    """Mean of the models' GMT histories before ``start_year`` (oldest first)
    and the mean recursive states at ``start_year - 1`` built along it."""
    paths = _as_paths(gmt_paths)
    hists = []
    for m in models:
        _, hy, hv = _history_series(paths, m, int(start_year), ssp)
        hists.append((hy, hv))
    if any(h[0].size == 0 for h in hists):
        return np.zeros(0, dtype=np.int64), np.zeros(0)
    first = max(int(h[0][0]) for h in hists)
    hy = np.arange(first, int(start_year))
    hv = np.mean([h[1][np.isin(h[0], hy)] for h in hists], axis=0)
    return hy, hv


def write_gams_units(
    path: Path,
    units: Sequence[GamsUnit],
    gmt_paths,
    start_year: int,
    *,
    models: Sequence[str],
    ssp: str | None = None,
    n_periods: int = 81,
    title: str = "TYLER surrogate UQ model",
    header_lines: Sequence[str] = (),
    k_labels: Sequence[str] = ("pt",),
    extra_writer=None,
) -> Path:
    """Write a multi-unit equation-mode model (see module docstring)."""
    path = Path(path)
    units = list(units)
    smooth = [u for u in units if FORM_META[u.form].smooth_tier and is_gams_exportable(u.form)]
    skipped = [u for u in units if u not in smooth]
    if not smooth:
        raise ConfigurationError("write_gams_units: no smooth-tier exportable units")
    hy, hv = shared_history(gmt_paths, models, start_year, ssp)
    nh = int(min(N_HISTORY, hv.size))
    hist_ship = hv[hv.size - nh:] if nh else hv[:0]
    check_absolute_gmt(hist_ship, "history")
    last_state = (
        {k: float(v[-1]) for k, v in build_path_state_features(hy, hv).items()}
        if hv.size else {}
    )
    M = nh + int(n_periods)
    need: set[str] = set()
    for u in smooth:
        need |= set(required_inputs(u.form)) - {"T"}
    bad = need - _SMOOTH_STATE_INPUTS
    if bad:
        raise ConfigurationError(f"units need unsupported state inputs {sorted(bad)}")
    terms = sorted({t for u in smooth for cs in u.coefsets.values() for t in cs} | {"intercept"})

    out: list[str] = []
    w = out.append
    w("$onText")
    w(f"{title} (generated; do not edit).")
    w(f"first model period {start_year}; {n_periods} periods; {nh} shipped GMT history")
    w(f"periods = mean of the paths of {len(models)} model(s) {list(models)[:10]}; absolute degC.")
    w("Fix X(te) over the model periods and solve <model> using cns to evaluate,")
    w("or leave X free/bounded inside an optimisation.")
    for line in header_lines:
        w(line)
    if skipped:
        w("Not smooth tier / not exportable (no equations): "
          + ", ".join(u.label for u in skipped[:30]) + (" ..." if len(skipped) > 30 else ""))
    w("$offText")
    w("")
    w(f"Scalar nh \"shipped history periods\" / {nh} /;")
    w(f"Scalar start_year \"first model period\" / {int(start_year)} /;")
    w(f"Set te \"history then model periods\" / e1*e{M} /;")
    w("Alias (te, te2);")
    w("Set u \"units (fitted forms)\" /")
    for u in smooth:
        w(f"    {u.uid} \"{u.label}\"")
    w("/;")
    w("Set k \"coefficient sets\" / " + ", ".join(k_labels) + " /;")
    w("Set tm \"terms\" / " + ", ".join(f"'{t}'" for t in terms) + " /;")
    w("Alias (tm, tm2);")

    def param(name: str, dom: str, pairs, text: str) -> None:
        if pairs:
            w(f"Parameter {name}({dom}) \"{text}\" /")
            for kk, v in pairs:
                w(f"    {kk} {_fnum(v)}")
            w("/;")
        else:
            # an empty declaration is "declared but no values assigned" (GAMS $141) wherever
            # it is referenced: give it its all-zero value explicitly
            w(f"Parameter {name}({dom}) \"{text}\";")
            w(f"{name}({dom}) = 0;")

    param("coef", "u, k, tm",
          [(f"{u.uid}.{k}.'{t}'", c) for u in smooth for k, cs in u.coefsets.items()
           for t, c in cs.items() if c != 0.0], "coefficients")
    param("knot", "u, tm",
          [(f"{u.uid}.'{t}'", v) for u in smooth for t, v in u.knots.items()
           if np.isfinite(v)], "primary frozen constants")
    param("scl", "u, tm",
          [(f"{u.uid}.'{t}'", v) for u in smooth for t, v in u.scales.items()
           if np.isfinite(v)], "secondary frozen constants")
    param("tlo", "u", [(u.uid, u.t_min) for u in smooth if np.isfinite(u.t_min)], "training T min")
    param("thi", "u", [(u.uid, u.t_max) for u in smooth if np.isfinite(u.t_max)], "training T max")
    param("lb", "u", [(u.uid, u.lb) for u in smooth if np.isfinite(u.lb)], "link lower bound")
    param("ub", "u", [(u.uid, u.ub) for u in smooth if np.isfinite(u.ub)], "link upper bound")
    for link in ("logistic", "cloglog", "log"):
        members = [u.uid for u in smooth if u.link == link]
        if members:
            w(f"Set u_{link}(u) \"{link}-link units\" / {', '.join(members)} /;")
        else:  # empty subset: assign it (an unassigned set referenced below is GAMS $141)
            w(f"Set u_{link}(u) \"{link}-link units\";")
            w(f"u_{link}(u) = no;")
    w("Set u_identity(u) \"identity-link units\";")
    w("u_identity(u) = yes$(not (u_logistic(u) or u_cloglog(u) or u_log(u)));")
    w("Set ut(u, tm) \"terms used by unit\" /")
    for u in smooth:
        used = sorted({t for cs in u.coefsets.values() for t in cs} | {"intercept"})
        for t in used:
            w(f"    {u.uid}.'{t}'")
    w("/;")
    if nh:
        param("Thist", "te", [(f"e{i + 1}", float(v)) for i, v in enumerate(hist_ship)],
              "shipped GMT history (mean of the models), oldest first")
    w("")
    state_vars = sorted(need)
    w("Variables")
    w("    X(te) \"GMT, absolute degC\"")
    for name in state_vars:
        w(f"    s_{name}(te) \"state {name}\"")
    w("    B(u, tm, te) \"basis values\"")
    w("    Y(u, k, te) \"indicator outputs\"")
    w("    ;")
    if nh:
        w("X.fx(te)$(ord(te) <= nh) = Thist(te);")
    lo_b, hi_b = ABSOLUTE_GMT_RANGE
    w(f"X.lo(te)$(ord(te) > nh) = {_fnum(lo_b)};")
    w(f"X.up(te)$(ord(te) > nh) = {_fnum(hi_b)};")
    w(f"X.l(te)$(ord(te) > nh) = {_fnum(float(hist_ship[-1]) if nh else 15.0)};")
    w("B.fx(u, 'intercept', te) = 1;")
    eq_names: list[str] = []
    eq_lines: list[str] = []

    def add_eq(name: str, cond: str, lhs: str, rhs: str) -> None:
        eq_names.append(name)
        eq_lines.append(f"{name}(te)$({cond}).. {lhs} =e= {rhs};")

    _emit_state_equations(state_vars, nh, last_state, max(nh, 1), w, add_eq)

    def sref(name: str) -> str:
        return "X(te)" if name == "T" else f"s_{name}(te)"

    for u in smooth:
        used = sorted({t for cs in u.coefsets.values() for t in cs if t != "intercept"})
        for j, t in enumerate(used):
            expr = smooth_term_gams(
                t, sref, lambda tt, uid=u.uid: f"knot('{uid}','{tt}')",
                lambda tt, uid=u.uid: f"scl('{uid}','{tt}')",
            )
            add_eq(f"eq_b_{u.uid}_{j + 1}", "ord(te) > nh", f"B('{u.uid}','{t}',te)", expr)
    eta = "sum(tm$ut(u,tm), coef(u,k,tm)*B(u,tm,te))"
    y_eqs = {
        "eq_y_identity": ("u_identity(u)", eta),
        "eq_y_logistic": ("u_logistic(u)", f"lb(u) + (ub(u)-lb(u))/(1+exp(-{eta}))"),
        "eq_y_cloglog": ("u_cloglog(u)", f"lb(u) + (ub(u)-lb(u))*(1-exp(-exp({eta})))"),
        "eq_y_log": ("u_log(u)", f"lb(u) + exp({eta})"),
    }
    used_links = {u.link for u in smooth}
    w("")
    w("Equations")
    for n in eq_names:
        w(f"    {n}(te)")
    for n in y_eqs:
        if n.split("_")[-1] in used_links:
            w(f"    {n}(u, k, te)")
    w("    ;")
    out.extend(eq_lines)
    w("Set uk(u, k) \"coefficient sets present per unit\" /")
    for u in smooth:
        for kk in u.coefsets:
            w(f"    {u.uid}.{kk}")
    w("/;")
    for n, (cond, rhs) in y_eqs.items():
        if n.split("_")[-1] in used_links:
            w(f"{n}(u, k, te)$({cond} and uk(u, k) and ord(te) > nh).. Y(u, k, te) =e= {rhs};")
    model_eqs = list(eq_names) + [n for n in y_eqs if n.split("_")[-1] in used_links]
    if extra_writer is not None:
        model_eqs += extra_writer(w, smooth)
    w("")
    w(f"Model {path.stem.replace('-', '_')} \"surrogate UQ equations\" /")
    w("    " + ",\n    ".join(model_eqs))
    w("/;")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(out) + "\n")
    return path


# ---------------------------------------------------------------------------
# Mode writers
# ---------------------------------------------------------------------------

def write_per_model(
    fits: Sequence[FitResult], out_dir: Path, gmt_paths=None, start_year: int | None = None,
    *, ssp: str | None = None, n_periods: int = 81,
) -> list[Path]:
    """``coef_per_model.csv`` (+ ``surrogate_ensemble.gms`` with start year)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / "coef_per_model.csv"]
    per_model_frame(fits).to_csv(paths[0], index=False)
    if start_year is None or gmt_paths is None:
        return paths
    units = []
    for i, f in enumerate(fits):
        units.append(GamsUnit(
            uid=f"u{i + 1}", label=f"{f.iso3} {f.indicator} {f.climate_model} {f.form}",
            form=f.form, knots=f.knots, scales=f.scales,
            coefsets={"pt": dict(f.coefficients)}, t_min=f.t_min, t_max=f.t_max,
            link=f.link, lb=f.link_lb, ub=f.link_ub,
            group=f"{f.iso3}.{f.indicator}", member=f.climate_model,
        ))
    models = sorted({f.climate_model for f in fits})

    def extra(w, smooth):
        groups = sorted({u.group for u in smooth})
        gid = {g: f"g{i + 1}" for i, g in enumerate(groups)}
        mid = {m: f"m{i + 1}" for i, m in enumerate(models)}
        w("Set g \"country.indicator groups\" /")
        for g in groups:
            w(f"    {gid[g]} \"{g}\"")
        w("/;")
        w("Set m \"climate models\" /")
        for m in models:
            w(f"    {mid[m]} \"{m}\"")
        w("/;")
        w("Set um(u, g, m) \"unit -> (group, model)\" /")
        for u in smooth:
            w(f"    {u.uid}.{gid[u.group]}.{mid[u.member]}")
        w("/;")
        w("Variables YMEAN(g, te) \"ensemble mean\", YHI(g, te) \"worst case over models (epigraph)\";")
        w("Equations eq_ymean(g, te), eq_yhi(u, g, m, te);")
        w("eq_ymean(g, te)$(ord(te) > nh and sum((u, m)$um(u, g, m), 1)).. YMEAN(g, te) =e= "
          "sum((u, m)$um(u, g, m), Y(u, 'pt', te)) / sum((u, m)$um(u, g, m), 1);")
        w("eq_yhi(u, g, m, te)$(um(u, g, m) and ord(te) > nh).. YHI(g, te) =g= Y(u, 'pt', te);")
        return ["eq_ymean", "eq_yhi"]

    header = [
        "per_model ensemble: Y(u,'pt',te) per (country, indicator, model) fit.",
        "Robust use: constrain / minimise YHI(g,te) (>= every member). Loop use:",
        "  loop(m, <fix the other members out of the objective>; solve ...);",
    ]
    p = write_gams_units(
        out / "surrogate_ensemble.gms", units, gmt_paths, start_year, models=models,
        ssp=ssp, n_periods=n_periods, title="TYLER surrogate per-model ensemble",
        header_lines=header, k_labels=("pt",), extra_writer=extra,
    )
    paths.append(p)
    return paths


def write_mean_cov(
    mm: Sequence[MultiModelFit], out_dir: Path, gmt_paths=None, start_year: int | None = None,
    *, ssp: str | None = None, n_periods: int = 81,
) -> list[Path]:
    """``coef_mean.csv``, ``coef_cov.csv``, ``coef_members.csv`` (+ the GAMS
    model and the variance ``.inc`` with a start year)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    mean, cov, mem = mean_cov_frames(mm)
    paths = [out / "coef_mean.csv", out / "coef_cov.csv", out / "coef_members.csv"]
    for frame, p in zip((mean, cov, mem), paths):
        frame.to_csv(p, index=False)
    if start_year is None or gmt_paths is None or not mm:
        return paths
    units = [
        GamsUnit(uid=f"u{i + 1}", label=f"{u.iso3} {u.indicator} {u.form}", form=u.form,
                 knots=u.knots, scales=u.scales, coefsets={"mean": u.coef_dict(u.mean)},
                 t_min=u.t_min, t_max=u.t_max, extra={"mm": u})
        for i, u in enumerate(mm)
    ]
    models = sorted({m for u in mm for m in u.models})
    gms = write_gams_units(
        out / "surrogate_meancov.gms", units, gmt_paths, start_year, models=models, ssp=ssp,
        n_periods=n_periods, title="TYLER surrogate multi-model mean (mean_cov)",
        header_lines=["Y(u,'mean',te) = multi-model mean prediction; include",
                      "surrogate_meancov_var.inc for its predictive variance V(u,te)."],
        k_labels=("mean",),
    )
    lines = ["$onText",
             "Predictive variance of the mean_cov surrogate (include after surrogate_meancov.gms):",
             "  V(u,te) = sig2(u) + sum((tm,tm2), cv(u,tm,tm2)*B(u,tm,te)*B(u,tm2,te))",
             "cv = cov_between + cov_fit (coef_cov.csv, cov_total); sig2 = residual variance.",
             "Chance constraint (Gaussian, one-sided level 1-a; z = 1.645 for a = 0.05):",
             "  Y(u,'mean',te) + z*sqrt(V(u,te) + 1e-12) =l= cap(u, te);",
             "$offText",
             "Parameter cv(u, tm, tm2) \"coefficient covariance (total)\" /"]
    for unit in units:
        u = unit.extra["mm"]
        ct = u.cov_total
        for a, ta in enumerate(u.terms):
            for b, tb in enumerate(u.terms):
                if ct[a, b] != 0.0:
                    lines.append(f"    {unit.uid}.'{ta}'.'{tb}' {_fnum(ct[a, b])}")
    lines.append("/;")
    lines.append("Parameter sig2(u) \"residual variance\" /")
    for unit in units:
        lines.append(f"    {unit.uid} {_fnum(unit.extra['mm'].sigma2_res)}")
    lines.append("/;")
    lines += [
        "Variable V(u, te) \"predictive variance\";",
        "Equation eq_var(u, te);",
        "eq_var(u, te)$(ord(te) > nh).. V(u, te) =e= sig2(u) + "
        "sum((tm, tm2)$(cv(u, tm, tm2)), cv(u, tm, tm2)*B(u, tm, te)*B(u, tm2, te));",
        "Model surrogate_meancov_var \"mean_cov with variance\" / surrogate_meancov, eq_var /;",
    ]
    inc = out / "surrogate_meancov_var.inc"
    inc.write_text("\n".join(lines) + "\n")
    return paths + [gms, inc]


def write_quantile(
    qf: Sequence[QuantileFit], out_dir: Path, gmt_paths=None, start_year: int | None = None,
    *, ssp: str | None = None, n_periods: int = 81,
) -> list[Path]:
    """``coef_quantile.csv`` (+ ``surrogate_quantile.gms`` with a start year)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    p = out / "coef_quantile.csv"
    quantile_frame(qf).to_csv(p, index=False)
    paths = [p]
    if start_year is None or gmt_paths is None or not qf:
        return paths
    qs = sorted({q for u in qf for q in u.quantiles})
    units = [
        GamsUnit(uid=f"u{i + 1}", label=f"{u.iso3} {u.indicator} {u.form}", form=u.form,
                 knots=u.knots, scales=u.scales,
                 coefsets={_q_label(q): u.coef_dict(j) for j, q in enumerate(u.quantiles)},
                 t_min=u.t_min, t_max=u.t_max)
        for i, u in enumerate(qf)
    ]
    models = sorted({m for u in qf for m in u.models})
    paths.append(write_gams_units(
        out / "surrogate_quantile.gms", units, gmt_paths, start_year, models=models, ssp=ssp,
        n_periods=n_periods, title="TYLER surrogate quantile bands",
        header_lines=["Y(u,q,te) = quantile-q prediction (non-crossing checked/repaired)."],
        k_labels=tuple(_q_label(q) for q in qs),
    ))
    return paths
