"""GAMS validation of REAL fitted surrogates (paper sec. surrogate, plan B2).

Complements :mod:`tyler.surrogate.gams_smoke` (synthetic data, a fixed form
list) with the forms actually selected on the ISIMIP3b store:

1. **equation mode** (:func:`tyler.surrogate.export.write_gams_model`): a
   sample of smooth-tier per-model fits of one climate model, exported with
   the model's own history and initial states for ``start_year``; GAMS
   solves the model with GMT fixed to the model's warming (ssp585),
   stabilisation (ssp245) and drawdown (ssp534) paths; the solution is
   compared with the Python rollout
   (:func:`tyler.surrogate.export.evaluate_with_initial_states`).
2. **derivative check**: on each path GMT is perturbed by +/- ``eps`` in one
   year and the central difference of the GAMS solutions is compared with
   :func:`tyler.surrogate.fit.total_derivative` (perturbation propagated
   through every recursive state in Python): the sensitivity an optimiser
   sees inside GAMS equals the Python one.
3. **UQ modes** (``per_model`` ensemble, ``mean_cov``, ``quantile``) for the
   sampled (country, indicator) groups, on the drawdown path, against the
   Python rollout along the shared multi-model history.

Pass criterion: max relative difference <= ``tol`` (values) and
``deriv_tol`` (derivatives; finite-difference noise of both sides).
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from .gams_smoke import _driver_units, _rel, _run_gams

PATHS = {"warming": "ssp585", "stabilisation": "ssp245", "drawdown": "ssp534"}


def _driver(fits, nh: int, T_model: np.ndarray, csv: str) -> str:
    lines = ["", "* ---- validation driver ----", "Parameter Tfix(te) /"]
    for i, v in enumerate(T_model):
        lines.append(f"    e{nh + i + 1} {float(v)!r}")
    lines += ["/;", "X.fx(te)$(ord(te) > nh) = Tfix(te);",
              "Variable zobj; Equation ezobj; ezobj.. zobj =e= 0;",
              "Model val_drv / surrogate_embed, ezobj /;",
              "option nlp = conopt;",
              "solve val_drv using nlp minimizing zobj;",
              "abort$(val_drv.modelstat > 2) 'validation model not solved';",
              f"file fout / '{csv}' /; fout.nr = 2; fout.nd = 15; fout.nw = 24;",
              "put fout;"]
    for i, _ in enumerate(fits):
        lines.append(f"loop(te$(ord(te) > nh), put 'f{i + 1},', yr(te):0:0, ',', "
                     f"y_f{i + 1}.l(te) /);")
    lines.append("putclose fout;")
    return "\n".join(lines) + "\n"


def _solve_model(fits, gmt, start_year, ssp, T_model, out: Path, tag: str, gams: str):
    from . import export

    gms = export.write_gams_model(fits, out / f"val_{tag}.gms", gmt, start_year, T_model.size,
                                  ssp=ssp)
    from .fit import gmt_paths_to_dict

    _, hy, _ = export._history_series(gmt_paths_to_dict(gmt), fits[0].climate_model,
                                      start_year, ssp)
    nh = int(min(export.N_HISTORY, hy.size))
    gms.write_text(gms.read_text() + _driver(fits, nh, T_model, f"val_{tag}_y.csv"))
    _run_gams(gms, gams)
    got = pd.read_csv(out / f"val_{tag}_y.csv", header=None, names=["fid", "year", "y"])
    return {f"f{i + 1}": got[got["fid"] == f"f{i + 1}"].sort_values("year")["y"].to_numpy()
            for i in range(len(fits))}


def run_validation(fits, gmt: pd.DataFrame, dataset: pd.DataFrame | None, out: Path,
                   gams: str = "gams", start_year: int = 2015, end_year: int = 2100,
                   eps: float = 1e-3, perturb_year: int = 2050, tol: float = 1e-10,
                   deriv_tol: float = 1e-6) -> dict:
    """Run checks 1-3 on ``fits`` (smooth-tier, ONE climate model for 1-2;
    ``dataset`` = the rows of the sampled groups, all models, for 3)."""
    from . import export, export_uq, uq
    from .features import FORM_META
    from .fit import gmt_paths_to_dict, total_derivative

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    fits = [f for f in fits if FORM_META[f.form].smooth_tier and export.is_gams_exportable(f.form)]
    if not fits:
        raise ValueError("no smooth-tier exportable fits to validate")
    model = fits[0].climate_model
    fits = [f for f in fits if f.climate_model == model]
    paths = gmt_paths_to_dict(gmt)
    res: dict = {"model": model, "n_fits": len(fits), "forms": sorted({f.form for f in fits}),
                 "values": {}, "derivatives": {}}
    for name, ssp in PATHS.items():
        if (model, ssp) not in paths:
            continue
        yrs, T = paths[(model, ssp)]
        if not np.all(np.diff(yrs) == 1):  # interior QC gap (e.g. one masked year): linear
            full = np.arange(yrs[0], yrs[-1] + 1)
            T = np.interp(full, yrs, T)
            yrs = full
            gmt = pd.concat([gmt[~((gmt["climate_model"] == model) & (gmt["ssp"] == ssp))],
                             pd.DataFrame({"climate_model": model, "ssp": ssp, "year": yrs, "T": T})],
                            ignore_index=True)
        k = (yrs >= start_year) & (yrs <= end_year)
        T_model = T[k]
        got = _solve_model(fits, gmt, start_year, ssp, T_model, out, name, gams)
        states = export.initial_states_frame(fits, gmt, start_year, ssp=ssp)
        hist = export.initial_history_frame(gmt, start_year, [model], ssp=ssp)
        worst = 0.0
        refs = {}
        for i, f in enumerate(fits):
            st = states[(states["iso3"] == f.iso3) & (states["indicator"] == f.indicator)
                        & (states["form"] == f.form)]
            ref = export.evaluate_with_initial_states(f, T_model, st if len(st) else {}, hist,
                                                      warn_extrapolation=False)
            refs[f"f{i + 1}"] = ref
            worst = max(worst, _rel(got[f"f{i + 1}"], ref))
        res["values"][name] = worst
        # derivative: +/- eps at perturb_year, GAMS central difference vs Python total derivative
        j = int(np.flatnonzero(yrs[k] == perturb_year)[0])
        up, dn = T_model.copy(), T_model.copy()
        up[j] += eps
        dn[j] -= eps
        g_up = _solve_model(fits, gmt, start_year, ssp, up, out, f"{name}_up", gams)
        g_dn = _solve_model(fits, gmt, start_year, ssp, dn, out, f"{name}_dn", gams)
        dworst = 0.0
        for i, f in enumerate(fits):
            d_g = (g_up[f"f{i + 1}"] - g_dn[f"f{i + 1}"]) / (2 * eps)
            d_p = total_derivative(f.coefficients, f.knots, f.scales, yrs, T, perturb_year,
                                   eps=eps)[k]
            scale = max(1.0, float(np.max(np.abs(d_p))))
            dworst = max(dworst, float(np.max(np.abs(d_g - d_p))) / scale)
        res["derivatives"][name] = dworst
    # UQ modes on the drawdown path
    if dataset is not None and len(dataset):
        res["uq"] = _uq_checks(fits, gmt, dataset, out, gams, start_year, end_year)
    res["pass_values"] = all(v <= tol for v in res["values"].values()) and all(
        v <= tol for v in res.get("uq", {}).values())
    res["pass_derivatives"] = all(v <= deriv_tol for v in res["derivatives"].values())
    res["tol"], res["deriv_tol"] = tol, deriv_tol
    (out / "gams_validation.json").write_text(json.dumps(res, indent=2))
    return res


def _uq_checks(fits, gmt, data, out, gams, start_year, end_year) -> dict:
    from . import export, export_uq, uq
    from .features import build_path_state_features, required_inputs
    from .features import predict as _pred
    from .export_uq import _q_label
    from .fit import gmt_paths_to_dict

    paths = gmt_paths_to_dict(gmt)
    ssp = "ssp534"
    keys = {(f.iso3, f.indicator) for f in fits}
    data = data[[(a, b) in keys for a, b in zip(data["iso3"], data["indicator"])]]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        forms_map = uq.choose_common_forms(fits, None, data.columns, smooth_only=True)
        mm = uq.fit_multi_model(data, forms_map, holdout_scenario=ssp)
        qf = uq.fit_quantile(data, forms_map, holdout_scenario=ssp)
    models_mm = sorted({m for u in mm for m in u.models})
    # drive with the mean of the models' drawdown paths (shared-history convention)
    yrs = np.arange(start_year, end_year + 1)
    T_model = np.mean([np.interp(yrs, *paths[(m, ssp)]) for m in models_mm if (m, ssp) in paths],
                      axis=0)
    n = T_model.size
    jobs = [
        ("surrogate_ensemble", export_uq.write_per_model(
            fits, out / "uq_per_model", gmt, start_year, ssp=None, n_periods=n)[-1], True,
         [(f"u{i + 1}", f.form, f.knots, f.scales, {"pt": f.coefficients}, f.link, f.link_lb,
           f.link_ub, [f.climate_model]) for i, f in enumerate(fits)]),
        ("surrogate_meancov", export_uq.write_mean_cov(
            mm, out / "uq_mean_cov", gmt, start_year, ssp=None, n_periods=n)[3], False,
         [(f"u{i + 1}", u.form, u.knots, u.scales, {"mean": u.coef_dict(u.mean)}, "identity",
           np.nan, np.nan, list(u.models)) for i, u in enumerate(mm)]),
        ("surrogate_quantile", export_uq.write_quantile(
            qf, out / "uq_quantile", gmt, start_year, ssp=None, n_periods=n)[-1], False,
         [(f"u{i + 1}", u.form, u.knots, u.scales,
           {_q_label(q): u.coef_dict(j) for j, q in enumerate(u.quantiles)}, "identity",
           np.nan, np.nan, list(u.models)) for i, u in enumerate(qf)]),
    ]
    res = {}
    for name, gpath, robust, units in jobs:
        models = sorted({m for *_, ms in units for m in ms})
        hy, hv = export_uq.shared_history(gmt, models, start_year, None)
        nh = int(min(export.N_HISTORY, hv.size))
        gpath.write_text(gpath.read_text() + _driver_units(name, nh, T_model, f"{name}_y.csv", robust))
        _run_gams(gpath, gams)
        got = pd.read_csv(gpath.parent / f"{name}_y.csv", header=None, names=["u", "k", "ord", "y"])
        worst = 0.0
        init = {s: float(v[-1]) for s, v in build_path_state_features(hy, hv).items()}
        for uid, form, knots, scales, coefsets, link, lb, ub, _ms in units:
            inp = export.rollout_states(T_model, set(required_inputs(form)), init,
                                        hv[-export.N_HISTORY:], {})
            for kk, coefs in coefsets.items():
                ref = _pred(form, coefs, inp, knots, scales, (lb, ub))
                g = got[(got["u"] == uid) & (got["k"] == kk)].sort_values("ord")["y"].to_numpy()
                if g.size:
                    worst = max(worst, _rel(g, ref))
        res[name] = worst
    return res


def main(argv=None) -> int:
    import argparse
    import pickle
    import sys

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fits", nargs="+", type=Path, required=True,
                    help="fits.pkl files of run_surrogate_fits.py (one per indicator)")
    ap.add_argument("--arm", default="smooth")
    ap.add_argument("--model", default="UK_ESM1")
    ap.add_argument("--countries", nargs="+", default=["IND", "FRA", "BRA", "NGA"])
    ap.add_argument("--store-dir", type=Path, required=True)
    ap.add_argument("--indicator-set", default="isimip3b_country51")
    ap.add_argument("--temperature-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--gams", default="gams")
    ns = ap.parse_args(argv)
    from .data_sources import build_gmt_paths, load_store_dataset

    fits_all = []
    for p in ns.fits:
        with open(p, "rb") as fh:
            fits_all.extend(pickle.load(fh)[ns.arm])
    sel = [f for f in fits_all if f.iso3 in set(ns.countries)]
    inds = sorted({f.indicator for f in sel})
    data = load_store_dataset(ns.store_dir, "country", temperature_dir=ns.temperature_dir,
                              indicator_set=ns.indicator_set, indicators=inds,
                              countries=ns.countries)
    gmt = build_gmt_paths(ns.temperature_dir)
    model_fits = [f for f in sel if f.climate_model == ns.model]
    res = run_validation(model_fits, gmt, data, ns.out, ns.gams)
    print(json.dumps(res, indent=2))
    return 0 if res["pass_values"] and res["pass_derivatives"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
