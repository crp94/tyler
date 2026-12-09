"""GAMS smoke test of the equation-mode exports (compile + solve + compare).

Builds a small deterministic synthetic dataset (one model, two countries,
four scenarios incl. an overshoot), fits smooth-tier default forms, the
v1.3 extended families (incl. logistic / log link forms) and the UQ modes,
writes the GAMS models, appends a driver that FIXES the GMT path and solves
the model (NLP with a constant objective -- every equation is an explicit
definition, so the solution is the evaluation), writes ``Y`` to CSV and
compares it with the Python rollout
(:func:`tyler.surrogate.export.evaluate_with_initial_states` /
:func:`tyler.surrogate.export.rollout_states`). Pass criterion: max
relative difference <= ``tol`` (default 1e-8).

Usage (needs a ``gams`` executable on PATH)::

    python -m tyler.surrogate.gams_smoke --out gams_smoke [--gams gams]

Exit code 0 on success, 1 on a mismatch, 2 when GAMS fails / is missing.
The test ``tests/test_surrogate_v13.py::test_gams_smoke`` runs the same
check and is skipped when ``gams`` is not on PATH.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

START_YEAR = 2030
N_PERIODS = 71  # 2030-2100
SMOKE_FORMS = (
    # default smooth tier (states: EWMA, T_bar, TVOL, lags)
    "P2", "SP3", "EWL80", "A1", "VOL80", "L2", "DQ1",
    # v1.3 extended (smooth hinges / drawdown / rate / anomaly / links)
    "SDEP1", "SDS1", "SMD2", "SMDX1", "RL80", "RLB80", "AN2", "ANR1",
    "LGT2", "CLL1", "LL1",
)


def synthetic_dataset():
    """``(dataset, gmt_paths_frame)`` for one model (CAN_ESM5), indicator WD
    (count_days 0-366: logistic / cloglog applicable) and RX (lower 0: log)."""
    from .fit import gmt_paths_to_dict  # noqa: F401  (import check)
    from .features import build_path_state_features

    rng = np.random.default_rng(7)
    years = np.arange(1850, 2101)
    hist = 13.2 + 1.1 * ((years - 1850) / 164.0) ** 2.2
    scen = {
        "ssp126": 0.5, "ssp245": 1.3, "ssp370": 2.3, "ssp534": None,
    }
    paths, rows = [], []
    for s, warm in scen.items():
        T = hist.copy()
        fut = years >= 2015
        x = (years[fut] - 2014) / 86.0
        if warm is None:  # overshoot
            T[fut] = hist[years == 2014][0] + 2.0 * np.sin(np.pi * np.minimum(x * 1.25, 1.0)) * 0.9 + 0.6 * x
        else:
            T[fut] = hist[years == 2014][0] + warm * x ** 1.3
        T = T + 0.08 * np.sin(years / 3.1) + 0.05 * rng.standard_normal(years.size)
        label = s
        paths.append(pd.DataFrame({"climate_model": "CAN_ESM5", "ssp": label, "year": years, "T": T}))
        feats = build_path_state_features(years, T)
        keep = years >= (1950 if s == "ssp126" else 2015)
        ssp_lab = np.where(years[keep] < 2015, "hist", label)
        for c, iso in enumerate(("AAA", "BBB")):
            a = T[keep] - 13.2
            wd = 366 / (1 + np.exp(-(-1.5 + 0.6 * a + 0.1 * c))) + 3 * rng.standard_normal(a.size)
            rx = np.exp(3.0 + 0.08 * a) * (1 + 0.03 * rng.standard_normal(a.size))
            for ind, v in (("WD", np.clip(wd, 0, 366)), ("RX", rx)):
                df = pd.DataFrame({
                    "iso3": iso, "climate_model": "CAN_ESM5", "ssp": ssp_lab,
                    "year": years[keep], "indicator": ind, "value": v,
                    **{k: col[keep] for k, col in feats.items()},
                })
                rows.append(df)
    data = pd.concat(rows, ignore_index=True)
    # hist rows only once (from the ssp126 path; identical history)
    data = data.drop_duplicates(subset=["iso3", "indicator", "ssp", "year"]).reset_index(drop=True)
    gmt = pd.concat(paths, ignore_index=True)
    hist_rows = gmt[(gmt["ssp"] == "ssp126") & (gmt["year"] <= 2014)].assign(ssp="hist")
    gmt = pd.concat([hist_rows, gmt], ignore_index=True)
    data.attrs["gmt_paths"] = gmt
    return data, gmt


def fit_smoke(data):
    from .fit import fit_dataset

    fits = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for form in SMOKE_FORMS:
            f, _ = fit_dataset(data, forms=[form], n_jobs=1, holdout_scenario="ssp370")
            fits.extend(f)
    return fits


def _driver_model(fits, nh: int, T_model: np.ndarray, csv: str) -> str:
    lines = ["", "* ---- smoke driver ----", "Parameter Tfix(te) /"]
    for i, v in enumerate(T_model):
        lines.append(f"    e{nh + i + 1} {float(v)!r}")
    lines += ["/;", "X.fx(te)$(ord(te) > nh) = Tfix(te);",
              "Variable zobj; Equation ezobj; ezobj.. zobj =e= 0;",
              "Model smoke_drv / surrogate_embed, ezobj /;",
              "option nlp = conopt;",
              "solve smoke_drv using nlp minimizing zobj;",
              "abort$(smoke_drv.modelstat > 2) 'smoke model not solved';",
              f"file fout / '{csv}' /; fout.nr = 2; fout.nd = 15; fout.nw = 24;",
              "put fout;"]
    for i, _ in enumerate(fits):
        fid = f"f{i + 1}"
        lines.append(f"loop(te$(ord(te) > nh), put '{fid},', yr(te):0:0, ',', "
                     f"y_{fid}.l(te) /);")
    lines.append("putclose fout;")
    return "\n".join(lines) + "\n"


def _driver_units(model_name: str, nh: int, T_model: np.ndarray, csv: str, robust: bool) -> str:
    lines = ["", "* ---- smoke driver ----", "Parameter Tfix(te) /"]
    for i, v in enumerate(T_model):
        lines.append(f"    e{nh + i + 1} {float(v)!r}")
    lines += ["/;", "X.fx(te)$(ord(te) > nh) = Tfix(te);", "Variable zobj; Equation ezobj;"]
    if robust:
        lines.append("ezobj.. zobj =e= sum((g, te)$(ord(te) > nh), YHI(g, te));")
    else:
        lines.append("ezobj.. zobj =e= 0;")
    lines += [f"Model smoke_drv / {model_name}, ezobj /;", "option nlp = conopt;",
              "solve smoke_drv using nlp minimizing zobj;",
              "abort$(smoke_drv.modelstat > 2) 'smoke model not solved';",
              f"file fout / '{csv}' /; fout.nr = 2; fout.nd = 15; fout.nw = 24;",
              "put fout;",
              "loop((u, k, te)$(uk(u, k) and ord(te) > nh), put u.tl:0, ',', k.tl:0, ',', "
              "ord(te):0:0, ',', Y.l(u, k, te) /);"]
    if robust:
        lines.append("loop((g, te)$(ord(te) > nh), put 'YHI_', g.tl:0, ',', 'hi', ',', "
                     "ord(te):0:0, ',', YHI.l(g, te) /);")
    lines.append("putclose fout;")
    return "\n".join(lines) + "\n"


def _run_gams(gms: Path, gams: str) -> None:
    res = subprocess.run([gams, gms.name, "lo=2"], cwd=gms.parent,
                         capture_output=True, text=True, timeout=600)
    if res.returncode != 0:
        lst = gms.with_suffix(".lst")
        tail = lst.read_text()[-3000:] if lst.is_file() else res.stdout[-3000:]
        raise RuntimeError(f"gams failed on {gms.name} (rc={res.returncode}):\n{tail}")


def _rel(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.max(np.abs(a - b) / np.maximum(1.0, np.abs(b))))


def run_smoke(
    out: Path, gams: str | None = "gams", tol: float = 1e-8
) -> dict[str, float]:
    """Run every smoke model; return ``{model: max rel diff}``; raise on failure.

    ``gams=None`` is a dry run: the models + drivers are written and linted
    (:func:`tyler.surrogate.export.gams_lint`) but not solved; returns
    ``{model: number of lint findings}``."""
    from . import export, export_uq, uq
    from .features import required_inputs
    from .fit import gmt_paths_to_dict

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    data, gmt = synthetic_dataset()
    paths = gmt_paths_to_dict(gmt)
    fits = fit_smoke(data)
    yrs, T = paths[("CAN_ESM5", "ssp534")]
    k = (yrs >= START_YEAR) & (yrs < START_YEAR + N_PERIODS)
    T_model = T[k]
    results: dict[str, float] = {}

    # 1) single-model equation mode (write_gams_model)
    gms = export.write_gams_model(fits, out / "smoke_model.gms", gmt, START_YEAR, N_PERIODS,
                                  ssp="ssp534")
    nh = int(min(export.N_HISTORY, np.sum(yrs < START_YEAR)))
    lint = export.gams_lint(gms.read_text())  # model only (the linter knows no put/solve)
    gms.write_text(gms.read_text() + _driver_model(fits, nh, T_model, "smoke_model_y.csv"))
    if gams is None:
        results["write_gams_model"] = float(len(lint))
    else:
        _run_gams(gms, gams)
        results.update(_compare_model(out, fits, gmt, T_model))
    jobs_and_check = _uq_jobs(out, fits, data, gmt, nh, T_model, gams, results)
    if gams is None:
        return results
    for name, gpath, robust in jobs_and_check:
        results[name] = _compare_units(name, gpath, fits, paths, T_model)
    bad = {k: v for k, v in results.items() if not v <= tol}
    if bad:
        raise AssertionError(f"GAMS vs Python mismatch > {tol}: {bad}")
    return results


def _compare_model(out, fits, gmt, T_model) -> dict[str, float]:
    from . import export

    got = pd.read_csv(out / "smoke_model_y.csv", header=None, names=["fid", "year", "y"])
    states = export.initial_states_frame(fits, gmt, START_YEAR, ssp="ssp534")
    hist = export.initial_history_frame(gmt, START_YEAR, ["CAN_ESM5"], ssp="ssp534")
    worst = 0.0
    for i, f in enumerate(fits):
        st = states[(states["iso3"] == f.iso3) & (states["indicator"] == f.indicator)
                    & (states["form"] == f.form)]
        ref = export.evaluate_with_initial_states(
            f, T_model, st if len(st) else {}, hist, warn_extrapolation=False)
        g = got[got["fid"] == f"f{i + 1}"].sort_values("year")["y"].to_numpy()
        worst = max(worst, _rel(g, ref))
    return {"write_gams_model": worst}


def _uq_jobs(out, fits, data, gmt, nh, T_model, gams, results):
    """Write the three UQ unit models + drivers (and lint them in a dry run)."""
    from . import export, export_uq, uq

    # UQ unit models (shared mean history = this single model's history)
    forms_map = uq.choose_common_forms(fits, None, data.columns, override="SDEP1")
    mm = uq.fit_multi_model(data, forms_map, holdout_scenario="ssp370")
    qf = uq.fit_quantile(data, forms_map, holdout_scenario="ssp370")
    jobs = [
        ("surrogate_ensemble", export_uq.write_per_model(
            [f for f in fits if f.form in ("P2", "SDEP1", "LGT2")],
            out / "uq_per_model", gmt, START_YEAR, ssp="ssp534", n_periods=N_PERIODS)[-1], True),
        ("surrogate_meancov", export_uq.write_mean_cov(
            mm, out / "uq_mean_cov", gmt, START_YEAR, ssp="ssp534", n_periods=N_PERIODS)[3], False),
        ("surrogate_quantile", export_uq.write_quantile(
            qf, out / "uq_quantile", gmt, START_YEAR, ssp="ssp534", n_periods=N_PERIODS)[-1], False),
    ]
    _UNITS_CACHE.clear()
    _UNITS_CACHE.update({"mm": mm, "qf": qf})
    for name, gpath, robust in jobs:
        csv = f"{name}_y.csv"
        text = gpath.read_text()
        if name == "surrogate_meancov":  # model + variance include
            text += (gpath.parent / "surrogate_meancov_var.inc").read_text()
        lint = export.gams_lint(text)
        gpath.write_text(gpath.read_text() + _driver_units(name, nh, T_model, csv, robust))
        if gams is None:
            results[name] = float(len(lint))
        else:
            _run_gams(gpath, gams)
    return jobs


_UNITS_CACHE: dict = {}


def _compare_units(name, gpath, fits, paths, T_model) -> float:
    from . import export
    from .features import predict as _pred
    from .features import required_inputs

    _, hy, hv = export._history_series(paths, "CAN_ESM5", START_YEAR, "ssp534")
    got = pd.read_csv(gpath.parent / f"{name}_y.csv", header=None, names=["u", "k", "ord", "y"])
    worst = 0.0
    units = _units_for(name, fits, _UNITS_CACHE["mm"], _UNITS_CACHE["qf"])
    if True:
        for uid, form, knots, scales, coefsets, link, lb, ub in units:
            needed = set(required_inputs(form))
            init = {s: float(v[-1]) for s, v in
                    export.build_path_state_features(hy, hv).items()}
            inp = export.rollout_states(T_model, needed, init, hv[-export.N_HISTORY:], {})
            for kk, coefs in coefsets.items():
                ref = _pred(form, coefs, inp, knots, scales, (lb, ub))
                g = got[(got["u"] == uid) & (got["k"] == kk)].sort_values("ord")["y"].to_numpy()
                worst = max(worst, _rel(g, ref))
    return worst


def _units_for(name, fits, mm, qf):
    from .export_uq import _q_label

    if name == "surrogate_ensemble":
        sel = [f for f in fits if f.form in ("P2", "SDEP1", "LGT2")]
        return [(f"u{i + 1}", f.form, f.knots, f.scales, {"pt": f.coefficients},
                 f.link, f.link_lb, f.link_ub) for i, f in enumerate(sel)]
    if name == "surrogate_meancov":
        return [(f"u{i + 1}", u.form, u.knots, u.scales, {"mean": u.coef_dict(u.mean)},
                 "identity", np.nan, np.nan) for i, u in enumerate(mm)]
    return [(f"u{i + 1}", u.form, u.knots, u.scales,
             {_q_label(q): u.coef_dict(j) for j, q in enumerate(u.quantiles)},
             "identity", np.nan, np.nan) for i, u in enumerate(qf)]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=Path("gams_smoke"))
    ap.add_argument("--gams", default="gams")
    ap.add_argument("--tol", type=float, default=1e-8)
    ns = ap.parse_args(argv)
    if shutil.which(ns.gams) is None:
        print(f"gams executable {ns.gams!r} not found", file=sys.stderr)
        return 2
    try:
        res = run_smoke(ns.out, ns.gams, ns.tol)
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except AssertionError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    for k, v in res.items():
        print(f"{k:24s} max rel diff {v:.3e}")
    print("GAMS smoke: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
