"""Multi-arm surrogate fitting (one candidate pass, several tiers x selections)
and path-based LOMO prediction (absolute / ΔT per-donor input)."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest

from tyler.errors import ConfigurationError
from tyler.surrogate import data_sources, evaluation, fit

FIX = Path(__file__).resolve().parent / "fixtures" / "surrogate_golden"
SUBSET = ("P1", "P2", "A1", "L1", "EW80", "CE1", "MSF1", "RCS3")


@pytest.fixture(scope="module")
def ds():
    df = data_sources.load_gdl_dataset(FIX / "country.csv", FIX / "gts")
    return df[df["indicator"].isin(["TM", "HW"])]


def _key(f):
    return (f.iso3, f.indicator, f.climate_model)


def _same(a, b):
    assert sorted(map(_key, a)) == sorted(map(_key, b))
    bm = {_key(f): f for f in b}
    for f in a:
        g = bm[_key(f)]
        assert f.form == g.form, _key(f)
        assert f.selection == g.selection
        assert f.coefficients.keys() == g.coefficients.keys()
        for k, v in f.coefficients.items():
            assert v == pytest.approx(g.coefficients[k], rel=1e-10, abs=1e-12)
        assert f.r2_holdout == pytest.approx(g.r2_holdout, nan_ok=True)


def test_arms_equal_separate_runs(ds):
    arms = {
        "mem": (("P1", "P2", "P3"), "honest"),
        "sub": (SUBSET, "honest"),
        "sub_leaky": (SUBSET, "leaky"),
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        by_arm, cands = fit.fit_dataset_arms(ds, arms, holdout_scenario="ssp370", n_jobs=1)
        for arm, (forms, sel) in arms.items():
            sep, _ = fit.fit_dataset(
                ds, forms=forms, holdout_scenario="ssp370", n_jobs=1,
                selection="loso" if sel == "honest" else "leaky_diagnostic",
            )
            _same(by_arm[arm], sep)
    # the pool is the union, in library order, fitted once per group
    pool = fit.arm_pool(arms)
    assert set(pool) == set(SUBSET) | {"P3"}
    n_groups = len({(c["iso3"], c["indicator"], c["climate_model"]) for c in cands})
    assert len(cands) <= n_groups * len(pool)
    assert {f.selection for f in by_arm["sub_leaky"]} == {"leaky_diagnostic"}


def test_arms_cv_mode_and_validation(ds):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        by_arm, _ = fit.fit_dataset_arms(
            ds, {"sub": (SUBSET, "honest")}, cv_folds=20, cv_scheme="loso", n_jobs=1)
        sep, _ = fit.fit_dataset(ds, forms=SUBSET, cv_folds=20, cv_scheme="loso", n_jobs=1)
    _same(by_arm["sub"], sep)
    with pytest.raises(ConfigurationError):
        fit.fit_dataset_arms(ds, {"x": (SUBSET, "leaky")}, cv_folds=20)
    with pytest.raises(ConfigurationError):
        fit.fit_dataset_arms(ds, {"x": (SUBSET, "bogus")})
    with pytest.raises(ConfigurationError):
        fit.fit_dataset_arms(ds, {"x": (SUBSET, "honest")}, forms=SUBSET)


def test_path_inputs_reproduce_dataset_rows(ds):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fits, _ = fit.fit_dataset(ds, forms=SUBSET, holdout_scenario="ssp370", n_jobs=1)
    paths = fit.gmt_paths_to_dict(ds.attrs["gmt_paths"])
    checked = 0
    for f in fits[:6]:
        rows = ds[(ds.iso3 == f.iso3) & (ds.indicator == f.indicator)
                  & (ds.climate_model == f.climate_model) & (ds.ssp == "ssp585")]
        rows = rows.sort_values("year")
        if rows.empty:
            continue
        years, T = paths[(f.climate_model, "ssp585")]
        sel = np.isin(years, rows["year"].to_numpy())
        # the path from its first year (1850): no history needed
        pi = evaluation.PathInputs(years, T)
        np.testing.assert_allclose(
            pi.predict(f)[sel], evaluation.predict_rows(f, rows, paths), rtol=1e-9, atol=1e-9)
        # a later start spliced onto the path's own history gives the same states
        cut = years >= 1950
        pi2 = evaluation.PathInputs(years[cut], T[cut], (years[~cut], T[~cut]))
        np.testing.assert_allclose(
            pi2.predict(f)[sel[cut]], evaluation.predict_rows(f, rows, paths), rtol=1e-9, atol=1e-9)
        checked += 1
    assert checked


def test_donor_mean_delta_input(ds):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fits, _ = fit.fit_dataset(ds, forms=("P1", "P2"), holdout_scenario="ssp370", n_jobs=1)
    paths = fit.gmt_paths_to_dict(ds.attrs["gmt_paths"])
    donors = [f for f in fits if f.iso3 == fits[0].iso3 and f.indicator == fits[0].indicator]
    target = donors[0].climate_model
    years, T = paths[(target, "ssp585")]
    base_t = evaluation.baseline_gmt(years, T)
    same = {d.climate_model: base_t for d in donors}
    a = evaluation.donor_mean_on_path(donors, years, T)
    d = evaluation.donor_mean_on_path(donors, years, T, input_kind="delta",
                                      target_baseline=base_t, donor_baselines=same)
    np.testing.assert_allclose(a, d)
    # a +1 degC donor baseline = the absolute prediction on T + 1
    plus = {k: v + 1.0 for k, v in same.items()}
    d1 = evaluation.donor_mean_on_path(donors, years, T, input_kind="delta",
                                       target_baseline=base_t, donor_baselines=plus)
    a1 = evaluation.donor_mean_on_path(donors, years, T + 1.0)
    np.testing.assert_allclose(d1, a1)
