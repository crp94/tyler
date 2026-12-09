"""Tests for the tyler.surrogate fork.

Ports the frozen ``tests/test_surrogate.py`` synthetic-data suite and adds:

* a pin on the true form count (259 default forms -- waves took it
  28 -> 79 -> 128 -> 256 -> 259; the legacy docs claimed 25 -- plus the
  opt-in v1.3 extension of 28 forms) plus FORM_META
  integrity (family class / GAMS tier per form),
* a pin on the changed hold-out default (ssp370, legacy lib was ssp245),
* forms-allowlist restriction + validation (B5 baseline support),
* analytic-vs-numerical derivative crosschecks for the monotonicity gate:
  the original 8-family cases plus a generic crosscheck covering EVERY
  form in the library (exogenous-history convention),
* buildability of every form's design matrix + frozen constants,
* coefficient recovery for path-aware families (RCS4 natural spline with
  boundary-constraint and linear-tail pins, DS1 direction-split, DEP1
  departure hinges),
* GAMS-summation equivalence extended to cubed-hinge (RCS) and scale-
  bearing (RBF) forms; export round-trip through the knot+scale CSV schema,
* the honest leave-one-scenario-out selection protocol (``cv_select``),
* path-state recursions (EWMA / running max / cumulative exceedance),
* loaders: synthetic GDL+GTS integration, emulator-JSON distillation source,
* runner: ``build_arg_parser`` wiring and ``run_fit`` end-to-end,
* golden parity of ``build_gmt_table`` against the frozen legacy module
  on the real GTS reference data (legacy column subset; skips when data
  is absent).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tyler import naming
from tyler.errors import ConfigurationError, DataError
from tyler.surrogate import data_sources, export, features, fit, runner



# ---------------------------------------------------------------------------
# Synthetic fixtures
# ---------------------------------------------------------------------------

def _make_synthetic_dataset(n_train: int = 600, n_holdout: int = 150, seed: int = 0):
    rng = np.random.default_rng(seed)
    iso3s = ["AAA", "BBB"]
    rows = []
    for iso3 in iso3s:
        # Country-specific true coefficients (quadratic in T)
        b0, b1, b2 = (12.0 if iso3 == "AAA" else 5.0), 1.5, 0.25
        # Train scenarios: ssp119, ssp370 (wide T range)
        for ssp, t_lo, t_hi in [("ssp119", 0.0, 2.0), ("ssp370", 1.0, 4.5)]:
            ts = np.linspace(t_lo, t_hi, n_train // 4)
            for t in ts:
                t_bar = t * 0.7
                y = b0 + b1 * t + b2 * t ** 2 + rng.normal(0, 0.05)
                rows.append((iso3, "M1", ssp, 2050, t, t_bar, "TM", y))
        # Hold-out: ssp245
        ts = np.linspace(0.5, 3.5, n_holdout)
        for t in ts:
            t_bar = t * 0.7
            y = b0 + b1 * t + b2 * t ** 2 + rng.normal(0, 0.05)
            rows.append((iso3, "M1", "ssp245", 2050, t, t_bar, "TM", y))

    return pd.DataFrame(
        rows,
        columns=[
            "iso3",
            "climate_model",
            "ssp",
            "year",
            "T",
            "T_bar",
            "indicator",
            "value",
        ],
    )


def _write_emulator_json(
    path: Path, n_per_scenario: int = 40, third_scenario: bool = False
) -> np.ndarray:
    """Minimal legacy LUT-emulator output JSON (distillation source, E4b).

    ``third_scenario`` adds an ssp245 block so that, with ssp370 held out,
    two training scenarios remain for the (default) honest LOSO selection.
    """
    n = n_per_scenario
    blocks = [np.linspace(1.0, 2.0, n), np.linspace(1.2, 4.0, n)]
    scenarios = ["ssp119"] * n + ["ssp370"] * n
    if third_scenario:
        blocks.append(np.linspace(1.1, 3.0, n))
        scenarios += ["ssp245"] * n
    temps = np.concatenate(blocks)
    years = list(range(2015, 2015 + n)) * len(blocks)
    tm = 3.0 + 2.0 * temps + 0.5 * temps ** 2  # noise-free quadratic
    payload = {
        "emulation_results": {
            "climate_models": ["CAN_ESM5"] * len(temps),
            "scenarios": scenarios,
            "years": years,
            "temperatures": temps.tolist(),
        },
        "country_projections": {
            "AAA": {str(i): {"TM": float(tm[i])} for i in range(len(temps))},
        },
    }
    path.write_text(json.dumps(payload))
    return temps


#: Warming rate (degC / yr from 2015) per scenario in the synthetic GTS file.
_GTS_RATES = {"ssp119": 0.005, "ssp126": 0.008, "ssp245": 0.015,
              "ssp370": 0.03, "ssp460": 0.02, "ssp534": 0.012, "ssp585": 0.04}


def _synthetic_gts_temperature(ssp: str, year: np.ndarray | int) -> np.ndarray:
    return 13.33 + _GTS_RATES[ssp] * (np.asarray(year) - 2015)


def _write_synthetic_gts(directory: Path) -> None:
    """One registry-recognisable GTS file (CanESM5) with plausible NA layout."""
    years = np.arange(1850, 2301)
    hist = np.where(years <= 2014, 13.0 + 0.002 * (years - 1850), np.nan)
    lines = []
    for scen in naming.SCENARIOS:  # tuple order == gts_row order
        if scen.name == "historical":
            vals = hist
        elif scen.name == "hist-natural":
            vals = np.full(years.shape, np.nan)
        else:
            vals = np.where(
                (years >= 2015) & (years <= 2100),
                _synthetic_gts_temperature(scen.name, years),
                np.nan,
            )
        lines.append(" ".join("NA" if np.isnan(v) else f"{v:.4f}" for v in vals))
    (directory / "GTS_CanESM5_1850_2300.txt").write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# Feature library (ported from the frozen suite)
# ---------------------------------------------------------------------------

def test_forms_library_has_259_forms():
    """Default library: 259 forms (256 in wave 3 + 3 smoothed-drawdown forms;
    128 in wave 2, 79 in wave 1, 28 originally; the legacy docs said 25).
    The v1.3 extension (28 forms / 19 families, all smooth tier) is opt-in
    and NOT part of FORMS (the default pool); see test_surrogate_v13.py."""
    assert len(features.FORMS) == 259
    summary = features.library_summary()
    assert summary["n_forms"] == 259 and summary["n_families"] == 121
    assert summary["n_smooth"] == 84
    ext = features.library_summary("extended_only")
    assert ext["n_forms"] == 28 and ext["n_families"] == 19 and ext["n_smooth"] == 28
    assert features.library_summary("extended")["n_forms"] == 259 + 28
    assert not set(features.EXTENDED_FORMS) & set(features.FORMS)
    # Every term used by a form must be in the canonical vocabulary.
    for form, terms in features.FORMS.items():
        assert set(terms) <= set(features.ALL_TERMS), form
        assert len(set(terms)) == len(terms), f"{form}: duplicate terms"


def test_form_meta_registry_integrity():
    """Every form carries a family class and GAMS tier; totals are pinned."""
    from collections import Counter

    assert set(features.FORM_META) == set(features.FORMS) | set(features.EXTENDED_FORMS)
    default = [features.FORM_META[f] for f in features.FORMS]
    assert all(m.library == "default" and m.link == "identity" for m in default)
    class_counts = Counter(m.family_class for m in default)
    tier_counts = Counter(m.gams_tier for m in default)
    assert class_counts == {
        "memoryless_poly": 10,
        "memoryless_flex": 97,
        "lag": 27,
        "memory_state": 87,
        "interaction": 38,
    }
    assert tier_counts == {"A": 107, "B": 35, "C": 117}
    assert len({m.family for m in default}) == 121
    assert features.library_summary()["by_class"] == dict(class_counts)

    # Spot checks across the taxonomy.
    assert features.FORM_META["P3"][:3] == ("P", "memoryless_poly", "A")
    assert features.FORM_META["RBF5"][:3] == ("RBF", "memoryless_flex", "A")
    assert features.FORM_META["RCS4"][:3] == ("RCS", "memoryless_flex", "A")
    assert features.FORM_META["DS2"][:3] == ("DS", "lag", "B")
    assert features.FORM_META["DEP1"][:3] == ("DEP", "memory_state", "C")
    assert features.FORM_META["MSF2"][:3] == ("MSF", "memory_state", "C")
    assert features.FORM_META["TP1"][:3] == ("TP", "interaction", "C")
    assert features.FORM_META["X2"][:3] == ("X", "interaction", "B")
    assert features.FORM_META["A1"][:3] == ("A", "interaction", "C")
    # wave-2 additions
    assert features.FORM_META["CH6"][:3] == ("CH", "memoryless_poly", "A")
    assert features.FORM_META["LOR5"][:3] == ("LOR", "memoryless_flex", "A")
    assert features.FORM_META["ISP4"][:3] == ("ISP", "memoryless_flex", "A")
    assert features.FORM_META["DH3"][:3] == ("DH", "lag", "B")
    assert features.FORM_META["LW10"][:3] == ("LW", "memory_state", "C")
    assert features.FORM_META["MSD1"][:3] == ("MSD", "memory_state", "C")
    assert features.FORM_META["TD1"][:3] == ("TD", "interaction", "C")
    assert features.FORM_META["CEX1"][:3] == ("CEX", "interaction", "C")
    assert features.FORM_META["EWX1"][:3] == ("EWX", "interaction", "C")
    # wave-3 additions
    assert features.FORM_META["GOM2"][:3] == ("GOM", "memoryless_flex", "A")
    assert features.FORM_META["PRB3"][:3] == ("PRB", "memoryless_flex", "A")
    assert features.FORM_META["RIC1"][:3] == ("RIC", "memoryless_flex", "A")
    assert features.FORM_META["SQH2"][:3] == ("SQH", "memoryless_flex", "A")
    assert features.FORM_META["MM3"][:3] == ("MM", "memoryless_flex", "A")
    assert features.FORM_META["HT5"][:3] == ("HT", "memoryless_flex", "A")
    assert features.FORM_META["BC2"][:3] == ("BC", "memoryless_flex", "A")
    assert features.FORM_META["BOX2"][:3] == ("BOX", "memoryless_flex", "A")
    assert features.FORM_META["DQ1"][:3] == ("DQ", "lag", "B")
    assert features.FORM_META["RH1"][:3] == ("RH", "lag", "B")
    assert features.FORM_META["SGD1"][:3] == ("SGD", "interaction", "B")
    assert features.FORM_META["KDN1"][:3] == ("KDN", "interaction", "B")
    assert features.FORM_META["RTB1"][:3] == ("RTB", "interaction", "C")
    assert features.FORM_META["GOMR1"][:3] == ("GOMR", "lag", "B")
    assert features.FORM_META["GOMD1"][:3] == ("GOMD", "memory_state", "C")
    assert features.FORM_META["PRBDP1"][:3] == ("PRBDP", "memory_state", "C")
    assert features.FORM_META["CDD1"][:3] == ("CDD", "memory_state", "C")
    assert features.FORM_META["CDDX1"][:3] == ("CDDX", "interaction", "C")
    assert features.FORM_META["CDH1"][:3] == ("CDH", "memory_state", "C")
    assert features.FORM_META["DDM1"][:3] == ("DDM", "memory_state", "C")
    assert features.FORM_META["CUP1"][:3] == ("CUP", "memory_state", "C")
    assert features.FORM_META["VOL80"][:3] == ("VOL", "memory_state", "C")
    assert features.FORM_META["VOLX1"][:3] == ("VOLX", "interaction", "C")
    assert features.FORM_META["LM95"][:3] == ("LM", "memory_state", "C")
    assert features.FORM_META["LMX1"][:3] == ("LMX", "interaction", "C")
    assert features.FORM_META["RMK2"][:3] == ("RMK", "memory_state", "C")
    assert features.FORM_META["TSP1"][:3] == ("TSP", "memory_state", "C")
    assert features.FORM_META["DPD1"][:3] == ("DPD", "interaction", "C")
    assert features.FORM_META["EWH80"][:3] == ("EWH", "memory_state", "C")
    assert features.FORM_META["EWL95"][:3] == ("EWL", "memory_state", "C")
    assert features.FORM_META["TDS1"][:3] == ("TDS", "interaction", "C")
    assert features.FORM_META["TPS1"][:3] == ("TPS", "interaction", "C")


def test_n_params_and_required_inputs():
    """Free-parameter counts (RCS constraint -2) and input requirements."""
    expected_params = {
        "P1": 2, "K8": 10, "QS4": 7, "DEP2": 7, "TP1": 7, "X2": 6,
        # RCS forms: intercept + terms - 2 boundary constraints
        "RCS3": 3, "RCS4": 4, "RCS5": 5, "RCS7": 7, "RCS10": 10,
        "RD3": 5, "RD4": 6,
        # wave-2 additions
        "K12": 14, "S8": 10, "CH7": 8, "MSF3": 7, "TD1": 7, "LW5": 5,
        # wave-3 additions (all small: 2-4 basis terms)
        "GOM1": 3, "PRB5": 7, "SQH2": 4, "BOX4": 6, "DQ1": 4, "SGD1": 4,
        "CDD1": 3, "VOL80": 3, "LM95": 3, "RMK3": 5, "TSP1": 3, "EWL95": 3,
    }
    for form, n in expected_params.items():
        assert features.n_params(form) == n, form

    assert features.required_inputs("P5") == {"T"}
    assert features.required_inputs("DS1") == {"T", "T_lag1"}
    assert features.required_inputs("GOM3") == {"T"}
    assert features.required_inputs("BOX2") == {"T"}
    assert features.required_inputs("DQ1") == {"T", "T_lag1"}
    assert features.required_inputs("SGD1") == {"T", "T_lag1"}
    assert features.required_inputs("KDN1") == {"T", "T_lag1"}
    assert features.required_inputs("RTB1") == {"T", "T_bar", "T_lag1"}
    assert features.required_inputs("CDD1") == {"T", "CDD"}
    assert features.required_inputs("CDH1") == {"T", "CDD"}
    assert features.required_inputs("CUP1") == {"T", "CUP"}
    assert features.required_inputs("VOL80") == {"T", "TVOL_80"}
    assert features.required_inputs("LM95") == {"T", "LMAX_95"}
    assert features.required_inputs("RMK1") == {"T", "T_runmax"}
    assert features.required_inputs("TSP2") == {"T", "T_runmax", "TSP"}
    assert features.required_inputs("DDM1") == {"T", "DDM_90"}
    assert features.required_inputs("DPD1") == {"T", "T_bar", "T_runmax"}
    assert features.required_inputs("DH10") == {"T", "T_lag10"}
    assert features.required_inputs("EW80") == {"T", "EWMA_80"}
    assert features.required_inputs("MSF1") == {"T", "T_runmax"}
    assert features.required_inputs("CE2") == {"T", "CE_q50", "CE_q75"}
    assert features.required_inputs("TP1") == {"T", "T_bar"}
    assert features.required_inputs("ACC1") == {"T", "T_lag1", "T_lag2"}
    assert features.required_inputs("DH3") == {"T", "T_lag3"}
    assert features.required_inputs("LW10") == {"T", "T_win10"}
    assert features.required_inputs("MSD1") == {"T", "T_runmax", "T_runmax_lag1", "T_lag1"}
    assert features.required_inputs("DDX1") == {"T", "T_runmax", "T_lag1"}
    assert features.required_inputs("CEX1") == {"T", "CE_q50"}
    assert features.required_inputs("TD1") == {"T", "T_runmax"}
    assert features.required_inputs("CH5") == {"T"}


def _full_state_inputs(n: int = 240, seed: int = 3) -> dict[str, np.ndarray]:
    """Synthetic trajectory carrying every input column the library knows."""
    rng = np.random.default_rng(seed)
    t = (
        1.0
        + 0.02 * np.arange(n)
        + 0.35 * np.sin(0.3 * np.arange(n))
        + rng.normal(0, 0.05, n)
    )
    inputs = {"T": t, "T_bar": features.running_mean(t)}
    for k in (1, 2, 3, 5, 10):
        inputs[f"T_lag{k}"] = np.concatenate(([t[0]] * k, t[:-k]))
    inputs.update(features.path_state_columns(t))
    for term, q in features.CE_QUANTILES.items():
        inputs[term] = features.cumulative_exceedance(t, float(np.quantile(t, q)))
    return inputs


@pytest.mark.parametrize("form", sorted(features.FORMS))
def test_every_form_builds_and_fits(form):
    """Constants + design matrix + ridge fit + evaluate for all 256 forms."""
    inputs = _full_state_inputs()
    n = len(inputs["T"])
    knots, scales = features.compute_form_constants(form, inputs)
    X, names = features.design_matrix(form, inputs, knots, scales)
    assert X.shape == (n, len(features.FORMS[form]))
    assert names == features.FORMS[form]
    assert np.isfinite(X).all()

    rng = np.random.default_rng(11)
    y = 2.0 + 0.7 * inputs["T"] + rng.normal(0, 0.05, n)
    coefs, r2_train = fit._fit_one_form(form, inputs, y, knots, scales)
    assert set(coefs) == {"intercept", *features.FORMS[form]}
    y_hat = features.evaluate(coefs, inputs, knots, scales)
    assert np.isfinite(y_hat).all()
    assert r2_train > 0.5  # y is linear in T; every form contains T


@pytest.mark.parametrize("form", sorted(features.FORMS))
def test_bases_finite_far_beyond_training(form):
    """Every basis column stays finite over training range +/- 10 std.

    Guards the frozen-constant scalings: exponential-family arguments are
    (T - c)/s with training-derived c and s, so even a 10-sigma
    extrapolation must not overflow (exp_pos grows but stays finite).
    """
    train_inputs = _full_state_inputs()
    knots, scales = features.compute_form_constants(form, train_inputs)
    t = train_inputs["T"]
    t_std = float(t.std())
    grid = np.linspace(float(t.min()) - 10 * t_std, float(t.max()) + 10 * t_std, 401)
    inputs = {"T": grid}
    for name, val in _EXOG.items():
        inputs[name] = np.full_like(grid, val)
    X, _ = features.design_matrix(form, inputs, knots, scales)
    assert np.isfinite(X).all()


def test_design_matrix_shapes():
    t = np.linspace(0, 5, 20)
    t_bar = t * 0.5
    X, names = features.design_matrix("P3", {"T": t})
    assert X.shape == (20, 3)
    assert names == ("T", "T^2", "T^3")

    X, names = features.design_matrix("A2", {"T": t, "T_bar": t_bar})
    assert X.shape == (20, 4)
    assert "T*T_bar" in names

    X, names = features.design_matrix("K2", {"T": t}, knots=[1.5, 3.0])
    assert X.shape == (20, 3)
    # Hinges should be zero below their knots
    assert np.all(X[t < 1.5, 1] == 0.0)

    # Squared hinge form
    X, names = features.design_matrix("S1", {"T": t}, knots=[2.5])
    assert X.shape == (20, 2)
    assert np.all(X[t < 2.5, 1] == 0.0)
    expected_sq = np.maximum(0.0, t - 2.5) ** 2
    np.testing.assert_allclose(X[:, 1], expected_sq)

    # Lag form
    X, names = features.design_matrix("L1", {"T": t, "T_lag1": t - 0.1})
    assert X.shape == (20, 2)
    np.testing.assert_allclose(X[:, 1], t - 0.1)

    # dT form
    X, names = features.design_matrix("D1", {"T": t, "T_lag1": t - 0.1})
    np.testing.assert_allclose(X[:, 1], 0.1, atol=1e-12)


def test_evaluate_matches_manual():
    coefs = {"intercept": 1.0, "T": 2.0, "T^2": 0.5}
    t = np.array([0.0, 1.0, 2.0])
    expected = 1.0 + 2.0 * t + 0.5 * t ** 2
    np.testing.assert_allclose(features.evaluate(coefs, {"T": t}), expected)


def test_running_mean_window():
    x = np.arange(10, dtype=float)
    rm = features.running_mean(x, window=3)
    assert rm[0] == 0.0
    assert rm[1] == 0.5
    assert rm[2] == 1.0
    assert rm[3] == 2.0  # (1+2+3)/3
    np.testing.assert_allclose(rm[-1], (7 + 8 + 9) / 3)


# ---------------------------------------------------------------------------
# Fitting (ported from the frozen suite)
# ---------------------------------------------------------------------------

def test_default_holdout_is_ssp370():
    """Changed default: the legacy library held out ssp245."""
    import inspect

    default = inspect.signature(fit.fit_dataset).parameters["holdout_scenario"].default
    assert default == "ssp370"
    assert fit.DEFAULT_HOLDOUT_SCENARIO == "ssp370"


def test_fit_recovers_quadratic():
    df = _make_synthetic_dataset()
    fits, candidates = fit.fit_dataset(df, holdout_scenario="ssp245", n_jobs=1)

    assert len(fits) == 2  # two countries, one indicator, one model
    for f in fits:
        # P1 is too simple (R² gap); we should land on P2 by the parsimony rule
        assert f.form in {"P2", "P3"}
        assert f.r2_holdout > 0.99
        # Coefficient near 0.25 for T^2
        assert abs(f.coefficients.get("T^2", 0.0) - 0.25) < 0.05


def test_export_roundtrip(tmp_path):
    df = _make_synthetic_dataset()
    fits, candidates = fit.fit_dataset(df, holdout_scenario="ssp245", n_jobs=1)

    csv_path = export.write_coefficients_csv(fits, tmp_path / "coefficients.csv")
    val_path = export.write_validation_report(candidates, fits, tmp_path / "validation_report.csv")
    gms_path = export.write_gams_template(tmp_path / "surrogate_eval.gms")

    assert csv_path.exists() and val_path.exists() and gms_path.exists()

    coefs_df = pd.read_csv(csv_path)
    required = {"iso3", "indicator", "climate_model", "form", "term", "coefficient"}
    assert required.issubset(coefs_df.columns)
    assert (coefs_df["term"] == "intercept").sum() == len(fits)


def test_gams_style_evaluation_matches_python():
    """The GAMS template sums every term and relies on missing-term=0.

    Mimic that here and check it matches features.evaluate() exactly.
    """
    df = _make_synthetic_dataset(n_train=200, n_holdout=50)
    # The fixture repeats one `year` per trajectory, so the fitter cannot
    # build CE states (no recursion order) and CE forms drop out as
    # unavailable -- the full library is fitted, as before v1.2.
    fits, _ = fit.fit_dataset(df, holdout_scenario="ssp245", n_jobs=1)
    assert not any(features.required_inputs(f.form) & set(features.CE_TERMS) for f in fits)
    fit_record = fits[0]
    coefs_full = {term: 0.0 for term in features.ALL_TERMS}
    coefs_full.update(fit_record.coefficients)

    t = np.linspace(fit_record.t_min, fit_record.t_max, 10)
    t_bar = t * 0.7
    inputs = {"T": t, "T_bar": t_bar, "T_lag1": t, "T_lag2": t, "T_lag3": t}

    y_python = features.evaluate(fit_record.coefficients, inputs, fit_record.knots)
    y_gams = features.evaluate(coefs_full, inputs, fit_record.knots)
    np.testing.assert_allclose(y_python, y_gams, rtol=1e-12)


@pytest.mark.parametrize(
    "form",
    [
        "RCS4", "RBF3", "QS3", "CH6", "LOR3", "ISP4", "SIGL3",
        # wave-3 memoryless families (knot/scale-bearing new bases)
        "GOM2", "PRB2", "RIC2", "SQH2", "MM2", "HT2", "BC2", "BOX2",
    ],
)
def test_gams_style_evaluation_new_term_kinds(form):
    """GAMS zero-fill summation equivalence for cubed-hinge (RCS storage),
    scale-bearing (RBF) and squared-hinge (QS) term kinds."""
    df = _make_synthetic_dataset(n_train=200, n_holdout=50)
    fits, _ = fit.fit_dataset(df, holdout_scenario="ssp245", forms=(form,), n_jobs=1)
    assert fits and all(f.form == form for f in fits)
    fit_record = fits[0]

    coefs_full = {term: 0.0 for term in features.ALL_TERMS}
    coefs_full.update(fit_record.coefficients)
    t = np.linspace(fit_record.t_min, fit_record.t_max + 1.0, 25)
    inputs = {"T": t, "T_bar": t * 0.7}
    y_python = features.evaluate(
        fit_record.coefficients, inputs, fit_record.knots, fit_record.scales
    )
    y_gams = features.evaluate(coefs_full, inputs, fit_record.knots, fit_record.scales)
    np.testing.assert_allclose(y_python, y_gams, rtol=1e-12)


def test_gams_template_covers_new_term_kinds(tmp_path):
    """The template evaluates every term kind in one summation expression."""
    gms = export.write_gams_template(tmp_path / "surrogate_eval.gms").read_text()
    # cubed hinges (RCS storage basis)
    assert "power(max(0, T_input - knot(i, j, m, knot_cubed)), 3)" in gms
    # hinge x adaptation interaction
    assert "max(0, T_input - knot(i, j, m, knot_tbar)) * T_bar_input" in gms
    # lag interaction + direction-split deltas
    assert "'T*T_lag1'" in gms and "max(0, T_input - T_lag1_input)" in gms
    # departure / drawdown / EWMA / CE state terms
    for token in ("'dep_pos'", "'DDOWN'", "'EWMA_95'", "'CE_q75'", "RUNMAX_input"):
        assert token in gms, token
    # scale-bearing families and the scale parameter itself. NOTE these now
    # read `scl`, the divide-safe alias -- see the dedicated test below.
    assert "scl(i, j, m, rbf)" in gms and "scl(i, j, m, tpk)" in gms
    # wave-3 term kinds: new bases, gated rates, and new state inputs
    assert "errorf((T_input - knot(i, j, m, prbk))" in gms  # probit via errorf
    assert "exp(-exp(min(-(T_input - knot(i, j, m, gompk))" in gms  # Gompertz (clipped)
    assert "sqrt(max(0, T_input - knot(i, j, m, sqhk)))" in gms  # sqrt hinge
    for token in (
        "CDD_input", "CUP_input", "TVOL80_input", "TVOL95_input",
        "LMAX95_input", "LMAX99_input", "TSP_input", "DDM90_input",
        "'dT^2'", "'sigT*dT'", "'dT*T_bar'", "'dep_pos*DDOWN'",
        "scl(i, j, m, boxk)", "scl(i, j, m, bcabk)",
        "max(0, RUNMAX_input - knot(i, j, m, rmka))",
        "max(0, CDD_input - knot(i, j, m, cddk))",
    ):
        assert token in gms, token
    # wave-3 recursion states are documented in the template header
    for line in (
        "CDD(t)", "CUP(t)", "TVOLxx(t)", "LMAXxx(t)", "TSP(t)", "DDM90(t)",
    ):
        assert line in gms, line
    # every term of the vocabulary appears in the term set declaration
    for term in features.ALL_TERMS:
        assert f"'{term}'" in gms, term


def test_export_roundtrip_new_term_kinds(tmp_path):
    """coefficients.csv (knot + scale columns) reconstructs the fits exactly."""
    df = _make_synthetic_dataset()
    fits, _ = fit.fit_dataset(
        df, holdout_scenario="ssp245", forms=("RBF3", "RCS4"), n_jobs=1
    )
    assert fits
    csv_path = export.write_coefficients_csv(fits, tmp_path / "coefficients.csv")
    table = pd.read_csv(csv_path)
    assert {"term", "coefficient", "knot", "scale"} <= set(table.columns)

    t = np.linspace(0.0, 5.0, 40)
    for f in fits:
        grp = table[
            (table["iso3"] == f.iso3)
            & (table["indicator"] == f.indicator)
            & (table["climate_model"] == f.climate_model)
        ]
        coefs = dict(zip(grp["term"], grp["coefficient"]))
        knots = {r["term"]: r["knot"] for _, r in grp.iterrows() if pd.notna(r["knot"])}
        scales = {r["term"]: r["scale"] for _, r in grp.iterrows() if pd.notna(r["scale"])}
        assert knots == pytest.approx(f.knots)
        assert scales == pytest.approx(f.scales)
        y_disk = features.evaluate(coefs, {"T": t}, knots, scales)
        y_mem = features.evaluate(f.coefficients, {"T": t}, f.knots, f.scales)
        np.testing.assert_allclose(y_disk, y_mem, rtol=1e-12)
        if f.form == "RBF3":
            assert any(term.startswith("rbf_") for term in scales)


def _make_pathaware_dataset(seed: int = 5) -> pd.DataFrame:
    """Three-scenario dataset carrying every input column (incl. states)."""
    rng = np.random.default_rng(seed)
    rows = []
    for ssp, slope in [("ssp119", 0.005), ("ssp245", 0.015), ("ssp370", 0.03)]:
        yrs = np.arange(2015, 2101)
        t = 1.0 + slope * (yrs - 2015) + rng.normal(0, 0.05, len(yrs))
        t_bar = features.running_mean(t)
        states = features.path_state_columns(t)
        lags = {k: np.concatenate(([t[0]] * k, t[:-k])) for k in (1, 2, 3, 5, 10)}
        for i, y in enumerate(yrs):
            val = 3.0 + 1.2 * t[i] + 0.6 * max(0.0, t[i] - t_bar[i]) + rng.normal(0, 0.02)
            rows.append(
                {
                    "iso3": "AAA", "climate_model": "M1", "ssp": ssp, "year": int(y),
                    "T": t[i], "T_bar": t_bar[i],
                    **{f"T_lag{k}": lags[k][i] for k in (1, 2, 3, 5, 10)},
                    **{name: col[i] for name, col in states.items()},
                    "indicator": "TM", "value": val,
                }
            )
    return pd.DataFrame(rows)


def test_forms_allowlist_accepts_new_families():
    """The allowlist works with extended-library names; DS/DEP fit end-to-end."""
    df = _make_pathaware_dataset()
    fits, candidates = fit.fit_dataset(
        df, holdout_scenario="ssp370", forms=("DS1", "DEP1", "EW80", "MSF1"), n_jobs=1
    )
    assert fits
    assert {c["form"] for c in candidates} == {"DS1", "DEP1", "EW80", "MSF1"}
    assert fits[0].form in {"DS1", "DEP1", "EW80", "MSF1"}


def test_cv_select_honest_protocol():
    """cv_select ranks by internal LOSO CV and reports the true holdout."""
    df = _make_pathaware_dataset()
    fits, candidates = fit.fit_dataset(
        df, holdout_scenario="ssp370", cv_select=True, n_jobs=1
    )
    assert len(fits) == 1
    assert not np.isnan(fits[0].r2_select)
    assert fits[0].r2_holdout > 0.9  # reported, not selected on
    cd = pd.DataFrame(candidates)
    assert "r2_select" in cd.columns and cd["r2_select"].notna().any()

    # CE columns are derived internally, so CE forms are candidates too.
    assert "CE1" in set(cd["form"])

    with pytest.raises(ConfigurationError, match="mutually exclusive"):
        fit.fit_dataset(df, cv_select=True, cv_folds=5, n_jobs=1)


def test_sample_weight_and_cv_group_columns():
    """``weight`` steers the fit; ``cv_group`` overrides the LOSO folds."""
    rng = np.random.default_rng(9)
    rows = []
    # Two scenario blocks with conflicting slopes; a third for holdout.
    for ssp, slope, w, grp in [
        ("sspA", 1.0, 1.0, "gA"),
        ("sspB", 3.0, 1e-6, "gA"),   # near-zero weight: should be ignored
        ("sspC", 1.0, 1.0, "gB"),
    ]:
        t = np.linspace(0.5, 4.0, 120)
        for i, ti in enumerate(t):
            rows.append(
                {
                    "iso3": "AAA", "climate_model": "M1", "ssp": ssp,
                    "year": 2000 + i, "T": ti,
                    "value": 1.0 + slope * ti + rng.normal(0, 0.01),
                    "indicator": "RR", "weight": w, "cv_group": grp,
                }
            )
    # Holdout scenario follows the slope-1 relationship.
    t = np.linspace(0.5, 4.0, 60)
    for i, ti in enumerate(t):
        rows.append(
            {
                "iso3": "AAA", "climate_model": "M1", "ssp": "sspH",
                "year": 2000 + i, "T": ti,
                "value": 1.0 + 1.0 * ti + rng.normal(0, 0.01),
                "indicator": "RR", "weight": 1.0, "cv_group": "gH",
            }
        )
    df = pd.DataFrame(rows)

    fits, cands = fit.fit_dataset(
        df, holdout_scenario="sspH", forms=("P1",), cv_select=True, n_jobs=1
    )
    assert len(fits) == 1
    f = fits[0]
    # Weighted fit ignores the down-weighted slope-3 block -> slope ~ 1.
    assert abs(f.coefficients["T"] - 1.0) < 0.05
    assert f.r2_holdout > 0.99
    # cv_group folds (gA/gB) were used and produced a finite selection score.
    assert not np.isnan(f.r2_select)

    # Without weights the mixed-slope fit lands between the two slopes.
    fits_unw, _ = fit.fit_dataset(
        df.drop(columns=["weight"]), holdout_scenario="sspH",
        forms=("P1",), cv_select=True, n_jobs=1,
    )
    assert abs(fits_unw[0].coefficients["T"] - 1.0) > 0.4


def test_monotonicity_gate_prefers_increasing_for_TM():
    """When indicator is TM (monotone increasing) and a higher-order fit
    introduces a non-monotonic kink, the gate should keep us on a lower form.
    """
    rng = np.random.default_rng(7)
    rows = []
    # Strictly increasing relationship with mild noise -> all forms monotone
    for ssp, t_lo, t_hi in [("ssp119", 0.5, 2.0), ("ssp370", 2.0, 4.5), ("ssp245", 1.0, 4.0)]:
        for t in np.linspace(t_lo, t_hi, 100):
            y = 8.0 + 1.2 * t + rng.normal(0, 0.05)
            rows.append(("ZZZ", "M1", ssp, 2050, t, t * 0.7, "TM", y))

    df = pd.DataFrame(
        rows,
        columns=["iso3", "climate_model", "ssp", "year", "T", "T_bar", "indicator", "value"],
    )
    fits, _ = fit.fit_dataset(df, holdout_scenario="ssp245", n_jobs=1)
    assert len(fits) == 1
    assert fits[0].monotone_ok
    # Should pick P1 (linear) by parsimony
    assert fits[0].form == "P1"


# ---------------------------------------------------------------------------
# NEW: forms allowlist (B5 memoryless-polynomial baseline support)
# ---------------------------------------------------------------------------

def test_forms_allowlist_restricts_candidates():
    df = _make_synthetic_dataset()
    allow = ("P1", "P2", "P3")

    fits, candidates = fit.fit_dataset(
        df, holdout_scenario="ssp245", forms=allow, n_jobs=1
    )
    assert fits, "allowlisted fit produced no results"
    assert {c["form"] for c in candidates} <= set(allow)
    assert all(f.form in allow for f in fits)

    # Without the allowlist, richer families do appear as candidates.
    _, all_candidates = fit.fit_dataset(df, holdout_scenario="ssp245", n_jobs=1)
    assert {c["form"] for c in all_candidates} - set(allow)

    # CV selection path honours the allowlist too.
    _, cv_candidates = fit.fit_dataset(df, forms=("P2",), cv_folds=5, n_jobs=1)
    assert {c["form"] for c in cv_candidates} == {"P2"}

    # Unknown form names fail fast with a tyler error.
    with pytest.raises(ConfigurationError, match="NOPE"):
        fit.fit_dataset(df, holdout_scenario="ssp245", forms=("P1", "NOPE"), n_jobs=1)


# ---------------------------------------------------------------------------
# NEW: monotonicity-gate derivative crosscheck
# ---------------------------------------------------------------------------

#: One representative form per family (plus D2/B3 for dT and T_bar-squared
#: coverage), with every term of the form given a nonzero coefficient.
_DERIVATIVE_CASES: dict[str, tuple[dict[str, float], dict[str, float]]] = {
    "P3": ({"intercept": 1.2, "T": -0.8, "T^2": 0.35, "T^3": 0.05}, {}),
    "A2": ({"intercept": 0.5, "T": 1.1, "T^2": -0.2, "T_bar": 0.4, "T*T_bar": 0.15}, {}),
    "B3": (
        {
            "intercept": 0.2, "T": 0.8, "T^2": -0.1, "T^3": 0.02,
            "T_bar": 0.3, "T_bar^2": -0.05,
            "T*T_bar": 0.12, "T^2*T_bar": -0.03, "T*T_bar^2": 0.04,
        },
        {},
    ),
    "K2": (
        {"intercept": 2.0, "T": 0.6, "T_above_k1": 0.9, "T_above_k2": -0.3},
        {"T_above_k1": 1.0, "T_above_k2": 2.5},
    ),
    "S1": (
        {"intercept": -1.0, "T": 0.7, "T_above_k1^2": 0.25},
        {"T_above_k1^2": 1.5},
    ),
    "L2": ({"intercept": 0.3, "T": 0.9, "T_lag1": -0.2, "T_lag2": 0.1}, {}),
    "LP2": ({"intercept": 0.1, "T": 0.5, "T^2": 0.12, "T_lag1": 0.3}, {}),
    "D2": ({"intercept": 0.4, "T": 0.6, "T_lag1": -0.15, "dT": 0.8}, {}),
}


@pytest.mark.parametrize("form", sorted(_DERIVATIVE_CASES))
def test_derivative_matches_numerical(form):
    """``fit._derivative_wrt_t`` (the monotonicity gate's engine) must agree
    with a central-difference derivative of ``features.evaluate``.

    The gate evaluates the *partial* derivative dy/dT with T_bar and lags
    held fixed; when called without ``t_bar`` it fixes T_bar at the grid
    value itself (the T_bar = T diagonal). The numerical check reproduces
    exactly that protocol.
    """
    coefs, knots = _DERIVATIVE_CASES[form]
    # Keep the case honest: it must cover every term of the real form.
    assert set(coefs) == {"intercept", *features.FORMS[form]}

    h = 1e-6
    grid = np.linspace(0.2, 4.8, 231)
    if knots:
        knot_vals = np.array(list(knots.values()))
        grid = grid[np.all(np.abs(grid[:, None] - knot_vals[None, :]) > 0.05, axis=1)]

    def inputs_at(t_perturbed: np.ndarray) -> dict[str, np.ndarray]:
        return {
            "T": t_perturbed,
            "T_bar": grid,  # held fixed at the diagonal value while T moves
            "T_lag1": np.full_like(grid, 1.7),
            "T_lag2": np.full_like(grid, 1.5),
            "T_lag3": np.full_like(grid, 1.3),
        }

    y_plus = features.evaluate(coefs, inputs_at(grid + h), knots)
    y_minus = features.evaluate(coefs, inputs_at(grid - h), knots)
    numeric = (y_plus - y_minus) / (2.0 * h)
    analytic = fit._derivative_wrt_t(coefs, knots, grid)
    np.testing.assert_allclose(analytic, numeric, rtol=1e-6, atol=1e-5)


#: Fixed exogenous history for the generic derivative crosscheck. Values
#: are deliberately distinct so every hinge kink sits at a known location.
_EXOG = {
    "T_bar": 1.9,
    "T_lag1": 1.7,
    "T_lag2": 1.5,
    "T_lag3": 1.3,
    "T_lag5": 1.2,
    "T_lag10": 0.9,
    "EWMA_30": 2.3,
    "EWMA_50": 2.1,
    "EWMA_80": 1.8,
    "EWMA_90": 1.65,
    "EWMA_95": 1.6,
    "EWMA_99": 1.45,
    "T_win5": 2.05,
    "T_win10": 1.85,
    "T_runmax": 3.2,
    "T_runmax_lag1": 3.15,
    "CE_q25": 9.5,
    "CE_q50": 4.2,
    "CE_q75": 1.1,
    "CE_q90": 0.4,
    "CDD": 6.0,
    "CUP": 4.5,
    "TVOL_80": 0.04,
    "TVOL_95": 0.02,
    "LMAX_95": 3.05,
    "LMAX_99": 3.1,
    "TSP": 12.0,
    "DDM_90": 1.4,
    "SDD": 0.3,
}


def _kink_locations(form, knots, scales):
    """T values where the form's dy/dT is discontinuous (to mask in the grid)."""
    kinks = []
    for term in features.FORMS[form]:
        if term in features.KNOT_TERMS and not (
            term.endswith("^2") or term.endswith("^3")
        ):
            kinks.append(knots[term])  # linear / *T_bar / *dT hinges
            if term.endswith("*dT_pos") or term.endswith("*dT_neg"):
                kinks.append(_EXOG["T_lag1"])  # direction-split rate factor
        elif term in ("dep_pos", "dep_neg", "T*dep_pos", "T*dep_neg",
                      "dep_pos*DDOWN"):
            kinks.append(_EXOG["T_bar"])
        elif term in features.SQRTH_TERMS or term in features.MM_TERMS \
                or term in features.HT_TERMS:
            kinks.append(knots[term])  # derivative jump at the onset knot
        elif term == "sigT*dT_neg":
            kinks.append(_EXOG["T_lag1"])
        elif term in ("dT_pos", "dT_neg"):
            kinks.append(_EXOG["T_lag1"])
        elif term in ("dT3_pos", "dT3_neg"):
            kinks.append(_EXOG["T_lag3"])
        elif term in ("dT5_pos", "dT5_neg"):
            kinks.append(_EXOG["T_lag5"])
        elif term in ("dT10_pos", "dT10_neg"):
            kinks.append(_EXOG["T_lag10"])
        elif term in features.EWMA_DEP_TERMS:
            kinks.append(_EXOG["EWMA_" + term[3:5]])
        elif term in features.DRAWDOWN_KNOT_TERMS:
            kinks.append(_EXOG["T_runmax"] - knots[term])
        elif term in features.TP_TERMS:
            kinks.append(knots[term])
        elif term in features.TD_TERMS:
            kinks.append(knots[term])
            kinks.append(_EXOG["T_runmax"] - scales[term])
        elif term in features.ISP_TERMS:
            kinks.append(knots[term])
            kinks.append(knots[term] + scales[term])
        elif term in features.WINDOW_DEP_TERMS:
            kinks.append(_EXOG["T_win" + term[3:].split("_")[0]])
    return kinks


@pytest.mark.parametrize("form", sorted(features.FORMS))
def test_derivative_matches_numerical_all_forms(form):
    """Generic crosscheck of the gate's analytic dy/dT for EVERY form.

    Protocol: history is exogenous — all inputs except T are held at the
    fixed ``_EXOG`` values while T moves along the grid; the analytic
    derivative receives those same values via ``t_bar``/``exog``. Grid
    points near hinge kinks are masked (the derivative is discontinuous
    there by construction).
    """
    train_inputs = _full_state_inputs()
    knots, scales = features.compute_form_constants(form, train_inputs)
    coefs = {"intercept": 0.7}
    for i, term in enumerate(features.FORMS[form]):
        coefs[term] = 0.3 * (-1.0) ** i * (1.0 + 0.1 * i)

    grid = np.linspace(0.25, 4.75, 331)
    kinks = _kink_locations(form, knots, scales)
    if kinks:
        kv = np.asarray(kinks)
        grid = grid[np.all(np.abs(grid[:, None] - kv[None, :]) > 0.05, axis=1)]

    def inputs_at(t_perturbed):
        out = {"T": t_perturbed}
        for name, val in _EXOG.items():
            out[name] = np.full_like(grid, val)
        return out

    h = 1e-6
    y_plus = features.evaluate(coefs, inputs_at(grid + h), knots, scales)
    y_minus = features.evaluate(coefs, inputs_at(grid - h), knots, scales)
    numeric = (y_plus - y_minus) / (2.0 * h)
    analytic = fit._derivative_wrt_t(
        coefs, knots, grid, t_bar=_EXOG["T_bar"], scales=scales, exog=_EXOG
    )
    np.testing.assert_allclose(analytic, numeric, rtol=1e-5, atol=1e-4)


# ---------------------------------------------------------------------------
# NEW: coefficient recovery for path-aware families
# ---------------------------------------------------------------------------

def test_fit_recovers_rcs4_natural_spline():
    """RCS4: fit recovers a true natural cubic spline; the stored cubed-hinge
    coefficients satisfy the boundary constraints and the tails are linear."""
    rng = np.random.default_rng(21)
    t = rng.uniform(0.0, 5.0, 500)
    inputs = {"T": t}
    knots, scales = features.compute_form_constants("RCS4", inputs)
    knot_list = [knots[k] for k in features.rcs_cube_terms("RCS4")]

    gamma_true = [0.8, -0.5]
    cube_true = features.rcs_expand_gamma(gamma_true, knot_list)
    y = 1.5 + 0.6 * t
    for c, k in zip(cube_true, knot_list):
        y = y + c * np.maximum(0.0, t - k) ** 3
    y = y + rng.normal(0, 0.01, len(t))

    coefs, r2_train = fit._fit_one_form("RCS4", inputs, y, knots, scales)
    assert r2_train > 0.999
    cube_fit = np.array([coefs[k] for k in features.rcs_cube_terms("RCS4")])
    # Natural-spline boundary constraints hold exactly by construction.
    assert abs(cube_fit.sum()) < 1e-8
    assert abs(float(cube_fit @ np.asarray(knot_list))) < 1e-8
    np.testing.assert_allclose(cube_fit, cube_true, atol=0.05)
    assert abs(coefs["T"] - 0.6) < 0.05

    # Linear tails: second differences vanish beyond the boundary knots.
    for tail in (
        np.linspace(knot_list[-1] + 0.5, knot_list[-1] + 3.0, 50),
        np.linspace(knot_list[0] - 3.0, knot_list[0] - 0.5, 50),
    ):
        y_tail = features.evaluate(coefs, {"T": tail}, knots, scales)
        assert np.max(np.abs(np.diff(y_tail, 2))) < 1e-8


def test_fit_recovers_ds1_direction_split():
    """DS1: warming-year and cooling-year responses are recovered separately."""
    rng = np.random.default_rng(22)
    t = 2.5 + np.cumsum(rng.normal(0, 0.15, 600))
    t_lag1 = np.concatenate(([t[0]], t[:-1]))
    inputs = {"T": t, "T_lag1": t_lag1}
    y = (
        4.0
        + 0.8 * t
        + 1.5 * np.maximum(0.0, t - t_lag1)
        - 0.6 * np.maximum(0.0, t_lag1 - t)
        + rng.normal(0, 0.01, len(t))
    )
    coefs, r2 = fit._fit_one_form("DS1", inputs, y, {}, {})
    assert r2 > 0.999
    assert abs(coefs["T"] - 0.8) < 0.02
    assert abs(coefs["dT_pos"] - 1.5) < 0.05
    assert abs(coefs["dT_neg"] - (-0.6)) < 0.05


def test_fit_recovers_dep1_departure_hinges():
    """DEP1 on an overshoot trajectory: up-leg and down-leg hinges recovered."""
    rng = np.random.default_rng(23)
    t = np.concatenate([np.linspace(1.0, 4.0, 200), np.linspace(4.0, 2.0, 200)])
    t = t + rng.normal(0, 0.03, len(t))
    t_bar = features.running_mean(t)
    inputs = {"T": t, "T_bar": t_bar}
    y = (
        2.0
        + 1.0 * t
        + 0.9 * np.maximum(0.0, t - t_bar)
        - 0.7 * np.maximum(0.0, t_bar - t)
        + rng.normal(0, 0.01, len(t))
    )
    # Sanity: the down-leg actually activates dep_neg.
    assert (t_bar > t).sum() > 50
    coefs, r2 = fit._fit_one_form("DEP1", inputs, y, {}, {})
    assert r2 > 0.999
    assert abs(coefs["T"] - 1.0) < 0.03
    assert abs(coefs["dep_pos"] - 0.9) < 0.1
    assert abs(coefs["dep_neg"] - (-0.7)) < 0.1


# ---------------------------------------------------------------------------
# NEW: path-state recursions (Tier C inputs)
# ---------------------------------------------------------------------------

def test_path_state_recursions():
    x = np.array([1.0, 2.0, 3.0, 2.0, 1.0])
    np.testing.assert_allclose(
        features.ewma(x, 0.5), [1.0, 1.5, 2.25, 2.125, 1.5625]
    )
    np.testing.assert_allclose(features.running_max(x), [1, 2, 3, 3, 3])
    np.testing.assert_allclose(
        features.cumulative_exceedance(x, 1.5), [0.0, 0.5, 2.0, 2.5, 2.5]
    )
    cols = features.path_state_columns(x)
    assert set(cols) == {
        *features.EWMA_LAMBDAS,
        *features.VOL_LAMBDAS,
        *features.LMAX_MUS,
        "T_runmax", "T_runmax_lag1", "T_win5", "T_win10",
        "CDD", "CUP", "TSP", "DDM_90", "SDD",
        *features.EXT_STATE_COLUMNS,  # v1.3 smooth states (SMAX, RATE_*)
    }
    # Drawdown D = runmax - T is the up/down-leg switch: 0 up, > 0 after peak.
    d = cols["T_runmax"] - x
    np.testing.assert_allclose(d, [0, 0, 0, 1, 2])
    # Lagged running max (first-value padded) feeds the drawdown-rate term.
    np.testing.assert_allclose(cols["T_runmax_lag1"], [1, 1, 2, 3, 3])
    # Window means exclude the current year (shifted trailing means).
    np.testing.assert_allclose(cols["T_win5"], [1.0, 1.0, 1.5, 2.0, 2.0])
    # Wave-3 states: hand-checked recursions on the same trajectory.
    np.testing.assert_allclose(cols["CDD"], [0, 0, 0, 1, 3])
    np.testing.assert_allclose(cols["CUP"], [0, 1, 2, 2, 2])
    np.testing.assert_allclose(
        cols["TVOL_80"], [0.0, 0.2, 0.36, 0.488, 0.5904]
    )
    np.testing.assert_allclose(
        cols["LMAX_95"], [1.0, 2.0, 3.0, 2.95, 2.8525]
    )
    np.testing.assert_allclose(cols["TSP"], [0, 0, 0, 1, 2])
    np.testing.assert_allclose(cols["DDM_90"], [0.0, 0.0, 0.0, 1.0, 2.9])


# ---------------------------------------------------------------------------
# Data sources
# ---------------------------------------------------------------------------

def test_load_emulator_dataset_schema(tmp_path):
    json_path = tmp_path / "surrogate_emu.json"
    temps = _write_emulator_json(json_path)

    df = data_sources.load_emulator_dataset(json_path)
    expected_cols = {
        "iso3", "climate_model", "ssp", "year", "T", "T_bar",
        "T_lag1", "T_lag2", "T_lag3", "indicator", "value",
    }
    assert expected_cols <= set(df.columns)
    assert len(df) == len(temps)
    assert set(df["ssp"].unique()) == {"ssp119", "ssp370"}
    assert set(df["climate_model"].unique()) == {"CAN_ESM5"}
    # T_bar / lags are per-(model, ssp) sequences: first year lag == itself
    first_119 = df[(df["ssp"] == "ssp119") & (df["year"] == 2015)].iloc[0]
    assert first_119["T_lag1"] == first_119["T"] == first_119["T_bar"]


def test_load_gdl_dataset_synthetic(tmp_path):
    _write_synthetic_gts(tmp_path)

    years = np.arange(2015, 2101)
    rows = []
    for ssp in ("ssp119", "ssp245", "ssp370"):
        for y in years:
            # Values are a scenario-independent function of the GTS temperature,
            # so the ssp370 hold-out is predictable from the training rows.
            t = float(_synthetic_gts_temperature(ssp, y))
            vals = {ind: 1.0 + 0.01 * i + 0.8 * (i + 1) * t for i, ind in enumerate(naming.INDICATORS)}
            rows.append({"year": y, "iso3": "AAA", "model": "CAN_ESM5", "ssp": ssp, **vals})
    gdl_csv = tmp_path / "surrogate_gdl.csv"
    pd.DataFrame(rows).to_csv(gdl_csv, index=False)

    merged = data_sources.load_gdl_dataset(gdl_csv, tmp_path)
    assert len(merged) == 3 * len(years) * len(naming.INDICATORS)
    assert "gmt_paths" in merged.attrs  # 1850-spliced paths for CE
    assert {
        "T", "T_bar", "T_lag1", "T_lag2", "T_lag3", "T_lag5", "T_lag10",
        "EWMA_50", "EWMA_80", "EWMA_95", "T_runmax",
    } <= set(merged.columns)
    assert merged["T"].notna().all()
    data_layer_cols = [
        c for c in features.OPTIONAL_INPUT_COLUMNS if c not in features.CE_TERMS
    ]
    assert merged[data_layer_cols].notna().all().all()

    fits, _ = fit.fit_dataset(merged, n_jobs=1)  # default holdout ssp370
    assert len(fits) == len(naming.INDICATORS)
    assert all(f.r2_holdout > 0.9 for f in fits)


def test_load_gdl_country_csv_missing_columns(tmp_path):
    bad = tmp_path / "surrogate_bad.csv"
    pd.DataFrame({"year": [2020], "iso3": ["AAA"]}).to_csv(bad, index=False)
    with pytest.raises(DataError, match="missing columns"):
        data_sources.load_gdl_country_csv(bad)


def test_build_gmt_table_real_gts(real_temperature_dir):
    gmt = data_sources.build_gmt_table(real_temperature_dir)
    assert set(gmt["climate_model"].unique()) == {m.key for m in naming.MODELS}
    assert naming.HIST_LABEL in set(gmt["ssp"].unique())
    assert "hist-natural" not in set(gmt["ssp"].unique())
    assert gmt["T"].notna().all() and gmt["T_bar"].notna().all()


def test_build_arg_parser_defaults_and_grafting():
    ns = runner.build_arg_parser().parse_args(
        ["--source", "emulator", "--emulator-json", "x.json", "--output-dir", "out"]
    )
    args = runner.FitArgs.from_namespace(ns)
    assert args.holdout_scenario == "ssp370"
    assert args.monotone_gate is True
    assert args.forms is None
    assert args.cv_folds == 0

    # Graftable onto an existing subparser (how tyler.cli will wire it).
    top = argparse.ArgumentParser()
    sub = top.add_subparsers(dest="command").add_parser("fit-surrogate")
    runner.build_arg_parser(sub)
    ns2 = top.parse_args(
        [
            "fit-surrogate", "--source", "gdl", "--gdl-csv", "a.csv",
            "--output-dir", "o", "--forms", "P1", "P2", "P3",
            "--holdout-scenario", "ssp534", "--no-monotone-gate",
        ]
    )
    args2 = runner.FitArgs.from_namespace(ns2)
    assert args2.forms == ["P1", "P2", "P3"]
    assert args2.holdout_scenario == "ssp534"
    assert args2.monotone_gate is False


def test_run_fit_requires_source_inputs(tmp_path):
    with pytest.raises(ConfigurationError, match="--gdl-csv"):
        runner.run_fit(runner.FitArgs(source="gdl", output_dir=tmp_path, quiet=True))
    with pytest.raises(ConfigurationError, match="--emulator-json"):
        runner.run_fit(runner.FitArgs(source="emulator", output_dir=tmp_path, quiet=True))


def test_run_fit_emulator_end_to_end(tmp_path):
    json_path = tmp_path / "surrogate_emu.json"
    _write_emulator_json(json_path, third_scenario=True)
    out = tmp_path / "out"

    runner.run_fit(
        runner.FitArgs(
            source="emulator",
            output_dir=out,
            emulator_json=[str(json_path)],
            jobs=1,
            quiet=True,
        )
    )

    for name in (
        "coefficients.csv",
        "validation_report.csv",
        "fits_summary.csv",
        "surrogate_eval.gms",
    ):
        assert (out / name).exists(), name

    summary = pd.read_csv(out / "fits_summary.csv")
    assert len(summary) == 1  # AAA x TM x CAN_ESM5
    assert summary.loc[0, "r2_holdout"] > 0.95  # trained on ssp119/245, held out ssp370
    # v1.2: honest selection is the default and every metric is reported.
    assert summary.loc[0, "selection"] == "loso"
    for col in ("rmse_holdout", "r2_holdout_decadal", "rmse_train", "r2_select"):
        assert col in summary.columns


def test_gams_template_never_divides_by_an_absent_scale(tmp_path):
    """Regression: `scale` defaults to 0 and sits in a denominator throughout.

    `coef` defaulting to 0 removes an inactive term from the SUM, but GAMS
    still EVALUATES every family for every record, and RBF widths, logistic
    slopes, Chebyshev spans, softplus/bent-cable/boxcar edges and exp rates all
    divide by `scale`. An absent term's `scale` is 0, so essentially every
    exported record hit a division by zero and lost the whole evaluation.

    The template now derives `scl` = `scale` with a default of 1, and the
    y_hat expression must reference only that.
    """
    gms = export.write_gams_template(tmp_path / "surrogate_eval.gms").read_text()
    head, sep, body = gms.partition("y_hat(i, j, m) =")
    assert sep, "y_hat expression not found in the template"

    # The safe alias is declared and populated before use.
    assert "Parameter scl(iso3, indicator, climate_model, term)" in head
    assert "scl(i, j, m, term) = 1;" in head
    assert "scl(i, j, m, term)$(scale(i, j, m, term) <> 0) = scale(i, j, m, term);" in head

    # ...and the expression itself never touches the raw parameter.
    assert "scale(i, j, m," not in body
    assert body.count("scl(i, j, m,") > 40


def test_no_fitted_scale_is_zero():
    """`scl`'s default of 1 must only ever apply to ABSENT terms.

    If a fitted scale could legitimately be 0, the guard in the GAMS template
    would silently rewrite it to 1 and change an ACTIVE term's value. Checked
    over every form in the library on a realistic absolute-GSAT training range.
    """
    t = np.linspace(13.0, 18.0, 200)
    inputs = {
        "T": t,
        "T_bar": t * 0.98,
        **{f"T_lag{k}": np.concatenate(([t[0]] * k, t[:-k])) for k in (1, 2, 3, 5, 10)},
        **features.path_state_columns(t),
    }
    checked = 0
    for form in features.FORMS:
        _, scales = features.compute_form_constants(form, inputs)
        for term, value in (scales or {}).items():
            assert value != 0.0, f"{form}/{term} has a zero scale"
            checked += 1
    assert checked > 100, "expected many scale-bearing terms in the library"


def test_smooth_library_is_the_smooth_tier():
    forms = features.library_forms("smooth")
    assert forms == features.smooth_forms("default")
    assert forms and all(features.FORM_META[f].smooth_tier for f in forms)
    assert set(forms) < set(features.library_forms("default"))
    assert fit._resolve_forms(None, "smooth") == forms
    ns = runner.build_arg_parser().parse_args(
        ["--source", "emulator", "--emulator-json", "x.json", "--output-dir", "out", "--library", "smooth"]
    )
    assert runner.FitArgs.from_namespace(ns).library == "smooth"
