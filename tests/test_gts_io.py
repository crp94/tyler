"""GTS parsing, ModelTemperatures/EmulatorLibrary/WindowLibrary behaviour."""

from __future__ import annotations

import math

import numpy as np
import pytest

from tyler.errors import ConfigurationError, DataError
from tyler.io.gts import (
    EmulatorLibrary,
    ModelTemperatures,
    discover_gts_files,
    load_gts_file,
    parse_gts_value,
)
from tyler.matching.splines import SplineCache, SplineCacheKey
from tyler.naming import MODELS_BY_KEY, SCENARIOS


@pytest.fixture(scope="module")
def synthetic_dir(fixtures_dir):
    return fixtures_dir / "gts_synthetic"


@pytest.fixture(scope="module")
def synthetic_path(synthetic_dir):
    return synthetic_dir / "GTS_CanESM5_1850_2300.txt"


# ---------------------------------------------------------------- parsing


def test_parse_gts_value_na_and_empty_are_nan():
    assert math.isnan(parse_gts_value("NA"))
    assert math.isnan(parse_gts_value(""))


def test_parse_gts_value_numeric():
    assert parse_gts_value("13.5") == 13.5
    assert parse_gts_value("-0.25") == -0.25


def test_parse_gts_value_tolerates_stray_leading_token():
    # Observed in GTS_UKESM1-0-LL_1850_2300.txt.
    assert parse_gts_value("r13.33") == 13.33


def test_parse_gts_value_garbage_is_nan():
    assert math.isnan(parse_gts_value("abc"))


def test_load_gts_file_keys_are_canonical_scenario_names(synthetic_path):
    data = load_gts_file(synthetic_path)
    assert set(data) == {s.name for s in SCENARIOS}
    assert all(arr.shape == (31,) for arr in data.values())


def test_load_gts_file_na_and_stray_token(synthetic_path):
    data = load_gts_file(synthetic_path)
    assert np.isnan(data["historical"][5]) and np.isnan(data["historical"][6])
    assert np.isnan(data["hist-natural"]).all()
    assert data["ssp585"][0] == 13.33  # 'r13.33' stray-token tolerance
    assert data["ssp126"][10] == pytest.approx(11.0)


def test_load_gts_file_wrong_row_count_raises(tmp_path):
    bad = tmp_path / "GTS_CanESM5_1850_2300.txt"
    bad.write_text("1 2 3\n4 5 6\n")
    with pytest.raises(DataError, match="scenario rows"):
        load_gts_file(bad)


# ----------------------------------------------------- ModelTemperatures


def test_model_temperatures_nan_filtering(synthetic_path):
    mt = ModelTemperatures.from_file(MODELS_BY_KEY["CAN_ESM5"], synthetic_path)
    years, temps = mt.series["historical"]
    expected_years = [*range(1850, 1855), *range(1857, 1881)]
    np.testing.assert_array_equal(years, expected_years)
    assert not np.isnan(temps).any()
    assert temps[0] == pytest.approx(10.0)
    # All-NA scenario stays present, but empty.
    assert mt.series["hist-natural"][0].size == 0
    # ssp534 starts late.
    assert mt.series["ssp534"][0].min() == 1860


def test_model_temperatures_scenario_subset(synthetic_path):
    mt = ModelTemperatures.from_file(
        MODELS_BY_KEY["CAN_ESM5"], synthetic_path, scenarios=("ssp126", "ssp585")
    )
    assert mt.scenario_names == ("ssp126", "ssp585")


# ------------------------------------------------------- EmulatorLibrary


def test_discover_and_load_synthetic(synthetic_dir, tmp_path):
    found = discover_gts_files(synthetic_dir)
    assert list(found) == ["CAN_ESM5"]

    lib = EmulatorLibrary.load(synthetic_dir, cache_dir=tmp_path / "cache")
    assert lib.model_keys == ("CAN_ESM5",)
    assert "CAN_ESM5" in lib
    with pytest.raises(KeyError):
        lib["MIRO_C6"]


def test_load_rejects_unknown_scenarios_and_missing_models(synthetic_dir, tmp_path):
    with pytest.raises(ConfigurationError, match="Unknown scenarios"):
        EmulatorLibrary.load(
            synthetic_dir, scenarios=("ssp999",), cache_dir=tmp_path / "c"
        )
    with pytest.raises(DataError, match="No GTS files"):
        EmulatorLibrary.load(
            synthetic_dir, models=("MIRO_C6",), cache_dir=tmp_path / "c"
        )


def test_exclude_is_a_cheap_view(synthetic_dir, tmp_path):
    lib = EmulatorLibrary.load(synthetic_dir, cache_dir=tmp_path / "cache")
    with pytest.raises(KeyError):
        lib.exclude("MIRO_C6")
    with pytest.raises(DataError, match="empty library"):
        lib.exclude("CAN_ESM5")


def test_window_library_windows_never_span_gaps(synthetic_dir, tmp_path):
    lib = EmulatorLibrary.load(synthetic_dir, cache_dir=tmp_path / "cache")
    wl = lib.window_library(3, 1)
    mw = wl["CAN_ESM5"]
    hist = mw.scenarios.index("historical")
    starts = set(mw.start_year[mw.scenario_idx == hist].tolist())
    # historical has NA at 1855-1856: runs are 1850-1854 and 1857-1880.
    assert starts == {1850, 1851, 1852, *range(1857, 1879)}
    # Flattened arrays are mutually aligned.
    assert (
        mw.raw.shape[0]
        == mw.grad_coeffs.shape[0]
        == mw.scenario_idx.shape[0]
        == mw.start_year.shape[0]
        == mw.center_temperature.shape[0]
    )
    np.testing.assert_array_equal(mw.center_temperature, mw.raw[:, 1])
    assert not np.isnan(mw.raw).any()


def test_window_library_w1_has_no_gradient_term(synthetic_dir, tmp_path):
    lib = EmulatorLibrary.load(synthetic_dir, cache_dir=tmp_path / "cache")
    wl = lib.window_library(1)
    mw = wl["CAN_ESM5"]
    assert wl.spline_degree == 0
    assert mw.grad_coeffs.shape == (mw.n_windows, 0)
    np.testing.assert_array_equal(mw.center_temperature, mw.raw[:, 0])


def test_window_library_bad_degree_raises(synthetic_dir, tmp_path):
    lib = EmulatorLibrary.load(synthetic_dir, cache_dir=tmp_path / "cache")
    with pytest.raises(ConfigurationError):
        lib.window_library(3, 3)


def test_spline_cache_roundtrip_and_reuse(synthetic_dir, tmp_path):
    cache_dir = tmp_path / "cache"
    lib = EmulatorLibrary.load(synthetic_dir, cache_dir=cache_dir)
    mw = lib.window_library(3, 1)["CAN_ESM5"]
    npz_files = sorted(p.name for p in cache_dir.glob("*.npz"))
    json_files = sorted(p.name for p in cache_dir.glob("*.json"))
    assert npz_files and len(npz_files) == len(json_files)

    # A fresh library instance (cold in-memory memo) must reproduce the
    # exact coefficients from the on-disk cache.
    lib2 = EmulatorLibrary.load(synthetic_dir, cache_dir=cache_dir)
    mw2 = lib2.window_library(3, 1)["CAN_ESM5"]
    np.testing.assert_array_equal(mw.grad_coeffs, mw2.grad_coeffs)
    np.testing.assert_array_equal(mw.start_year, mw2.start_year)


def test_spline_cache_key_mismatch_is_a_miss(tmp_path):
    cache = SplineCache(tmp_path / "cache")
    key = SplineCacheKey("CAN_ESM5", "ssp126", 3, 1, "abcdef123456")
    cache.store(key, np.array([1850, 1851]), np.zeros((2, 2)))
    assert cache.load(key) is not None
    other_hash = SplineCacheKey("CAN_ESM5", "ssp126", 3, 1, "000000000000")
    assert cache.load(other_hash) is None
    # Corrupt sidecar -> miss, not crash.
    for meta in (tmp_path / "cache").glob("*.json"):
        meta.write_text("{not json")
    assert cache.load(key) is None


# ------------------------------------------------------------- real data


def test_real_library_loads_ten_models(real_temperature_dir, tmp_path):
    lib = EmulatorLibrary.load(real_temperature_dir, cache_dir=tmp_path / "cache")
    assert len(lib.model_keys) == 10
    assert set(lib.model_keys) == set(MODELS_BY_KEY)


def test_real_canesm5_ssp534_starts_2040(real_temperature_dir, tmp_path):
    lib = EmulatorLibrary.load(
        real_temperature_dir, models=("CAN_ESM5",), cache_dir=tmp_path / "cache"
    )
    years, temps = lib["CAN_ESM5"].series["ssp534"]
    assert years.min() == 2040
    assert years.max() == 2300
    assert not np.isnan(temps).any()


# ---------------------------------------------------------------- TYLER v1.2 splice


def test_splice_off_is_the_default_window_library(synthetic_dir, tmp_path):
    lib = EmulatorLibrary.load(synthetic_dir, cache_dir=tmp_path / "cache")
    default = lib.window_library(3, 1)
    off = lib.window_library(3, 1, splice_historical=False)
    assert off["CAN_ESM5"] is default["CAN_ESM5"]
    assert default.splice_historical is False
    on = lib.window_library(3, 1, splice_historical=True)
    assert on.splice_historical is True
    assert on["CAN_ESM5"] is not default["CAN_ESM5"]
    # historical windows never change under the splice
    mw_on, mw_off = on["CAN_ESM5"], default["CAN_ESM5"]
    h_on = mw_on.scenario_idx == mw_on.scenarios.index("historical")
    h_off = mw_off.scenario_idx == mw_off.scenarios.index("historical")
    np.testing.assert_array_equal(mw_on.raw[h_on], mw_off.raw[h_off])
    np.testing.assert_array_equal(mw_on.grad_coeffs[h_on], mw_off.grad_coeffs[h_off])


def test_real_canesm5_splice_reaches_2015_and_ssp534_2040(real_temperature_dir, tmp_path):
    lib = EmulatorLibrary.load(
        real_temperature_dir, models=("CAN_ESM5",), cache_dir=tmp_path / "cache"
    )
    off = lib.window_library(3)["CAN_ESM5"]
    on = lib.window_library(3, splice_historical=True)["CAN_ESM5"]
    for mw, reach in ((off, False), (on, True)):
        idx = mw.scenarios.index("ssp126")
        centres = set((mw.start_year[mw.scenario_idx == idx] + 1).tolist())
        assert (2015 in centres) is reach
        assert 2016 in centres
    idx = on.scenarios.index("ssp534")
    assert (on.start_year[on.scenario_idx == idx] + 1).min() == 2040
    # the 2040-centred ssp534 window borrows ssp585's 2039 value
    row = np.flatnonzero((on.scenario_idx == idx) & (on.start_year == 2039))[0]
    y585, t585 = lib["CAN_ESM5"].series["ssp585"]
    assert on.raw[row, 0] == t585[y585 == 2039][0]
