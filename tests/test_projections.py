"""project_indicators / IndicatorProjection against the tiny GDL fixture store.

The GTS library built here is aligned with ``fixtures/gdl_tiny_gdlcode.csv``
(CAN_ESM5: hist 1950-1959, ssp126 2015-2024, ssp534 2040-2049 *without*
2045; UK_ESM1: ssp126 only), so feasibility-mask and missing-triple paths
can be driven surgically.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tyler.config import EmulatorConfig
from tyler.emulator import EmulationResult, TylerEmulator
from tyler.errors import ConfigurationError, DataError
from tyler.io.gdl import IndicatorStore
from tyler.io.gts import EmulatorLibrary
from tyler.naming import INDICATORS
from tyler.projections import IndicatorProjection, project_indicators

from test_emulator import make_library, ramp

FIXTURES = Path(__file__).resolve().parent / "fixtures"
GDL_FIXTURE = FIXTURES / "gdl_tiny_gdlcode.csv"

REGIONS = ("AFGr101", "AFGr102", "USAr101")

# Deterministic fixture cell values (mirrors fixtures/gdl_make_fixtures.py).
SSP_INDEX = {"hist": 0, "ssp126": 1, "ssp534": 2}
MODEL_INDEX = {"CAN_ESM5": 0, "UK_ESM1": 1}
REGION_INDEX = {r: i for i, r in enumerate(REGIONS)}


def fixture_value(model: str, ssp: str, year: int, region: str, indicator: str) -> float:
    return (
        MODEL_INDEX[model] * 1000
        + SSP_INDEX[ssp] * 100
        + (year - 1900)
        + REGION_INDEX[region] * 0.5
        + INDICATORS.index(indicator) * 0.01
    )


@pytest.fixture(scope="module")
def store(tmp_path_factory) -> IndicatorStore:
    return IndicatorStore.ingest(
        GDL_FIXTURE, tmp_path_factory.mktemp("gdl_cache"), "gdlcode"
    )


@pytest.fixture(scope="module")
def library(tmp_path_factory) -> EmulatorLibrary:
    """GTS temperatures whose calendar coverage matches the fixture store."""
    return make_library(
        tmp_path_factory.mktemp("gts_aligned"),
        {
            "CAN_ESM5": {
                "historical": ramp(1950, 1959, 13.0, 0.1),
                "ssp126": ramp(2015, 2024, 14.0, 0.1),
                "ssp534": ramp(2040, 2049, 15.0, 0.1),
            },
            "UK_ESM1": {"ssp126": ramp(2015, 2024, 14.02, 0.1)},
        },
    )


def make_config(**overrides) -> EmulatorConfig:
    base = dict(
        window_size=3,
        magnitude_weight=0.75,
        gradient_weight=0.25,
        year_range=(1950, 2100),
        active_scenarios=("historical", "ssp126", "ssp534"),
        max_temperature_distance=2.0,
        top_k=1,
        n_samples=1,
        model_sampling="fixed",
    )
    base.update(overrides)
    return EmulatorConfig(**base)


#: Center steps hit ssp534 years 2044 / 2045 / 2046 exactly.
SSP534_TRAJ = [15.4, 15.5, 15.6]


# ------------------------------------------------------- feasibility-mask on


@pytest.fixture(scope="module")
def projection(library, store) -> IndicatorProjection:
    emulator = TylerEmulator(library, make_config(), indicator_store=store)
    result = emulator.emulate(
        SSP534_TRAJ, seed=0, start_year=2044, models=["CAN_ESM5"]
    )
    # The mask must have steered the match away from the 2045 hole.
    assert 2045 not in set(result.frame["year"])
    return project_indicators(result, store)


class TestMaskOn:
    def test_join_is_complete(self, projection):
        frame = projection.frame
        assert list(frame.columns) == [
            "member",
            "t_index",
            "year_input",
            "region",
            "indicator",
            "value",
        ]
        # 1 member x 3 steps x 3 regions x 9 indicators, no losses.
        assert len(frame) == 1 * 3 * 3 * 9
        assert set(frame["region"]) == set(REGIONS)
        assert set(frame["indicator"]) == set(INDICATORS)
        assert frame["value"].notna().all()

    def test_values_match_store_cells(self, projection, library, store):
        emulator = TylerEmulator(library, make_config(), indicator_store=store)
        result = emulator.emulate(
            SSP534_TRAJ, seed=0, start_year=2044, models=["CAN_ESM5"]
        )
        matched = result.frame.set_index("t_index")
        frame = projection.frame
        for t in range(3):
            year = int(matched.loc[t, "year"])
            got = frame[
                (frame["t_index"] == t)
                & (frame["region"] == "AFGr101")
                & (frame["indicator"] == "HW")
            ]["value"].item()
            assert got == pytest.approx(
                fixture_value("CAN_ESM5", "ssp534", year, "AFGr101", "HW"),
                rel=1e-6,
            )

    def test_attrs(self, projection):
        assert projection.region_level == "gdlcode"
        assert projection.input_name == "array"


def test_historical_scenario_joins_via_gdl_label(library, store):
    """Canonical 'historical' matches join against the store's 'hist' rows."""
    emulator = TylerEmulator(library, make_config(), indicator_store=store)
    result = emulator.emulate(
        [13.4, 13.5, 13.6], seed=0, start_year=1954, models=["CAN_ESM5"]
    )
    assert set(result.frame["scenario"]) == {"historical"}
    projection = project_indicators(result, store)
    assert len(projection.frame) == 3 * 3 * 9
    year = int(result.frame.loc[result.frame["t_index"] == 1, "year"].item())
    got = projection.frame[
        (projection.frame["t_index"] == 1)
        & (projection.frame["region"] == "USAr101")
        & (projection.frame["indicator"] == "PEXT")
    ]["value"].item()
    assert got == pytest.approx(
        fixture_value("CAN_ESM5", "hist", year, "USAr101", "PEXT"), rel=1e-6
    )


# ---------------------------------------------------- missing-triple errors


class TestMaskOff:
    def test_missing_triple_raises_data_error(self, library, store):
        emulator = TylerEmulator(library, make_config())  # no store: no mask
        result = emulator.emulate(
            SSP534_TRAJ, seed=0, start_year=2044, models=["CAN_ESM5"]
        )
        # Without the mask the exact match lands on the 2045 coverage hole.
        assert 2045 in set(result.frame["year"])
        with pytest.raises(DataError, match=r"\(CAN_ESM5, ssp534, 2045\)"):
            project_indicators(result, store)

    def test_model_without_scenario_raises(self, store):
        frame = pd.DataFrame(
            {
                "member": [0],
                "t_index": [0],
                "year_input": [2040],
                "input_temp": [15.0],
                "model": ["UK_ESM1"],
                "scenario": ["ssp534"],  # UK_ESM1 has no ssp534 rows
                "year": [2040],
                "matched_temp": [15.0],
                "distance": [0.0],
            }
        )
        result = EmulationResult(frame, "manual", 1, make_config())
        with pytest.raises(DataError, match=r"\(UK_ESM1, ssp534, 2040\)"):
            project_indicators(result, store)

    def test_scenario_without_indicator_data_raises(self, store):
        frame = pd.DataFrame(
            {
                "member": [0],
                "t_index": [0],
                "year_input": [1950],
                "input_temp": [13.0],
                "model": ["CAN_ESM5"],
                "scenario": ["hist-natural"],  # gdl_label is None
                "year": [1950],
                "matched_temp": [13.0],
                "distance": [0.0],
            }
        )
        result = EmulationResult(frame, "manual", 1, make_config())
        with pytest.raises(DataError, match="hist-natural"):
            project_indicators(result, store)


def test_historical_model_filter_false_with_store_raises(library, store):
    config = make_config(historical_model_filter=False)
    with pytest.raises(ConfigurationError, match="historical_model_filter"):
        TylerEmulator(library, config, indicator_store=store)


# ----------------------------------------------------------- bands / wide


def manual_projection() -> IndicatorProjection:
    """4 members x 2 steps x 1 region x 2 indicators with known values."""
    rows = []
    for member in range(4):
        for t, year in enumerate((2000, 2001)):
            rows.append((member, t, year, "AFGr101", "HW", float(member + 1)))
            rows.append(
                (member, t, year, "AFGr101", "RR", 10.0 * (member + 1) + t)
            )
    frame = pd.DataFrame(
        rows,
        columns=["member", "t_index", "year_input", "region", "indicator", "value"],
    )
    return IndicatorProjection(frame, input_name="manual", region_level="gdlcode")


class TestBands:
    def test_quantiles_match_manual(self):
        bands = manual_projection().bands(q=(0.05, 0.25, 0.5, 0.75, 0.95))
        assert list(bands.columns) == [
            "t_index",
            "year_input",
            "region",
            "indicator",
            "mean",
            "std",
            "q05",
            "q25",
            "q50",
            "q75",
            "q95",
        ]
        hw = bands[(bands["t_index"] == 0) & (bands["indicator"] == "HW")].iloc[0]
        values = np.array([1.0, 2.0, 3.0, 4.0])
        assert hw["mean"] == pytest.approx(values.mean())
        assert hw["std"] == pytest.approx(values.std(ddof=1))
        for q, col in ((0.05, "q05"), (0.25, "q25"), (0.5, "q50"), (0.95, "q95")):
            assert hw[col] == pytest.approx(np.quantile(values, q))
        rr = bands[(bands["t_index"] == 1) & (bands["indicator"] == "RR")].iloc[0]
        rr_values = np.array([11.0, 21.0, 31.0, 41.0])
        assert rr["q50"] == pytest.approx(np.quantile(rr_values, 0.5))

    def test_nan_values_skipped(self):
        proj = manual_projection()
        frame = proj.frame.copy()
        mask = (
            (frame["member"] == 0)
            & (frame["t_index"] == 0)
            & (frame["indicator"] == "HW")
        )
        frame.loc[mask, "value"] = np.nan
        bands = IndicatorProjection(frame, "manual", "gdlcode").bands(q=(0.5,))
        hw = bands[(bands["t_index"] == 0) & (bands["indicator"] == "HW")].iloc[0]
        assert hw["mean"] == pytest.approx(3.0)  # mean of 2, 3, 4
        assert hw["q50"] == pytest.approx(3.0)

    def test_bad_quantiles_rejected(self):
        proj = manual_projection()
        with pytest.raises(ConfigurationError):
            proj.bands(q=())
        with pytest.raises(ConfigurationError):
            proj.bands(q=(0.0, 0.5))
        with pytest.raises(ConfigurationError):
            proj.bands(q=(0.5, 0.5))

    def test_fractional_percent_label(self):
        bands = manual_projection().bands(q=(0.025, 0.975))
        assert "q2_5" in bands.columns and "q97_5" in bands.columns


class TestMemberWide:
    def test_shape_and_values(self):
        wide = manual_projection().member_wide()
        # Indicator columns follow the INDICATORS registry order (RR < HW).
        assert list(wide.columns) == ["member", "t_index", "region", "RR", "HW"]
        assert len(wide) == 4 * 2 * 1
        row = wide[(wide["member"] == 2) & (wide["t_index"] == 1)].iloc[0]
        assert row["HW"] == pytest.approx(3.0)
        assert row["RR"] == pytest.approx(31.0)

    def test_full_indicator_set_ordered(self, library, store):
        emulator = TylerEmulator(
            library, make_config(n_samples=2, top_k=3), indicator_store=store
        )
        result = emulator.emulate(
            SSP534_TRAJ, seed=1, start_year=2044, models=["CAN_ESM5"]
        )
        wide = project_indicators(result, store).member_wide()
        assert list(wide.columns) == ["member", "t_index", "region", *INDICATORS]
        assert len(wide) == 2 * 3 * 3


# ------------------------------------------------------------- parquet I/O


def test_projection_parquet_round_trip(tmp_path):
    proj = manual_projection()
    path = tmp_path / "projection.parquet"
    proj.to_parquet(path)
    loaded = IndicatorProjection.from_parquet(path)
    assert loaded.input_name == "manual"
    assert loaded.region_level == "gdlcode"
    pd.testing.assert_frame_equal(loaded.frame, proj.frame, check_exact=True)


def test_wrong_artifact_kind_rejected(tmp_path, library):
    emulator = TylerEmulator(library, make_config())
    result = emulator.emulate(
        SSP534_TRAJ, seed=0, start_year=2044, models=["CAN_ESM5"]
    )
    path = tmp_path / "emulation.parquet"
    result.to_parquet(path)
    with pytest.raises(DataError, match="metadata"):
        IndicatorProjection.from_parquet(path)
    with pytest.raises(DataError, match="not found"):
        IndicatorProjection.from_parquet(tmp_path / "absent.parquet")


def test_bands_fast_path_nonuniform_keys_preserves_cells():
    # If member 0 has Asia and member 1 has Europe, fast path must NOT
    # average them together or drop Europe.
    df = pd.DataFrame(
        {
            "member": [0, 1, 0, 1],
            "t_index": [0, 0, 1, 1],
            "year_input": [2020, 2020, 2021, 2021],
            "region": ["Asia", "Europe", "Asia", "Europe"],
            "indicator": ["TM", "TM", "TM", "TM"],
            "value": [10.0, 30.0, 12.0, 32.0],
        }
    )
    proj = IndicatorProjection(df, "probe", "country")
    bands = proj.bands([0.5])
    assert set(bands["region"]) == {"Asia", "Europe"}
    assert len(bands) == 4
    asia_2020 = bands[(bands["region"] == "Asia") & (bands["year_input"] == 2020)].iloc[0]
    europe_2020 = bands[(bands["region"] == "Europe") & (bands["year_input"] == 2020)].iloc[0]
    assert asia_2020["mean"] == pytest.approx(10.0)
    assert europe_2020["mean"] == pytest.approx(30.0)


def test_conformal_bands_per_indicator():
    from tyler.calibration import SplitConformalInterval
    df = pd.DataFrame(
        {
            "member": [0, 0, 0, 0],
            "t_index": [0, 1, 0, 1],
            "year_input": [2020, 2021, 2020, 2021],
            "region": ["R1", "R1", "R1", "R1"],
            "indicator": ["TM", "TM", "WD", "WD"],
            "value": [15.0, 16.0, 100.0, 110.0],
        }
    )
    proj = IndicatorProjection(df, "probe", "gdlcode")
    cal_tm = SplitConformalInterval(alpha=0.1, radius=1.2, n_calibration=20)
    cal_wd = SplitConformalInterval(alpha=0.1, radius=18.5, n_calibration=20)
    bands = proj.conformal_bands({"TM": cal_tm, "WD": cal_wd})

    tm_row = bands[bands["indicator"] == "TM"].iloc[0]
    wd_row = bands[bands["indicator"] == "WD"].iloc[0]
    assert tm_row["conf_radius_90"] == pytest.approx(1.2)
    assert tm_row["conf_lo_90"] == pytest.approx(15.0 - 1.2)
    assert tm_row["conf_hi_90"] == pytest.approx(15.0 + 1.2)

    assert wd_row["conf_radius_90"] == pytest.approx(18.5)
    assert wd_row["conf_lo_90"] == pytest.approx(100.0 - 18.5)
    assert wd_row["conf_hi_90"] == pytest.approx(100.0 + 18.5)
