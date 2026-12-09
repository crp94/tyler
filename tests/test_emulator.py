"""TylerEmulator semantics on tiny hand-built GTS libraries.

Libraries are written as real GTS files (9 scenario rows, NA-filled)
into tmp dirs and loaded through EmulatorLibrary, exactly like
test_matcher_synthetic.py, so these tests exercise the full
parse -> windows -> match -> sample pipeline.
"""

from __future__ import annotations

from pathlib import Path

import logging

import numpy as np
import pandas as pd
import pytest

from tyler.config import EmulatorConfig
from tyler.emulator import EmulationResult, TylerEmulator
from tyler.errors import ConfigurationError
from tyler.io.gts import EmulatorLibrary
from tyler.io.trajectories import Trajectory
from tyler.matching.matcher import match_window
from tyler.matching.windows import extract_window

N_COLS = 201  # years 1850-2050
FIRST_YEAR = 1850

# canonical key -> GTS filename stem
STEMS = {"CAN_ESM5": "CanESM5", "UK_ESM1": "UKESM1-0-LL"}

# gts_row index -> canonical scenario name (from the registry)
from tyler.naming import SCENARIOS  # noqa: E402

_ROW_TO_NAME = {s.gts_row: s.name for s in SCENARIOS}


def write_gts(directory: Path, model_key: str, series: dict[str, dict[int, float]]) -> None:
    """Write one synthetic GTS file; series maps scenario -> {year: temp}."""
    rows = []
    for row_idx in range(9):
        by_year = series.get(_ROW_TO_NAME[row_idx], {})
        rows.append(
            " ".join(
                repr(by_year[FIRST_YEAR + i]) if FIRST_YEAR + i in by_year else "NA"
                for i in range(N_COLS)
            )
        )
    path = directory / f"GTS_{STEMS[model_key]}_1850_2300.txt"
    path.write_text("\n".join(rows) + "\n")


def make_library(root: Path, per_model: dict[str, dict[str, dict[int, float]]]) -> EmulatorLibrary:
    data_dir = root / "gts"
    data_dir.mkdir()
    for model_key, series in per_model.items():
        write_gts(data_dir, model_key, series)
    return EmulatorLibrary.load(data_dir, cache_dir=root / "cache")


def ramp(start_year: int, end_year: int, t0: float, step: float) -> dict[int, float]:
    return {y: t0 + step * (y - start_year) for y in range(start_year, end_year + 1)}


BASE_CONFIG = dict(
    window_size=3,
    magnitude_weight=0.75,
    gradient_weight=0.25,
    temporal_weighting="center",
    center_weight_strength=2.0,
    year_range=(1950, 2050),
    active_scenarios=("ssp126",),
    max_temperature_distance=2.0,
    top_k=5,
    weight_kernel="softmax",
    weight_temperature=0.5,
    n_samples=8,
    model_sampling="per_member",
    matching_backend="exact",
)


def make_config(**overrides) -> EmulatorConfig:
    return EmulatorConfig(**{**BASE_CONFIG, **overrides})


#: 12-step input inside both ramps, offset off the candidate grid so the
#: top-5 pools hold several comparably distant candidates.
TRAJ_VALUES = np.linspace(12.507, 13.311, 12)
TRAJ = Trajectory(TRAJ_VALUES, start_year=2000, name="synthetic")


@pytest.fixture(scope="module")
def two_model_library(tmp_path_factory) -> EmulatorLibrary:
    """CAN_ESM5 and UK_ESM1, each one ssp126 ramp over 1950-2050."""
    return make_library(
        tmp_path_factory.mktemp("gts_two"),
        {
            "CAN_ESM5": {"ssp126": ramp(1950, 2050, 12.0, 0.02)},
            "UK_ESM1": {"ssp126": ramp(1950, 2050, 12.01, 0.02)},
        },
    )


# --------------------------------------------------------------- determinism


def test_same_seed_byte_identical_frames(two_model_library):
    emulator = TylerEmulator(two_model_library, make_config())
    a = emulator.emulate(TRAJ, seed=1234)
    b = emulator.emulate(TRAJ, seed=1234)
    pd.testing.assert_frame_equal(a.frame, b.frame, check_exact=True)
    assert a.input_name == b.input_name == "synthetic"
    assert a.n_members == b.n_members == 8


def test_diagnostics_are_additive_and_do_not_sample(two_model_library):
    emulator = TylerEmulator(two_model_library, make_config(n_samples=1))
    before = emulator.emulate(TRAJ, seed=19).frame
    diag = emulator.diagnostics(TRAJ)
    after = emulator.emulate(TRAJ, seed=19).frame
    pd.testing.assert_frame_equal(before, after, check_exact=True)
    assert len(diag) == 2 * len(TRAJ)
    assert {"candidate_count", "distance_margin", "tolerance_fallback", "cooling_candidate_available"} <= set(diag)
    assert (diag["candidate_count"] >= 1).all()


def test_different_seeds_differ(two_model_library):
    emulator = TylerEmulator(two_model_library, make_config())
    a = emulator.emulate(TRAJ, seed=1)
    b = emulator.emulate(TRAJ, seed=2)
    assert not a.frame.equals(b.frame)


def test_global_rng_state_untouched(two_model_library):
    emulator = TylerEmulator(two_model_library, make_config())
    before = np.random.get_state()
    emulator.emulate(TRAJ, seed=99)
    after = np.random.get_state()
    assert before[0] == after[0]
    np.testing.assert_array_equal(before[1], after[1])
    assert before[2:] == after[2:]


def test_member_streams_order_stable(two_model_library):
    """Member i is identical whether 3 or 8 members were requested."""
    emulator_small = TylerEmulator(two_model_library, make_config(n_samples=3))
    emulator_big = TylerEmulator(two_model_library, make_config(n_samples=8))
    small = emulator_small.emulate(TRAJ, seed=7).frame
    big = emulator_big.emulate(TRAJ, seed=7).frame
    pd.testing.assert_frame_equal(
        small,
        big[big["member"] < 3].reset_index(drop=True),
        check_exact=True,
    )


def test_generator_seed_is_stateful(two_model_library):
    emulator = TylerEmulator(two_model_library, make_config())
    rng = np.random.default_rng(0)
    a = emulator.emulate(TRAJ, seed=rng)
    b = emulator.emulate(TRAJ, seed=rng)
    assert not a.frame.equals(b.frame)  # spawn tree advanced


def test_bad_seed_rejected(two_model_library):
    emulator = TylerEmulator(two_model_library, make_config())
    with pytest.raises(ConfigurationError, match="seed"):
        emulator.emulate(TRAJ, seed="42")
    with pytest.raises(ConfigurationError, match="seed"):
        emulator.emulate(TRAJ, seed=True)


# ----------------------------------------------------------- model sampling


def test_per_member_holds_model_constant(two_model_library):
    emulator = TylerEmulator(two_model_library, make_config(n_samples=16))
    frame = emulator.emulate(TRAJ, seed=5).frame
    per_member = frame.groupby("member")["model"].nunique()
    assert (per_member == 1).all()
    # Across members both donors get drawn (P(all same) = 2^-15).
    assert set(frame["model"]) == {"CAN_ESM5", "UK_ESM1"}


def test_per_year_varies_model_within_member(two_model_library):
    emulator = TylerEmulator(
        two_model_library, make_config(model_sampling="per_year", n_samples=4)
    )
    frame = emulator.emulate(TRAJ, seed=5).frame
    per_member = frame.groupby("member")["model"].nunique()
    assert (per_member > 1).any()  # 12 draws over 2 donors per member


def test_fixed_requires_exactly_one_model(two_model_library):
    emulator = TylerEmulator(
        two_model_library, make_config(model_sampling="fixed", n_samples=2)
    )
    with pytest.raises(ConfigurationError, match="exactly one donor"):
        emulator.emulate(TRAJ, seed=0)  # library default = 2 donors
    with pytest.raises(ConfigurationError, match="exactly one donor"):
        emulator.emulate(TRAJ, seed=0, models=["CAN_ESM5", "UK_ESM1"])
    frame = emulator.emulate(TRAJ, seed=0, models=["UK_ESM1"]).frame
    assert set(frame["model"]) == {"UK_ESM1"}


def test_models_argument_validation(two_model_library):
    emulator = TylerEmulator(two_model_library, make_config())
    with pytest.raises(ConfigurationError, match="Unknown climate model"):
        emulator.emulate(TRAJ, seed=0, models=["NOPE"])
    with pytest.raises(ConfigurationError, match="not a bare string"):
        emulator.emulate(TRAJ, seed=0, models="CAN_ESM5")
    with pytest.raises(ConfigurationError, match="not be empty"):
        emulator.emulate(TRAJ, seed=0, models=[])
    # GTS stems resolve to canonical keys.
    frame = emulator.emulate(TRAJ, seed=0, models=["CanESM5"]).frame
    assert set(frame["model"]) == {"CAN_ESM5"}


# ------------------------------------------------------- deterministic path


def test_top1_single_member_equals_manual_argmin(two_model_library):
    """top_k=1, n_samples=1 bypasses sampling: pure per-step argmin."""
    config = make_config(top_k=1, n_samples=1, model_sampling="fixed")
    emulator = TylerEmulator(two_model_library, config)
    frame = emulator.emulate(TRAJ, seed=0, models=["CAN_ESM5"]).frame

    wl = two_model_library.window_library(3, config.effective_spline_degree)
    for t in range(len(TRAJ_VALUES)):
        window, pos = extract_window(TRAJ_VALUES, t, 3)
        best = match_window(
            window,
            pos,
            wl,
            "CAN_ESM5",
            magnitude_weight=config.magnitude_weight,
            gradient_weight=config.gradient_weight,
            temporal_weighting=config.temporal_weighting,
            center_weight_strength=config.center_weight_strength,
            year_range=config.year_range,
            max_temperature_distance=config.max_temperature_distance,
        ).best()
        row = frame[frame["t_index"] == t].iloc[0]
        assert (row["model"], row["scenario"], row["year"]) == (
            best.model,
            best.scenario,
            best.year,
        )
        assert row["matched_temp"] == pytest.approx(best.temperature)
        assert row["distance"] == pytest.approx(best.distance)


def test_top1_members_all_identical(two_model_library):
    """With top_k=1 every member of a fixed-model run picks the argmin."""
    config = make_config(top_k=1, n_samples=5, model_sampling="fixed")
    emulator = TylerEmulator(two_model_library, config)
    frame = emulator.emulate(TRAJ, seed=3, models=["CAN_ESM5"]).frame
    picks = frame.groupby("t_index")[["year", "scenario", "matched_temp"]].nunique()
    assert (picks == 1).all().all()


# ------------------------------------------------------------- year range


def test_year_range_end_is_reachable_regression(tmp_path):
    """The matched year may equal year_range[1] (legacy off-by-one fixed)."""
    library = make_library(
        tmp_path, {"CAN_ESM5": {"ssp126": ramp(1850, 1910, 12.0, 0.05)}}
    )
    config = make_config(
        year_range=(1900, 1909), top_k=1, n_samples=1, model_sampling="fixed"
    )
    emulator = TylerEmulator(library, config)
    values = [12.0 + 0.05 * (y - 1850) for y in (1908, 1909, 1910)]
    frame = emulator.emulate(
        values, seed=0, start_year=2000, models=["CAN_ESM5"]
    ).frame
    assert frame.loc[frame["t_index"] == 1, "year"].item() == 1909
    assert frame.loc[frame["t_index"] == 1, "distance"].item() == pytest.approx(
        0.0, abs=1e-12
    )
    assert frame["year"].between(1900, 1909).all()


# ------------------------------------------------------ scenario restriction


def test_active_scenarios_veto_other_scenarios(tmp_path):
    """ssp585 is a perfect level match but inactive -> never matched."""
    library = make_library(
        tmp_path,
        {
            "CAN_ESM5": {
                "ssp126": ramp(1950, 2050, 12.0, 0.02),
                "ssp585": {y: 12.5 for y in range(1950, 2051)},
            }
        },
    )
    flat = [12.5] * 6
    config = make_config(top_k=1, n_samples=1, model_sampling="fixed")
    emulator = TylerEmulator(library, config)
    frame = emulator.emulate(flat, seed=0, start_year=2000, models=["CAN_ESM5"]).frame
    assert set(frame["scenario"]) == {"ssp126"}
    # Sanity: with ssp585 active it wins (exact level match).
    both = make_config(
        active_scenarios=("ssp126", "ssp585"),
        top_k=1,
        n_samples=1,
        model_sampling="fixed",
    )
    frame2 = TylerEmulator(library, both).emulate(
        flat, seed=0, start_year=2000, models=["CAN_ESM5"]
    ).frame
    assert set(frame2["scenario"]) == {"ssp585"}


def test_no_active_scenario_in_library_raises(two_model_library):
    with pytest.raises(ConfigurationError, match="active scenarios"):
        TylerEmulator(two_model_library, make_config(active_scenarios=("ssp585",)))


# -------------------------------------------------------- trajectory inputs


def test_trajectory_input_forms_are_equivalent(two_model_library, tmp_path):
    emulator = TylerEmulator(two_model_library, make_config(n_samples=2))
    from_traj = emulator.emulate(TRAJ, seed=11)

    from_array = emulator.emulate(list(TRAJ_VALUES), seed=11, start_year=2000)
    txt = tmp_path / "input.txt"
    txt.write_text("\n".join(repr(float(v)) for v in TRAJ_VALUES) + "\n")
    from_file = emulator.emulate(txt, seed=11, start_year=2000)

    for other in (from_array, from_file):
        pd.testing.assert_frame_equal(
            from_traj.frame.drop(columns=["input_temp"]),
            other.frame.drop(columns=["input_temp"]),
            check_exact=True,
        )
        np.testing.assert_allclose(
            from_traj.frame["input_temp"], other.frame["input_temp"], rtol=0, atol=1e-12
        )


def test_array_without_start_year_raises(two_model_library):
    emulator = TylerEmulator(two_model_library, make_config())
    with pytest.raises(ConfigurationError, match="start_year is required"):
        emulator.emulate(list(TRAJ_VALUES), seed=0)


def test_conflicting_start_year_raises(two_model_library):
    emulator = TylerEmulator(two_model_library, make_config())
    with pytest.raises(ConfigurationError, match="conflicts"):
        emulator.emulate(TRAJ, seed=0, start_year=1999)


# ----------------------------------------------------------- result object


def test_frame_layout_and_alignment(two_model_library):
    emulator = TylerEmulator(two_model_library, make_config(n_samples=3))
    result = emulator.emulate(TRAJ, seed=21)
    frame = result.frame
    assert list(frame.columns) == [
        "member",
        "t_index",
        "year_input",
        "input_temp",
        "model",
        "scenario",
        "year",
        "matched_temp",
        "distance",
    ]
    assert len(frame) == 3 * len(TRAJ_VALUES)
    assert set(frame["member"]) == {0, 1, 2}
    np.testing.assert_array_equal(
        frame["year_input"], frame["t_index"] + TRAJ.start_year
    )
    np.testing.assert_allclose(
        frame["input_temp"], TRAJ_VALUES[frame["t_index"].to_numpy()]
    )
    assert (frame["distance"] >= 0).all()


def test_summary_one_row_per_member(two_model_library):
    emulator = TylerEmulator(two_model_library, make_config(n_samples=4))
    summary = emulator.emulate(TRAJ, seed=13).summary()
    assert list(summary["member"]) == [0, 1, 2, 3]
    for col in ("mae", "rmse", "bias", "mean_abs_year_jump", "scenario_entropy_bits"):
        assert col in summary.columns
    assert (summary["n"] == len(TRAJ_VALUES)).all()
    assert (summary["n_steps"] == len(TRAJ_VALUES)).all()
    # Single active scenario -> zero entropy, no switches.
    assert (summary["scenario_entropy_bits"] == 0.0).all()


def test_triples_unique_and_sorted(two_model_library):
    emulator = TylerEmulator(two_model_library, make_config(n_samples=6))
    result = emulator.emulate(TRAJ, seed=17)
    triples = result.triples()
    assert list(triples.columns) == ["model", "scenario", "year"]
    assert not triples.duplicated().any()
    assert len(triples) <= len(result.frame)
    assert triples.equals(
        triples.sort_values(["model", "scenario", "year"], ignore_index=True)
    )


def test_parquet_round_trip(two_model_library, tmp_path):
    config = make_config(n_samples=3, top_k=4, weight_temperature=0.25)
    emulator = TylerEmulator(two_model_library, config)
    result = emulator.emulate(TRAJ, seed=29)
    path = tmp_path / "emulation.parquet"
    result.to_parquet(path)
    loaded = EmulationResult.from_parquet(path)
    assert loaded.config == config  # frozen dataclass equality
    assert loaded.input_name == "synthetic"
    assert loaded.n_members == 3
    pd.testing.assert_frame_equal(loaded.frame, result.frame, check_exact=True)


class TestCoolingLegDetection:
    """The cooling guard must key on the forced trend, not on weather.

    Regression: both the input side (``_requires_cooling``) and the candidate
    side (``_CoolingGate``) classified a year's leg with a one-year centred
    difference. Annual GMT noise (s.d. ~0.1 degC) is several times an
    overshoot's forced cooling rate (~0.02 degC/yr), so on real ssp534 legs the
    two sides were statistically indistinguishable -- the up leg read as
    "cooling" 18-54% of the time and the down leg only 38-57%. The gate was
    close to a coin toss against the physical leg.
    """

    @staticmethod
    def _noisy_overshoot(seed: int = 11):
        rng = np.random.default_rng(seed)
        t = np.arange(121, dtype=np.float64)
        clean = 15.0 + 2.0 - 0.0005 * (t - 60.0) ** 2  # symmetric peak at t=60
        return clean, clean + rng.normal(0.0, 0.1, t.size)

    def test_smoothed_slope_separates_the_legs_where_a_one_year_diff_cannot(self):
        from tyler.io.gts import smoothed_slope

        clean, gmt = self._noisy_overshoot()
        up = slice(10, 45)
        down = slice(75, 110)

        one_year = np.gradient(gmt)
        smoothed = smoothed_slope(gmt)

        # The forced signal is unambiguous on both legs.
        assert (smoothed[up] > 0).mean() > 0.95
        assert (smoothed[down] < 0).mean() > 0.95
        # The one-year difference is not: it mistakes a large share of each
        # leg for the other, which is exactly the shipped failure.
        assert (one_year[up] < 0).mean() > 0.2
        assert (one_year[down] < 0).mean() < 0.85

    def test_requires_cooling_flags_the_down_leg_only(self, two_model_library):
        _, gmt = self._noisy_overshoot()
        emulator = TylerEmulator(
            library=two_model_library,
            config=EmulatorConfig(cooling_match_policy="require"),
        )
        required = emulator._requires_cooling(gmt)
        assert required.shape == gmt.shape
        assert not required[10:45].any()       # up leg: never demand cooling
        assert required[75:110].mean() > 0.95  # down leg: always demand it

    def test_policy_ignore_is_a_no_op(self, two_model_library):
        _, gmt = self._noisy_overshoot()
        emulator = TylerEmulator(library=two_model_library, config=EmulatorConfig())
        assert not emulator._requires_cooling(gmt).any()


class TestOutOfLibraryRangeWarning:
    """An input on the wrong temperature scale must not pass silently.

    Regression: handing TYLER an anomaly-scale trajectory (degC above
    pre-industrial) when the library is absolute GMST emptied the tolerance
    band at every step, so the documented legacy fallback kept the single
    closest candidate 860 times over and returned a full 100-member emulation
    with a mean GMT match error of 11.66 degC -- at INFO level, with no warning.
    """

    def test_warns_when_the_band_fallback_fires_almost_everywhere(
        self, two_model_library, caplog
    ):
        emulator = TylerEmulator(library=two_model_library, config=EmulatorConfig())
        library_mean = float(
            np.concatenate(
                [two_model_library[k].series["ssp126"][1] for k in two_model_library.model_keys]
            ).mean()
        )
        # Same shape, shifted well outside the library's range.
        off_scale = np.linspace(0.0, 2.0, 40) + (library_mean - 40.0)
        with caplog.at_level(logging.WARNING, logger="tyler.emulator"):
            emulator.emulate(
                Trajectory(values=off_scale, start_year=1960, name="off_scale"), seed=0
            )
        assert any("ABSOLUTE GMST" in r.message for r in caplog.records)

    def test_silent_for_an_in_range_input(self, two_model_library, caplog):
        emulator = TylerEmulator(library=two_model_library, config=EmulatorConfig())
        years, values = two_model_library[two_model_library.model_keys[0]].series["ssp126"]
        with caplog.at_level(logging.WARNING, logger="tyler.emulator"):
            emulator.emulate(
                Trajectory(values=np.asarray(values, dtype=float)[:40],
                           start_year=int(years[0]), name="in_range"),
                seed=0,
            )
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


# ---------------------------------------------------------------- TYLER v1.2


def test_result_records_effective_matching_backend(two_model_library, tmp_path):
    exact = TylerEmulator(two_model_library, make_config(n_samples=1, top_k=1))
    res = exact.emulate(TRAJ, seed=0)
    assert res.matching["matching_backend"] == "exact"
    assert res.matching["matching_backend_effective"] == "exact"
    assert res.matching["splice_historical_windows"] is True

    # lattice requested but unsupported (top_k=None) -> exact, with reason
    lat = TylerEmulator(
        two_model_library, make_config(matching_backend="lattice", top_k=None)
    )
    res_lat = lat.emulate(TRAJ, seed=0)
    assert res_lat.matching["matching_backend"] == "lattice"
    assert res_lat.matching["matching_backend_effective"] == "exact"
    assert res_lat.matching["lattice_fallback_reason"] == "top_k=None"

    batched = TylerEmulator(
        two_model_library, make_config(batch_tensorization=True, n_samples=1, top_k=1)
    ).emulate_batch([TRAJ], seed=0)[0]
    assert batched.matching["matching_backend_effective"] == "exact"

    path = tmp_path / "res.parquet"
    res_lat.to_parquet(path)
    assert EmulationResult.from_parquet(path).matching == res_lat.matching


def test_pre_v12_payload_loads_without_splice(two_model_library, tmp_path):
    """A stored config without the v1.2 flag predates the splice."""
    from dataclasses import asdict

    from tyler.emulator import _config_from_payload

    raw = asdict(make_config())
    raw.pop("splice_historical_windows")
    assert _config_from_payload(raw).splice_historical_windows is False
