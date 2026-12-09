"""Tests for Option 3: Precomputed State-Lattice LUT ("The Instant Map")."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tyler.config import EmulatorConfig
from tyler.emulator import TylerEmulator
from tyler.errors import ConfigurationError
from tyler.io.gts import EmulatorLibrary
from tyler.io.trajectories import Trajectory
from tyler.matching.lattice import StateLatticeIndex
from tyler.matching.matcher import match_window
from tyler.naming import SCENARIOS

N_COLS = 201
FIRST_YEAR = 1850
STEMS = {"CAN_ESM5": "CanESM5", "UK_ESM1": "UKESM1-0-LL"}
_ROW_TO_NAME = {s.gts_row: s.name for s in SCENARIOS}


def write_gts(directory: Path, model_key: str, series: dict[str, dict[int, float]]) -> None:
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


@pytest.fixture(scope="module")
def lattice_library(tmp_path_factory) -> EmulatorLibrary:
    return make_library(
        tmp_path_factory.mktemp("gts_lattice"),
        {
            "CAN_ESM5": {"ssp126": ramp(1950, 2050, 12.0, 0.02)},
            "UK_ESM1": {"ssp126": ramp(1950, 2050, 12.01, 0.02)},
        },
    )


def test_lattice_index_initialization_and_validation(lattice_library):
    cfg = EmulatorConfig(active_scenarios=("ssp126",))
    windows = lattice_library.window_library(cfg.window_size, cfg.spline_degree)

    # Valid
    lat = StateLatticeIndex(windows, cfg, t_min=11.0, t_max=15.0, n_t=50, s_min=-0.05, s_max=0.05, n_s=25)
    assert lat.delta_t == pytest.approx((15.0 - 11.0) / 50)
    assert lat.delta_s == pytest.approx((0.05 - (-0.05)) / 25)

    # Invalids
    with pytest.raises(ConfigurationError, match="t_min .* must be < t_max"):
        StateLatticeIndex(windows, cfg, t_min=15.0, t_max=11.0)
    with pytest.raises(ConfigurationError, match="s_min .* must be < s_max"):
        StateLatticeIndex(windows, cfg, s_min=0.1, s_max=0.0)
    with pytest.raises(ConfigurationError, match="n_t and n_s must be >= 2"):
        StateLatticeIndex(windows, cfg, n_t=1)


def test_lattice_build_and_query(lattice_library):
    cfg = EmulatorConfig(active_scenarios=("ssp126",))
    windows = lattice_library.window_library(cfg.window_size, cfg.spline_degree)
    lat = StateLatticeIndex(windows, cfg, t_min=12.0, t_max=14.0, n_t=50, s_min=-0.02, s_max=0.05, n_s=25)

    lat.build(["CAN_ESM5"])
    cands = lat.query("CAN_ESM5", 12.5, 0.02)
    assert cands is not None
    assert len(cands) == 1
    assert cands[0].model == "CAN_ESM5"
    assert cands[0].scenario == "ssp126"
    assert abs(cands[0].temperature - 12.5) <= 0.05


def test_lattice_query_out_of_bounds_returns_none(lattice_library):
    cfg = EmulatorConfig(active_scenarios=("ssp126",))
    windows = lattice_library.window_library(cfg.window_size, cfg.spline_degree)
    lat = StateLatticeIndex(windows, cfg, t_min=12.0, t_max=14.0, n_t=50, s_min=-0.02, s_max=0.05, n_s=25)

    # Temperature out of bounds
    assert lat.query("CAN_ESM5", 10.0, 0.02) is None
    assert lat.query("CAN_ESM5", 16.0, 0.02) is None

    # Slope out of bounds
    assert lat.query("CAN_ESM5", 12.5, -0.10) is None
    assert lat.query("CAN_ESM5", 12.5, 0.20) is None


def test_lattice_matches_track_exact_matches(lattice_library):
    cfg = EmulatorConfig(active_scenarios=("ssp126",), window_size=3)
    windows = lattice_library.window_library(cfg.window_size, cfg.spline_degree)
    lat = StateLatticeIndex(windows, cfg, t_min=12.0, t_max=14.0, n_t=100, s_min=-0.02, s_max=0.05, n_s=50)

    # Query at a test point
    T_target = 12.84
    slope_target = 0.02
    test_window = np.array([T_target - slope_target, T_target, T_target + slope_target])

    exact_set = match_window(
        test_window,
        1,
        windows,
        "CAN_ESM5",
        magnitude_weight=cfg.magnitude_weight,
        gradient_weight=cfg.gradient_weight,
    )
    exact_best = exact_set.best()

    lat_cands = lat.query("CAN_ESM5", T_target, slope_target)
    assert lat_cands is not None
    lat_best = lat_cands[0]

    # Matched temperature within lattice cell resolution
    assert abs(lat_best.temperature - exact_best.temperature) <= lat.delta_t + 1e-4


def test_emulator_with_lattice_backend_and_fallback(lattice_library):
    cfg = EmulatorConfig(
        active_scenarios=("ssp126",),
        matching_backend="lattice",
        window_size=3,
        n_samples=2,
    )
    emulator = TylerEmulator(lattice_library, cfg)

    # In-bounds trajectory
    traj_in = Trajectory(np.linspace(12.2, 13.5, 10), start_year=2000, name="in_bounds")
    res_in = emulator.emulate(traj_in, seed=123)
    assert len(res_in.frame) == 20
    assert not res_in.frame["matched_temp"].isna().any()

    # Trajectory with points exceeding normal operational bounds (forcing fallback to exact)
    traj_oob = Trajectory(np.array([12.5, 25.0, 12.8]), start_year=2000, name="oob")
    res_oob = emulator.emulate(traj_oob, seed=123)
    assert len(res_oob.frame) == 6
    assert not res_oob.frame["matched_temp"].isna().any()


def test_matching_backend_default_is_exact(monkeypatch):
    monkeypatch.delenv("TYLER_MATCHING_BACKEND", raising=False)
    assert EmulatorConfig().matching_backend == "exact"


def test_lattice_rerank_reproduces_exact_on_noisy_library(tmp_path):
    """Proposer + exact re-rank == exact matcher, for both emulate paths."""
    rng = np.random.default_rng(7)
    noisy = {
        y: 12.0 + 0.02 * (y - 1950) + 0.1 * float(rng.standard_normal())
        for y in range(1950, 2051)
    }
    lib = make_library(tmp_path, {"CAN_ESM5": {"ssp126": noisy}})
    base = EmulatorConfig(
        active_scenarios=("ssp126",), top_k=3, n_samples=4, model_sampling="fixed"
    )
    traj = Trajectory(
        np.linspace(12.3, 13.6, 25) + 0.05 * rng.standard_normal(25),
        start_year=2000,
        name="noisy",
    )
    exact = TylerEmulator(lib, base).emulate(traj, seed=3, models=["CAN_ESM5"])
    for batched in (False, True):
        cfg = EmulatorConfig(
            **{**{f: getattr(base, f) for f in ("active_scenarios", "top_k", "n_samples", "model_sampling")}},
            matching_backend="lattice",
            batch_tensorization=batched,
        )
        em = TylerEmulator(lib, cfg)
        got = (
            em.emulate_batch([traj], seed=3, models=["CAN_ESM5"])[0]
            if batched
            else em.emulate(traj, seed=3, models=["CAN_ESM5"])
        )
        info = got.matching
        assert info["matching_backend_effective"] == "lattice+exact-rerank"
        assert info["lattice_certified_steps"] + info["lattice_fallback_steps"] == 25
        assert info["lattice_certified_steps"] > 0
        ref = exact
        if batched:
            ref = TylerEmulator(
                lib, EmulatorConfig(**{**{f: getattr(base, f) for f in ("active_scenarios", "top_k", "n_samples", "model_sampling")}}, batch_tensorization=True)
            ).emulate_batch([traj], seed=3, models=["CAN_ESM5"])[0]
        assert got.frame[["scenario", "year"]].equals(ref.frame[["scenario", "year"]])
        np.testing.assert_allclose(
            got.frame["distance"], ref.frame["distance"], rtol=0, atol=1e-12
        )


def test_lattice_match_returns_none_outside_grid(lattice_library):
    cfg = EmulatorConfig(active_scenarios=("ssp126",))
    windows = lattice_library.window_library(cfg.window_size, cfg.spline_degree)
    lat = StateLatticeIndex(windows, cfg, t_min=12.0, t_max=14.0, n_t=20, s_min=-0.1, s_max=0.1, n_s=10)
    out = lat.match([(np.array([16.0, 16.1, 16.2]), 1), (np.array([12.48, 12.5, 12.52]), 1)], "CAN_ESM5")
    assert out[0] is None
    assert out[1] is not None and out[1].best().year == 1975


def test_matching_backend_env_var(monkeypatch):
    monkeypatch.setenv("TYLER_MATCHING_BACKEND", "lattice")
    cfg = EmulatorConfig()
    assert cfg.matching_backend == "lattice"

    monkeypatch.setenv("TYLER_MATCHING_BACKEND", "exact")
    cfg2 = EmulatorConfig()
    assert cfg2.matching_backend == "exact"

    monkeypatch.setenv("TYLER_MATCHING_BACKEND", "unsupported")
    with pytest.raises(ConfigurationError, match="matching_backend must be one of"):
        EmulatorConfig()


def test_lattice_memoised_per_library_and_config(tmp_path, monkeypatch):
    """A new emulator on the same library + config reuses the built lattice.

    The memo lives on the EmulatorLibrary (shared by exclude() views); a
    cost-relevant config change or a different feasibility (year_range)
    misses it, and memoised results are identical to a fresh build.
    """
    from tyler.matching import lattice as lattice_mod

    rng = np.random.default_rng(11)
    noisy = {
        y: 12.0 + 0.02 * (y - 1950) + 0.1 * float(rng.standard_normal())
        for y in range(1950, 2051)
    }
    other = {y: v + 0.03 for y, v in noisy.items()}
    lib = make_library(tmp_path, {"CAN_ESM5": {"ssp126": noisy}, "UK_ESM1": {"ssp126": other}})
    cfg = EmulatorConfig(
        active_scenarios=("ssp126",), top_k=3, n_samples=4, model_sampling="fixed",
        matching_backend="lattice",
    )
    traj = Trajectory(np.linspace(12.3, 13.6, 25), start_year=2000, name="memo")

    builds: list[str] = []
    real_load = lattice_mod.StateLatticeIndex._load_cached

    def counting_load(self, model):  # every non-memo build goes through here
        builds.append(model)
        return real_load(self, model)

    monkeypatch.setattr(lattice_mod.StateLatticeIndex, "_load_cached", counting_load)

    first = TylerEmulator(lib, cfg).emulate(traj, seed=5, models=["CAN_ESM5"])
    assert builds == ["CAN_ESM5"]
    em2 = TylerEmulator(lib, cfg)
    second = em2.emulate(traj, seed=5, models=["CAN_ESM5"])
    assert builds == ["CAN_ESM5"]  # memo hit: no rebuild
    assert em2._lattice.stats["memo_hits"] == 1
    pd_cols = ["scenario", "year", "distance", "matched_temp"]
    assert first.frame[pd_cols].equals(second.frame[pd_cols])

    # LOMO-style view of the same library shares the memo
    TylerEmulator(lib.exclude("UK_ESM1"), cfg).emulate(traj, seed=5, models=["CAN_ESM5"])
    assert builds == ["CAN_ESM5"]

    # a cost-relevant change misses the memo
    cfg_w = EmulatorConfig(
        active_scenarios=("ssp126",), top_k=3, n_samples=4, model_sampling="fixed",
        matching_backend="lattice", magnitude_weight=0.5, gradient_weight=0.5,
    )
    TylerEmulator(lib, cfg_w).emulate(traj, seed=5, models=["CAN_ESM5"])
    assert builds == ["CAN_ESM5", "CAN_ESM5"]
    # ... and so does a different admissible set (year_range)
    cfg_y = EmulatorConfig(
        active_scenarios=("ssp126",), top_k=3, n_samples=4, model_sampling="fixed",
        matching_backend="lattice", year_range=(1960, 2050),
    )
    TylerEmulator(lib, cfg_y).emulate(traj, seed=5, models=["CAN_ESM5"])
    assert builds == ["CAN_ESM5", "CAN_ESM5", "CAN_ESM5"]

    # memoised lattice == lattice built from scratch on a fresh library
    (tmp_path / "fresh").mkdir()
    fresh_lib = make_library(tmp_path / "fresh", {"CAN_ESM5": {"ssp126": noisy}, "UK_ESM1": {"ssp126": other}})
    fresh = TylerEmulator(fresh_lib, cfg).emulate(traj, seed=5, models=["CAN_ESM5"])
    assert fresh.frame[pd_cols].equals(second.frame[pd_cols])
