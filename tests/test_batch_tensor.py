"""Tests for Option 4: Full Batch Tensorization (vectorized multi-trajectory BLAS matching)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tyler.config import EmulatorConfig
from tyler.emulator import TylerEmulator
from tyler.errors import ConfigurationError
from tyler.io.gts import EmulatorLibrary
from tyler.io.trajectories import Trajectory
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
def sample_library(tmp_path_factory) -> EmulatorLibrary:
    return make_library(
        tmp_path_factory.mktemp("gts_batch"),
        {
            "CAN_ESM5": {"ssp126": ramp(1950, 2050, 12.0, 0.02)},
            "UK_ESM1": {"ssp126": ramp(1950, 2050, 12.01, 0.02)},
        },
    )


def test_batch_tensorization_parity_with_sequential(sample_library):
    t1 = Trajectory(np.linspace(12.5, 13.0, 10), start_year=2000, name="t1")
    t2 = Trajectory(np.linspace(12.8, 13.5, 10), start_year=2005, name="t2")
    t3 = Trajectory(np.linspace(12.2, 12.9, 12), start_year=1995, name="t3")
    trajectories = [t1, t2, t3]

    cfg_seq = EmulatorConfig(
        window_size=3,
        active_scenarios=("ssp126",),
        batch_tensorization=False,
        top_k=3,
        n_samples=4,
    )
    cfg_batched = EmulatorConfig(
        window_size=3,
        active_scenarios=("ssp126",),
        batch_tensorization=True,
        batch_chunk_size=4,  # Intentionally small to exercise multi-chunk logic
        top_k=3,
        n_samples=4,
    )

    em_seq = TylerEmulator(sample_library, cfg_seq)
    em_batched = TylerEmulator(sample_library, cfg_batched)

    res_seq = em_seq.emulate_batch(trajectories, seed=42)
    res_batched = em_batched.emulate_batch(trajectories, seed=42)

    assert len(res_seq) == len(res_batched) == 3
    for i in range(3):
        assert res_seq[i].input_name == res_batched[i].input_name
        pd.testing.assert_frame_equal(res_seq[i].frame, res_batched[i].frame, check_exact=True)


def test_batch_chunk_size_invariance(sample_library):
    t1 = Trajectory(np.linspace(12.4, 13.2, 15), start_year=2000, name="t1")
    t2 = Trajectory(np.linspace(12.6, 13.4, 15), start_year=2005, name="t2")
    trajectories = [t1, t2]

    res_k1 = TylerEmulator(
        sample_library,
        EmulatorConfig(
            window_size=3,
            active_scenarios=("ssp126",),
            batch_tensorization=True,
            batch_chunk_size=1,
            top_k=1,
            n_samples=1,
        ),
    ).emulate_batch(trajectories, seed=10)

    res_k100 = TylerEmulator(
        sample_library,
        EmulatorConfig(
            window_size=3,
            active_scenarios=("ssp126",),
            batch_tensorization=True,
            batch_chunk_size=100,
            top_k=1,
            n_samples=1,
        ),
    ).emulate_batch(trajectories, seed=10)

    for i in range(len(trajectories)):
        pd.testing.assert_frame_equal(res_k1[i].frame, res_k100[i].frame, check_exact=True)


def test_batch_tensorization_env_var(monkeypatch):
    monkeypatch.setenv("TYLER_BATCH_TENSORIZATION", "true")
    cfg = EmulatorConfig()
    assert cfg.batch_tensorization is True

    monkeypatch.setenv("TYLER_BATCH_TENSORIZATION", "false")
    cfg2 = EmulatorConfig()
    assert cfg2.batch_tensorization is False


def test_batch_error_handling(sample_library):
    emulator = TylerEmulator(sample_library, EmulatorConfig(active_scenarios=("ssp126",)))

    # Empty list returns empty list
    assert emulator.emulate_batch([], seed=1) == []

    # Mismatched start_years
    t1 = np.array([12.5, 12.6, 12.7])
    with pytest.raises(ConfigurationError, match="start_years length"):
        emulator.emulate_batch([t1, t1], seed=1, start_years=[2000])

    # Missing start_years when raw arrays passed
    with pytest.raises(ConfigurationError, match="start_year is required"):
        emulator.emulate_batch([t1], seed=1)


def test_asymmetric_slope_w1_without_drawdown_matches_match_window(sample_library):
    """Regression: the W=1 asymmetric-slope branch of the tensor matcher read
    ``cand_dd`` (None when drawdown_weight == 0) and crashed; it must score
    exactly like match_window, which reads the library drawdown directly."""
    from tyler.matching.matcher import match_trajectories_tensor_batch, match_window

    wl = sample_library.window_library(1)
    temps = np.array([12.3, 12.5, 12.7, 12.9])
    slopes = np.array([-0.02, 0.01, -0.03, -0.01])
    windows = [(np.array([t]), 0) for t in temps]
    kw = dict(
        magnitude_weight=1.0,
        gradient_weight=0.0,
        drawdown_weight=0.0,
        asymmetric_slope_weight=0.5,
        year_range=(1950, 2050),
        top_k=5,
    )
    batch = match_trajectories_tensor_batch(
        windows, wl, "CAN_ESM5", input_slopes=slopes, **kw
    )
    for (w, pos), slope, got in zip(windows, slopes, batch):
        ref = match_window(w, pos, wl, "CAN_ESM5", input_slope=float(slope), **kw)
        assert [(c.scenario, c.year) for c in got] == [(c.scenario, c.year) for c in ref]
        np.testing.assert_allclose(got.distances, ref.distances, rtol=0, atol=1e-12)
    # the penalty is actually applied on the cooling steps (all ramp windows
    # are on the warming leg, drawdown == 0)
    plain = match_trajectories_tensor_batch(
        windows, wl, "CAN_ESM5", input_slopes=slopes, **{**kw, "asymmetric_slope_weight": 0.0}
    )
    assert batch[0].best().distance == pytest.approx(plain[0].best().distance + 0.5)
    assert batch[1].best().distance == pytest.approx(plain[1].best().distance)
