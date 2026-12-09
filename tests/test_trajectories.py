"""Tests for tyler.io.trajectories."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from tyler.errors import DataError
from tyler.io.trajectories import (
    GSAT_MAX,
    GSAT_MIN,
    Trajectory,
    add_noise,
    load_trajectory,
)

VALUES = 14.4 + 0.01 * np.arange(101)


class TestLoading:
    def test_txt_with_comments_and_blanks(self, tmp_path):
        path = tmp_path / "demo_q_50_2000_2100_gsat.txt"
        lines = ["# absolute GSAT, degC", ""]
        lines += [f"{v:.6f}" for v in VALUES[:5]]
        lines += ["  ", "14.5  # inline comment"]
        path.write_text("\n".join(lines) + "\n")
        traj = load_trajectory(path, start_year=2000)
        np.testing.assert_allclose(traj.values[:5], VALUES[:5], atol=1e-6)
        assert traj.values[5] == pytest.approx(14.5)
        assert len(traj) == 6
        assert traj.name == "demo_q_50_2000_2100_gsat"
        assert traj.start_year == 2000
        np.testing.assert_array_equal(traj.years, np.arange(2000, 2006))
        assert traj.end_year == 2005

    def test_npy(self, tmp_path):
        path = tmp_path / "demo.npy"
        np.save(path, VALUES)
        traj = load_trajectory(path, start_year=2000)
        np.testing.assert_allclose(traj.values, VALUES)
        assert traj.name == "demo"

    def test_list_and_ndarray(self):
        for src in (list(VALUES[:10]), VALUES[:10], tuple(VALUES[:10])):
            traj = load_trajectory(src, start_year=2000)
            np.testing.assert_allclose(traj.values, VALUES[:10])
            assert traj.name == "array"

    def test_explicit_name_overrides(self, tmp_path):
        traj = load_trajectory([14.0, 14.1], start_year=2000, name="witch_D")
        assert traj.name == "witch_D"


class TestValidation:
    def test_missing_file(self, tmp_path):
        with pytest.raises(DataError, match="not found"):
            load_trajectory(tmp_path / "nope.txt", start_year=2000)

    def test_unsupported_suffix(self, tmp_path):
        path = tmp_path / "demo.csv"
        path.write_text("14.4\n")
        with pytest.raises(DataError, match="Unsupported trajectory file format"):
            load_trajectory(path, start_year=2000)

    def test_unparseable_line_reports_position(self, tmp_path):
        path = tmp_path / "bad.txt"
        path.write_text("14.4\nnot-a-number\n")
        with pytest.raises(DataError, match="bad.txt:2"):
            load_trajectory(path, start_year=2000)

    def test_empty_txt(self, tmp_path):
        path = tmp_path / "empty.txt"
        path.write_text("# only comments\n\n")
        with pytest.raises(DataError, match="no temperature values"):
            load_trajectory(path, start_year=2000)

    def test_nan_rejected(self):
        with pytest.raises(DataError, match="NaN"):
            load_trajectory([14.4, float("nan"), 14.6], start_year=2000)

    def test_inf_rejected(self):
        with pytest.raises(DataError, match="NaN"):
            load_trajectory([14.4, float("inf")], start_year=2000)

    def test_out_of_range_is_error_not_warning(self):
        """Legacy printed a warning outside 5-25 degC; now a hard DataError."""
        with pytest.raises(DataError, match="absolute GSAT"):
            load_trajectory([1.5, 2.0, 2.5], start_year=2000)  # anomalies
        with pytest.raises(DataError, match="absolute GSAT"):
            load_trajectory([14.4, GSAT_MAX + 1.0], start_year=2000)
        # boundary values pass
        load_trajectory([GSAT_MIN, GSAT_MAX], start_year=2000)

    def test_non_1d_rejected(self):
        with pytest.raises(DataError, match="1-D"):
            load_trajectory(np.ones((2, 3)) * 14.0, start_year=2000)

    def test_unsupported_type(self):
        with pytest.raises(DataError, match="Unsupported trajectory input type"):
            load_trajectory({"a": 1}, start_year=2000)


class TestTrajectoryImmutability:
    def test_frozen_dataclass(self):
        traj = Trajectory(VALUES[:5], start_year=2000, name="x")
        with pytest.raises(dataclasses.FrozenInstanceError):
            traj.start_year = 1999

    def test_values_read_only_and_copied(self):
        src = VALUES[:5].copy()
        traj = Trajectory(src, start_year=2000)
        with pytest.raises(ValueError):
            traj.values[0] = 0.0
        src[0] = 0.0  # mutating the source must not reach the trajectory
        assert traj.values[0] == pytest.approx(VALUES[0])

    def test_constructor_validates(self):
        with pytest.raises(DataError):
            Trajectory(np.array([]), start_year=2000)
        with pytest.raises(DataError):
            Trajectory(np.array([np.nan]), start_year=2000)


class TestAddNoise:
    def test_deterministic_with_fixed_generator(self):
        traj = load_trajectory(VALUES, start_year=2000, name="clean")
        a = add_noise(traj, 0.05, np.random.default_rng(42))
        b = add_noise(traj, 0.05, np.random.default_rng(42))
        np.testing.assert_array_equal(a.values, b.values)
        c = add_noise(traj, 0.05, np.random.default_rng(43))
        assert not np.array_equal(a.values, c.values)

    def test_never_mutates_input(self):
        traj = load_trajectory(VALUES, start_year=2000, name="clean")
        before = traj.values.copy()
        noisy = add_noise(traj, 0.05, np.random.default_rng(0))
        np.testing.assert_array_equal(traj.values, before)
        assert noisy is not traj
        assert not np.array_equal(noisy.values, before)
        assert noisy.start_year == traj.start_year
        assert noisy.name == "clean_noisy"

    def test_zero_std_is_identity(self):
        traj = load_trajectory(VALUES[:10], start_year=2000)
        noisy = add_noise(traj, 0.0, np.random.default_rng(0))
        np.testing.assert_array_equal(noisy.values, traj.values)

    def test_requires_generator(self):
        traj = load_trajectory(VALUES[:10], start_year=2000)
        with pytest.raises(TypeError, match="Generator"):
            add_noise(traj, 0.05, 42)  # seeds are not allowed: explicit rng only

    def test_negative_std_rejected(self):
        traj = load_trajectory(VALUES[:10], start_year=2000)
        with pytest.raises(ValueError, match="non-negative"):
            add_noise(traj, -0.1, np.random.default_rng(0))
