"""Window extraction: center anchoring, edge padding, error handling."""

from __future__ import annotations

import numpy as np
import pytest

from tyler.errors import ConfigurationError, DataError
from tyler.matching.windows import extract_window

TRAJ = np.arange(10, dtype=float)  # 0..9


def test_w1_is_identity():
    window, tp = extract_window(TRAJ, 4, 1)
    assert tp == 0
    np.testing.assert_array_equal(window, [4.0])


def test_odd_window_is_centered():
    window, tp = extract_window(TRAJ, 4, 3)
    assert tp == 1
    np.testing.assert_array_equal(window, [3.0, 4.0, 5.0])

    window, tp = extract_window(TRAJ, 4, 5)
    assert tp == 2
    np.testing.assert_array_equal(window, [2.0, 3.0, 4.0, 5.0, 6.0])


def test_even_window_target_right_of_center():
    window, tp = extract_window(TRAJ, 4, 2)
    assert tp == 1
    np.testing.assert_array_equal(window, [3.0, 4.0])

    window, tp = extract_window(TRAJ, 4, 4)
    assert tp == 2
    np.testing.assert_array_equal(window, [2.0, 3.0, 4.0, 5.0])


def test_edge_padding_left():
    window, tp = extract_window(TRAJ, 0, 5)
    assert tp == 2
    np.testing.assert_array_equal(window, [0.0, 0.0, 0.0, 1.0, 2.0])

    window, tp = extract_window(TRAJ, 1, 5)
    np.testing.assert_array_equal(window, [0.0, 0.0, 1.0, 2.0, 3.0])


def test_edge_padding_right():
    window, tp = extract_window(TRAJ, 9, 5)
    assert tp == 2
    np.testing.assert_array_equal(window, [7.0, 8.0, 9.0, 9.0, 9.0])

    window, tp = extract_window(TRAJ, 8, 5)
    np.testing.assert_array_equal(window, [6.0, 7.0, 8.0, 9.0, 9.0])


@pytest.mark.parametrize("window_size", [1, 2, 3, 5, 9])
def test_target_position_always_holds_anchor_value(window_size):
    for index in range(TRAJ.size):
        window, tp = extract_window(TRAJ, index, window_size)
        assert window.shape == (window_size,)
        assert tp == window_size // 2
        assert window[tp] == TRAJ[index]


def test_window_larger_than_trajectory_pads_both_sides():
    window, tp = extract_window(np.array([1.0, 2.0]), 0, 9)
    assert tp == 4
    np.testing.assert_array_equal(window, [1.0] * 5 + [2.0] * 4)


def test_empty_trajectory_raises():
    with pytest.raises(DataError):
        extract_window(np.array([]), 0, 3)


def test_index_out_of_range_raises():
    with pytest.raises(DataError):
        extract_window(TRAJ, 10, 3)
    with pytest.raises(DataError):
        extract_window(TRAJ, -1, 3)


def test_bad_window_size_raises():
    with pytest.raises(ConfigurationError):
        extract_window(TRAJ, 4, 0)


def test_non_1d_trajectory_raises():
    with pytest.raises(DataError):
        extract_window(np.zeros((3, 3)), 0, 3)
