"""Unit tests for tyler.ensemble (candidate sampling + RNG spawning)."""

from __future__ import annotations

import numpy as np
import pytest

from tyler.ensemble import candidate_weights, sample_indices, spawn_rngs
from tyler.errors import ConfigurationError

# ---------------------------------------------------------------------------
# candidate_weights
# ---------------------------------------------------------------------------


def test_softmax_weights_hand_computed():
    d = np.array([0.0, 0.05, 0.2])
    w = candidate_weights(d, kernel="softmax", temperature=0.05)
    raw = np.exp(-(d - d.min()) / 0.05)  # [1, e^-1, e^-4]
    np.testing.assert_allclose(w, raw / raw.sum(), rtol=1e-14)
    assert w.sum() == pytest.approx(1.0, abs=1e-14)
    assert w[0] > w[1] > w[2] > 0


def test_softmax_argmin_recovery_unique_min():
    # tau -> 0: off-minimum weights underflow exactly to 0.
    w = candidate_weights(np.array([0.3, 0.1, 0.2]), temperature=1e-9)
    np.testing.assert_array_equal(w, [0.0, 1.0, 0.0])


def test_softmax_argmin_recovery_ties_split_evenly():
    w = candidate_weights(np.array([0.5, 0.1, 0.1, 0.9]), temperature=1e-9)
    np.testing.assert_array_equal(w, [0.0, 0.5, 0.5, 0.0])


def test_uniform_kernel_equal_weights():
    w = candidate_weights(np.array([3.0, 1.0, 2.0, 9.0]), kernel="uniform")
    np.testing.assert_array_equal(w, np.full(4, 0.25))


def test_infinite_distance_gets_zero_weight_under_both_kernels():
    d = np.array([1.0, np.inf, 2.0])
    w_uni = candidate_weights(d, kernel="uniform")
    np.testing.assert_array_equal(w_uni, [0.5, 0.0, 0.5])
    w_soft = candidate_weights(d, kernel="softmax", temperature=1.0)
    assert w_soft[1] == 0.0
    assert w_soft.sum() == pytest.approx(1.0, abs=1e-14)
    assert w_soft[0] > w_soft[2] > 0


@pytest.mark.parametrize("bad_temp", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_temperature_raises(bad_temp):
    with pytest.raises(ConfigurationError):
        candidate_weights(np.array([1.0, 2.0]), temperature=bad_temp)


def test_invalid_kernel_raises():
    with pytest.raises(ConfigurationError):
        candidate_weights(np.array([1.0, 2.0]), kernel="banana")


@pytest.mark.parametrize(
    "bad",
    [
        np.array([]),
        np.array([[1.0, 2.0]]),
        np.array([1.0, np.nan]),
        np.array([1.0, -np.inf]),
        np.array([np.inf, np.inf]),
    ],
)
def test_invalid_distances_raise(bad):
    with pytest.raises(ValueError):
        candidate_weights(bad)


# ---------------------------------------------------------------------------
# sample_indices
# ---------------------------------------------------------------------------


def test_sample_indices_shape_range_and_determinism():
    d = np.array([0.2, 0.1, 0.3, 0.15])
    a = sample_indices(d, 64, np.random.default_rng(123), temperature=0.1)
    b = sample_indices(d, 64, np.random.default_rng(123), temperature=0.1)
    assert a.shape == (64,)
    assert np.issubdtype(a.dtype, np.integer)
    assert a.min() >= 0 and a.max() < d.size
    np.testing.assert_array_equal(a, b)
    c = sample_indices(d, 64, np.random.default_rng(124), temperature=0.1)
    assert not np.array_equal(a, c)


def test_sample_indices_argmin_limit_unique_min():
    # tau -> 0 with a unique minimum: every draw is the argmin, exactly.
    d = np.array([0.4, 0.1, 0.3])
    draws = sample_indices(d, 2000, np.random.default_rng(0), temperature=1e-9)
    np.testing.assert_array_equal(draws, np.full(2000, 1))


def test_sample_indices_argmin_limit_ties_split_evenly():
    d = np.array([0.1, 0.1, 0.7])
    draws = sample_indices(d, 4000, np.random.default_rng(1), temperature=1e-9)
    freq = np.bincount(draws, minlength=3) / draws.size
    assert freq[2] == 0.0
    assert freq[0] == pytest.approx(0.5, abs=0.05)
    assert freq[1] == pytest.approx(0.5, abs=0.05)


def test_sample_indices_validation():
    d = np.array([0.1, 0.2])
    with pytest.raises(ConfigurationError):
        sample_indices(d, 0, np.random.default_rng(0))
    with pytest.raises(TypeError):
        sample_indices(d, 1, rng=42)  # type: ignore[arg-type]


def test_sample_indices_leaves_global_rng_untouched():
    np.random.seed(777)
    state_before = np.random.get_state()[1].copy()
    sample_indices(np.array([0.1, 0.2, 0.3]), 100, np.random.default_rng(5))
    np.testing.assert_array_equal(np.random.get_state()[1], state_before)


# ---------------------------------------------------------------------------
# spawn_rngs
# ---------------------------------------------------------------------------


def test_spawn_rngs_order_stable_for_int_seed():
    # Spawning 5 then using the first 3 must equal spawning 3 outright.
    five = spawn_rngs(42, 5)
    three = spawn_rngs(42, 3)
    for a, b in zip(three, five[:3]):
        np.testing.assert_array_equal(a.random(8), b.random(8))


def test_spawn_rngs_streams_are_distinct():
    rngs = spawn_rngs(42, 4)
    draws = [r.random(6) for r in rngs]
    for i in range(4):
        for j in range(i + 1, 4):
            assert not np.array_equal(draws[i], draws[j])


def test_spawn_rngs_from_generator_parent():
    parent = np.random.default_rng(7)
    rngs = spawn_rngs(parent, 3)
    assert len(rngs) == 3
    assert all(isinstance(r, np.random.Generator) for r in rngs)
    a, b, c = (r.random(4) for r in rngs)
    assert not np.array_equal(a, b) and not np.array_equal(b, c)


def test_spawn_rngs_edge_counts():
    assert spawn_rngs(0, 0) == []
    with pytest.raises(ConfigurationError):
        spawn_rngs(0, -1)
