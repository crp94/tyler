"""Unit tests for adaptive softmax temperature and effective sample size (ESS)."""

import numpy as np
import pytest

from tyler.config import EmulatorConfig
from tyler.ensemble import (
    candidate_weights,
    effective_sample_size,
    sample_indices,
    solve_adaptive_temperature,
)
from tyler.errors import ConfigurationError


def test_effective_sample_size_pure_argmin():
    # Pure 1-hot vector -> ESS = 1.0
    w = np.array([1.0, 0.0, 0.0, 0.0])
    assert pytest.approx(effective_sample_size(w)) == 1.0


def test_effective_sample_size_uniform():
    # K uniform entries -> ESS = K
    k = 5
    w = np.full(k, 1.0 / k)
    assert pytest.approx(effective_sample_size(w)) == 5.0


def test_solve_adaptive_temperature_convergence():
    distances = np.array([0.0, 0.05, 0.12, 0.30, 0.85])
    target_ess = 2.5
    tau = solve_adaptive_temperature(distances, target_ess)
    weights = candidate_weights(distances, temperature=tau)
    ess = effective_sample_size(weights)
    assert pytest.approx(ess, abs=1e-2) == target_ess


def test_solve_adaptive_temperature_edge_cases():
    distances = np.array([0.1, 0.2, 0.3, 0.4])
    # Target ESS close to 1
    tau_low = solve_adaptive_temperature(distances, target_ess=1.01)
    w_low = candidate_weights(distances, temperature=tau_low)
    assert effective_sample_size(w_low) < 1.1

    # Target ESS >= K (4 candidates)
    tau_high = solve_adaptive_temperature(distances, target_ess=4.0)
    w_high = candidate_weights(distances, temperature=tau_high)
    assert pytest.approx(effective_sample_size(w_high), abs=0.1) == 4.0


def test_candidate_weights_target_ess():
    distances = np.array([0.0, 0.1, 0.2, 0.5])
    weights = candidate_weights(distances, target_ess=2.0)
    assert pytest.approx(effective_sample_size(weights), abs=1e-2) == 2.0


def test_sample_indices_with_target_ess():
    rng = np.random.default_rng(42)
    distances = np.array([0.0, 0.02, 0.5, 0.9])
    draws = sample_indices(distances, 1000, rng, target_ess=1.5)
    # The first two candidates (closest) should dominate draws
    unique, counts = np.unique(draws, return_counts=True)
    assert set(unique).issubset({0, 1, 2, 3})
    counts_dict = dict(zip(unique, counts))
    assert counts_dict.get(0, 0) > counts_dict.get(2, 0)


def test_config_validation_adaptive_temperature():
    with pytest.raises(ConfigurationError, match="adaptive_temperature"):
        EmulatorConfig(adaptive_temperature="invalid_mode")

    with pytest.raises(ConfigurationError, match="target_ess must be a float > 1.0"):
        EmulatorConfig(adaptive_temperature="target_ess", target_ess=None)

    with pytest.raises(ConfigurationError, match="target_ess must be a float > 1.0"):
        EmulatorConfig(adaptive_temperature="target_ess", target_ess=1.0)

    cfg = EmulatorConfig(adaptive_temperature="target_ess", target_ess=2.5)
    assert cfg.adaptive_temperature == "target_ess"
    assert cfg.target_ess == 2.5
