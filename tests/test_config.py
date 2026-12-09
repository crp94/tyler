"""Validation behaviour of tyler.config.EmulatorConfig."""

import pytest

from tyler.config import EmulatorConfig
from tyler.errors import ConfigurationError


def test_defaults_are_valid_paper_operating_point():
    cfg = EmulatorConfig()
    assert cfg.window_size == 3
    assert cfg.magnitude_weight + cfg.gradient_weight == pytest.approx(1.0)
    assert cfg.historical_model_filter is True
    assert cfg.effective_spline_degree == 1  # min(3, max(1, 3-2))


def test_effective_spline_degree_rule():
    assert EmulatorConfig(window_size=1).effective_spline_degree == 1
    assert EmulatorConfig(window_size=5).effective_spline_degree == 3
    assert EmulatorConfig(window_size=9).effective_spline_degree == 3
    assert EmulatorConfig(window_size=5, spline_degree=2).effective_spline_degree == 2


@pytest.mark.parametrize(
    "kwargs",
    [
        {"window_size": 0},
        {"magnitude_weight": -0.1},
        {"magnitude_weight": 0.0, "gradient_weight": 0.0},
        {"temporal_weighting": "sideways"},
        {"year_range": (2101, 2000)},
        {"year_range": (1700, 2100)},
        {"year_range": (1950, 2500)},
        {"active_scenarios": ("ssp999",)},
        {"active_scenarios": ()},
        {"max_temperature_distance": 0.0},
        {"top_k": 0},
        {"weight_kernel": "gaussian"},
        {"weight_temperature": 0.0},
        {"n_samples": 0},
        {"model_sampling": "roulette"},
        {"window_size": 5, "spline_degree": 5},
    ],
)
def test_invalid_configs_raise(kwargs):
    with pytest.raises(ConfigurationError):
        EmulatorConfig(**kwargs)


def test_frozen():
    cfg = EmulatorConfig()
    with pytest.raises(Exception):
        cfg.window_size = 7  # type: ignore[misc]


# ---------------------------------------------------------------- TYLER v1.2


def test_v12_defaults(monkeypatch):
    monkeypatch.delenv("TYLER_MATCHING_BACKEND", raising=False)
    cfg = EmulatorConfig()
    assert cfg.matching_backend == "exact"
    assert cfg.splice_historical_windows is True


def test_splice_flag_must_be_bool():
    with pytest.raises(ConfigurationError, match="splice_historical_windows"):
        EmulatorConfig(splice_historical_windows=1)  # type: ignore[arg-type]


def test_frozen_v1_0_preset(monkeypatch):
    monkeypatch.setenv("TYLER_MATCHING_BACKEND", "lattice")
    monkeypatch.setenv("TYLER_BATCH_TENSORIZATION", "true")
    cfg = EmulatorConfig.frozen_v1_0()
    assert cfg.matching_backend == "exact"
    assert cfg.splice_historical_windows is False
    assert cfg.batch_tensorization is False
    assert (cfg.window_size, cfg.spline_degree, cfg.effective_spline_degree) == (3, None, 1)
    assert (cfg.magnitude_weight, cfg.gradient_weight) == (0.75, 0.25)
    assert (cfg.temporal_weighting, cfg.center_weight_strength) == ("center", 2.0)
    assert cfg.year_range == (1950, 2100)
    assert (cfg.top_k, cfg.n_samples, cfg.model_sampling) == (1, 1, "per_member")
    assert cfg.max_temperature_distance == 2.0
    assert cfg.level_space == "absolute"
    assert cfg.drawdown_weight == 0.0 and cfg.asymmetric_slope_weight == 0.0
    assert cfg.sequence_matching == "independent"
    assert cfg.cooling_match_policy == "ignore"
    assert cfg.gradient_spec().is_default
    # overrides apply and are validated
    sub = EmulatorConfig.frozen_v1_0(active_scenarios=("ssp126",))
    assert sub.active_scenarios == ("ssp126",) and sub.splice_historical_windows is False
    with pytest.raises(ConfigurationError):
        EmulatorConfig.frozen_v1_0(not_a_field=1)
    with pytest.raises(ConfigurationError):
        EmulatorConfig.frozen_v1_0(window_size=0)
