"""TYLER — Tyler, the Emulator.

Trajectory-aware lookup-table emulation of subnational climate-extreme
indicators, with closed-form GMT->indicator surrogates for integrated
assessment models.

Public API
----------
Core pipeline: :class:`EmulatorLibrary` (GTS reference temperatures) +
:class:`EmulatorConfig` -> :class:`TylerEmulator` ->
:class:`EmulationResult` -> :func:`project_indicators` against an
:class:`IndicatorStore` -> :class:`IndicatorProjection`. Inputs are
:class:`Trajectory` objects (see :func:`load_trajectory`). Ensemble
sampling primitives live in :mod:`tyler.ensemble`, the paper's metric
layer (M1-M5) in :mod:`tyler.metrics`; the most-used functions are
re-exported here. Lower-level building blocks (matching, splines,
surrogates, stress suite) remain importable from their submodules.
"""

from __future__ import annotations

__version__ = "1.0.0"

from .config import EmulatorConfig
from .calibration import SplitConformalInterval
from .residual import RidgeResidualCorrector
from .errors import (
    ConfigurationError,
    DataError,
    MatchingError,
    TylerError,
)
from .ensemble import candidate_weights, sample_indices, spawn_rngs
from .indicator_sets import IndicatorSet, IndicatorSpec, get_indicator_set
from .io.gdl import FeasibilityMask, IndicatorStore
from .io.gts import EmulatorLibrary
from .io.trajectories import Trajectory, add_noise, load_trajectory
from .input_noise import gmt_noise, with_gmt_noise
from .metrics import (
    branch_area,
    coverage,
    crps_ensemble,
    crpss,
    gmt_match_metrics,
    hysteresis_delta,
    hysteresis_agreement,
    indicator_metrics,
    indicator_error_decomposition,
    interval_from_members,
    loop_area,
    path_integral_area,
    rank_histogram,
    skill_score,
    spread_error_expected,
    spread_error_ratio,
    temporal_consistency_metrics,
)
from .emulator import EmulationResult, TylerEmulator
from .projections import IndicatorProjection, project_indicators

__all__ = [
    "__version__",
    # configuration & errors
    "EmulatorConfig",
    "SplitConformalInterval",
    "RidgeResidualCorrector",
    "TylerError",
    "ConfigurationError",
    "DataError",
    "MatchingError",
    # data layer
    "EmulatorLibrary",
    "IndicatorStore",
    "IndicatorSet",
    "IndicatorSpec",
    "get_indicator_set",
    "FeasibilityMask",
    "Trajectory",
    "load_trajectory",
    "add_noise",
    "gmt_noise",
    "with_gmt_noise",
    # emulation core
    "TylerEmulator",
    "EmulationResult",
    "project_indicators",
    "IndicatorProjection",
    # ensemble sampling
    "candidate_weights",
    "sample_indices",
    "spawn_rngs",
    # metrics (M1-M5 highlights)
    "gmt_match_metrics",
    "temporal_consistency_metrics",
    "indicator_metrics",
    "indicator_error_decomposition",
    "skill_score",
    "hysteresis_delta",
    "hysteresis_agreement",
    "branch_area",
    "path_integral_area",
    "loop_area",  # deprecated alias of path_integral_area
    "crps_ensemble",
    "coverage",
    "interval_from_members",
    "rank_histogram",
    "spread_error_ratio",
    "spread_error_expected",
    "crpss",
]
