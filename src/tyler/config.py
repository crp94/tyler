"""Emulator configuration.

Defaults are the published TYLER operating point: centred 3-year windows
(W=3), level/slope cost weights 0.75/0.25 with centre-Gaussian weighting
inside the window, the exact matcher, SSP candidate windows spliced onto
each donor's historical run across the 2014/2015 seam, and reachable
series-edge years. Every opt-in extension (drawdown term, sequence/Viterbi
matching, gradient variants, match cache, ...) is off by default.
:meth:`EmulatorConfig.frozen_v1_0` returns the earlier operating point
(no seam splice, no edge windows) with every field pinned.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from .errors import ConfigurationError
from .matching.gradients import (
    GRADIENT_FEATURES,
    GRADIENT_NORMALIZATIONS,
    GradientSpec,
)
from .naming import SCENARIOS_BY_NAME

__all__ = ["EmulatorConfig", "DEFAULT_ACTIVE_SCENARIOS"]

#: Scenarios active by default: everything with indicator data in the GDL
#: store (hist-natural has none; ssp460 is empty in the indicator DB).
DEFAULT_ACTIVE_SCENARIOS: tuple[str, ...] = (
    "historical", "ssp119", "ssp126", "ssp245", "ssp370", "ssp534", "ssp585",
)

_TEMPORAL_WEIGHTINGS = ("uniform", "center", "recent", "early")
_WEIGHT_KERNELS = ("softmax", "uniform")
_MODEL_SAMPLING = ("per_year", "per_member", "fixed")
_SEQUENCE_MATCHING = ("independent", "dp")
_LEVEL_SPACES = ("absolute", "historical_anomaly")
_COOLING_MATCH_POLICIES = ("ignore", "require", "prefer")
_ADAPTIVE_TEMPERATURES = ("fixed", "target_ess")
_MATCHING_BACKENDS = ("exact", "lattice")



@dataclass(frozen=True, slots=True)
class EmulatorConfig:
    """Immutable configuration for :class:`tyler.emulator.TylerEmulator`.

    Matching
    --------
    window_size
        Number of consecutive years in the matching window (W). 1 = pure
        level matching; the paper default is 3.
    spline_degree
        Degree of the gradient spline; ``None`` auto-selects
        ``min(3, max(1, window_size - 2))`` (legacy rule).
    magnitude_weight / gradient_weight
        Weights of the level and trend terms of the matching cost.
    drawdown_weight
        Weight of the drawdown (overshoot-state) matching term
        (TYLER v1.1). 0.0 (default) reproduces the v1.0 cost exactly;
        > 0 adds ``drawdown_weight * |dd_input(t) - dd_candidate|``
        where dd is the running-max drawdown of the smoothed GMT
        series (:func:`tyler.io.gts.smoothed_drawdown`, fixed 21-year
        centered smoothing — the harness's nearest-year convention).
    temporal_weighting / center_weight_strength
        Within-window weighting of the level term ("center" = Gaussian
        centred on the target year with strength gamma).
    gradient_window
        TYLER v2 (direction G-a): centered window (years) over which the
        gradient features are computed, decoupled from the level window.
        ``None`` (default) uses ``window_size`` — the v1.x behaviour.
        Spline gradient features only.
    gradient_normalization
        TYLER v2 (G-b): ``"library_std"`` standardizes every gradient
        feature dimension by its standard deviation across the donor
        model's candidate windows before the L2 distance (slope degC/yr
        and curvature degC/yr^2 otherwise mix raw units). ``"none"``
        (default) is the raw v1.x distance.
    gradient_features
        TYLER v2 (G-c): ``"spline"`` (default, v1.x derivative-spline
        coefficients) or ``"multiscale"`` (least-squares slopes over 3/11/
        31-year centered windows + one 11-year curvature term; see
        :mod:`tyler.matching.gradients`).
    gradient_presmooth
        TYLER v2 (G-d): centered rolling-mean smoothing (odd years,
        ``min_periods=1`` edge semantics) applied to the series before
        gradient features are computed — the level term always sees raw
        temperatures. 0 (default) = off.
    sequence_matching / switch_penalty / jump_penalty / sequence_top_m
        TYLER v2 (direction S): ``"independent"`` (default) picks every
        year's candidate independently (v1.x). ``"dp"`` selects, per
        donor model, the joint path over years minimizing match cost plus
        transition penalties via Viterbi DP over the per-year
        top-``sequence_top_m`` candidates: ``switch_penalty`` per donor
        (model, scenario)-curve change between consecutive years,
        ``jump_penalty`` per |Delta matched_year - 1| within the same
        curve (see :mod:`tyler.matching.sequence`). Zero penalties
        reproduce independent matching exactly. Ensemble members in dp
        mode are whole-path Gibbs samples at ``weight_temperature``
        (``weight_kernel`` is ignored); ``model_sampling="per_year"`` is
        incompatible with dp.
    year_range
        Inclusive (start, end) years admissible for matched windows.
    active_scenarios
        Canonical scenario names the matcher may draw from.
    max_temperature_distance
        Candidate pool tolerance in degC; if no candidate is within it,
        the single closest feasible candidate is used (legacy fallback).
    historical_model_filter
        If True (default), historical indicator retrieval is filtered by
        model like the SSPs. Must be True for leave-one-model-out runs
        (prevents held-out-model leakage through historical rows).

    Ensemble / UQ
    -------------
    top_k
        Candidate pool size per (time step, model); ``None`` keeps every
        admissible candidate. 1 with n_samples=1 reproduces the legacy
        deterministic argmin.
    weight_kernel / weight_temperature
        Member-draw weights over the pool: ``softmax`` uses
        exp(-(d - d_min)/tau) with tau = weight_temperature; ``uniform``
        ignores distances. tau -> 0 recovers the argmin.
    n_samples
        Number of ensemble members to draw.
    model_sampling
        "per_member" (default): one donor model per member;
        "per_year": legacy behaviour (fresh model each time step);
        "fixed": caller pins the model.
    """

    window_size: int = 3
    spline_degree: int | None = None
    magnitude_weight: float = 0.75
    gradient_weight: float = 0.25
    drawdown_weight: float = 0.0
    temporal_weighting: str = "center"
    center_weight_strength: float = 2.0
    year_range: tuple[int, int] = (1950, 2100)
    active_scenarios: tuple[str, ...] = field(default=DEFAULT_ACTIVE_SCENARIOS)
    max_temperature_distance: float | None = 2.0
    historical_model_filter: bool = True

    # Opt-in matching coordinate.  ``absolute`` is the published TYLER
    # operating point.  ``historical_anomaly`` subtracts the mean over
    # ``reference_period`` from both the input trajectory and each donor's
    # historical curve before scoring the level term; gradients are invariant
    # to a constant offset and are therefore unchanged.
    level_space: str = "absolute"
    reference_period: tuple[int, int] = (1995, 2014)
    # Opt-in abstention guard: on an input cooling leg, ``require`` rejects
    # non-cooling donor windows.  If none remain matching raises instead of
    # silently borrowing a warming analogue.
    cooling_match_policy: str = "ignore"

    gradient_window: int | None = None
    gradient_normalization: str = "none"
    gradient_features: str = "spline"
    gradient_presmooth: int = 0

    sequence_matching: str = "independent"
    switch_penalty: float = 0.0
    jump_penalty: float = 0.0
    sequence_top_m: int = 30

    asymmetric_slope_weight: float = 0.0
    ensemble_leg_filter: bool = False

    top_k: int | None = 1
    weight_kernel: str = "softmax"
    weight_temperature: float = 0.05
    adaptive_temperature: str = "fixed"
    target_ess: float | None = None
    n_samples: int = 1
    model_sampling: str = "per_member"

    # Acceleration flags & options (Options 3 & 4)
    batch_tensorization: bool = field(
        default_factory=lambda: os.environ.get("TYLER_BATCH_TENSORIZATION", "false").lower()
        in ("true", "1", "yes")
    )
    batch_chunk_size: int = 256
    # TYLER v1.2: the exact matcher is the default. ``"lattice"`` is an
    # explicitly approximate *proposer* (see :mod:`tyler.matching.lattice`):
    # it shortlists candidates which the exact cost then re-ranks, and it
    # falls back to the exact matcher whenever it cannot certify the result
    # or the configuration uses a cost term it does not model.
    matching_backend: str = field(
        default_factory=lambda: os.environ.get("TYLER_MATCHING_BACKEND", "exact").lower()
    )

    # TYLER v1.2 seam fix: build SSP candidate windows (and their gradient
    # features, drawdown and slope series) on the scenario series spliced
    # onto the donor's own historical run (and, for ssp534 branches that
    # start after 2015, onto its ssp585 for the gap years), keeping only
    # windows whose matched (centre) year belongs to the SSP itself. Makes
    # matched year 2015 reachable at W=3 and removes the cold-start of the
    # drawdown/slope features at the SSP's first year. ``False`` reproduces
    # the v1.0/v1.1 per-scenario windows bitwise.
    splice_historical_windows: bool = True

    # TYLER v1.2 edge windows (WS1-A, closes the 2014/2100 gap of the seam
    # fix): make the series-edge years reachable as matched years at W>1.
    # The historical run is windowed on its continuation by one of the
    # donor's own SSPs (SSP2-4.5 first, the CMIP6 DAMIP convention), so the
    # windows centred on 2014 exist and stay keyed ("historical", 2014);
    # each SSP series end is edge-padded by W // 2 years (the same rule the
    # input trajectory gets at its own end), so 2100 is reachable where the
    # SSP stops in 2100 (scenarios extended past 2100 use their real data).
    # Indicator lookup always uses the candidate's own (scenario, year).
    # ``False`` reproduces the windows without edge rows bitwise.
    edge_windows: bool = True

    # Opt-in exact-key match cache (2026-11, for IAM loops that emulate many
    # trajectories sharing windows): per (donor, step) MatchSets keyed on the
    # exact window bytes, the per-step input features, the level offsets, the
    # config and the window library / feasibility mask identity
    # (:mod:`tyler.matching.match_cache`). Results are bitwise identical with
    # it on or off; it never enters method fingerprints. Off by default.
    match_cache: bool = False

    def __post_init__(self) -> None:
        if self.window_size < 1:
            raise ConfigurationError("window_size must be >= 1")
        # GradientSpec validates gradient_window / gradient_features /
        # gradient_presmooth (and their interactions).
        spec = self.gradient_spec()
        effective_gw = spec.effective_window(self.window_size)
        if self.spline_degree is not None and not (
            1 <= self.spline_degree < effective_gw or effective_gw == 1
        ):
            raise ConfigurationError(
                "spline_degree must satisfy 1 <= degree < the gradient "
                "window (gradient_window, or window_size when unset)"
            )
        if self.gradient_normalization not in GRADIENT_NORMALIZATIONS:
            raise ConfigurationError(
                f"gradient_normalization must be one of "
                f"{GRADIENT_NORMALIZATIONS}"
            )
        if self.sequence_matching not in _SEQUENCE_MATCHING:
            raise ConfigurationError(
                f"sequence_matching must be one of {_SEQUENCE_MATCHING}"
            )
        if self.switch_penalty < 0 or self.jump_penalty < 0:
            raise ConfigurationError(
                "switch_penalty and jump_penalty must be non-negative"
            )
        if self.sequence_top_m < 1:
            raise ConfigurationError("sequence_top_m must be >= 1")
        if self.sequence_matching == "dp" and self.model_sampling == "per_year":
            raise ConfigurationError(
                "sequence_matching='dp' selects a joint path per donor model; "
                "model_sampling='per_year' is incompatible (use 'per_member' "
                "or 'fixed')"
            )
        if self.magnitude_weight < 0 or self.gradient_weight < 0:
            raise ConfigurationError("cost weights must be non-negative")
        if self.drawdown_weight < 0:
            raise ConfigurationError("drawdown_weight must be non-negative")
        if self.asymmetric_slope_weight < 0:
            raise ConfigurationError("asymmetric_slope_weight must be non-negative")
        if self.magnitude_weight + self.gradient_weight <= 0:
            raise ConfigurationError("at least one cost weight must be positive")
        if self.temporal_weighting not in _TEMPORAL_WEIGHTINGS:
            raise ConfigurationError(
                f"temporal_weighting must be one of {_TEMPORAL_WEIGHTINGS}"
            )
        if self.center_weight_strength <= 0:
            raise ConfigurationError("center_weight_strength must be positive")

        start, end = self.year_range
        if not (isinstance(start, int) and isinstance(end, int)):
            raise ConfigurationError("year_range must contain integers")
        if start > end:
            raise ConfigurationError("year_range start must be <= end")
        if start < 1850 or end > 2300:
            raise ConfigurationError("year_range must lie within 1850-2300")

        unknown = [s for s in self.active_scenarios if s not in SCENARIOS_BY_NAME]
        if unknown:
            raise ConfigurationError(
                f"Unknown scenarios {unknown}; valid: {sorted(SCENARIOS_BY_NAME)}"
            )
        if not self.active_scenarios:
            raise ConfigurationError("active_scenarios must not be empty")

        if self.max_temperature_distance is not None and self.max_temperature_distance <= 0:
            raise ConfigurationError("max_temperature_distance must be positive or None")
        if self.top_k is not None and self.top_k < 1:
            raise ConfigurationError("top_k must be >= 1 or None")
        if self.weight_kernel not in _WEIGHT_KERNELS:
            raise ConfigurationError(f"weight_kernel must be one of {_WEIGHT_KERNELS}")
        if self.weight_temperature <= 0:
            raise ConfigurationError("weight_temperature must be positive")
        if self.adaptive_temperature not in _ADAPTIVE_TEMPERATURES:
            raise ConfigurationError(
                f"adaptive_temperature must be one of {_ADAPTIVE_TEMPERATURES}"
            )
        if self.adaptive_temperature == "target_ess":
            if self.target_ess is None or self.target_ess <= 1.0:
                raise ConfigurationError(
                    "target_ess must be a float > 1.0 when adaptive_temperature='target_ess'"
                )
        if self.n_samples < 1:
            raise ConfigurationError("n_samples must be >= 1")
        if self.model_sampling not in _MODEL_SAMPLING:
            raise ConfigurationError(f"model_sampling must be one of {_MODEL_SAMPLING}")
        if self.level_space not in _LEVEL_SPACES:
            raise ConfigurationError(
                f"level_space must be one of {_LEVEL_SPACES}"
            )
        if self.cooling_match_policy not in _COOLING_MATCH_POLICIES:
            raise ConfigurationError(
                f"cooling_match_policy must be one of {_COOLING_MATCH_POLICIES}"
            )
        ref_start, ref_end = self.reference_period
        if not (isinstance(ref_start, int) and isinstance(ref_end, int)):
            raise ConfigurationError("reference_period must contain integers")
        if ref_start > ref_end:
            raise ConfigurationError(
                "reference_period start must be <= reference_period end"
            )
        if self.batch_chunk_size < 1:
            raise ConfigurationError("batch_chunk_size must be >= 1")
        if not isinstance(self.splice_historical_windows, bool):
            raise ConfigurationError("splice_historical_windows must be a bool")
        if not isinstance(self.edge_windows, bool):
            raise ConfigurationError("edge_windows must be a bool")
        if not isinstance(self.match_cache, bool):
            raise ConfigurationError("match_cache must be a bool")
        if self.matching_backend not in _MATCHING_BACKENDS:
            raise ConfigurationError(
                f"matching_backend must be one of {_MATCHING_BACKENDS}"
            )

    @classmethod
    def ensemble(cls, **overrides) -> "EmulatorConfig":
        """The probabilistic TYLER-ens operating point of the paper.

        Same matching cost as the default; per target year the five
        lowest-cost candidates of each donor model form the pool
        (``top_k=5``), and 50 members are drawn with softmax weights at
        temperature 0.05 (one donor model per member). ``overrides``
        replace individual fields.
        """
        return cls(**{"top_k": 5, "n_samples": 50, "weight_kernel": "softmax",
                      "weight_temperature": 0.05, "model_sampling": "per_member", **overrides})

    @classmethod
    def frozen_v1_0(cls, **overrides) -> "EmulatorConfig":
        """The frozen TYLER v1.0 paper operating point.

        Every field is pinned explicitly to its v1.0 value — so neither a
        future change of the dataclass defaults nor an environment
        variable (``TYLER_MATCHING_BACKEND``, ``TYLER_BATCH_TENSORIZATION``)
        can move it: W=3 with the auto spline degree, magnitude/gradient
        0.75/0.25, centre-Gaussian weighting (strength 2.0), year_range
        (1950, 2100), the seven default active scenarios, the 2 degC
        tolerance band, absolute level space, top-1 deterministic argmin
        (``top_k=1``, ``n_samples=1``), none of the v1.1/v2 terms, the
        **exact** matcher, **no** historical window splice
        (``splice_historical_windows=False``) and **no** edge windows
        (``edge_windows=False``).

        ``overrides`` are applied on top (e.g. ``active_scenarios=...``
        for a restricted library); they are validated as usual.

        This is a *matcher* preset only: it does not change the indicator
        data QC (zero-block and fill-row masking in
        :class:`tyler.io.gdl.IndicatorStore`), so ``tyler-v1.0-frozen`` is
        scored on QC'd data; use ``LOMOConfig.store_qc=False`` to reproduce
        the v1.0 data.
        """
        values = dict(
            window_size=3,
            spline_degree=None,
            magnitude_weight=0.75,
            gradient_weight=0.25,
            drawdown_weight=0.0,
            temporal_weighting="center",
            center_weight_strength=2.0,
            year_range=(1950, 2100),
            active_scenarios=DEFAULT_ACTIVE_SCENARIOS,
            max_temperature_distance=2.0,
            historical_model_filter=True,
            level_space="absolute",
            reference_period=(1995, 2014),
            cooling_match_policy="ignore",
            gradient_window=None,
            gradient_normalization="none",
            gradient_features="spline",
            gradient_presmooth=0,
            sequence_matching="independent",
            switch_penalty=0.0,
            jump_penalty=0.0,
            sequence_top_m=30,
            asymmetric_slope_weight=0.0,
            ensemble_leg_filter=False,
            top_k=1,
            weight_kernel="softmax",
            weight_temperature=0.05,
            adaptive_temperature="fixed",
            target_ess=None,
            n_samples=1,
            model_sampling="per_member",
            batch_tensorization=False,
            batch_chunk_size=256,
            matching_backend="exact",
            splice_historical_windows=False,
            edge_windows=False,
        )
        unknown = sorted(set(overrides) - set(values))
        if unknown:
            raise ConfigurationError(f"Unknown EmulatorConfig fields {unknown}")
        values.update(overrides)
        return cls(**values)

    @property
    def effective_spline_degree(self) -> int:
        """Legacy auto-degree rule ``min(3, max(1, G - 2))`` on the gradient window.

        ``G`` is ``gradient_window`` when set, else ``window_size`` — for
        the default configuration this is exactly the legacy
        ``min(3, max(1, W - 2))`` rule.
        """
        if self.spline_degree is not None:
            return self.spline_degree
        gw = self.gradient_spec().effective_window(self.window_size)
        return min(3, max(1, gw - 2))

    def gradient_spec(self) -> GradientSpec:
        """The :class:`~tyler.matching.gradients.GradientSpec` of this config."""
        return GradientSpec(
            window=self.gradient_window,
            features=self.gradient_features,
            presmooth=self.gradient_presmooth,
        )
