"""Trajectory-aware LUT emulation: the :class:`TylerEmulator` orchestration layer.

Ties the matching core (:mod:`tyler.matching`), the reference library
(:mod:`tyler.io.gts`) and the ensemble sampling layer
(:mod:`tyler.ensemble`) into the end-to-end map

    GMT trajectory -> per-member matched (model, scenario, year) paths,

returned as an :class:`EmulationResult` whose ``triples()`` feed the
indicator join in :mod:`tyler.projections`.

Scenario restriction
--------------------
The matcher may only draw candidates from ``config.active_scenarios``.
This is enforced through the matcher's feasibility hook: scenarios loaded
in the library but absent from ``active_scenarios`` are vetoed per
candidate. Callers who want to avoid building candidate windows for
inactive scenarios in the first place should load the library with
``EmulatorLibrary.load(..., scenarios=config.active_scenarios)`` (the
``tyler emulate`` CLI does exactly that); the emulator then skips the
veto entirely.

Feasibility
-----------
When an :class:`~tyler.io.gdl.IndicatorStore` is passed, its
``availability()`` mask is composed into the same hook so every matched
candidate is guaranteed joinable against the indicator data — this
replaces the legacy post-hoc retry loop. The mask is keyed per model, so
historical rows are inherently model-filtered
(``historical_model_filter=True``). Legacy cross-model historical
averaging (``historical_model_filter=False``) is not supported by the
mask join; requesting it together with a store raises
:class:`~tyler.errors.ConfigurationError`. Without a store the flag is a
no-op, since matching is per-model by construction.

Randomness
----------
All randomness flows through explicit :class:`numpy.random.Generator`
streams spawned via :func:`tyler.ensemble.spawn_rngs`; NumPy's global RNG
is never touched. With an integer seed, member streams are order-stable:
member ``i`` of an ``n_samples=100`` run is byte-identical to member
``i`` of an ``n_samples=10`` run. Passing a ``Generator`` instead
continues that generator's spawn tree, which is *stateful* — successive
``emulate`` calls with the same ``Generator`` yield different members.
Each member draws its donor model(s) from its own stream, so member
streams stay independent under every ``model_sampling`` mode.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .config import EmulatorConfig
from .diagnostics import match_diagnostics
from . import fastpath
from .ensemble import candidate_weights, sample_indices, spawn_rngs
from .errors import ConfigurationError, DataError, MatchingError
from .io.gdl import IndicatorStore
from .io.gts import (
    EmulatorLibrary,
    slope_series,
    smoothed_drawdown,
    smoothed_slope,
    historical_continuation_series,
    spliced_scenario_series,
)
from .io.trajectories import DELTA_BASELINE, Trajectory, load_trajectory
from .matching.gradients import series_gradient_features
from .matching.lattice import StateLatticeIndex, lattice_unsupported_reason
from .matching.matcher import (
    Candidate,
    MatchSet,
    match_trajectories_tensor_batch,
    match_window,
    match_windows_batch,
    window_gradients,
)
from .matching.sequence import SequenceProblem, sample_paths, viterbi_path
from .matching.splines import gradient_coefficients
from .matching.windows import extract_window
from .metrics import gmt_match_metrics, temporal_consistency_metrics
from .naming import resolve_model

__all__ = ["RESULT_COLUMNS", "EmulationResult", "TylerEmulator"]

logger = logging.getLogger(__name__)

#: Column order of :attr:`EmulationResult.frame`.
RESULT_COLUMNS: tuple[str, ...] = (
    "member",
    "t_index",
    "year_input",
    "input_temp",
    "model",
    "scenario",
    "year",
    "matched_temp",
    "distance",
)

_EMULATION_META_KEY = b"tyler.emulation"
_META_FORMAT = 1


# ---------------------------------------------------------------------------
# parquet round-trip helpers (shared with tyler.projections)
# ---------------------------------------------------------------------------

def _write_frame_with_meta(
    frame: pd.DataFrame, path: Path, key: bytes, payload: dict
) -> None:
    """Write ``frame`` to parquet with ``payload`` JSON in the schema metadata."""
    table = pa.Table.from_pandas(frame, preserve_index=False)
    meta = dict(table.schema.metadata or {})
    meta[key] = json.dumps(payload).encode("utf-8")
    pq.write_table(table.replace_schema_metadata(meta), Path(path))


def _read_frame_with_meta(path: Path, key: bytes) -> tuple[pd.DataFrame, dict]:
    """Read a parquet written by :func:`_write_frame_with_meta`."""
    path = Path(path)
    if not path.is_file():
        raise DataError(f"Parquet file not found: {path}")
    table = pq.read_table(path)
    meta = table.schema.metadata or {}
    if key not in meta:
        raise DataError(
            f"{path} carries no {key.decode()!r} metadata; "
            "not a TYLER artifact of this kind"
        )
    try:
        payload = json.loads(meta[key].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DataError(f"{path}: corrupt {key.decode()!r} metadata: {exc}") from exc
    return table.to_pandas(), payload


def _config_from_payload(raw: dict) -> EmulatorConfig:
    """Rebuild an :class:`EmulatorConfig` from its JSON-decoded ``asdict``."""
    data = dict(raw)
    # Payloads written before TYLER v1.2 predate the historical splice;
    # they were produced with per-scenario windows.
    data.setdefault("splice_historical_windows", False)
    data.setdefault("edge_windows", False)
    if data.get("year_range") is not None:
        data["year_range"] = tuple(int(y) for y in data["year_range"])
    if data.get("active_scenarios") is not None:
        data["active_scenarios"] = tuple(str(s) for s in data["active_scenarios"])
    if data.get("reference_period") is not None:
        data["reference_period"] = tuple(int(y) for y in data["reference_period"])
    try:
        return EmulatorConfig(**data)
    except TypeError as exc:
        raise DataError(f"Stored config is not a valid EmulatorConfig: {exc}") from exc


# ---------------------------------------------------------------------------
# result container
# ---------------------------------------------------------------------------

@dataclass
class EmulationResult:
    """Tidy per-member matching result of one :meth:`TylerEmulator.emulate` call.

    ``frame`` holds one row per (member, input time step) with columns
    :data:`RESULT_COLUMNS`: ``member``/``t_index`` (int), ``year_input``
    (calendar year of the input step), ``input_temp`` (degC), the matched
    ``model`` (canonical key), ``scenario`` (canonical name), ``year``,
    ``matched_temp`` and the match ``distance``.
    """

    frame: pd.DataFrame
    input_name: str
    n_members: int
    config: EmulatorConfig
    #: TYLER v1.2: effective matching provenance — ``matching_backend``
    #: (requested), ``matching_backend_effective`` (``"exact"`` or
    #: ``"lattice+exact-rerank"``), ``lattice_fallback_reason``,
    #: ``lattice_certified_steps`` / ``lattice_fallback_steps`` and
    #: ``splice_historical_windows``. ``None`` for results built
    #: elsewhere or read from pre-v1.2 files.
    matching: dict | None = None
    #: donor pool of the emulating library (sorted model keys): the anchor
    #: pool of the model-relative anomaly lookup (:mod:`tyler.model_relative`)
    #: in :func:`tyler.projections.project_indicators`. ``None`` for results
    #: built elsewhere / read from older files (then the matched models).
    donor_pool: tuple[str, ...] | None = None

    def summary(self) -> pd.DataFrame:
        """Per-member M1 + M2 metrics (one row per member).

        Columns: ``member`` plus everything from
        :func:`tyler.metrics.gmt_match_metrics` and
        :func:`tyler.metrics.temporal_consistency_metrics`.
        """
        rows = []
        for member, grp in self.frame.groupby("member", sort=True):
            grp = grp.sort_values("t_index")
            m1 = gmt_match_metrics(
                grp["input_temp"].to_numpy(dtype=float),
                grp["matched_temp"].to_numpy(dtype=float),
            )
            m2 = temporal_consistency_metrics(
                grp["year"].to_numpy(dtype=float),
                grp["scenario"].to_numpy(),
                grp["input_temp"].to_numpy(dtype=float),
            )
            rows.append({"member": int(member), **m1, **m2})
        return pd.DataFrame(rows)

    def triples(self) -> pd.DataFrame:
        """Unique matched (model, scenario, year) keys, sorted.

        Directly consumable by :meth:`tyler.io.gdl.IndicatorStore.lookup`
        (scenario is the canonical name; the store resolves it).
        """
        return (
            self.frame[["model", "scenario", "year"]]
            .drop_duplicates()
            .sort_values(["model", "scenario", "year"], ignore_index=True)
        )

    def to_parquet(self, path: Path | str) -> None:
        """Write ``frame`` plus attrs (config JSON) into one parquet file."""
        payload = {
            "format": _META_FORMAT,
            "input_name": self.input_name,
            "n_members": int(self.n_members),
            "config": asdict(self.config),
        }
        if self.matching is not None:
            payload["matching"] = dict(self.matching)
        if self.donor_pool is not None:
            payload["donor_pool"] = list(self.donor_pool)
        _write_frame_with_meta(self.frame, Path(path), _EMULATION_META_KEY, payload)

    @classmethod
    def from_parquet(cls, path: Path | str) -> "EmulationResult":
        """Rebuild a result written by :meth:`to_parquet`."""
        frame, payload = _read_frame_with_meta(Path(path), _EMULATION_META_KEY)
        return cls(
            frame=frame,
            input_name=str(payload["input_name"]),
            n_members=int(payload["n_members"]),
            config=_config_from_payload(payload["config"]),
            matching=payload.get("matching"),
            donor_pool=(
                tuple(payload["donor_pool"]) if payload.get("donor_pool") is not None else None
            ),
        )


@dataclass
class _Prepared:
    """Per-trajectory matching inputs shared by every donor (see TylerEmulator._prepare)."""

    traj: Trajectory
    input_record: dict | None
    windows: list
    input_dd: np.ndarray | None
    input_grad: np.ndarray | None
    batch_grad: np.ndarray | None
    require_cooling: np.ndarray
    input_slopes: np.ndarray | None


# ---------------------------------------------------------------------------
# candidate gating
# ---------------------------------------------------------------------------

#: Sentinel: "use config.top_k" for TylerEmulator._match (None is a valid
#: top_k meaning "keep every candidate", so it cannot double as sentinel).
_USE_CONFIG_TOP_K = object()


class _CandidateGate:
    """Feasibility hook: active-scenario veto composed with the store mask."""

    __slots__ = ("_active", "_inner")

    def __init__(self, active_scenarios, inner) -> None:
        self._active = frozenset(active_scenarios)
        self._inner = inner

    def is_feasible(
        self, model_key: str, scenario_name: str, years: np.ndarray
    ) -> np.ndarray:
        years = np.atleast_1d(np.asarray(years))
        if scenario_name not in self._active:
            return np.zeros(years.shape, dtype=bool)
        if self._inner is None:
            return np.ones(years.shape, dtype=bool)
        return np.asarray(
            self._inner.is_feasible(model_key, scenario_name, years), dtype=bool
        )


class _CoolingGate:
    """Compose a feasibility gate with a strict cooling-leg requirement.

    Leg membership is decided from the *smoothed* trend
    (:func:`~tyler.io.gts.slope_series`), not a one-year centred difference:
    annual GMT noise (s.d. ~0.1 degC) swamps an overshoot's forced cooling rate
    (~0.02 degC/yr), so the raw difference rejected ~56% of genuinely-cooling
    donor years and admitted ~33% of warming ones -- close to a coin toss
    against the physical leg, which defeats the point of the gate.
    """

    __slots__ = ("_inner", "_library", "_slopes", "_splice", "_edge")

    def __init__(
        self, inner, library: EmulatorLibrary, splice: bool = False, edge: bool = False
    ) -> None:
        self._inner = inner
        self._library = library
        self._splice = bool(splice)
        self._edge = bool(edge)
        self._slopes: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}

    def _slope(self, model_key: str, scenario_name: str):
        key = (model_key, scenario_name)
        cached = self._slopes.get(key)
        if cached is None:
            temps = self._library[model_key]
            series_years, values = temps.series[scenario_name]
            spliced = (
                spliced_scenario_series(temps, scenario_name) if self._splice else None
            )
            ext = (
                historical_continuation_series(temps)
                if self._edge and scenario_name == "historical"
                else None
            )
            if ext is not None:
                # TYLER v1.2 edge windows: the late historical years see
                # their SSP continuation (no edge shrinkage at 2014).
                e_years, e_values, n_own, _ = ext
                cached = (e_years[:n_own], slope_series(e_years, e_values)[:n_own])
            elif spliced is None:
                cached = (series_years, slope_series(series_years, values))
            else:
                # TYLER v1.2 splice: the smoothed slope of an SSP year sees
                # the historical run across the seam (no cold start).
                s_years, s_values, n_prefix = spliced
                cached = (
                    s_years[n_prefix:],
                    slope_series(s_years, s_values)[n_prefix:],
                )
            self._slopes[key] = cached
        return cached

    def is_feasible(self, model_key: str, scenario_name: str, years: np.ndarray) -> np.ndarray:
        years = np.asarray(years, dtype=int)
        allowed = (
            np.ones(years.shape, dtype=bool)
            if self._inner is None
            else np.asarray(self._inner.is_feasible(model_key, scenario_name, years), dtype=bool)
        )
        series_years, slopes = self._slope(model_key, scenario_name)
        at = np.searchsorted(series_years, years)
        good = np.zeros(years.shape, dtype=bool)
        # Years outside the donor series carry no slope and stay unknown,
        # i.e. not cooling.
        inside = (at < series_years.size) & (at >= 0)
        idx = at[inside]
        on_axis = series_years[idx] == years[inside]
        hit = np.flatnonzero(inside)[on_axis]
        good[hit] = slopes[idx[on_axis]] < 0.0
        return allowed & good


def _candidate_pool(
    match_set: MatchSet,
    config: EmulatorConfig,
    cooling_gate: _CoolingGate | None = None,
    is_cooling: bool = False,
) -> list[Candidate]:
    """Sampling pool = top(top_k) ∩ within(max_temperature_distance).

    ``match_window`` already applied both filters internally (band before
    truncation), so this re-derivation is normally the identity; it only
    differs when the matcher fell back to the single
    closest-in-temperature candidate outside the band, in which case the
    intersection is empty and the pool falls back to ``[best()]`` —
    exactly the legacy fallback candidate.

    When ``config.ensemble_leg_filter`` is True and ``is_cooling`` is True,
    candidates are filtered to retain only those on the cooling leg, preventing
    cancellation of the hysteresis asymmetry from mixing warming/cooling analogues.
    """
    if config.top_k is not None:
        top = match_set.top(config.top_k)
    else:
        top = list(match_set.candidates)
    tol = config.max_temperature_distance
    if tol is not None:
        target = match_set.target_temperature
        top = [c for c in top if abs(c.temperature - target) <= tol]

    if config.ensemble_leg_filter and is_cooling and cooling_gate is not None:
        cooling_cands = [
            c
            for c in top
            if cooling_gate.is_feasible(c.model, c.scenario, np.array([c.year]))[0]
        ]
        if cooling_cands:
            return cooling_cands

    return top if top else [match_set.best()]


# ---------------------------------------------------------------------------
# emulator
# ---------------------------------------------------------------------------

class TylerEmulator:
    """Trajectory-aware lookup-table emulator over a reference library.

    Parameters
    ----------
    library
        Loaded GTS reference temperatures. For efficiency, load with
        ``scenarios=config.active_scenarios`` (see module docstring);
        extra scenarios present in the library are vetoed at match time.
    config
        Frozen matching/ensemble configuration.
    indicator_store
        Optional GDL indicator store. When given, its availability mask
        vetoes non-joinable (model, scenario, year) candidates *before*
        the argmin, guaranteeing that :func:`tyler.projections.
        project_indicators` loses no rows. Requires
        ``config.historical_model_filter=True`` (the mask is per-model).

    The gradient-spline window arrays are built once at construction for
    ``(config.window_size, config.effective_spline_degree)`` and shared
    across every :meth:`emulate` call (and across ``library.exclude``
    views, via the library's window cache).
    """

    def __init__(
        self,
        library: EmulatorLibrary,
        config: EmulatorConfig,
        indicator_store: IndicatorStore | None = None,
        *,
        input_anchor: str = "pool",
        observed_gmt: float | None = None,
    ) -> None:
        from .anchoring import ANCHORS

        if input_anchor not in ANCHORS:
            raise ConfigurationError(
                f"input_anchor must be one of {ANCHORS}, got {input_anchor!r}"
            )
        if input_anchor == "per-donor" and not (
            config.level_space == "historical_anomaly"
            and tuple(config.reference_period) == DELTA_BASELINE
        ):
            raise ConfigurationError(
                "input_anchor='per-donor' matches in each donor's 1850-1900 "
                "anomaly space: build the config with "
                "tyler.anchoring.config_for_anchor(config, 'per-donor')"
            )
        #: ΔT-input anchor (absolute inputs ignore it; see tyler.anchoring).
        self.input_anchor = str(input_anchor)
        self.observed_gmt = None if observed_gmt is None else float(observed_gmt)
        if indicator_store is not None and not config.historical_model_filter:
            raise ConfigurationError(
                "historical_model_filter=False is not supported together with "
                "an indicator store: the store's feasibility mask is keyed per "
                "model, so historical candidates are inherently model-filtered. "
                "Legacy cross-model historical averaging is not implemented."
            )
        self._library = library
        self.config = config

        # Scenarios with actual data (all-NA GTS rows load as empty series).
        library_scenarios: set[str] = set()
        for key in library.model_keys:
            series = library[key].series
            library_scenarios.update(
                name for name, (years, _) in series.items() if years.size > 0
            )
        active = frozenset(config.active_scenarios)
        if not active & library_scenarios:
            raise ConfigurationError(
                f"None of the active scenarios {sorted(active)} are present in "
                f"the library (loaded: {sorted(library_scenarios)}); load the "
                "library with scenarios=config.active_scenarios"
            )

        inner = indicator_store.availability() if indicator_store is not None else None
        if inner is None and library_scenarios <= active:
            self._gate = None
        else:
            self._gate = _CandidateGate(active, inner)
        self._cooling: _CoolingGate | None = None

        self._windows = library.window_library(
            config.window_size,
            config.spline_degree,
            gradient=config.gradient_spec(),
            splice_historical=config.splice_historical_windows,
            edge_windows=config.edge_windows,
        )
        # TYLER v1.2: the lattice is an approximate *proposer* re-ranked by
        # the exact cost (tyler.matching.lattice). It is skipped entirely
        # for every cost feature it does not model.
        self._lattice: StateLatticeIndex | None = None
        self._lattice_fallback_reason: str | None = None
        if config.matching_backend == "lattice":
            reason = lattice_unsupported_reason(config, self._windows)
            if reason is None:
                self._lattice = StateLatticeIndex(
                    self._windows,
                    config,
                    feasible=self._gate,
                    top_k=int(config.top_k),  # type: ignore[arg-type]
                )
            else:
                self._lattice_fallback_reason = reason
                logger.info(
                    "matching_backend='lattice' unsupported for this config "
                    "(%s); using the exact matcher", reason
                )
        logger.info(
            "TylerEmulator ready: %d models, W=%d, degree=%d, gate=%s, "
            "matching=%s (effective %s), splice_historical_windows=%s",
            len(library.model_keys),
            self._windows.window_size,
            self._windows.spline_degree,
            "on" if self._gate is not None else "off",
            config.matching_backend,
            self.effective_matching_backend,
            config.splice_historical_windows,
        )

    # -- helpers --------------------------------------------------------------

    @property
    def effective_matching_backend(self) -> str:
        """``"lattice+exact-rerank"`` when the lattice proposer is active, else ``"exact"``."""
        return "lattice+exact-rerank" if self._lattice is not None else "exact"

    def _matching_info(
        self, certified: int = 0, fallback: int = 0, input_record: dict | None = None
    ) -> dict:
        """Provenance record stored on every :class:`EmulationResult`.

        ΔT inputs add ``input_kind``/``baseline``/``anchor``/
        ``anchor_offset``/``anchor_source`` (absolute inputs keep the
        pre-ΔT record unchanged).
        """
        cfg = self.config
        extra = dict(input_record) if input_record is not None else {}
        return {
            **extra,
            "matching_backend": cfg.matching_backend,
            "matching_backend_effective": self.effective_matching_backend,
            "lattice_fallback_reason": self._lattice_fallback_reason,
            "lattice_certified_steps": int(certified),
            "lattice_fallback_steps": int(fallback),
            "splice_historical_windows": bool(cfg.splice_historical_windows),
            "edge_windows": bool(cfg.edge_windows),
        }

    def _lattice_match(
        self, windows: Sequence[tuple[np.ndarray, int]], model_key: str
    ) -> list[MatchSet | None]:
        """Certified lattice matches (None = needs the exact matcher)."""
        if self._lattice is None:
            return [None] * len(windows)
        return self._lattice.match(
            windows,
            model_key,
            top_k=self.config.top_k,
            max_temperature_distance=self.config.max_temperature_distance,
        )

    def _resolve_donors(self, models: Sequence[str] | None) -> tuple[str, ...]:
        if models is None:
            return tuple(self._library.model_keys)
        if isinstance(models, str):
            raise ConfigurationError(
                "models must be a sequence of model keys, not a bare string"
            )
        donors: list[str] = []
        for name in models:
            try:
                key = resolve_model(str(name)).key
            except KeyError as exc:
                raise ConfigurationError(str(exc.args[0])) from None
            if key not in self._library:
                raise ConfigurationError(
                    f"Donor model {key!r} not in library; available: "
                    f"{list(self._library.model_keys)}"
                )
            if key not in donors:
                donors.append(key)
        if not donors:
            raise ConfigurationError("models must not be empty")
        return tuple(donors)

    @staticmethod
    def _coerce_trajectory(
        trajectory, start_year: int | None
    ) -> Trajectory:
        if isinstance(trajectory, Trajectory):
            if start_year is not None and int(start_year) != trajectory.start_year:
                raise ConfigurationError(
                    f"start_year={start_year} conflicts with the Trajectory's "
                    f"own start_year={trajectory.start_year}"
                )
            return trajectory
        if start_year is None:
            raise ConfigurationError(
                "start_year is required when trajectory is not a Trajectory"
            )
        return load_trajectory(trajectory, start_year=int(start_year))

    def _anchor(self, traj: Trajectory) -> tuple[Trajectory, dict | None]:
        """ΔT inputs -> the matcher's degC scale (:mod:`tyler.anchoring`).

        The pool constant always comes from the *whole* emulator library
        (not a per-call ``models`` restriction), so per-donor members of
        one input share one input scale. Returns the provenance dict for
        ΔT inputs, None for absolute ones (whose results stay unchanged).
        """
        if not traj.is_delta:
            return traj, None
        from .anchoring import anchor_trajectory

        out, record = anchor_trajectory(
            traj,
            anchor=self.input_anchor,
            library=self._library,
            observed_gmt=self.observed_gmt,
        )
        return out, record.as_dict()

    def _match(
        self,
        window: np.ndarray,
        target_position: int,
        model_key: str,
        input_drawdown: float | None = None,
        input_gradient: np.ndarray | None = None,
        target_level_offset: float = 0.0,
        candidate_level_offset: float = 0.0,
        require_cooling: bool = False,
        input_slope: float | None = None,
        top_k: int | None | object = _USE_CONFIG_TOP_K,
    ) -> MatchSet:
        cfg = self.config
        if top_k is _USE_CONFIG_TOP_K:
            top_k = cfg.top_k

        if require_cooling and cfg.cooling_match_policy == "prefer":
            try:
                return match_window(
                    window,
                    target_position,
                    self._windows,
                    model_key,
                    magnitude_weight=cfg.magnitude_weight,
                    gradient_weight=cfg.gradient_weight,
                    drawdown_weight=cfg.drawdown_weight,
                    input_drawdown=input_drawdown,
                    asymmetric_slope_weight=cfg.asymmetric_slope_weight,
                    input_slope=input_slope,
                    gradient_normalization=cfg.gradient_normalization,
                    input_gradient=input_gradient,
                    target_level_offset=target_level_offset,
                    candidate_level_offset=candidate_level_offset,
                    temporal_weighting=cfg.temporal_weighting,
                    center_weight_strength=cfg.center_weight_strength,
                    year_range=cfg.year_range,
                    feasible=self._cooling_gate(),
                    max_temperature_distance=cfg.max_temperature_distance,
                    top_k=top_k,  # type: ignore[arg-type]
                )
            except MatchingError:
                # Soft fallback: if donor model has no cooling candidates, match from base pool
                pass

        feasible = self._cooling_gate() if require_cooling and cfg.cooling_match_policy == "require" else self._gate
        return match_window(
            window,
            target_position,
            self._windows,
            model_key,
            magnitude_weight=cfg.magnitude_weight,
            gradient_weight=cfg.gradient_weight,
            drawdown_weight=cfg.drawdown_weight,
            input_drawdown=input_drawdown,
            asymmetric_slope_weight=cfg.asymmetric_slope_weight,
            input_slope=input_slope,
            gradient_normalization=cfg.gradient_normalization,
            input_gradient=input_gradient,
            target_level_offset=target_level_offset,
            candidate_level_offset=candidate_level_offset,
            temporal_weighting=cfg.temporal_weighting,
            center_weight_strength=cfg.center_weight_strength,
            year_range=cfg.year_range,
            feasible=feasible,
            max_temperature_distance=cfg.max_temperature_distance,
            top_k=top_k,  # type: ignore[arg-type]
        )

    def _cooling_gate(self) -> "_CoolingGate":
        """The shared cooling gate, built once.

        Constructing it per call threw away its per-(model, scenario) slope
        cache immediately, so `slope_series` -- a convolution over the donor's
        whole series -- was recomputed for every candidate scenario at every
        time step.
        """
        gate = self._cooling
        if gate is None:
            gate = _CoolingGate(
                self._gate,
                self._library,
                splice=self.config.splice_historical_windows,
                edge=self.config.edge_windows,
            )
            self._cooling = gate
        return gate

    @staticmethod
    def _mean_over_years(
        years: np.ndarray, values: np.ndarray, period: tuple[int, int], label: str
    ) -> float:
        """Mean of a complete annual reference period, or a clear error.

        Requiring complete coverage avoids quietly comparing trajectories on
        different climatological baselines.
        """
        wanted = np.arange(period[0], period[1] + 1)
        positions = np.searchsorted(years, wanted)
        if (
            positions.size != wanted.size
            or np.any(positions >= years.size)
            or np.any(years[positions] != wanted)
        ):
            raise ConfigurationError(
                f"historical_anomaly matching requires complete {period[0]}-"
                f"{period[1]} coverage for {label}"
            )
        return float(np.mean(values[positions]))

    def _level_offsets(
        self, trajectory: Trajectory, donors: Sequence[str]
    ) -> tuple[float, dict[str, float]]:
        """Return input and donor offsets for the configured level space.

        ``historical_anomaly`` with any ``reference_period``: the input's
        offset is its known ``reference_level`` when it carries one for
        that period (an anchored ΔT input: the ΔT definition itself, so
        the period need not lie inside the input), else its own mean over
        the period (complete coverage required). Donor offsets come from
        the donor's GTS history (:func:`tyler.anchoring.donor_baseline_gmt`;
        the historical run, continued by its SSP past its end).
        """
        if self.config.level_space == "absolute":
            return 0.0, {key: 0.0 for key in donors}
        from .anchoring import donor_baseline_gmt

        period = tuple(int(y) for y in self.config.reference_period)
        if (
            trajectory.reference_level is not None
            and trajectory.baseline == period
        ):
            input_offset = float(trajectory.reference_level)
        else:
            input_offset = self._mean_over_years(
                trajectory.years, trajectory.values, period, "the input trajectory"
            )
        donor_offsets: dict[str, float] = {}
        for key in donors:
            if "historical" not in self._library[key].series:
                raise ConfigurationError(
                    f"historical_anomaly matching requires a historical curve for {key}"
                )
            donor_offsets[key] = donor_baseline_gmt(self._library[key], period)
        return input_offset, donor_offsets

    def _input_drawdown(self, values: np.ndarray) -> np.ndarray | None:
        """Per-step input drawdown series, or None when the term is off.

        Computed once over the *full* input trajectory (running max from
        the input's own first year, 21-year centered smoothing — see
        :func:`tyler.io.gts.smoothed_drawdown`), never over the padded
        per-step windows.
        """
        if self.config.drawdown_weight <= 0:
            return None
        return smoothed_drawdown(values)

    def _input_gradient(self, values: np.ndarray) -> np.ndarray | None:
        """Per-step input gradient features (TYLER v2), or None.

        None whenever the library's gradient spec is the default (the
        matcher then derives the target features from the level window,
        the bitwise v1.x path) or the gradient term is off. Otherwise the
        per-position features of the *full* input trajectory under the
        library's :class:`~tyler.matching.gradients.GradientSpec` —
        row ``t`` is passed to the matcher as ``input_gradient``.
        """
        cfg = self.config
        if cfg.gradient_weight <= 0 or self._windows.gradient.is_default:
            return None
        feats = series_gradient_features(
            values,
            self._windows.gradient,
            cfg.window_size,
            self._windows.spline_degree or None,
        )
        return feats if feats.shape[1] > 0 else None

    def _requires_cooling(self, values: np.ndarray) -> np.ndarray:
        """True where the opt-in guard must enforce a cooling analogue.

        Uses the same smoothed-trend criterion as :class:`_CoolingGate`, so the
        input side and the candidate side agree on what "cooling" means.
        """
        required = np.zeros(values.size, dtype=bool)
        if self.config.cooling_match_policy not in ("require", "prefer") or values.size < 3:
            return required
        return smoothed_slope(np.asarray(values, dtype=float)) < 0.0

    def _dp_members(
        self,
        donors: tuple[str, ...],
        member_rngs: Sequence[np.random.Generator],
        n_t: int,
        match_for,
    ) -> list[list[Candidate]]:
        """Per-member candidate paths under ``sequence_matching='dp'``.

        Each member first draws its donor model exactly as in the
        independent path (``fixed`` / ``per_member``; ``per_year`` is
        rejected by the config), then gets a whole *path* over the years:

        * ``n_samples == 1``: the Viterbi (minimum-total-cost) path —
          deterministic, no RNG draw beyond the donor choice.
        * ``n_samples > 1``: one draw from the Gibbs path distribution
          ``P(path) ∝ exp(-total_cost / weight_temperature)``
          (:func:`tyler.matching.sequence.sample_paths`; the ensemble
          analogue of the per-year softmax draw — ``weight_kernel`` does
          not apply to paths and is ignored). Members are grouped by
          donor so each donor's forward pass runs once; member ``i`` uses
          only its own stream, so member streams stay order-stable.

        The per-year candidate sets are the top-``sequence_top_m``
        matches (``top_k`` governs the independent sampler only).
        """
        cfg = self.config
        n_donors = len(donors)
        member_models: list[str] = []
        for rng in member_rngs:
            if cfg.model_sampling == "fixed":
                member_models.append(donors[0])
            else:  # per_member (per_year rejected by EmulatorConfig)
                member_models.append(donors[int(rng.integers(n_donors))])

        problems: dict[str, SequenceProblem] = {}
        for model_key in dict.fromkeys(member_models):
            problems[model_key] = SequenceProblem(
                [
                    match_for(model_key, t, cfg.sequence_top_m)
                    for t in range(n_t)
                ]
            )

        paths: list[np.ndarray | None] = [None] * len(member_models)
        if cfg.n_samples == 1:
            model_key = member_models[0]
            paths[0] = viterbi_path(
                problems[model_key],
                switch_penalty=cfg.switch_penalty,
                jump_penalty=cfg.jump_penalty,
            )
        else:
            for model_key, problem in problems.items():
                idx = [i for i, m in enumerate(member_models) if m == model_key]
                drawn = sample_paths(
                    problem,
                    len(idx),
                    [member_rngs[i] for i in idx],
                    switch_penalty=cfg.switch_penalty,
                    jump_penalty=cfg.jump_penalty,
                    temperature=cfg.weight_temperature,
                )
                for slot, member in enumerate(idx):
                    paths[member] = drawn[slot]
        return [
            problems[model_key].candidates_for(path)
            for model_key, path in zip(member_models, paths)
        ]

    def match_sets(
        self,
        trajectory,
        *,
        start_year: int | None = None,
        models: Sequence[str] | None = None,
    ) -> dict[str, list[MatchSet]]:
        """Per-donor :class:`MatchSet` for every time step (no sampling).

        Returns ``{model_key: [MatchSet for t in steps]}`` using exactly
        the matching cost, filters and ``top_k`` truncation of
        :meth:`emulate` — this is the deterministic matching layer that
        both the ensemble sampler and the blended ensemble consume. No RNG is touched.
        """
        traj, _ = self._anchor(self._coerce_trajectory(trajectory, start_year))
        donors = self._resolve_donors(models)
        values = traj.values
        input_dd = self._input_drawdown(values)
        input_grad = self._input_gradient(values)
        input_offset, donor_offsets = self._level_offsets(traj, donors)
        require_cooling = self._requires_cooling(values)
        input_slopes = (
            smoothed_slope(np.asarray(values, dtype=float))
            if values.size >= 3
            else None
        )
        windows_and_positions = [
            extract_window(values, t, self.config.window_size)
            for t in range(values.size)
        ]
        out: dict[str, list[MatchSet]] = {}
        for model_key in donors:
            out[model_key] = match_windows_batch(
                windows_and_positions,
                self._windows,
                model_key,
                magnitude_weight=self.config.magnitude_weight,
                gradient_weight=self.config.gradient_weight,
                drawdown_weight=self.config.drawdown_weight,
                input_drawdowns=input_dd,
                asymmetric_slope_weight=self.config.asymmetric_slope_weight,
                input_slopes=input_slopes,
                gradient_normalization=self.config.gradient_normalization,
                input_gradients=input_grad,
                target_level_offset=input_offset,
                candidate_level_offset=donor_offsets[model_key],
                temporal_weighting=self.config.temporal_weighting,
                center_weight_strength=self.config.center_weight_strength,
                year_range=self.config.year_range,
                feasible=self._gate,
                require_cooling=require_cooling,
                cooling_feasible=self._cooling_gate(),
                cooling_match_policy=self.config.cooling_match_policy,
                max_temperature_distance=self.config.max_temperature_distance,
                top_k=self.config.top_k,
            )
        return out

    def _warn_if_out_of_library_range(self, frame: pd.DataFrame, name: str) -> None:
        """Warn when the input sits outside the donor library's temperature range.

        When no candidate lies within ``max_temperature_distance`` the matcher
        falls back to the single closest-in-temperature window (documented
        legacy behaviour, correct for a trajectory that briefly overshoots the
        archive). But if that fallback fires at *most* steps the input is not
        overshooting the library, it is on a different scale entirely -- the
        usual cause being an anomaly-scale trajectory (degC above
        pre-industrial) handed to a matcher whose library is in absolute GMST.
        That returns a full, plausible-looking emulation built from the
        library's coldest years, so it must not pass silently.
        """
        tol = self.config.max_temperature_distance
        if tol is None or frame.empty:
            return
        self._warn_out_of_range_arrays(
            frame["input_temp"].to_numpy(dtype=np.float64),
            frame["matched_temp"].to_numpy(dtype=np.float64),
            name,
        )

    def _warn_out_of_range_arrays(
        self, input_temp: np.ndarray, matched_temp: np.ndarray, name: str
    ) -> None:
        """Array form of :meth:`_warn_if_out_of_library_range`."""
        tol = self.config.max_temperature_distance
        if tol is None or input_temp.size == 0:
            return
        error = np.abs(matched_temp - input_temp)
        outside = float((error > tol).mean())
        if outside <= 0.5:
            return
        logger.warning(
            "%r: %.0f%% of matched steps miss the input temperature by more "
            "than max_temperature_distance=%.3g degC (median miss %.3g degC, "
            "input range %.3g-%.3g, matched range %.3g-%.3g). The tolerance "
            "fallback is firing almost everywhere, which usually means the "
            "input is not on the library's temperature scale -- TYLER matches "
            "ABSOLUTE GMST, not an anomaly relative to pre-industrial. "
            "Inspect TylerEmulator.diagnostics() before using this result.",
            name,
            100.0 * outside,
            float(tol),
            float(np.median(error)),
            float(input_temp.min()),
            float(input_temp.max()),
            float(matched_temp.min()),
            float(matched_temp.max()),
        )

    def diagnostics(
        self,
        trajectory,
        *,
        start_year: int | None = None,
        models: Sequence[str] | None = None,
    ) -> pd.DataFrame:
        """Return additive candidate-quality diagnostics for ``trajectory``.

        This method never samples and does not alter :meth:`emulate` output.
        A candidate's direction is its centred one-year GMST difference in the
        donor curve; unavailable edge neighbours yield ``nan`` and are not
        counted as cooling analogues.
        """
        traj, _ = self._anchor(self._coerce_trajectory(trajectory, start_year))
        sets = self.match_sets(traj, models=models)

        def direction(candidate: Candidate) -> float:
            years, values = self._library[candidate.model].series[candidate.scenario]
            at = np.flatnonzero(years == candidate.year)
            if at.size != 1:
                return float("nan")
            idx = int(at[0])
            if idx == 0 or idx == len(years) - 1 or years[idx + 1] - years[idx - 1] != 2:
                return float("nan")
            return float((values[idx + 1] - values[idx - 1]) / 2.0)

        return match_diagnostics(
            sets,
            self.config,
            start_year=traj.start_year,
            input_temperatures=traj.values,
            candidate_direction=direction,
        )

    # -- main entry point -----------------------------------------------------

    def emulate(
        self,
        trajectory,
        *,
        seed: int | np.random.Generator,
        start_year: int | None = None,
        models: Sequence[str] | None = None,
        input_noise: float = 0.0,
        input_noise_seed: int = 0,
    ) -> EmulationResult:
        """Emulate one GMT trajectory into ``config.n_samples`` members.

        Parameters
        ----------
        trajectory
            A :class:`~tyler.io.trajectories.Trajectory`, an
            array/list of absolute GMT values (``start_year`` required),
            or a ``.txt``/``.npy`` path (loaded via
            :func:`~tyler.io.trajectories.load_trajectory`).
        seed
            Integer seed (order-stable member streams) or a
            ``numpy.random.Generator`` (stateful spawn tree; see module
            docstring).
        start_year
            Calendar year of the first trajectory value; ignored (but
            checked for consistency) when ``trajectory`` is a Trajectory.
        models
            Donor model keys (canonical or GTS stems) overriding the
            library default. ``model_sampling='fixed'`` requires exactly
            one donor.
        input_noise
            Add AR(1) interannual noise to the input before matching, as a
            multiple of the library's GMT variability (0 = off, the
            default; 1 = the ESMs' own; see :mod:`tyler.input_noise`).
        input_noise_seed
            Seed of that noise (independent of ``seed``); the same
            ``(input_noise, input_noise_seed)`` gives the same noise as the
            TYLER web explorer.

        Per (member, time step): a center-anchored window is extracted,
        matched against the member's donor model, and one candidate is
        drawn from the pool ``top(top_k) ∩ within(max_temperature_distance)``
        with :func:`tyler.ensemble.sample_indices`
        (``weight_kernel``/``weight_temperature``). Single-candidate
        pools — in particular the deterministic ``top_k=1`` operating
        point — bypass sampling entirely (pure argmin, no RNG draw).
        MatchSets are cached per (model, t_index) within the call, so
        members share the matching work and differ only in sampling.

        Under ``sequence_matching='dp'`` (TYLER v2) the per-year picks
        are replaced by a whole-path selection per member — see
        :meth:`_dp_members`.
        """
        if not isinstance(seed, (int, np.integer, np.random.Generator)) or isinstance(
            seed, bool
        ):
            raise ConfigurationError(
                "seed must be an int or a numpy.random.Generator, got "
                f"{type(seed).__name__}"
            )
        cfg = self.config
        noise_record: dict = {}
        if float(input_noise) != 0.0:
            from .input_noise import GMT_IAV_RHO, GMT_IAV_SIGMA, with_gmt_noise

            trajectory = with_gmt_noise(
                self._coerce_trajectory(trajectory, start_year),
                float(input_noise), int(input_noise_seed),
            )
            noise_record = {
                "input_noise": float(input_noise),
                "input_noise_seed": int(input_noise_seed),
                "input_noise_sigma": GMT_IAV_SIGMA,
                "input_noise_rho": GMT_IAV_RHO,
            }
        prep = self._prepare(trajectory, start_year)
        traj = prep.traj
        donors = self._resolve_donors(models)
        if cfg.model_sampling == "fixed" and len(donors) != 1:
            raise ConfigurationError(
                "model_sampling='fixed' requires exactly one donor model; got "
                f"{len(donors)} ({list(donors)}). Pass models=['<key>']."
            )

        member_rngs = spawn_rngs(
            seed if isinstance(seed, np.random.Generator) else int(seed),
            cfg.n_samples,
        )
        input_offset, donor_offsets = self._level_offsets(traj, donors)
        needed_donors = [donors[0]] if cfg.model_sampling == "fixed" else list(donors)
        match_cache, n_certified, n_fallback = self._match_sets(
            prep, needed_donors, input_offset, donor_offsets
        )
        match_for = self._match_for(prep, match_cache, input_offset, donor_offsets)

        return self._assemble_emulation_result(
            traj,
            match_for,
            donors,
            member_rngs,
            prep.require_cooling,
            n_match_sets=len(match_cache),
            matching_info={
                **self._matching_info(
                    n_certified, n_fallback, input_record=prep.input_record
                ),
                **noise_record,
            },
        )

    # -- shared per-trajectory preprocessing ------------------------------------

    def _prepare(self, trajectory, start_year: int | None) -> "_Prepared":
        """Anchoring, windows and per-step input features of one trajectory.

        Computed once per :meth:`emulate` / :meth:`emulate_per_donor` call and
        shared by every donor. ``batch_grad`` is the input's default-spec
        gradient features (one FITPACK fit -- or the bitwise-equal closed
        form for W=3, k=1 -- per window instead of one per window per donor);
        it equals ``input_grad`` whenever that is set, and is None on the
        legacy path (:func:`tyler.fastpath.disabled`).
        """
        cfg = self.config
        traj, input_record = self._anchor(self._coerce_trajectory(trajectory, start_year))
        values = traj.values
        n_t = values.size
        windows = [extract_window(values, t, cfg.window_size) for t in range(n_t)]
        input_dd = self._input_drawdown(values)
        input_grad = self._input_gradient(values)
        batch_grad = input_grad
        wl = self._windows
        degree = int(wl.spline_degree or 0)
        if (
            batch_grad is None
            and fastpath.enabled()
            and cfg.gradient_weight > 0
            and wl.gradient.is_default
            and degree >= 1
            and wl.window_size > degree
            and n_t > 0
        ):
            batch_grad = window_gradients(np.stack([w for w, _ in windows]), degree)
        require_cooling = self._requires_cooling(values)
        input_slopes = (
            smoothed_slope(np.asarray(values, dtype=float)) if values.size >= 3 else None
        )
        return _Prepared(
            traj=traj, input_record=input_record, windows=windows, input_dd=input_dd,
            input_grad=input_grad, batch_grad=batch_grad,
            require_cooling=require_cooling, input_slopes=input_slopes,
        )

    def _match_sets(
        self,
        prep: "_Prepared",
        needed_donors: Sequence[str],
        input_offset: float,
        donor_offsets: dict[str, float],
    ) -> tuple[dict[tuple[str, int], MatchSet], int, int]:
        """Exact (or lattice-certified) MatchSets of every step for ``needed_donors``."""
        cfg = self.config
        windows = prep.windows
        n_t = len(windows)
        input_dd, grads = prep.input_dd, prep.batch_grad
        input_slopes, require_cooling = prep.input_slopes, prep.require_cooling
        match_cache: dict[tuple[str, int], MatchSet] = {}
        n_certified = n_fallback = 0
        if cfg.sequence_matching == "dp":
            return match_cache, 0, 0
        # Lattice proposer + exact re-rank (TYLER v1.2): only certified
        # steps are taken from the lattice; the rest run the exact path.
        if self._lattice is not None:
            for m_key in needed_donors:
                for t, ms in enumerate(self._lattice_match(windows, m_key)):
                    if ms is not None:
                        match_cache[(m_key, t)] = ms
                        n_certified += 1
                    else:
                        n_fallback += 1

        use_cache = cfg.match_cache and self._lattice is None
        keys: dict[tuple[str, int], tuple] = {}
        if use_cache:
            from .matching import match_cache as mc

            inner = getattr(self._gate, "_inner", None)
            scope = (repr(replace(cfg, match_cache=False)),)
            for m_key in needed_donors:
                for t in range(n_t):
                    window, pos = windows[t]
                    key = mc.step_key(
                        scope, m_key, window, pos,
                        drawdown=None if input_dd is None else input_dd[t],
                        gradient=None if grads is None else grads[t],
                        slope=None if input_slopes is None else input_slopes[t],
                        cooling=bool(require_cooling[t]),
                        target_offset=input_offset,
                        candidate_offset=donor_offsets[m_key],
                    )
                    keys[(m_key, t)] = key
                    hit = mc.get(key, self._windows, inner)
                    if hit is not None:
                        match_cache[(m_key, t)] = hit

        # Match any unresolved steps
        for m_key in needed_donors:
            unresolved = [t for t in range(n_t) if (m_key, t) not in match_cache]
            if unresolved:
                unresolved_windows = [windows[t] for t in unresolved]
                b_sets = match_windows_batch(
                    unresolved_windows,
                    self._windows,
                    m_key,
                    magnitude_weight=cfg.magnitude_weight,
                    gradient_weight=cfg.gradient_weight,
                    drawdown_weight=cfg.drawdown_weight,
                    input_drawdowns=None if input_dd is None else input_dd[unresolved],
                    asymmetric_slope_weight=cfg.asymmetric_slope_weight,
                    input_slopes=None if input_slopes is None else input_slopes[unresolved],
                    gradient_normalization=cfg.gradient_normalization,
                    input_gradients=None if grads is None else grads[unresolved],
                    target_level_offset=input_offset,
                    candidate_level_offset=donor_offsets[m_key],
                    temporal_weighting=cfg.temporal_weighting,
                    center_weight_strength=cfg.center_weight_strength,
                    year_range=cfg.year_range,
                    feasible=self._gate,
                    require_cooling=require_cooling[unresolved],
                    cooling_feasible=self._cooling_gate(),
                    cooling_match_policy=cfg.cooling_match_policy,
                    max_temperature_distance=cfg.max_temperature_distance,
                    top_k=cfg.top_k,
                )
                for idx, t in enumerate(unresolved):
                    match_cache[(m_key, t)] = b_sets[idx]
                    if use_cache:
                        mc.put(keys[(m_key, t)], self._windows, inner, b_sets[idx])
        return match_cache, n_certified, n_fallback

    def _match_for(
        self,
        prep: "_Prepared",
        match_cache: dict[tuple[str, int], MatchSet],
        input_offset: float,
        donor_offsets: dict[str, float],
    ):
        """The memoised per-(model, step) matcher used by the member assembly."""
        windows = prep.windows
        input_dd, grads = prep.input_dd, prep.batch_grad
        input_slopes, require_cooling = prep.input_slopes, prep.require_cooling

        def match_for(
            model_key: str, t: int, top_k: int | None | object = _USE_CONFIG_TOP_K
        ) -> MatchSet:
            key = (model_key, t)
            ms = match_cache.get(key)
            if ms is None:
                window, target_position = windows[t]
                ms = self._match(
                    window,
                    target_position,
                    model_key,
                    None if input_dd is None else float(input_dd[t]),
                    None if grads is None else grads[t],
                    target_level_offset=input_offset,
                    candidate_level_offset=donor_offsets[model_key],
                    require_cooling=bool(require_cooling[t]),
                    input_slope=None if input_slopes is None else float(input_slopes[t]),
                    top_k=top_k,
                )
                match_cache[key] = ms
            return ms

        return match_for

    def emulate_per_donor(
        self,
        trajectory,
        *,
        seed: int | np.random.Generator,
        models: Sequence[str],
        start_year: int | None = None,
    ) -> EmulationResult:
        """One ``model_sampling='fixed'`` emulation per donor, as one result.

        Bitwise the concatenation of ``emulate(trajectory, seed=seed,
        models=[d])`` over ``models`` with member = donor position (one
        member per donor), but the
        anchoring, windows, input features and level offsets are computed
        once, and the result frame is assembled once with numpy. Each donor
        gets its own ``spawn_rngs(seed, 1)`` stream exactly as the per-donor
        ``emulate`` calls did (a Generator seed is spawned once per donor, in
        order). ``matching`` keeps the per-trajectory input record of the
        last donor's provenance.
        """
        if not isinstance(seed, (int, np.integer, np.random.Generator)) or isinstance(
            seed, bool
        ):
            raise ConfigurationError(
                "seed must be an int or a numpy.random.Generator, got "
                f"{type(seed).__name__}"
            )
        cfg = self.config
        if cfg.model_sampling != "fixed" or cfg.n_samples != 1:
            raise ConfigurationError(
                "emulate_per_donor needs model_sampling='fixed' and n_samples=1"
            )
        donors_all = [self._resolve_donors([m])[0] for m in models]
        if not donors_all:
            raise ConfigurationError("models must not be empty")
        prep = self._prepare(trajectory, start_year)
        traj = prep.traj
        n_t = traj.values.size
        uniq = tuple(dict.fromkeys(donors_all))
        input_offset, donor_offsets = self._level_offsets(traj, uniq)

        cols: list[list] = [[], [], [], [], []]
        n_cert_last = n_fb_last = 0
        for m_key in donors_all:
            member_rngs = spawn_rngs(
                seed if isinstance(seed, np.random.Generator) else int(seed), 1
            )
            match_cache, n_cert_last, n_fb_last = self._match_sets(
                prep, [m_key], input_offset, donor_offsets
            )
            match_for = self._match_for(prep, match_cache, input_offset, donor_offsets)
            c = self._member_columns(traj, match_for, (m_key,), member_rngs, prep.require_cooling)
            temps = np.asarray(c[3], dtype=np.float64)
            self._warn_out_of_range_arrays(
                traj.values.astype(np.float64), temps, traj.name
            )
            for acc, part in zip(cols, c):
                acc.extend(part)

        n_members = len(donors_all)
        t_index = np.tile(np.arange(n_t, dtype=np.int64), n_members)
        frame = pd.DataFrame(
            {
                "member": np.repeat(np.arange(n_members, dtype=np.int64), n_t),
                "t_index": t_index,
                "year_input": traj.start_year + t_index,
                "input_temp": traj.values[t_index].astype(np.float64),
                "model": np.asarray(cols[0], dtype=object),
                "scenario": np.asarray(cols[1], dtype=object),
                "year": np.asarray(cols[2], dtype=np.int64),
                "matched_temp": np.asarray(cols[3], dtype=np.float64),
                "distance": np.asarray(cols[4], dtype=np.float64),
            },
            columns=list(RESULT_COLUMNS),
        )
        logger.info(
            "Emulated %r per donor: %d steps x %d donors", traj.name, n_t, n_members
        )
        return EmulationResult(
            frame=frame,
            input_name=traj.name,
            n_members=n_members,
            config=cfg,
            matching=self._matching_info(
                n_cert_last, n_fb_last, input_record=prep.input_record
            ),
            donor_pool=tuple(sorted(self._library.model_keys)),
        )

    def _member_columns(
        self,
        traj: Trajectory,
        match_for,
        donors: tuple[str, ...],
        member_rngs: Sequence[np.random.Generator],
        require_cooling: np.ndarray,
    ) -> tuple[list, list, list, list, list]:
        """Per-(member, step) picks: (model, scenario, year, temperature, distance) columns.

        Fast path: the sampling pool and its softmax weights depend only on
        (donor, step), so they are built once per (donor, step) and reused by
        every member; the RNG call sequence is unchanged (``rng.integers``
        for the member's donor, then one ``rng.choice`` per multi-candidate
        step -- exactly what :func:`tyler.ensemble.sample_indices` calls).
        """
        cfg = self.config
        n_t = traj.values.size
        n_donors = len(donors)

        col_model: list[str] = []
        col_scenario: list[str] = []
        col_year: list[int] = []
        col_temp: list[float] = []
        col_dist: list[float] = []

        if cfg.sequence_matching == "dp":
            chosen = self._dp_members(
                donors, member_rngs, n_t, match_for
            )
            for member_path in chosen:
                for candidate in member_path:
                    col_model.append(candidate.model)
                    col_scenario.append(candidate.scenario)
                    col_year.append(candidate.year)
                    col_temp.append(candidate.temperature)
                    col_dist.append(candidate.distance)
            return col_model, col_scenario, col_year, col_temp, col_dist

        fast = fastpath.enabled()
        pools: dict[tuple[str, int], tuple[list[Candidate], np.ndarray | None]] = {}
        target_ess = cfg.target_ess if cfg.adaptive_temperature == "target_ess" else None
        cooling_gate = self._cooling_gate() if cfg.ensemble_leg_filter else None
        for rng in member_rngs:
            if cfg.model_sampling == "fixed":
                member_model: str | None = donors[0]
            elif cfg.model_sampling == "per_member":
                member_model = donors[int(rng.integers(n_donors))]
            else:  # per_year
                member_model = None
            for t in range(n_t):
                model_key = (
                    member_model
                    if member_model is not None
                    else donors[int(rng.integers(n_donors))]
                )
                if fast:
                    entry = pools.get((model_key, t))
                    if entry is None:
                        pool = _candidate_pool(
                            match_for(model_key, t), cfg, cooling_gate=cooling_gate,
                            is_cooling=bool(require_cooling[t]),
                        )
                        weights = None
                        if len(pool) > 1:
                            weights = candidate_weights(
                                np.fromiter(
                                    (c.distance for c in pool), dtype=float, count=len(pool)
                                ),
                                kernel=cfg.weight_kernel,
                                temperature=cfg.weight_temperature,
                                target_ess=target_ess,
                            )
                        entry = (pool, weights)
                        pools[(model_key, t)] = entry
                    pool, weights = entry
                    if weights is None:
                        candidate = pool[0]
                    else:
                        idx = int(rng.choice(weights.size, size=1, replace=True, p=weights)[0])
                        candidate = pool[idx]
                else:
                    pool = _candidate_pool(
                        match_for(model_key, t),
                        cfg,
                        cooling_gate=cooling_gate,
                        is_cooling=bool(require_cooling[t]),
                    )
                    if len(pool) == 1:
                        candidate = pool[0]
                    else:
                        distances = np.fromiter(
                            (c.distance for c in pool), dtype=float, count=len(pool)
                        )
                        idx = int(
                            sample_indices(
                                distances,
                                1,
                                rng,
                                kernel=cfg.weight_kernel,
                                temperature=cfg.weight_temperature,
                                target_ess=target_ess,
                            )[0]
                        )
                        candidate = pool[idx]
                col_model.append(candidate.model)
                col_scenario.append(candidate.scenario)
                col_year.append(candidate.year)
                col_temp.append(candidate.temperature)
                col_dist.append(candidate.distance)
        return col_model, col_scenario, col_year, col_temp, col_dist

    def _assemble_emulation_result(
        self,
        traj: Trajectory,
        match_for,
        donors: tuple[str, ...],
        member_rngs: Sequence[np.random.Generator],
        require_cooling: np.ndarray,
        n_match_sets: int = 0,
        matching_info: dict | None = None,
    ) -> EmulationResult:
        cfg = self.config
        n_t = traj.values.size
        n_donors = len(donors)
        col_model, col_scenario, col_year, col_temp, col_dist = self._member_columns(
            traj, match_for, donors, member_rngs, require_cooling
        )

        t_index = np.tile(np.arange(n_t, dtype=np.int64), cfg.n_samples)
        frame = pd.DataFrame(
            {
                "member": np.repeat(
                    np.arange(cfg.n_samples, dtype=np.int64), n_t
                ),
                "t_index": t_index,
                "year_input": traj.start_year + t_index,
                "input_temp": traj.values[t_index].astype(np.float64),
                "model": np.asarray(col_model, dtype=object),
                "scenario": np.asarray(col_scenario, dtype=object),
                "year": np.asarray(col_year, dtype=np.int64),
                "matched_temp": np.asarray(col_temp, dtype=np.float64),
                "distance": np.asarray(col_dist, dtype=np.float64),
            },
            columns=list(RESULT_COLUMNS),
        )
        if matching_info is None:
            matching_info = self._matching_info()
        logger.info(
            "Emulated %r: %d steps x %d members, %d donors (%s), "
            "%d MatchSets computed, matching=%s, splice_historical_windows=%s",
            traj.name,
            n_t,
            cfg.n_samples,
            n_donors,
            cfg.model_sampling,
            n_match_sets,
            matching_info["matching_backend_effective"],
            matching_info["splice_historical_windows"],
        )
        self._warn_if_out_of_library_range(frame, traj.name)
        return EmulationResult(
            frame=frame,
            input_name=traj.name,
            n_members=cfg.n_samples,
            config=cfg,
            matching=matching_info,
            donor_pool=tuple(sorted(self._library.model_keys)),
        )

    def emulate_batch(
        self,
        trajectories: Sequence[Trajectory | np.ndarray | str | Path],
        *,
        seed: int | np.random.Generator,
        start_years: int | Sequence[int] | None = None,
        models: Sequence[str] | None = None,
    ) -> list[EmulationResult]:
        """Batch emulate a sequence of GMT trajectories.

        When ``config.batch_tensorization=True``, batches candidate window matching
        across trajectories via BLAS tensor contractions in chunks of
        ``config.batch_chunk_size``.
        When ``config.batch_tensorization=False`` (default), executes single-trajectory
        emulations sequentially with identical member sampling.
        """
        n_trajs = len(trajectories)
        if n_trajs == 0:
            return []

        if isinstance(start_years, (int, np.integer)):
            sy_list: list[int | None] = [int(start_years)] * n_trajs
        elif start_years is not None:
            sy_list = [int(y) for y in start_years]
            if len(sy_list) != n_trajs:
                raise ConfigurationError(
                    f"start_years length ({len(sy_list)}) must match trajectories length ({n_trajs})"
                )
        else:
            sy_list = [None] * n_trajs

        if isinstance(seed, np.random.Generator):
            traj_rngs = [seed.spawn(1)[0] for _ in range(n_trajs)]
        elif isinstance(seed, (int, np.integer)) and not isinstance(seed, bool):
            traj_rngs = spawn_rngs(int(seed), n_trajs)
        else:
            raise ConfigurationError(
                f"seed must be an int or a numpy.random.Generator, got {type(seed).__name__}"
            )

        cfg = self.config
        if not cfg.batch_tensorization:
            return [
                self.emulate(
                    traj,
                    seed=traj_rngs[i],
                    start_year=sy_list[i],
                    models=models,
                )
                for i, traj in enumerate(trajectories)
            ]

        anchored = [
            self._anchor(self._coerce_trajectory(traj, sy_list[i]))
            for i, traj in enumerate(trajectories)
        ]
        trajs = [a[0] for a in anchored]
        donors = self._resolve_donors(models)
        if cfg.model_sampling == "fixed" and len(donors) != 1:
            raise ConfigurationError(
                "model_sampling='fixed' requires exactly one donor model; got "
                f"{len(donors)} ({list(donors)}). Pass models=['<key>']."
            )

        all_windows: list[tuple[np.ndarray, int]] = []
        all_drawdowns: list[float] = []
        all_gradients: list[np.ndarray] = []
        all_slopes: list[float] = []
        all_cooling: list[bool] = []
        all_target_offsets: list[float] = []
        traj_slices: list[slice] = []

        curr_offset = 0
        has_drawdown = cfg.drawdown_weight > 0
        has_gradient = cfg.gradient_weight > 0
        has_slope = (
            cfg.asymmetric_slope_weight > 0
            or cfg.cooling_match_policy in ("require", "prefer")
        )

        for traj in trajs:
            vals = traj.values
            n_t = vals.size
            traj_windows = [extract_window(vals, t, cfg.window_size) for t in range(n_t)]
            all_windows.extend(traj_windows)

            if has_drawdown:
                dd = self._input_drawdown(vals)
                all_drawdowns.extend(dd.tolist() if dd is not None else [0.0] * n_t)

            if has_gradient:
                if not self._windows.gradient.is_default:
                    grad = self._input_gradient(vals)
                    all_gradients.extend(grad if grad is not None else [np.zeros(0)] * n_t)
                elif self._windows.spline_degree is not None and self._windows.spline_degree > 0:
                    deg = self._windows.spline_degree
                    traj_grads = [gradient_coefficients(w[0], deg)[0] for w in traj_windows]
                    all_gradients.extend(traj_grads)
                else:
                    all_gradients.extend([np.zeros(0)] * n_t)

            if has_slope:
                slp = smoothed_slope(np.asarray(vals, dtype=float)) if vals.size >= 3 else np.zeros(n_t)
                all_slopes.extend(slp.tolist())

            req_cool = self._requires_cooling(vals)
            all_cooling.extend(req_cool.tolist())

            inp_offset, _ = self._level_offsets(traj, donors)
            all_target_offsets.extend([inp_offset] * n_t)

            traj_slices.append(slice(curr_offset, curr_offset + n_t))
            curr_offset += n_t

        arr_drawdowns = np.asarray(all_drawdowns, dtype=np.float64) if has_drawdown else None
        arr_gradients = np.asarray(all_gradients, dtype=np.float64) if has_gradient else None
        arr_slopes = np.asarray(all_slopes, dtype=np.float64) if has_slope else None
        arr_target_offsets = np.asarray(all_target_offsets, dtype=np.float64)
        arr_cooling = np.asarray(all_cooling, dtype=bool)

        needed_donors = [donors[0]] if cfg.model_sampling == "fixed" else donors
        all_match_sets: dict[str, list[MatchSet]] = {}
        total_windows = len(all_windows)

        traj_certified = np.zeros(total_windows, dtype=np.int64)
        traj_fallback = np.zeros(total_windows, dtype=np.int64)
        for m_key in needed_donors:
            m_sets: list[MatchSet | None] = [None] * total_windows
            if self._lattice is not None:
                m_sets = list(self._lattice_match(all_windows, m_key))
                for i, ms in enumerate(m_sets):
                    if ms is None:
                        traj_fallback[i] += 1
                    else:
                        traj_certified[i] += 1

            unresolved_indices = [i for i in range(total_windows) if m_sets[i] is None]
            if unresolved_indices:
                unresolved_windows = [all_windows[i] for i in unresolved_indices]
                _, donor_offsets = self._level_offsets(trajs[0], [m_key])
                d_offset = donor_offsets[m_key]

                b_sub = match_trajectories_tensor_batch(
                    unresolved_windows,
                    self._windows,
                    m_key,
                    magnitude_weight=cfg.magnitude_weight,
                    gradient_weight=cfg.gradient_weight,
                    drawdown_weight=cfg.drawdown_weight,
                    input_drawdowns=None if arr_drawdowns is None else arr_drawdowns[unresolved_indices],
                    asymmetric_slope_weight=cfg.asymmetric_slope_weight,
                    input_slopes=None if arr_slopes is None else arr_slopes[unresolved_indices],
                    gradient_normalization=cfg.gradient_normalization,
                    input_gradients=None if arr_gradients is None else arr_gradients[unresolved_indices],
                    target_level_offsets=arr_target_offsets[unresolved_indices],
                    candidate_level_offset=d_offset,
                    temporal_weighting=cfg.temporal_weighting,
                    center_weight_strength=cfg.center_weight_strength,
                    year_range=cfg.year_range,
                    feasible=self._gate,
                    require_cooling=arr_cooling[unresolved_indices],
                    cooling_feasible=self._cooling_gate(),
                    cooling_match_policy=cfg.cooling_match_policy,
                    max_temperature_distance=cfg.max_temperature_distance,
                    top_k=cfg.top_k,
                    batch_chunk_size=cfg.batch_chunk_size,
                )
                for idx_pos, orig_idx in enumerate(unresolved_indices):
                    m_sets[orig_idx] = b_sub[idx_pos]

            all_match_sets[m_key] = m_sets  # type: ignore[assignment]

        results: list[EmulationResult] = []
        for i, traj in enumerate(trajs):
            sl = traj_slices[i]
            traj_match_sets = {
                m_key: all_match_sets[m_key][sl] for m_key in needed_donors
            }
            member_rngs_i = spawn_rngs(traj_rngs[i], cfg.n_samples)

            def make_match_for(t_ms):
                def _mf(model_key: str, t: int, top_k: int | None | object = _USE_CONFIG_TOP_K) -> MatchSet:
                    return t_ms[model_key][t]
                return _mf

            results.append(
                self._assemble_emulation_result(
                    traj,
                    make_match_for(traj_match_sets),
                    donors,
                    member_rngs_i,
                    arr_cooling[sl],
                    n_match_sets=len(traj_match_sets) * traj.values.size,
                    matching_info=self._matching_info(
                        int(traj_certified[sl].sum()),
                        int(traj_fallback[sl].sum()),
                        input_record=anchored[i][1],
                    ),
                )
            )

        return results
