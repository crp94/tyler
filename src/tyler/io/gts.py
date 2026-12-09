"""Reading the GTS_*.txt global-mean-temperature reference files.

Each ``GTS_{model}_1850_2300.txt`` file holds one whitespace-separated row
per scenario (see :data:`tyler.naming.SCENARIOS` for the row order), each
with 451 columns = years 1850-2300, absolute degC, ``NA`` for missing.

Parsing primitives are forked from the frozen
``src/surrogate/data_sources.py``. On top of them sit the matching-core
containers: :class:`ModelTemperatures` (NaN-filtered per-scenario series),
:class:`EmulatorLibrary` (a set of loaded models, with cheap ``exclude``
views for leave-one-model-out folds) and :class:`WindowLibrary`
(flattened per-model candidate-window arrays consumed by
:func:`tyler.matching.matcher.match_window`).
"""

from __future__ import annotations

from dataclasses import dataclass, replace as _dc_replace
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np

from ..errors import ConfigurationError, DataError
from ..matching.gradients import GradientSpec, series_gradient_features
from ..matching.splines import (
    CACHE_DIRNAME,
    SplineCache,
    SplineCacheKey,
    file_content_hash,
    gradient_coefficients,
)
from ..naming import (
    ClimateModel,
    SCENARIOS,
    SCENARIOS_BY_NAME,
    model_for_gts_stem,
    resolve_model,
    resolve_scenario,
)

__all__ = [
    "GTS_FIRST_YEAR",
    "DRAWDOWN_SMOOTH_WINDOW",
    "smoothed_slope",
    "slope_series",
    "parse_gts_value",
    "load_gts_file",
    "glue_trajectory",
    "smoothed_drawdown",
    "discover_gts_files",
    "ModelTemperatures",
    "ModelWindows",
    "SPLICE_CACHE_SUFFIX",
    "EDGE_CACHE_SUFFIX",
    "HISTORICAL_CONTINUATION_ORDER",
    "spliced_scenario_series",
    "historical_continuation_series",
    "windowing_series",
    "WindowLibrary",
    "EmulatorLibrary",
]

GTS_FIRST_YEAR = 1850

#: Smoothing window (years) of the drawdown matching term (TYLER v1.1).
#: Fixed at 21 — the same centered-rolling-mean convention the
#: nearest-year baseline uses (``NearestYearMethod(smooth_window=21)``):
#: wide enough to suppress the interannual noise that would otherwise
#: create spurious drawdowns on the warming leg (annual GMT noise has
#: ~0.1 degC std; a 21-year mean shrinks it ~4.6x, well below overshoot
#: declines of 0.3-0.5 degC), short enough to keep the multidecadal
#: overshoot decline itself. Kept a module constant (not an
#: ``EmulatorConfig`` field) so the window-library memoization key stays
#: unchanged.
DRAWDOWN_SMOOTH_WINDOW = 21

_STEM_SUFFIXES = ("_1850_2300", "_1850_2100")


def parse_gts_value(token: str) -> float:
    """Parse one GTS token; ``NA``/empty -> NaN.

    Tolerates stray leading non-numeric characters (one observed in
    ``GTS_UKESM1-0-LL_1850_2300.txt``: ``'r13.33'``).
    """
    if token in ("NA", ""):
        return float("nan")
    try:
        return float(token)
    except ValueError:
        stripped = token.lstrip("rRcC ")
        try:
            return float(stripped)
        except ValueError:
            return float("nan")


def load_gts_file(path: Path) -> dict[str, np.ndarray]:
    """Read one GTS file into ``{scenario_name: temperatures}``.

    Scenario keys are canonical names; row order comes from the registry,
    never from downstream position assumptions.
    """
    raw = np.genfromtxt(path, dtype=str)
    if raw.ndim != 2 or raw.shape[0] != len(SCENARIOS):
        raise DataError(
            f"Unexpected GTS shape {raw.shape} in {Path(path).name}: "
            f"expected {len(SCENARIOS)} scenario rows"
        )
    return {
        scenario.name: np.array([parse_gts_value(v) for v in raw[scenario.gts_row]])
        for scenario in SCENARIOS
    }


def glue_trajectory(historical: np.ndarray, ssp: np.ndarray) -> np.ndarray:
    """Splice historical into an SSP row wherever the SSP is NaN.

    Used both for continuous T-bar computation (surrogates) and for
    building spliced leave-one-model-out input trajectories
    (e.g. ssp585 2015-2039 + ssp534 2040-2100, which is native NaN
    before its 2040 branch point in most models).
    """
    return np.where(np.isnan(ssp), historical, ssp)


def smoothed_drawdown(
    temps: np.ndarray, smooth_window: int = DRAWDOWN_SMOOTH_WINDOW
) -> np.ndarray:
    """Running-max drawdown of a smoothed temperature series (TYLER v1.1).

    ``dd[t] = max_{s <= t}(smoothed[s]) - smoothed[t]`` where ``smoothed``
    is a centered ``smooth_window``-year rolling mean with edge shrinkage
    (``min_periods=1`` semantics — identical to the nearest-year
    baseline's smoothing and :func:`tyler.metrics.find_peak`). The
    running max starts at the series' own first element: for library
    scenario series this is the scenario's first available year, for
    input trajectories the input's first year (both documented in the
    matcher). dd is 0 on any never-yet-exceeded warming path and
    positive on the cooling leg of an overshoot.

    Parameters
    ----------
    temps
        1-D NaN-free absolute temperature series over *consecutive*
        years (callers split at year gaps).
    smooth_window
        Positive odd window length in years.
    """
    x = np.asarray(temps, dtype=np.float64)
    if x.ndim != 1 or x.size == 0:
        raise DataError("temps must be a non-empty 1-D array")
    if np.isnan(x).any():
        raise DataError("temps must be NaN-free (split at gaps first)")
    if smooth_window < 1 or smooth_window % 2 == 0:
        raise ConfigurationError("smooth_window must be a positive odd integer")
    n = x.size
    half = smooth_window // 2
    csum = np.concatenate(([0.0], np.cumsum(x)))
    lo = np.maximum(np.arange(n) - half, 0)
    hi = np.minimum(np.arange(n) + half + 1, n)
    smoothed = (csum[hi] - csum[lo]) / (hi - lo)
    return np.maximum.accumulate(smoothed) - smoothed


def smoothed_slope(
    temps: np.ndarray, smooth_window: int = DRAWDOWN_SMOOTH_WINDOW
) -> np.ndarray:
    """Centred slope (degC/yr) of the ``smooth_window``-smoothed series.

    A one-year centred difference on annual GMT is dominated by interannual
    variability: on CanESM5's real ssp534 cooling leg its interannual s.d. is
    ~0.095 degC against a forced trend of ~0.02 degC/yr, so only ~44% of
    genuinely-cooling years register as cooling and ~33% of warming years
    falsely do. Smoothing first -- with the same window and edge-shrinkage
    convention as :func:`smoothed_drawdown` -- recovers the forced signal, so
    the leg a year belongs to is decided by the trend rather than by weather.
    """
    x = np.asarray(temps, dtype=np.float64)
    if x.ndim != 1 or x.size == 0:
        raise DataError("temps must be a non-empty 1-D array")
    if np.isnan(x).any():
        raise DataError("temps must be NaN-free (split at gaps first)")
    if smooth_window < 1 or smooth_window % 2 == 0:
        raise ConfigurationError("smooth_window must be a positive odd integer")
    n = x.size
    half = smooth_window // 2
    csum = np.concatenate(([0.0], np.cumsum(x)))
    lo = np.maximum(np.arange(n) - half, 0)
    hi = np.minimum(np.arange(n) + half + 1, n)
    smoothed = (csum[hi] - csum[lo]) / (hi - lo)
    if n == 1:
        return np.zeros(1, dtype=np.float64)
    return np.gradient(smoothed)


def slope_series(years: np.ndarray, temps: np.ndarray) -> np.ndarray:
    """Per-run :func:`smoothed_slope` aligned with ``years`` (splits at gaps)."""
    out = np.empty(years.size, dtype=np.float64)
    if years.size == 0:
        return out
    breaks = np.flatnonzero(np.diff(years) != 1) + 1
    for run_start, run_end in zip(
        np.concatenate(([0], breaks)), np.concatenate((breaks, [years.size]))
    ):
        out[run_start:run_end] = smoothed_slope(temps[run_start:run_end])
    return out


def _drawdown_series(years: np.ndarray, temps: np.ndarray) -> np.ndarray:
    """Per-run smoothed drawdown aligned with ``years``.

    Splits the series at year gaps exactly like :func:`_scenario_windows`
    (smoothing and running max never cross a gap) and applies
    :func:`smoothed_drawdown` to each contiguous run.
    """
    out = np.empty(years.size, dtype=np.float64)
    if years.size == 0:
        return out
    breaks = np.flatnonzero(np.diff(years) != 1) + 1
    for run_start, run_end in zip(
        np.concatenate(([0], breaks)), np.concatenate((breaks, [years.size]))
    ):
        out[run_start:run_end] = smoothed_drawdown(temps[run_start:run_end])
    return out


def discover_gts_files(temperature_dir: Path) -> dict[str, tuple[ClimateModel, Path]]:
    """Map canonical model key -> (model, GTS path) for a directory."""
    out: dict[str, tuple[ClimateModel, Path]] = {}
    for path in sorted(Path(temperature_dir).glob("GTS_*.txt")):
        stem = path.stem[len("GTS_"):]
        for suffix in _STEM_SUFFIXES:
            if stem.endswith(suffix):
                stem = stem[: -len(suffix)]
                break
        try:
            model = model_for_gts_stem(stem)
        except KeyError:
            continue
        if model.key in out:
            raise DataError(
                f"two GTS files map to model {model.key!r}: "
                f"{out[model.key][1].name} and {path.name}. Their year ranges "
                "differ (e.g. _1850_2100 vs _1850_2300), so silently keeping "
                "the last one would change every library built from this "
                "directory. Remove or move one."
            )
        out[model.key] = (model, path)
    if not out:
        raise DataError(f"No recognised GTS_*.txt files in {temperature_dir}")
    return out


@dataclass(frozen=True, slots=True)
class ModelTemperatures:
    """NaN-filtered per-scenario temperature series for one model.

    ``series`` maps canonical scenario name to ``(years, temps)`` where
    both arrays have shape (M,) and hold only the non-NaN entries of the
    GTS row (M may be 0, e.g. an all-NA row). Treat as immutable.
    """

    model: ClimateModel
    path: Path
    source_hash: str
    series: dict[str, tuple[np.ndarray, np.ndarray]]

    @classmethod
    def from_file(
        cls,
        model: ClimateModel,
        path: Path,
        scenarios: Iterable[str] | None = None,
    ) -> ModelTemperatures:
        """Load one GTS file, keeping only ``scenarios`` (None = all)."""
        wanted = None if scenarios is None else tuple(scenarios)
        data = load_gts_file(path)
        series: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for name in (data if wanted is None else wanted):
            temps = data[name]
            valid = np.flatnonzero(~np.isnan(temps))
            series[name] = (
                (valid + GTS_FIRST_YEAR).astype(np.int64),
                temps[valid].astype(np.float64),
            )
        return cls(model, Path(path), file_content_hash(path), series)

    @property
    def scenario_names(self) -> tuple[str, ...]:
        return tuple(self.series)


@dataclass(frozen=True, slots=True)
class ModelWindows:
    """All admissible candidate windows of one model, flattened.

    One row per (scenario, start_year) window of ``window_size``
    consecutive years drawn from a contiguous non-NaN run (windows never
    span NaN gaps or non-contiguous years). ``spline_degree`` is 0 for
    ``window_size == 1``, where the gradient term does not exist and
    ``grad_coeffs`` is empty with shape (N, 0).

    ``drawdown`` (TYLER v1.1) mirrors ``raw``: entry ``[i, j]`` is the
    :func:`smoothed_drawdown` of the window's scenario series at year
    ``start_year[i] + j`` (running max from the scenario series' first
    available year, per contiguous run). ``None`` only for manually
    constructed instances predating v1.1; the matcher requires it when
    ``drawdown_weight > 0``.

    ``grad_coeffs`` holds whatever gradient features the library's
    :class:`~tyler.matching.gradients.GradientSpec` prescribes (TYLER v2);
    for the default spec these are the v1.x derivative-spline
    coefficients of the raw windows, bitwise. ``grad_std`` (TYLER v2) is
    the per-dimension standard deviation of ``grad_coeffs`` across all
    of this model's candidate windows — the scale used by
    ``gradient_normalization = "library_std"``; ``None`` when there are
    no gradient features or for manually constructed instances (the
    matcher then computes it on the fly).
    """

    model: str
    window_size: int
    spline_degree: int
    scenarios: tuple[str, ...]
    raw: np.ndarray  # (N, W) float64
    grad_coeffs: np.ndarray  # (N, C) float64; (N, 0) when W == 1
    scenario_idx: np.ndarray  # (N,) int64, index into `scenarios`
    start_year: np.ndarray  # (N,) int64
    center_temperature: np.ndarray  # (N,) float64 == raw[:, W // 2]
    drawdown: np.ndarray | None = None  # (N, W) float64; see docstring
    grad_std: np.ndarray | None = None  # (C,) float64; see docstring

    @property
    def n_windows(self) -> int:
        return int(self.raw.shape[0])


def _scenario_windows(
    years: np.ndarray, temps: np.ndarray, window_size: int
) -> tuple[np.ndarray, np.ndarray]:
    """Sliding windows over each contiguous run of years.

    Returns ``(windows (n, W), start_years (n,))``; empty when no run is
    long enough.
    """
    if years.size < window_size:
        return np.empty((0, window_size)), np.empty(0, dtype=np.int64)
    # Boundaries of maximal runs of consecutive years.
    breaks = np.flatnonzero(np.diff(years) != 1) + 1
    windows: list[np.ndarray] = []
    starts: list[np.ndarray] = []
    for run_start, run_end in zip(
        np.concatenate(([0], breaks)), np.concatenate((breaks, [years.size]))
    ):
        if run_end - run_start < window_size:
            continue
        block = np.lib.stride_tricks.sliding_window_view(
            temps[run_start:run_end], window_size
        )
        windows.append(np.ascontiguousarray(block))
        starts.append(years[run_start : run_end - window_size + 1])
    if not windows:
        return np.empty((0, window_size)), np.empty(0, dtype=np.int64)
    return np.concatenate(windows), np.concatenate(starts)


#: Suffix that distinguishes spliced (``splice_historical=True``) blocks
#: in the in-memory window memo and the on-disk spline cache (appended to
#: the gradient token of :class:`~tyler.matching.splines.SplineCacheKey`),
#: so spliced and unspliced coefficient blocks can never collide while
#: pre-existing (unspliced, default-spec) cache entries stay valid.
SPLICE_CACHE_SUFFIX = "splicehist"


def spliced_scenario_series(
    temperatures: "ModelTemperatures", scenario: str
) -> tuple[np.ndarray, np.ndarray, int] | None:
    """``scenario``'s series spliced onto the model's historical run (v1.2).

    Returns ``(years, temps, n_prefix)`` where the first ``n_prefix``
    entries are the borrowed continuation (historical years before the
    scenario's first year, plus — for ``ssp534`` branches that start after
    the historical run ends — the model's ``ssp585`` values for the gap
    years, the same splice used for the held-out-model inputs) and the rest is the scenario's own series,
    unchanged. Returns ``None`` when no splice applies: non-SSP scenarios
    (``historical``, ``hist-natural``), an empty series, or a model whose
    ``historical`` row is not loaded or does not precede the scenario.
    """
    if not scenario.startswith("ssp"):
        return None
    series = temperatures.series
    years, temps = series.get(scenario, (np.empty(0, dtype=np.int64), np.empty(0)))
    hist = series.get("historical")
    if years.size == 0 or hist is None or hist[0].size == 0:
        return None
    first = int(years[0])
    hy, ht = hist
    keep = hy < first
    if not keep.any():
        return None
    pre_years = [hy[keep]]
    pre_temps = [ht[keep]]
    hist_end = int(hy[keep][-1])
    if scenario == "ssp534" and first > hist_end + 1 and "ssp585" in series:
        fy, ft = series["ssp585"]
        gap = (fy > hist_end) & (fy < first)
        if gap.any():
            pre_years.append(fy[gap])
            pre_temps.append(ft[gap])
    p_years = np.concatenate(pre_years).astype(np.int64)
    p_temps = np.concatenate(pre_temps).astype(np.float64)
    return (
        np.concatenate((p_years, years)),
        np.concatenate((p_temps, temps)),
        int(p_years.size),
    )


#: Suffix that distinguishes edge-window (``edge_windows=True``) blocks in
#: the window memo and the spline cache (see :func:`windowing_series`).
EDGE_CACHE_SUFFIX = "edgewin"

#: Continuation of the historical run used for the windows centred on its
#: last years (``edge_windows=True``). SSP2-4.5 first, the CMIP6 DAMIP
#: convention for extending historical-type runs past 2014 (Gillett et al.
#: 2016, GMD 9, 3685); then the remaining SSPs from the closest forcing
#: outward. Only an SSP whose own series starts the year after the
#: historical run ends is eligible.
HISTORICAL_CONTINUATION_ORDER = (
    "ssp245", "ssp370", "ssp126", "ssp460", "ssp585", "ssp119", "ssp534",
)


def historical_continuation_series(
    temperatures: "ModelTemperatures",
) -> tuple[np.ndarray, np.ndarray, int, str] | None:
    """The model's historical run continued by one of its own SSPs (v1.2).

    Returns ``(years, temps, n_own, continuation)``: the first ``n_own``
    entries are the historical series, unchanged; the rest is the whole
    series of ``continuation``, the first loaded SSP of
    :data:`HISTORICAL_CONTINUATION_ORDER` that starts at
    ``historical_end + 1``. ``None`` when no historical run or no such SSP
    is loaded.

    Used only to give the historical windows centred on the last
    ``W // 2`` historical years (2014 at W=3) their right-hand context —
    and the drawdown / smoothed-slope / presmoothed-gradient series of the
    late historical years their centred smoothing support. The candidate
    stays keyed ``("historical", year)``, so indicator lookup is the real
    historical year. A single canonical continuation (rather than one per
    SSP) keeps every donor key ``(model, scenario, year)`` unique; the SSPs
    branch from the same historical state, so their first years differ by
    a few hundredths of a degree.
    """
    hist = temperatures.series.get("historical")
    if hist is None or hist[0].size == 0:
        return None
    hy, ht = hist
    end = int(hy[-1])
    for name in HISTORICAL_CONTINUATION_ORDER:
        cont = temperatures.series.get(name)
        if cont is None or cont[0].size == 0 or int(cont[0][0]) != end + 1:
            continue
        return (
            np.concatenate((hy, cont[0])).astype(np.int64),
            np.concatenate((ht, cont[1])).astype(np.float64),
            int(hy.size),
            name,
        )
    return None


def windowing_series(
    temperatures: "ModelTemperatures",
    scenario: str,
    *,
    splice_historical: bool = False,
    edge_windows: bool = False,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """The (unpadded) series a scenario's windows and features are built on.

    Returns ``(years, temps, restricted)``. ``restricted`` is True when the
    series carries years that are not the scenario's own (a historical
    splice before an SSP, or the continuation after the historical run),
    so only windows centred on own years may be kept. With both flags off
    this is ``temperatures.series[scenario]`` and ``False`` (v1.0/v1.1).
    """
    years, temps = temperatures.series[scenario]
    if splice_historical:
        spliced = spliced_scenario_series(temperatures, scenario)
        if spliced is not None:
            return spliced[0], spliced[1], True
    if edge_windows and scenario == "historical":
        ext = historical_continuation_series(temperatures)
        if ext is not None:
            return ext[0], ext[1], True
    return years, temps, False


def _edge_pad(window_size: int, scenario: str, years: np.ndarray, edge_windows: bool) -> int:
    """Right-edge padding (years) of an SSP series under ``edge_windows``.

    An SSP's last own year (2100 for most CMIP6 SSP runs) has no right
    neighbour, so no centred window exists for it. ``edge_windows`` pads
    the series end by ``W // 2`` repeats of its last value — the same
    ``np.pad(mode="edge")`` rule :func:`tyler.matching.windows.extract_window`
    applies to the input trajectory at its own end — so the donor's last
    year becomes a candidate and is compared on equal terms with an input
    that also ends there. Scenarios that run past ``year_range`` (e.g.
    extended ssp534/ssp585 to 2300) already have real data to the right
    of 2100; padding then only touches their last year (filtered by
    ``year_range``). The historical run is continued with real SSP data
    instead (:func:`historical_continuation_series`).
    """
    if not edge_windows or not scenario.startswith("ssp") or years.size == 0:
        return 0
    return window_size // 2


def _scenario_gradient_features(
    years: np.ndarray,
    temps: np.ndarray,
    window_size: int,
    spline_degree: int,
    gradient: GradientSpec,
    pad_right: int = 0,
) -> np.ndarray:
    """Per-candidate-window gradient features under a non-default spec.

    Mirrors :func:`_scenario_windows` run-by-run (same run order, same
    admissible windows): per contiguous run the per-position features of
    :func:`tyler.matching.gradients.series_gradient_features` are sliced
    at each candidate window's matched position ``i + W // 2``, so row j
    of the result belongs to row j of ``_scenario_windows``' output.
    """
    target_position = window_size // 2
    breaks = np.flatnonzero(np.diff(years) != 1) + 1
    blocks: list[np.ndarray] = []
    for run_start, run_end in zip(
        np.concatenate(([0], breaks)), np.concatenate((breaks, [years.size]))
    ):
        length = run_end - run_start
        # ``pad_right`` (edge windows) extends the series' last run by
        # padded years: features are computed on the real values only
        # (series_gradient_features edge-pads itself, like the input side)
        # and the padded positions repeat the last row; windows centred on
        # padded years are dropped by the caller.
        pad = pad_right if run_end == years.size else 0
        if length + pad < window_size:
            continue
        feats = series_gradient_features(
            temps[run_start:run_end], gradient, window_size, spline_degree or None
        )
        if pad:
            feats = np.concatenate((feats, np.repeat(feats[-1:], pad, axis=0)))
        n_windows = length + pad - window_size + 1
        blocks.append(feats[target_position : target_position + n_windows])
    if not blocks:
        return np.empty((0, 0))
    return np.concatenate(blocks)


def _build_model_windows(
    temperatures: ModelTemperatures,
    window_size: int,
    spline_degree: int,
    cache: SplineCache | None,
    gradient: GradientSpec | None = None,
    splice_historical: bool = False,
    edge_windows: bool = False,
) -> ModelWindows:
    """Assemble the flattened window arrays for one model.

    ``splice_historical`` (TYLER v1.2): SSP windows, drawdown and gradient
    features are built on :func:`spliced_scenario_series` and only the
    windows whose matched year ``start + W // 2`` is one of the SSP's own
    years are kept. ``edge_windows`` (TYLER v1.2) makes the series-edge
    years reachable: the historical run is windowed on
    :func:`historical_continuation_series` (2014 at W=3), and each SSP
    series end is edge-padded by ``W // 2`` years (:func:`_edge_pad`;
    2100 at W=3 when the SSP stops in 2100). Drawdown and gradient series
    are computed on the real (unpadded) values; candidates stay keyed on
    their own scenario and year. Both ``False`` is the v1.0/v1.1 code
    path, untouched.
    """
    gradient = gradient if gradient is not None else GradientSpec()
    raw_blocks: list[np.ndarray] = []
    grad_blocks: list[np.ndarray] = []
    dd_blocks: list[np.ndarray] = []
    idx_blocks: list[np.ndarray] = []
    year_blocks: list[np.ndarray] = []
    scenarios = temperatures.scenario_names
    target_position = window_size // 2

    for scenario_index, name in enumerate(scenarios):
        own_years = temperatures.series[name][0]
        years, temps, restricted = windowing_series(
            temperatures,
            name,
            splice_historical=splice_historical,
            edge_windows=edge_windows,
        )
        spliced = splice_historical and restricted and name != "historical"
        pad = _edge_pad(window_size, name, years, edge_windows)
        dd_series = _drawdown_series(years, temps)
        if pad:
            # Edge padding (see _edge_pad): repeat the last value / last
            # drawdown; the per-year series of the real years are unchanged.
            w_years = np.concatenate(
                (years, years[-1] + np.arange(1, pad + 1, dtype=np.int64))
            )
            w_temps = np.concatenate((temps, np.repeat(temps[-1:], pad)))
            w_dd = np.concatenate((dd_series, np.repeat(dd_series[-1:], pad)))
        else:
            w_years, w_temps, w_dd = years, temps, dd_series
        keep: np.ndarray | None = None
        windows, start_years = _scenario_windows(w_years, w_temps, window_size)
        if restricted or pad:
            # Window the extended series (runs still split at year gaps),
            # then keep only windows centred on the scenario's own years.
            keep = np.isin(start_years + target_position, own_years)
            windows, start_years = windows[keep], start_years[keep]
        if start_years.size == 0:
            continue
        # Drawdown windows share the run structure of the raw windows:
        # windowing the aligned per-run drawdown series yields identical
        # start_years by construction.
        dd_windows, _ = _scenario_windows(w_years, w_dd, window_size)
        if keep is not None:
            dd_windows = dd_windows[keep]
        suffixes = []
        if spliced:
            suffixes.append(SPLICE_CACHE_SUFFIX)
        if pad or (restricted and name == "historical"):
            suffixes.append(EDGE_CACHE_SUFFIX)
        token_suffix = "-".join(suffixes)
        if gradient.is_default and spline_degree > 0:
            key = SplineCacheKey(
                model_key=temperatures.model.key,
                scenario=name,
                window_size=window_size,
                degree=spline_degree,
                source_hash=temperatures.source_hash,
                **({"gradient": f"default-{token_suffix}"} if token_suffix else {}),
            )
            grads = None
            if cache is not None:
                cached = cache.load(key)
                if cached is not None and np.array_equal(cached[0], start_years):
                    grads = cached[1]
            if grads is None:
                grads = gradient_coefficients(windows, spline_degree)
                if cache is not None:
                    cache.store(key, start_years, grads)
        elif gradient.is_default:
            grads = np.empty((start_years.size, 0))
        else:
            # TYLER v2 gradient representations: distinct cache stem via
            # the gradient token; identical start-year alignment guard.
            key = SplineCacheKey(
                model_key=temperatures.model.key,
                scenario=name,
                window_size=window_size,
                degree=spline_degree,
                source_hash=temperatures.source_hash,
                gradient=(
                    gradient.cache_token()
                    if not token_suffix
                    else f"{gradient.cache_token()}-{token_suffix}"
                ),
            )
            grads = None
            if cache is not None:
                cached = cache.load(key)
                if cached is not None and np.array_equal(cached[0], start_years):
                    grads = cached[1]
            if grads is None:
                grads = _scenario_gradient_features(
                    years, temps, window_size, spline_degree, gradient, pad_right=pad
                )
                if keep is not None and grads.shape[0] == keep.size:
                    grads = grads[keep]
                if grads.shape[0] != start_years.size:
                    # A row count that disagrees with the window count means
                    # the gradient builder and the level builder disagree about
                    # this scenario's windows. Reshaping silently re-bins the
                    # features onto the wrong windows; refuse instead.
                    if grads.size % start_years.size:
                        raise DataError(
                            f"gradient features for {temperatures.model.key}/{name} "
                            f"have shape {grads.shape}, which is not "
                            f"reshapeable onto {start_years.size} candidate "
                            "windows - the level and gradient window builders "
                            "disagree"
                        )
                    grads = grads.reshape(start_years.size, -1)
                if cache is not None and grads.shape[1] > 0:
                    cache.store(key, start_years, grads)
        raw_blocks.append(windows)
        grad_blocks.append(grads)
        dd_blocks.append(dd_windows)
        idx_blocks.append(np.full(start_years.size, scenario_index, dtype=np.int64))
        year_blocks.append(start_years)

    if raw_blocks:
        raw = np.concatenate(raw_blocks)
        grad_coeffs = np.concatenate(grad_blocks)
        drawdown = np.concatenate(dd_blocks)
        scenario_idx = np.concatenate(idx_blocks)
        start_year = np.concatenate(year_blocks)
    else:
        raw = np.empty((0, window_size))
        grad_coeffs = np.empty((0, 0))
        drawdown = np.empty((0, window_size))
        scenario_idx = np.empty(0, dtype=np.int64)
        start_year = np.empty(0, dtype=np.int64)

    grad_std = (
        grad_coeffs.std(axis=0)
        if grad_coeffs.shape[0] > 0 and grad_coeffs.shape[1] > 0
        else None
    )
    return ModelWindows(
        model=temperatures.model.key,
        window_size=window_size,
        spline_degree=spline_degree,
        scenarios=scenarios,
        raw=raw,
        grad_coeffs=grad_coeffs,
        scenario_idx=scenario_idx,
        start_year=start_year,
        center_temperature=raw[:, window_size // 2].copy(),
        drawdown=drawdown,
        grad_std=grad_std,
    )


class WindowLibrary:
    """Per-model flattened candidate windows for one (W, degree, gradient).

    ``gradient`` (TYLER v2) records the
    :class:`~tyler.matching.gradients.GradientSpec` the ``grad_coeffs``
    were built with; the default spec reproduces v1.x. The matcher uses
    it to decide whether target gradient features can be derived from
    the level window (default spec) or must be supplied by the caller
    (decoupled specs).
    """

    def __init__(
        self,
        window_size: int,
        spline_degree: int,
        per_model: Mapping[str, ModelWindows],
        gradient: GradientSpec | None = None,
        *,
        splice_historical: bool = False,
        edge_windows: bool = False,
        lattice_memo: dict | None = None,
    ) -> None:
        self.window_size = window_size
        self.spline_degree = spline_degree
        #: In-memory memo of built state lattices
        #: (:class:`tyler.matching.lattice.StateLatticeIndex`), owned by the
        #: :class:`EmulatorLibrary` that built these windows and shared by
        #: every window library / ``exclude`` view drawn from it, so a new
        #: emulator on the same library and config reuses the lattice instead
        #: of rebuilding it. None (manual instances) disables the memo.
        self.lattice_memo = lattice_memo
        self.gradient = gradient if gradient is not None else GradientSpec()
        #: TYLER v1.2: True when SSP windows were built on the
        #: historical-spliced series (see EmulatorLibrary.window_library).
        self.splice_historical = bool(splice_historical)
        #: TYLER v1.2: True when the series-edge windows (historical tail
        #: continued by an SSP, SSP end edge-padded) were built.
        self.edge_windows = bool(edge_windows)
        self._per_model = dict(per_model)

    @property
    def model_keys(self) -> tuple[str, ...]:
        return tuple(self._per_model)

    def __contains__(self, model_key: str) -> bool:
        return model_key in self._per_model

    def __getitem__(self, model_key: str) -> ModelWindows:
        try:
            return self._per_model[model_key]
        except KeyError:
            raise KeyError(
                f"Model {model_key!r} not in window library; "
                f"available: {sorted(self._per_model)}"
            ) from None


class EmulatorLibrary:
    """Loaded GTS reference temperatures for a set of models.

    ``exclude`` returns a cheap view over the same parsed data and the
    same window cache, so leave-one-model-out folds never reload or refit
    anything. Gradient-spline coefficients are additionally cached on
    disk under ``cache_dir`` (default
    ``<temperature_dir>/.tyler_spline_cache``).
    """

    def __init__(
        self,
        models: dict[str, ModelTemperatures],
        model_keys: Iterable[str],
        cache_dir: Path | None,
        _window_cache: dict[tuple[int, int, str, str], ModelWindows] | None = None,
        _lattice_memo: dict | None = None,
        dropped_scenarios: tuple[str, ...] = (),
    ) -> None:
        #: Scenarios hidden from every model by :meth:`without_scenarios`
        #: (sorted; ``()`` for a normal library). Part of every per-donor-set
        #: fit-cache key, so a fit made without a scenario is never reused by
        #: a fold that may see it.
        self.dropped_scenarios: tuple[str, ...] = tuple(sorted(dropped_scenarios))
        self._models = models
        self._keys = tuple(model_keys)
        self._cache_dir = cache_dir
        self._window_cache = _window_cache if _window_cache is not None else {}
        #: Built state lattices, keyed like the window memo plus the lattice
        #: grid / cost / admissible-row identity (see WindowLibrary.lattice_memo).
        self._lattice_memo = _lattice_memo if _lattice_memo is not None else {}

    @classmethod
    def load(
        cls,
        temperature_dir: Path,
        models: Iterable[str] | None = None,
        scenarios: Iterable[str] | None = None,
        cache_dir: Path | None = None,
    ) -> EmulatorLibrary:
        """Load GTS files from ``temperature_dir``.

        Parameters
        ----------
        models
            Model identifiers (canonical keys or GTS stems) to load;
            None loads every recognised file.
        scenarios
            Canonical scenario names to keep; None keeps all nine.
        cache_dir
            Directory for the on-disk spline cache; None uses
            ``<temperature_dir>/.tyler_spline_cache``.
        """
        temperature_dir = Path(temperature_dir)
        discovered = discover_gts_files(temperature_dir)
        if models is not None:
            wanted = {resolve_model(name).key for name in models}
            missing = sorted(wanted - discovered.keys())
            if missing:
                raise DataError(
                    f"No GTS files in {temperature_dir} for models {missing}"
                )
            discovered = {k: v for k, v in discovered.items() if k in wanted}
        if scenarios is not None:
            scenarios = tuple(scenarios)
            unknown = [s for s in scenarios if s not in SCENARIOS_BY_NAME]
            if unknown:
                raise ConfigurationError(
                    f"Unknown scenarios {unknown}; valid: {sorted(SCENARIOS_BY_NAME)}"
                )
        loaded = {
            key: ModelTemperatures.from_file(model, path, scenarios=scenarios)
            for key, (model, path) in sorted(discovered.items())
        }
        resolved_cache = (
            Path(cache_dir) if cache_dir is not None else temperature_dir / CACHE_DIRNAME
        )
        return cls(loaded, loaded.keys(), resolved_cache)

    @property
    def model_keys(self) -> tuple[str, ...]:
        return self._keys

    def __contains__(self, model_key: str) -> bool:
        return model_key in self._keys

    def __getitem__(self, model_key: str) -> ModelTemperatures:
        if model_key not in self._keys:
            raise KeyError(
                f"Model {model_key!r} not in library; available: {list(self._keys)}"
            )
        return self._models[model_key]

    def exclude(self, *model_keys: str) -> EmulatorLibrary:
        """View of this library without ``model_keys`` (for LOMO folds)."""
        dropped = {resolve_model(name).key for name in model_keys}
        missing = sorted(dropped - set(self._keys))
        if missing:
            raise KeyError(f"Cannot exclude models not in library: {missing}")
        remaining = tuple(k for k in self._keys if k not in dropped)
        if not remaining:
            raise DataError("exclude() would leave an empty library")
        return EmulatorLibrary(
            self._models, remaining, self._cache_dir, self._window_cache,
            self._lattice_memo, dropped_scenarios=self.dropped_scenarios,
        )

    def without_scenarios(self, *scenarios: str) -> EmulatorLibrary:
        """View of this library with ``scenarios`` removed from every model
        (leave-one-scenario-out folds).

        The scenarios' GMT series are dropped from each model's
        :class:`ModelTemperatures`, so analogue candidate windows and every
        baseline's training data (all of which enumerate
        ``ModelTemperatures.series``) lose them alike. ``historical`` cannot
        be dropped. The view has its own window/lattice memo and its own
        spline-cache directory (``<cache_dir>/dropped-<names>``), so its
        windows never mix with the full library's. Calling it on a view
        accumulates: the result hides the union.
        """
        names = {resolve_scenario(str(s)).name for s in scenarios}
        if "historical" in names:
            raise ConfigurationError("without_scenarios: 'historical' cannot be dropped")
        dropped = tuple(sorted(set(self.dropped_scenarios) | names))
        if dropped == self.dropped_scenarios:
            return self
        models = {
            key: _dc_replace(
                temps,
                series={n: v for n, v in temps.series.items() if n not in names},
            )
            for key, temps in self._models.items()
        }
        cache_dir = (
            None if self._cache_dir is None
            else Path(self._cache_dir) / ("dropped-" + "-".join(dropped))
        )
        return EmulatorLibrary(models, self._keys, cache_dir, dropped_scenarios=dropped)

    def window_library(
        self,
        window_size: int,
        spline_degree: int | None = None,
        gradient: GradientSpec | None = None,
        *,
        splice_historical: bool = False,
        edge_windows: bool = False,
    ) -> WindowLibrary:
        """Build (or fetch from cache) the window arrays for (W, degree, gradient).

        ``spline_degree=None`` applies the legacy auto rule
        ``min(3, max(1, G - 2))`` on the gradient window ``G``
        (``gradient.window`` when set, else ``window_size``); the degree
        is forced to 0 when no gradient features exist (``G == 1``, or
        multiscale features, which have no spline). ``gradient=None`` is
        the default :class:`~tyler.matching.gradients.GradientSpec`
        (v1.x features). Per-model results are memoized in memory
        (shared across ``exclude`` views, keyed by (W, degree, gradient
        token, model)) and backed by the on-disk spline cache.

        ``splice_historical`` (TYLER v1.2, see
        :attr:`tyler.config.EmulatorConfig.splice_historical_windows`)
        builds SSP windows on the historical-spliced series; it extends the
        memo key and the spline-cache gradient token, so spliced and
        unspliced blocks never collide. The default ``False`` keeps the
        pre-v1.2 windows and cache entries bitwise.

        ``edge_windows`` (TYLER v1.2, see
        :attr:`tyler.config.EmulatorConfig.edge_windows`) adds the windows
        centred on the series-edge years (historical 2014, SSP 2100 at
        W=3); it extends the memo key and cache token in the same way.
        """
        if window_size < 1:
            raise ConfigurationError("window_size must be >= 1")
        gradient = gradient if gradient is not None else GradientSpec()
        if gradient.is_default:
            # Legacy resolution path, error message included.
            if window_size == 1:
                degree = 0
            elif spline_degree is None:
                degree = min(3, max(1, window_size - 2))
            else:
                degree = spline_degree
                if not 1 <= degree < window_size:
                    raise ConfigurationError(
                        f"spline_degree must satisfy 1 <= degree < window_size, "
                        f"got {degree} for window_size {window_size}"
                    )
        else:
            degree = gradient.effective_degree(window_size, spline_degree)
        disk_cache = SplineCache(self._cache_dir) if self._cache_dir is not None else None
        token = gradient.cache_token()
        if splice_historical:
            token = f"{token}|{SPLICE_CACHE_SUFFIX}"
        if edge_windows:
            token = f"{token}|{EDGE_CACHE_SUFFIX}"
        per_model: dict[str, ModelWindows] = {}
        for key in self._keys:
            memo_key = (window_size, degree, token, key)
            if memo_key not in self._window_cache:
                self._window_cache[memo_key] = _build_model_windows(
                    self._models[key],
                    window_size,
                    degree,
                    disk_cache,
                    gradient,
                    splice_historical=bool(splice_historical),
                    edge_windows=bool(edge_windows),
                )
            per_model[key] = self._window_cache[memo_key]
        return WindowLibrary(
            window_size,
            degree,
            per_model,
            gradient,
            splice_historical=bool(splice_historical),
            edge_windows=bool(edge_windows),
            lattice_memo=self._lattice_memo,
        )
