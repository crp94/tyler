"""Vectorized trajectory-window matching against a :class:`WindowLibrary`.

Semantics forked from the frozen
``src/temperature_matcher.py::get_closest_temperature_spline_sequence``
(the live W>1 path) unified with the legacy W=1 absolute-distance path,
with two deliberate fixes over the legacy code:

* the dead per-candidate ``UnivariateSpline`` refit (and the unused
  magnitude coefficients) inside the hot loop are gone — one broadcast
  distance expression scores every candidate window at once;
* the year gate is applied to the *matched* year
  (``start_year + target_position``) with inclusive bounds. The legacy
  gate ``start <= start_year <= end - W`` was both off by one (it
  dropped the last valid window) and anchored on the window start, which
  made the final years of the admissible range unreachable.

The tolerance band keeps the legacy W=1 fallback: when no candidate
temperature lies within ``max_temperature_distance`` of the target, the
single closest-in-temperature candidate is kept instead.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Protocol, Sequence

import numpy as np

from .. import fastpath
from ..errors import ConfigurationError, DataError, MatchingError
from ..io.gts import WindowLibrary
from .distance import gradient_distance, temporal_weights, weighted_level_distance
from .splines import gradient_coefficients

__all__ = [
    "Candidate",
    "MatchSet",
    "FeasibilityMask",
    "match_window",
    "match_windows_batch",
    "match_trajectories_tensor_batch",
    "window_gradients",
]


def window_gradients(windows: np.ndarray, degree: int) -> np.ndarray:
    """Default-spec gradient features of a stack of target windows, ``(N, C)``.

    Bitwise equal to :func:`~tyler.matching.splines.gradient_coefficients`
    (the per-window FITPACK fit): for ``W = 3, k = 1`` the interpolating
    linear spline's derivative coefficients are exactly ``np.diff(window)``
    (verified bitwise on 2.6e5 real and synthetic windows,
    ``test_fast_path_parity``); every other ``(W, k)`` runs FITPACK once per
    window. Used to compute the input trajectory's features once per call
    instead of once per window per donor.
    """
    windows = np.asarray(windows, dtype=np.float64)
    if windows.ndim == 2 and windows.shape[1] == 3 and int(degree) == 1 and windows.shape[0]:
        if np.isnan(windows).any():
            raise DataError("windows must be NaN-free for spline fitting")
        return np.diff(windows, axis=1)
    return gradient_coefficients(windows, degree)


def _scenario_ranks(scenarios: Sequence[str]) -> np.ndarray:
    """Rank of each scenario name in string order (ties share a rank).

    ``np.lexsort`` on these integer ranks orders exactly like on the names
    (``astype(str)``), without the per-step string conversion.
    """
    names = [str(s) for s in scenarios]
    uniq = sorted(set(names))
    pos = {n: i for i, n in enumerate(uniq)}
    return np.asarray([pos[n] for n in names], dtype=np.int64)


def _rank_order(
    d_row: np.ndarray, rank: np.ndarray, years: np.ndarray, top_k: int | None
) -> np.ndarray:
    """``np.lexsort((years, rank, d_row))[:top_k]`` (fast for ``top_k == 1``).

    For ``top_k == 1`` an argmin with a tie mask returns the same element:
    the lowest distance, ties broken by scenario name then year, then by
    position (lexsort is stable). NaN distances take the lexsort path.
    """
    if top_k == 1 and d_row.size and not np.isnan(d_row).any():
        tie = np.flatnonzero(d_row == d_row.min())
        if tie.size == 1:
            return tie
        return tie[np.lexsort((years[tie], rank[tie]))][:1]
    if top_k is not None and 1 < top_k < d_row.size // 4 and not np.isnan(d_row).any():
        # every element of the top_k has d <= the top_k-th smallest distance;
        # the stable lexsort of that subset (index order kept) is the head of
        # the full lexsort
        kth = np.partition(d_row, top_k - 1)[top_k - 1]
        sub = np.flatnonzero(d_row <= kth)
        return sub[np.lexsort((years[sub], rank[sub], d_row[sub]))][:top_k]
    order = np.lexsort((years, rank, d_row))
    return order if top_k is None else order[:top_k]


class FeasibilityMask(Protocol):
    """Anything that can veto (model, scenario, year) candidates.

    The production implementation is the indicator data layer's
    availability index (excluding non-joinable candidates *before* the
    argmin replaces the legacy retry loop); the matcher depends only on
    this protocol.
    """

    def is_feasible(
        self, model_key: str, scenario_name: str, years: np.ndarray
    ) -> np.ndarray:
        """Return a boolean array aligned with ``years``."""
        ...


@dataclass(frozen=True, slots=True)
class Candidate:
    """One matched (model, scenario, year) candidate."""

    model: str
    scenario: str
    year: int
    temperature: float
    distance: float


class MatchSet:
    """Candidates for one target window, deterministically ordered.

    Candidates are sorted by ``(distance, scenario, year)`` so ties break
    identically across runs and platforms.
    """

    __slots__ = ("candidates", "target_temperature")

    def __init__(
        self, candidates: Iterable[Candidate], target_temperature: float
    ) -> None:
        self.candidates: tuple[Candidate, ...] = tuple(
            sorted(candidates, key=lambda c: (c.distance, c.scenario, c.year))
        )
        if not self.candidates:
            raise MatchingError("MatchSet requires at least one candidate")
        self.target_temperature = float(target_temperature)

    def __len__(self) -> int:
        return len(self.candidates)

    def __iter__(self):
        return iter(self.candidates)

    def best(self) -> Candidate:
        """The lowest-distance candidate (deterministic under ties)."""
        return self.candidates[0]

    def top(self, k: int) -> list[Candidate]:
        """The ``k`` lowest-distance candidates (fewer if unavailable)."""
        if k < 1:
            raise ConfigurationError("k must be >= 1")
        return list(self.candidates[:k])

    def within(self, tolerance: float) -> list[Candidate]:
        """Candidates whose temperature is within ``tolerance`` degC of the target."""
        if tolerance < 0:
            raise ConfigurationError("tolerance must be non-negative")
        return [
            c
            for c in self.candidates
            if abs(c.temperature - self.target_temperature) <= tolerance
        ]

    @property
    def distances(self) -> np.ndarray:
        """Distances aligned with :attr:`candidates`."""
        return np.array([c.distance for c in self.candidates], dtype=np.float64)


def match_window(
    window: np.ndarray,
    target_position: int,
    library: WindowLibrary,
    model: str,
    *,
    magnitude_weight: float,
    gradient_weight: float,
    drawdown_weight: float = 0.0,
    input_drawdown: float | None = None,
    asymmetric_slope_weight: float = 0.0,
    input_slope: float | None = None,
    gradient_normalization: str = "none",
    input_gradient: np.ndarray | None = None,
    target_level_offset: float = 0.0,
    candidate_level_offset: float = 0.0,
    temporal_weighting: str = "center",
    center_weight_strength: float = 2.0,
    year_range: tuple[int, int] | None = None,
    feasible: FeasibilityMask | None = None,
    max_temperature_distance: float | None = 2.0,
    top_k: int | None = None,
) -> MatchSet:
    """Match one target window against ``model``'s candidate windows.

    Cost per candidate: ``magnitude_weight * weighted-L1(raw temps) +
    gradient_weight * L2(derivative-spline coeffs)``; the gradient term
    is short-circuited for W=1 (and when ``gradient_weight == 0``), where
    the cost reduces to ``magnitude_weight * |target - candidate|``.

    TYLER v1.1: when ``drawdown_weight > 0`` a third term
    ``drawdown_weight * |input_drawdown - dd_candidate|`` is added, where
    ``dd_candidate`` is the library's precomputed
    :func:`~tyler.io.gts.smoothed_drawdown` at the candidate's matched
    year (running max from the candidate scenario series' first
    available year) and ``input_drawdown`` is the caller-supplied
    drawdown of the *input* trajectory at the target step (running max
    from the input's own first year — the emulator computes it over the
    full trajectory, not the padded window). Both sides use the same
    fixed 21-year centered smoothing. ``drawdown_weight = 0`` (default)
    skips the term entirely, reproducing the v1.0 cost bitwise.

    TYLER v2 gradient options: ``gradient_normalization = "library_std"``
    divides every gradient-feature dimension (target and candidates) by
    the donor model's per-dimension feature std
    (:attr:`~tyler.io.gts.ModelWindows.grad_std` — the std across *all*
    of the model's candidate windows, before per-call filters; zero /
    non-finite stds fall back to 1) before the L2 distance. When the
    library was built with a non-default
    :class:`~tyler.matching.gradients.GradientSpec` (decoupled gradient
    window, multiscale features or presmoothing), the target's features
    can no longer be derived from the level window: the caller must pass
    ``input_gradient`` (the input trajectory's per-step feature row,
    matching ``grad_coeffs``' dimensionality — the emulator computes it
    via :func:`~tyler.matching.gradients.series_gradient_features`).
    With the default spec and ``input_gradient=None`` the target features
    are computed from ``window`` exactly as in v1.x.

    Filters, in order: ``year_range`` (inclusive, on the matched year
    ``start_year + target_position``), the ``feasible`` mask, then the
    ``max_temperature_distance`` band with legacy fallback-to-closest
    when the band is empty.

    Raises
    ------
    MatchingError
        Only when zero candidates survive year/feasibility filtering
        (the tolerance band never empties the set).
    """
    window = np.asarray(window, dtype=np.float64)
    if window.ndim != 1 or window.shape[0] != library.window_size:
        raise ConfigurationError(
            f"window shape {window.shape} does not match library "
            f"window_size {library.window_size}"
        )
    if np.isnan(window).any():
        raise DataError("target window must be NaN-free")
    if not 0 <= target_position < library.window_size:
        raise ConfigurationError(
            f"target_position {target_position} out of range for "
            f"window_size {library.window_size}"
        )
    if magnitude_weight < 0 or gradient_weight < 0:
        raise ConfigurationError("cost weights must be non-negative")
    if drawdown_weight < 0:
        raise ConfigurationError("drawdown_weight must be non-negative")
    if asymmetric_slope_weight < 0:
        raise ConfigurationError("asymmetric_slope_weight must be non-negative")
    if magnitude_weight + gradient_weight <= 0:
        raise ConfigurationError("at least one cost weight must be positive")
    if drawdown_weight > 0 and (
        input_drawdown is None or not np.isfinite(input_drawdown)
    ):
        raise ConfigurationError(
            "drawdown_weight > 0 requires a finite input_drawdown"
        )
    if asymmetric_slope_weight > 0 and (
        input_slope is None or not np.isfinite(input_slope)
    ):
        raise ConfigurationError(
            "asymmetric_slope_weight > 0 requires a finite input_slope"
        )
    if gradient_normalization not in ("none", "library_std"):
        raise ConfigurationError(
            "gradient_normalization must be 'none' or 'library_std', "
            f"got {gradient_normalization!r}"
        )
    if top_k is not None and top_k < 1:
        raise ConfigurationError("top_k must be >= 1 or None")
    if max_temperature_distance is not None and max_temperature_distance <= 0:
        raise ConfigurationError("max_temperature_distance must be positive or None")

    try:
        model_windows = library[model]
    except KeyError as exc:
        raise MatchingError(str(exc)) from None

    matched_years = model_windows.start_year + target_position
    mask = np.ones(model_windows.n_windows, dtype=bool)
    if year_range is not None:
        start, end = year_range
        if start > end:
            raise ConfigurationError("year_range start must be <= end")
        mask &= (matched_years >= start) & (matched_years <= end)
    if feasible is not None and mask.any():
        for scenario_index, scenario_name in enumerate(model_windows.scenarios):
            selected = mask & (model_windows.scenario_idx == scenario_index)
            if not selected.any():
                continue
            verdict = np.asarray(
                feasible.is_feasible(
                    model_windows.model, scenario_name, matched_years[selected]
                ),
                dtype=bool,
            )
            mask[selected] = verdict
    if not mask.any():
        raise MatchingError(
            f"No admissible candidate windows for model {model!r} "
            f"(year_range={year_range}, feasibility filter "
            f"{'on' if feasible is not None else 'off'})"
        )

    indices = np.flatnonzero(mask)
    raw = model_windows.raw[indices]
    # These offsets are deliberately confined to the level coordinate:
    # derivatives and drawdown retain their absolute-series definitions.
    scored_raw = raw - float(candidate_level_offset)
    scored_window = window - float(target_level_offset)
    candidate_temps = scored_raw[:, target_position] + float(target_level_offset)
    target_temperature = float(window[target_position])

    weights = temporal_weights(
        library.window_size, target_position, temporal_weighting, center_weight_strength
    )
    distances = magnitude_weight * weighted_level_distance(scored_window, scored_raw, weights)
    if gradient_weight > 0 and model_windows.grad_coeffs.shape[1] > 0:
        if input_gradient is not None:
            target_grad = np.asarray(input_gradient, dtype=np.float64)
            if (
                target_grad.ndim != 1
                or target_grad.shape[0] != model_windows.grad_coeffs.shape[1]
            ):
                raise DataError(
                    f"input_gradient shape {target_grad.shape} does not match "
                    f"the library's gradient features "
                    f"(C={model_windows.grad_coeffs.shape[1]})"
                )
        elif not library.gradient.is_default:
            raise ConfigurationError(
                "the window library uses a non-default gradient "
                "representation (decoupled from the level window); pass "
                "input_gradient for the target step"
            )
        else:
            target_grad = gradient_coefficients(window, library.spline_degree)[0]
        candidate_grads = model_windows.grad_coeffs[indices]
        if gradient_normalization == "library_std":
            scale = model_windows.grad_std
            if scale is None:
                scale = model_windows.grad_coeffs.std(axis=0)
            scale = np.where(np.isfinite(scale) & (scale > 0.0), scale, 1.0)
            target_grad = target_grad / scale
            candidate_grads = candidate_grads / scale
        distances = distances + gradient_weight * gradient_distance(
            target_grad, candidate_grads
        )
    if drawdown_weight > 0:
        if model_windows.drawdown is None:
            raise MatchingError(
                f"Model {model!r}: window library has no precomputed drawdown "
                "array; rebuild it via EmulatorLibrary.window_library (v1.1+)"
            )
        candidate_dd = model_windows.drawdown[indices, target_position]
        distances = distances + drawdown_weight * np.abs(
            candidate_dd - float(input_drawdown)
        )
    if asymmetric_slope_weight > 0 and input_slope is not None and input_slope < 0:
        if model_windows.window_size > 1:
            cand_slopes = (raw[:, -1] - raw[:, 0]) / (model_windows.window_size - 1)
            wrong_leg = cand_slopes > 0.0
            distances = distances + asymmetric_slope_weight * wrong_leg * (cand_slopes - float(input_slope))
        elif model_windows.drawdown is not None:
            candidate_dd = model_windows.drawdown[indices, target_position]
            wrong_leg = candidate_dd == 0.0
            distances = distances + asymmetric_slope_weight * wrong_leg.astype(float)

    if max_temperature_distance is not None:
        temp_deltas = np.abs(candidate_temps - target_temperature)
        band = temp_deltas <= max_temperature_distance
        if not band.any():
            # Legacy fallback: keep the single closest-in-temperature candidate.
            band = np.zeros_like(band)
            band[np.argmin(temp_deltas)] = True
        indices = indices[band]
        raw = raw[band]
        candidate_temps = candidate_temps[band]
        distances = distances[band]

    # Deterministic order before any truncation: distance, then scenario
    # name, then matched year.
    scenario_names = np.array(model_windows.scenarios, dtype=object)[
        model_windows.scenario_idx[indices]
    ]
    order = np.lexsort(
        (matched_years[indices], scenario_names.astype(str), distances)
    )
    if top_k is not None:
        order = order[:top_k]

    candidates = [
        Candidate(
            model=model_windows.model,
            scenario=str(scenario_names[i]),
            year=int(matched_years[indices[i]]),
            temperature=float(candidate_temps[i]),
            distance=float(distances[i]),
        )
        for i in order
    ]
    return MatchSet(candidates, target_temperature)


def match_windows_batch(
    windows: Sequence[tuple[np.ndarray, int]],
    library: WindowLibrary,
    model: str,
    *,
    magnitude_weight: float,
    gradient_weight: float,
    drawdown_weight: float = 0.0,
    input_drawdowns: np.ndarray | None = None,
    asymmetric_slope_weight: float = 0.0,
    input_slopes: np.ndarray | None = None,
    gradient_normalization: str = "none",
    input_gradients: np.ndarray | None = None,
    target_level_offset: float = 0.0,
    candidate_level_offset: float = 0.0,
    temporal_weighting: str = "center",
    center_weight_strength: float = 2.0,
    year_range: tuple[int, int] | None = None,
    feasible: FeasibilityMask | None = None,
    require_cooling: Sequence[bool] | None = None,
    cooling_feasible: FeasibilityMask | None = None,
    cooling_match_policy: str = "ignore",
    max_temperature_distance: float | None = 2.0,
    top_k: int | None = None,
) -> list[MatchSet]:
    """Batch match a sequence of windows across trajectory steps for a single donor model.

    Accelerates matching by reusing model candidate windows and broadcasting
    matrix distance computations across trajectory steps where possible.
    """
    return match_trajectories_tensor_batch(
        windows,
        library,
        model,
        magnitude_weight=magnitude_weight,
        gradient_weight=gradient_weight,
        drawdown_weight=drawdown_weight,
        input_drawdowns=input_drawdowns,
        asymmetric_slope_weight=asymmetric_slope_weight,
        input_slopes=input_slopes,
        gradient_normalization=gradient_normalization,
        input_gradients=input_gradients,
        target_level_offsets=target_level_offset,
        candidate_level_offset=candidate_level_offset,
        temporal_weighting=temporal_weighting,
        center_weight_strength=center_weight_strength,
        year_range=year_range,
        feasible=feasible,
        require_cooling=require_cooling,
        cooling_feasible=cooling_feasible,
        cooling_match_policy=cooling_match_policy,
        max_temperature_distance=max_temperature_distance,
        top_k=top_k,
    )


def match_trajectories_tensor_batch(
    windows: Sequence[tuple[np.ndarray, int]],
    library: WindowLibrary,
    model: str,
    *,
    magnitude_weight: float,
    gradient_weight: float,
    drawdown_weight: float = 0.0,
    input_drawdowns: np.ndarray | None = None,
    asymmetric_slope_weight: float = 0.0,
    input_slopes: np.ndarray | None = None,
    gradient_normalization: str = "none",
    input_gradients: np.ndarray | None = None,
    target_level_offsets: np.ndarray | float = 0.0,
    candidate_level_offset: float = 0.0,
    temporal_weighting: str = "center",
    center_weight_strength: float = 2.0,
    year_range: tuple[int, int] | None = None,
    feasible: FeasibilityMask | None = None,
    require_cooling: Sequence[bool] | None = None,
    cooling_feasible: FeasibilityMask | None = None,
    cooling_match_policy: str = "ignore",
    max_temperature_distance: float | None = 2.0,
    top_k: int | None = None,
    batch_chunk_size: int = 256,
) -> list[MatchSet]:
    """Batch match a sequence of windows across multiple trajectories and steps.

    Uses BLAS-accelerated tensor contraction and matrix broadcasting in chunks
    bounded by ``batch_chunk_size`` to compute level, gradient, drawdown, and
    slope penalties in parallel while bounding peak RAM overhead.
    """
    n_tot = len(windows)
    if n_tot == 0:
        return []

    req_cooling = (
        np.zeros(n_tot, dtype=bool)
        if require_cooling is None
        else np.asarray(require_cooling, dtype=bool)
    )
    target_offsets = (
        np.full(n_tot, float(target_level_offsets), dtype=np.float64)
        if np.isscalar(target_level_offsets)
        else np.asarray(target_level_offsets, dtype=np.float64)
    )
    input_dds = (
        None if input_drawdowns is None else np.asarray(input_drawdowns, dtype=np.float64)
    )
    input_slps = (
        None if input_slopes is None else np.asarray(input_slopes, dtype=np.float64)
    )
    input_grads = (
        None if input_gradients is None else np.asarray(input_gradients, dtype=np.float64)
    )

    try:
        model_windows = library[model]
    except KeyError as exc:
        raise MatchingError(str(exc)) from None

    # Group window indices by (target_position, is_cooling)
    groups: dict[tuple[int, bool], list[int]] = {}
    for i, (_, pos) in enumerate(windows):
        groups.setdefault((pos, bool(req_cooling[i])), []).append(i)

    results: list[MatchSet | None] = [None] * n_tot

    for (t_pos, is_cooling), idx_list in groups.items():
        matched_years = model_windows.start_year + t_pos
        mask = np.ones(model_windows.n_windows, dtype=bool)
        if year_range is not None:
            mask &= (matched_years >= year_range[0]) & (matched_years <= year_range[1])

        # Resolve feasibility gate
        gate = feasible
        if is_cooling:
            if cooling_match_policy == "require":
                gate = cooling_feasible
            elif cooling_match_policy == "prefer" and cooling_feasible is not None:
                pref_mask = mask.copy()
                for scenario_index, scenario_name in enumerate(model_windows.scenarios):
                    selected = pref_mask & (model_windows.scenario_idx == scenario_index)
                    if not selected.any():
                        continue
                    pref_mask[selected] = np.asarray(
                        cooling_feasible.is_feasible(
                            model_windows.model, scenario_name, matched_years[selected]
                        ),
                        dtype=bool,
                    )
                if pref_mask.any():
                    mask = pref_mask
                    gate = None  # Already filtered with cooling feasible

        if gate is not None and mask.any():
            for scenario_index, scenario_name in enumerate(model_windows.scenarios):
                selected = mask & (model_windows.scenario_idx == scenario_index)
                if not selected.any():
                    continue
                mask[selected] = np.asarray(
                    gate.is_feasible(
                        model_windows.model, scenario_name, matched_years[selected]
                    ),
                    dtype=bool,
                )

        if not mask.any():
            raise MatchingError(
                f"No admissible candidate windows for model {model!r} "
                f"(target_pos={t_pos}, cooling={is_cooling})"
            )

        indices = np.flatnonzero(mask)
        raw = model_windows.raw[indices]
        scored_raw = raw - float(candidate_level_offset)
        candidate_temps_base = scored_raw[:, t_pos]
        matched_years_cand = matched_years[indices]
        scenario_names = np.array(model_windows.scenarios, dtype=object)[
            model_windows.scenario_idx[indices]
        ]
        fast = fastpath.enabled()
        scen_rank = (
            _scenario_ranks(model_windows.scenarios)[model_windows.scenario_idx[indices]]
            if fast else None
        )
        cand_grads = model_windows.grad_coeffs[indices] if gradient_weight > 0 and model_windows.grad_coeffs.shape[1] > 0 else None
        cand_dd = (
            model_windows.drawdown[indices, t_pos]
            if drawdown_weight > 0 and model_windows.drawdown is not None
            else None
        )
        if drawdown_weight > 0 and model_windows.drawdown is None:
            raise MatchingError(
                f"Model {model!r}: window library has no precomputed drawdown array"
            )

        weights = temporal_weights(
            library.window_size, t_pos, temporal_weighting, center_weight_strength
        )

        # Process in chunks of batch_chunk_size
        n_group = len(idx_list)
        for c_start in range(0, n_group, batch_chunk_size):
            c_end = min(c_start + batch_chunk_size, n_group)
            chunk_idxs = idx_list[c_start:c_end]
            K = len(chunk_idxs)

            W_mat = np.stack([windows[i][0] for i in chunk_idxs])
            chunk_target_offsets = target_offsets[chunk_idxs]
            scored_windows = W_mat - chunk_target_offsets[:, None]
            target_temps = W_mat[:, t_pos]

            # Level distance via tensordot
            abs_diff = np.abs(scored_windows[:, None, :] - scored_raw[None, :, :])
            dists = magnitude_weight * np.tensordot(abs_diff, weights, axes=([2], [0]))

            # Gradient distance
            if gradient_weight > 0 and model_windows.grad_coeffs.shape[1] > 0:
                if input_grads is not None:
                    t_grads = input_grads[chunk_idxs]
                elif not library.gradient.is_default:
                    raise ConfigurationError(
                        "the window library uses a non-default gradient representation "
                        "(decoupled from the level window); pass input_gradients"
                    )
                else:
                    t_grads = np.stack(
                        [gradient_coefficients(windows[i][0], library.spline_degree)[0] for i in chunk_idxs]
                    )
                c_g = cand_grads
                if gradient_normalization == "library_std":
                    scale = model_windows.grad_std
                    if scale is None:
                        scale = model_windows.grad_coeffs.std(axis=0)
                    scale = np.where(np.isfinite(scale) & (scale > 0.0), scale, 1.0)
                    t_grads = t_grads / scale
                    c_g = c_g / scale
                diff_g = t_grads[:, None, :] - c_g[None, :, :]
                dists += gradient_weight * np.sqrt(np.sum(diff_g ** 2, axis=2))

            # Drawdown distance
            if drawdown_weight > 0 and input_dds is not None and cand_dd is not None:
                dists += drawdown_weight * np.abs(input_dds[chunk_idxs, None] - cand_dd[None, :])

            # Asymmetric slope penalty
            if asymmetric_slope_weight > 0 and input_slps is not None:
                chunk_slps = input_slps[chunk_idxs]
                neg_mask = chunk_slps < 0.0
                if neg_mask.any():
                    if model_windows.window_size > 1:
                        cand_slopes = (raw[:, -1] - raw[:, 0]) / (model_windows.window_size - 1)
                        wrong_leg = cand_slopes > 0.0
                        diff = wrong_leg[None, :] * (cand_slopes[None, :] - chunk_slps[:, None])
                        dists[neg_mask] += asymmetric_slope_weight * diff[neg_mask]
                    elif model_windows.drawdown is not None:
                        # Same rule as match_window: read the candidate
                        # drawdown straight from the library — ``cand_dd``
                        # is only populated when drawdown_weight > 0.
                        slope_dd = model_windows.drawdown[indices, t_pos]
                        wrong_leg = slope_dd == 0.0
                        dists[neg_mask] += asymmetric_slope_weight * wrong_leg[None, :].astype(float)

            # Band filter and deterministic ordering per window
            for k in range(K):
                orig_i = chunk_idxs[k]
                t_temp = float(target_temps[k])
                c_temp_k = candidate_temps_base + chunk_target_offsets[k]
                d_row = dists[k].copy()
                scen_k = scenario_names
                my_k = matched_years_cand
                rank_k = scen_rank

                if max_temperature_distance is not None:
                    d_temp = np.abs(c_temp_k - t_temp)
                    band = d_temp <= max_temperature_distance
                    if not band.any():
                        band = np.zeros_like(band)
                        band[np.argmin(d_temp)] = True
                    d_row = d_row[band]
                    c_temp_k = c_temp_k[band]
                    scen_k = scen_k[band]
                    my_k = my_k[band]
                    if rank_k is not None:
                        rank_k = rank_k[band]

                if rank_k is not None:
                    order = _rank_order(d_row, rank_k, my_k, top_k)
                else:
                    order = np.lexsort((my_k, scen_k.astype(str), d_row))
                    if top_k is not None:
                        order = order[:top_k]

                candidates = [
                    Candidate(
                        model=model_windows.model,
                        scenario=str(scen_k[idx]),
                        year=int(my_k[idx]),
                        temperature=float(c_temp_k[idx]),
                        distance=float(d_row[idx]),
                    )
                    for idx in order
                ]
                results[orig_i] = MatchSet(candidates, t_temp)

    return results  # type: ignore[return-value]
