"""Gradient-representation options for the matching cost (TYLER v2).

The v1.0 matcher describes a window's trajectory context with the
coefficients of an interpolating derivative spline fitted on the *level
window itself* (``W`` years). :class:`GradientSpec` generalizes how those
gradient features are built, as three independent, individually
defaultable options (each default reproduces the v1.0 features bitwise):

``window`` (``gradient_window``)
    Decouple the gradient context from the level window: gradient
    features are computed over a ``window``-year centered window around
    the matched year (edge-padded within each contiguous run of years)
    while the level term keeps the ``window_size``-year window.
    ``None`` (default) uses the level window — the v1.0 behaviour.
``features`` (``gradient_features``)
    ``"spline"`` (default): derivative-spline coefficients, as v1.0.
    ``"multiscale"``: least-squares slopes over
    :data:`MULTISCALE_SLOPE_WINDOWS` = (3, 11, 31)-year centered windows
    plus one least-squares curvature term over
    :data:`MULTISCALE_CURVATURE_WINDOW` = 11 years, all edge-padded —
    4 dimensions of explicit short/mid/long trajectory context.
``presmooth`` (``gradient_presmooth``)
    Centered ``presmooth``-year rolling mean (edge shrinkage,
    ``min_periods=1`` semantics — the same convention as
    :func:`tyler.io.gts.smoothed_drawdown`) applied to the series
    *before* gradient features are computed. The level term always sees
    the raw temperatures. 0 (default) = off.

A fourth option, ``gradient_normalization`` (``"none"`` | ``"library_std"``),
lives in :class:`tyler.config.EmulatorConfig` only: it standardizes each
gradient-feature dimension by its standard deviation across the donor
model's candidate windows at *match* time (see
:func:`tyler.matching.matcher.match_window`), so it never changes the
stored/cached features and deliberately stays out of the cache keys.

Feature semantics
-----------------
All feature builders are *per-position*: given a contiguous-year series
they return one feature row per position, aligned with the series. The
window library slices these rows at each candidate window's matched year
(``start_year + window_size // 2``); the emulator slices them at each
input time step. Windows overhanging the series are edge-padded
(``np.pad(mode="edge")``) — the identical convention to
:func:`tyler.matching.windows.extract_window`, so input and library
features are exchangeable. For the default spec the per-position spline
features equal the v1.0 per-window computation exactly (same windows,
same :func:`~tyler.matching.splines.gradient_coefficients` call).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..errors import ConfigurationError, DataError
from .splines import gradient_coefficients

__all__ = [
    "GRADIENT_FEATURES",
    "GRADIENT_NORMALIZATIONS",
    "MULTISCALE_SLOPE_WINDOWS",
    "MULTISCALE_CURVATURE_WINDOW",
    "GradientSpec",
    "centered_rolling_mean",
    "multiscale_features",
    "series_gradient_features",
]

GRADIENT_FEATURES: tuple[str, ...] = ("spline", "multiscale")
GRADIENT_NORMALIZATIONS: tuple[str, ...] = ("none", "library_std")

#: Centered window lengths (years) of the multiscale slope features.
MULTISCALE_SLOPE_WINDOWS: tuple[int, ...] = (3, 11, 31)
#: Centered window length (years) of the single multiscale curvature term.
MULTISCALE_CURVATURE_WINDOW: int = 11


@dataclass(frozen=True, slots=True)
class GradientSpec:
    """How gradient features are built (see module docstring).

    The default instance (``window=None, features="spline",
    presmooth=0``) reproduces the TYLER v1.x gradient features bitwise;
    :attr:`is_default` gates every legacy fast path and keeps legacy
    spline-cache entries valid (:meth:`cache_token` == ``"default"``).
    """

    window: int | None = None
    features: str = "spline"
    presmooth: int = 0

    def __post_init__(self) -> None:
        if self.window is not None:
            if int(self.window) < 2:
                raise ConfigurationError("gradient_window must be >= 2 or None")
            if self.features == "multiscale":
                raise ConfigurationError(
                    "gradient_window applies to spline gradient features only; "
                    "multiscale windows are fixed at "
                    f"{MULTISCALE_SLOPE_WINDOWS} years"
                )
            object.__setattr__(self, "window", int(self.window))
        if self.features not in GRADIENT_FEATURES:
            raise ConfigurationError(
                f"gradient_features must be one of {GRADIENT_FEATURES}, "
                f"got {self.features!r}"
            )
        presmooth = int(self.presmooth)
        if presmooth != 0 and (presmooth < 3 or presmooth % 2 == 0):
            raise ConfigurationError(
                "gradient_presmooth must be 0 (off) or an odd integer >= 3"
            )
        object.__setattr__(self, "presmooth", presmooth)

    @property
    def is_default(self) -> bool:
        """True when this spec reproduces the v1.0 gradient features."""
        return self.window is None and self.features == "spline" and self.presmooth == 0

    def effective_window(self, window_size: int) -> int:
        """The gradient context window: ``window`` or the level window."""
        return int(self.window) if self.window is not None else int(window_size)

    def effective_degree(self, window_size: int, spline_degree: int | None) -> int:
        """Resolved gradient-spline degree for this spec.

        Mirrors the legacy auto rule on the *gradient* window ``G``:
        degree 0 (no gradient features) for ``G == 1`` or multiscale
        features (which have no spline), else ``spline_degree`` if given
        (validated ``1 <= degree < G``) or ``min(3, max(1, G - 2))``.
        """
        if self.features == "multiscale":
            return 0
        gw = self.effective_window(window_size)
        if gw == 1:
            return 0
        if spline_degree is None:
            return min(3, max(1, gw - 2))
        degree = int(spline_degree)
        if not 1 <= degree < gw:
            raise ConfigurationError(
                f"spline_degree must satisfy 1 <= degree < gradient window, "
                f"got {degree} for gradient window {gw}"
            )
        return degree

    def cache_token(self) -> str:
        """Deterministic short token identifying non-default feature content.

        ``"default"`` for the default spec — the spline cache and the
        in-memory window memo special-case it so pre-v2 cache entries
        stay valid byte-for-byte. ``gradient_normalization`` is absent
        by design (it is applied at match time, not baked into features).
        """
        if self.is_default:
            return "default"
        parts: list[str] = []
        if self.window is not None:
            parts.append(f"gw{self.window}")
        if self.features != "spline":
            parts.append(f"f{self.features}")
        if self.presmooth:
            parts.append(f"ps{self.presmooth}")
        return "-".join(parts)


def centered_rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    """Centered ``window``-year rolling mean with edge shrinkage.

    ``min_periods=1`` semantics (identical to the smoothing inside
    :func:`tyler.io.gts.smoothed_drawdown` and the nearest-year
    baseline): at the edges the window shrinks to the available points.
    ``window`` must be a positive odd integer; 1 is the identity.
    """
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 1 or x.size == 0:
        raise DataError("values must be a non-empty 1-D array")
    if window < 1 or window % 2 == 0:
        raise ConfigurationError("window must be a positive odd integer")
    n = x.size
    half = window // 2
    csum = np.concatenate(([0.0], np.cumsum(x)))
    lo = np.maximum(np.arange(n) - half, 0)
    hi = np.minimum(np.arange(n) + half + 1, n)
    return (csum[hi] - csum[lo]) / (hi - lo)


def _ls_slope_kernel(window: int) -> np.ndarray:
    """Least-squares linear-slope kernel over a centered odd window.

    ``slope(t) = sum_j k[j] * x[t + j - h]`` with ``k = j / sum(j^2)``,
    ``j = -h..h`` — the ordinary-least-squares slope on a unit-spaced
    grid (degC / year). For ``window == 3`` this is the central
    difference ``(x[t+1] - x[t-1]) / 2``.
    """
    if window < 3 or window % 2 == 0:
        raise ConfigurationError("slope window must be an odd integer >= 3")
    j = np.arange(window, dtype=np.float64) - window // 2
    return j / np.sum(j**2)


def _ls_curvature_kernel(window: int) -> np.ndarray:
    """Least-squares curvature kernel (2nd derivative of the LS parabola).

    ``curv(t) = 2 a`` where ``a`` is the quadratic coefficient of the
    least-squares parabola over the centered window (degC / year^2):
    ``k = 2 (j^2 - mean(j^2)) / sum((j^2 - mean(j^2))^2)``.
    """
    if window < 5 or window % 2 == 0:
        raise ConfigurationError("curvature window must be an odd integer >= 5")
    j = np.arange(window, dtype=np.float64) - window // 2
    q = j**2 - np.mean(j**2)
    return 2.0 * q / np.sum(q**2)


def _apply_kernel(values: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Correlate an edge-padded copy of ``values`` with ``kernel``.

    Returns one value per position of ``values`` (edge positions see the
    edge-padded series, mirroring ``extract_window``'s convention).
    """
    half = kernel.size // 2
    padded = np.pad(values, (half, half), mode="edge")
    return np.correlate(padded, kernel, mode="valid")


def multiscale_features(values: np.ndarray) -> np.ndarray:
    """Multiscale gradient features per position, shape ``(n, 4)``.

    Columns, in order: least-squares slopes over the
    :data:`MULTISCALE_SLOPE_WINDOWS` = (3, 11, 31)-year centered windows
    (degC/year) and the least-squares curvature over the
    :data:`MULTISCALE_CURVATURE_WINDOW` = 11-year centered window
    (degC/year^2). Edge positions use edge-value padding. Raw units are
    mixed by construction — pair with ``gradient_normalization =
    "library_std"`` unless deliberately ablating.
    """
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 1 or x.size == 0:
        raise DataError("values must be a non-empty 1-D array")
    if np.isnan(x).any():
        raise DataError("values must be NaN-free (split at gaps first)")
    columns = [
        _apply_kernel(x, _ls_slope_kernel(w)) for w in MULTISCALE_SLOPE_WINDOWS
    ]
    columns.append(_apply_kernel(x, _ls_curvature_kernel(MULTISCALE_CURVATURE_WINDOW)))
    return np.column_stack(columns)


def series_gradient_features(
    values: np.ndarray,
    spec: GradientSpec,
    window_size: int,
    spline_degree: int | None = None,
) -> np.ndarray:
    """Per-position gradient features of one contiguous series, ``(n, C)``.

    ``values`` must be a NaN-free series over consecutive years (library
    callers split scenario series at year gaps first; input trajectories
    are contiguous by construction). ``C = 0`` when the spec yields no
    gradient features (spline mode with an effective gradient window of
    1). The row at position ``t`` is the feature vector of the window
    centered on ``t`` (edge-padded), so for the *default* spec row ``t``
    equals ``gradient_coefficients(extract_window(values, t, W), k)[0]``
    bitwise.
    """
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 1 or x.size == 0:
        raise DataError("values must be a non-empty 1-D array")
    if np.isnan(x).any():
        raise DataError("values must be NaN-free (split at gaps first)")
    if spec.presmooth:
        x = centered_rolling_mean(x, spec.presmooth)
    if spec.features == "multiscale":
        return multiscale_features(x)
    gw = spec.effective_window(window_size)
    degree = spec.effective_degree(window_size, spline_degree)
    if degree < 1:
        return np.empty((x.size, 0))
    left = gw // 2
    right = gw - 1 - left
    padded = np.pad(x, (left, right), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, gw)
    return gradient_coefficients(np.ascontiguousarray(windows), degree)
