"""Gradient-spline coefficients for candidate windows, with an on-disk cache.

Semantics forked from the frozen ``src/utils.py``: each window is fit
with an interpolating ``scipy.interpolate.UnivariateSpline(k=degree, s=0)``
on ``x = 0..W-1`` and the coefficients of its *derivative* spline are the
gradient signature used by the matching cost
(``precompute_model_splines``' gradient part). Magnitude spline
coefficients are intentionally not computed: they were dead weight in the
legacy live matching path, which measures the level term on raw
temperatures.

The cache replaces the legacy positional npz layout (v1, keyed by
scenario row index and prone to silent misalignment) with one npz + json
sidecar per (model key, scenario name, window size, degree, source-file
content hash).
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.interpolate import UnivariateSpline

from ..errors import ConfigurationError, DataError

__all__ = [
    "CACHE_DIRNAME",
    "CACHE_FORMAT",
    "file_content_hash",
    "gradient_coefficients",
    "SplineCacheKey",
    "SplineCache",
]

#: Default cache directory name, created inside the temperature dir.
CACHE_DIRNAME = ".tyler_spline_cache"

#: Bumped whenever the on-disk layout changes; mismatches force a recompute.
CACHE_FORMAT = 2


def file_content_hash(path: Path) -> str:
    """First 12 hex chars of the sha256 of the file's contents."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()[:12]


def gradient_coefficients(windows: np.ndarray, degree: int) -> np.ndarray:
    """Derivative-spline coefficients for a stack of windows.

    Parameters
    ----------
    windows
        Candidate windows, shape (N, W) (a single (W,) window is
        promoted to (1, W)). Must be NaN-free.
    degree
        Spline degree k, with ``1 <= degree < W`` (scipy requires more
        points than the degree).

    Returns
    -------
    Coefficients of ``UnivariateSpline(arange(W), row, k=degree, s=0)
    .derivative()``, shape (N, C). C is constant for fixed (W, degree).
    Empty input yields shape (0, 0).
    """
    windows = np.asarray(windows, dtype=np.float64)
    if windows.ndim == 1:
        windows = windows[np.newaxis, :]
    if windows.ndim != 2:
        raise DataError(f"windows must be 1-D or 2-D, got shape {windows.shape}")
    n_windows, window_size = windows.shape
    if degree < 1:
        raise ConfigurationError("spline degree must be >= 1")
    if window_size <= degree:
        raise ConfigurationError(
            f"window_size {window_size} must exceed spline degree {degree}"
        )
    if n_windows == 0:
        return np.empty((0, 0))
    if np.isnan(windows).any():
        raise DataError("windows must be NaN-free for spline fitting")

    x = np.arange(window_size, dtype=np.float64)
    rows = [
        UnivariateSpline(x, row, k=degree, s=0).derivative().get_coeffs()
        for row in windows
    ]
    return np.asarray(rows, dtype=np.float64)


#: Key fields absent from pre-v2 sidecars, with the value such sidecars
#: implicitly carry. Lets old cache entries stay valid without a rewrite.
_KEY_FIELD_DEFAULTS = {"gradient": "default"}


@dataclass(frozen=True, slots=True)
class SplineCacheKey:
    """Identity of one cached coefficient block.

    ``source_hash`` is :func:`file_content_hash` of the GTS source file,
    so edited reference data can never be served stale coefficients.
    ``gradient`` (TYLER v2) is the
    :meth:`tyler.matching.gradients.GradientSpec.cache_token` of the
    gradient representation the block was built with; ``"default"``
    (the v1.x features) keeps the pre-v2 stem and matches pre-v2
    sidecars that carry no ``gradient`` field at all, so existing caches
    stay valid.
    """

    model_key: str
    scenario: str
    window_size: int
    degree: int
    source_hash: str
    gradient: str = "default"

    @property
    def stem(self) -> str:
        base = (
            f"{self.model_key}_{self.scenario}"
            f"_w{self.window_size}_k{self.degree}_{self.source_hash}"
        )
        if self.gradient != "default":
            base = f"{base}_{self.gradient}"
        return base


class SplineCache:
    """npz + json-sidecar store for precomputed gradient coefficients.

    Corrupt, stale, or foreign entries are treated as misses (the caller
    recomputes and overwrites); the sidecar makes entries auditable and
    guards against key/content drift.
    """

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = Path(cache_dir)

    def _paths(self, key: SplineCacheKey) -> tuple[Path, Path]:
        base = self.cache_dir / key.stem
        return base.with_suffix(".npz"), base.with_suffix(".json")

    def load(self, key: SplineCacheKey) -> tuple[np.ndarray, np.ndarray] | None:
        """Return ``(start_years, grad_coeffs)`` for ``key``, or None on miss."""
        npz_path, meta_path = self._paths(key)
        if not (npz_path.is_file() and meta_path.is_file()):
            return None
        try:
            meta = json.loads(meta_path.read_text())
            if meta.get("format") != CACHE_FORMAT:
                return None
            if any(
                meta.get(field, _KEY_FIELD_DEFAULTS.get(field)) != value
                for field, value in asdict(key).items()
            ):
                return None
            with np.load(npz_path) as data:
                start_years = np.asarray(data["start_years"], dtype=np.int64)
                grad_coeffs = np.asarray(data["grad_coeffs"], dtype=np.float64)
        except (OSError, ValueError, KeyError, json.JSONDecodeError):
            return None
        if grad_coeffs.ndim != 2 or start_years.shape[0] != grad_coeffs.shape[0]:
            return None
        return start_years, grad_coeffs

    def store(
        self, key: SplineCacheKey, start_years: np.ndarray, grad_coeffs: np.ndarray
    ) -> Path:
        """Persist one coefficient block; returns the npz path."""
        start_years = np.asarray(start_years, dtype=np.int64)
        grad_coeffs = np.asarray(grad_coeffs, dtype=np.float64)
        if grad_coeffs.ndim != 2 or start_years.shape[0] != grad_coeffs.shape[0]:
            raise DataError(
                f"misaligned cache block: {start_years.shape[0]} start years vs "
                f"grad_coeffs shape {grad_coeffs.shape}"
            )
        npz_path, meta_path = self._paths(key)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        meta = {
            "format": CACHE_FORMAT,
            **asdict(key),
            "n_windows": int(grad_coeffs.shape[0]),
            "n_coeffs": int(grad_coeffs.shape[1]),
        }
        # Write through unique temporaries and rename: concurrent runs share the
        # cache directory, and a reader must never observe a half-written block.
        # The npz lands before the meta, so a crash between the two leaves the
        # entry unreadable (no meta) rather than mismatched.
        self._atomic_write(npz_path, lambda p: np.savez_compressed(
            p, start_years=start_years, grad_coeffs=grad_coeffs
        ))
        self._atomic_write(
            meta_path,
            lambda p: p.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n"),
        )
        return npz_path

    @staticmethod
    def _atomic_write(path: Path, write: Callable[[Path], object]) -> None:
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        try:
            write(tmp)
            # np.savez_compressed appends .npz unless the name already ends in it
            written = tmp if tmp.is_file() else tmp.with_name(tmp.name + ".npz")
            os.replace(written, path)
        finally:
            for leftover in (tmp, tmp.with_name(tmp.name + ".npz")):
                leftover.unlink(missing_ok=True)
