"""Optional interannual noise on the input GMT trajectory.

IAM pathways are smooth; the GMT series of an Earth system model is not.
``with_gmt_noise(trajectory, scale, seed)`` adds a realisation of red noise
to the input, so that an emulation can be driven by a pathway that wiggles
like a model's GMT. ``scale`` is a multiple of the library's own internal
variability: 0 (the default everywhere) leaves the input untouched, 1 adds
noise with the interannual standard deviation and lag-1 autocorrelation of
the ESMs' GMT, 2 doubles the standard deviation, and so on.

Noise model: a stationary AR(1) process,

    e_0 = sigma * z_0,   e_t = rho * e_{t-1} + sigma * sqrt(1 - rho^2) * z_t,

with z_t standard normal, and the added noise is ``scale * e``.
:data:`GMT_IAV_SIGMA` and :data:`GMT_IAV_RHO` are the median over the ten
ISIMIP3b models of the per-model values given by
:func:`estimate_gmt_variability` (historical + SSP GMT, 1850-2100, minus a
Gaussian smooth with an 8-year standard deviation).

The random numbers come from :class:`Xoshiro128`, a port of the TYLER web
explorer's generator, and the normals
from Box-Muller, also mirrored there (``gmtNoise``): the same ``(n, scale,
seed)`` gives the same noise in the package and in the browser, to rounding
in ``log``/``cos`` (~1e-16).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from .io.trajectories import Trajectory

__all__ = [
    "GMT_IAV_SIGMA",
    "GMT_IAV_RHO",
    "NOISE_STREAM",
    "MAX_NOISE_SCALE",
    "Xoshiro128",
    "gmt_noise",
    "with_gmt_noise",
    "estimate_gmt_variability",
]

#: Interannual standard deviation of the ESMs' GMT (degC): median over the
#: ten library models of :func:`estimate_gmt_variability` (range 0.09-0.12).
GMT_IAV_SIGMA: float = 0.101
#: Lag-1 autocorrelation of the same residuals (median; range 0.13-0.46).
GMT_IAV_RHO: float = 0.39
#: Generator stream of the input noise (distinct from the ensemble streams).
NOISE_STREAM: int = 0x4E4F4953
#: Largest accepted ``scale``.
MAX_NOISE_SCALE: float = 10.0

_M32 = 0xFFFFFFFF


def _imul(a: int, b: int) -> int:
    return (a * b) & _M32


def _rotl(x: int, k: int) -> int:
    return ((x << k) | (x >> (32 - k))) & _M32


class Xoshiro128:
    """xoshiro128** seeded through splitmix32; bit-for-bit the JS engine's
    ``xoshiro128(seed, stream)``. ``random()`` returns a float in [0, 1)
    with 53 random bits."""

    def __init__(self, seed: int, stream: int = 0) -> None:
        self._s = (_imul(int(seed) & _M32, 0x9E3779B1) ^ _imul((int(stream) + 1) & _M32, 0x85EBCA77)) & _M32
        a, b, c, d = (self._splitmix() for _ in range(4))
        if (a | b | c | d) == 0:
            a = 1
        self._state = [a, b, c, d]

    def _splitmix(self) -> int:
        self._s = (self._s + 0x9E3779B9) & _M32
        z = self._s
        z = _imul(z ^ (z >> 16), 0x85EBCA6B)
        z = _imul(z ^ (z >> 13), 0xC2B2AE35)
        return (z ^ (z >> 16)) & _M32

    def next_uint32(self) -> int:
        a, b, c, d = self._state
        r = _imul(_rotl(_imul(b, 5), 7), 9)
        t = (b << 9) & _M32
        c ^= a
        d ^= b
        b ^= c
        a ^= d
        c ^= t
        d = _rotl(d, 11)
        self._state = [a, b, c, d]
        return r

    def random(self) -> float:
        hi = self.next_uint32() >> 5
        lo = self.next_uint32() >> 6
        return (hi * 67108864 + lo) / 9007199254740992.0

    def normal(self) -> float:
        """One standard normal (Box-Muller, cosine branch)."""
        u1 = 1.0 - self.random()  # (0, 1]: log never sees 0
        u2 = self.random()
        return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)


def gmt_noise(
    n: int,
    scale: float,
    seed: int = 0,
    *,
    sigma: float = GMT_IAV_SIGMA,
    rho: float = GMT_IAV_RHO,
) -> np.ndarray:
    """``n`` years of AR(1) noise, ``scale`` times the library variability."""
    n = int(n)
    scale = float(scale)
    if n < 0:
        raise ValueError(f"n must be non-negative, got {n}")
    if not (0.0 <= scale <= MAX_NOISE_SCALE) or not math.isfinite(scale):
        raise ValueError(f"scale must be in [0, {MAX_NOISE_SCALE}], got {scale}")
    if not (-1.0 < rho < 1.0):
        raise ValueError(f"rho must be in (-1, 1), got {rho}")
    out = np.zeros(n, dtype=float)
    if n == 0 or scale == 0.0:
        return out
    rng = Xoshiro128(seed, NOISE_STREAM)
    innov = sigma * math.sqrt(1.0 - rho * rho)
    e = sigma * rng.normal()
    out[0] = scale * e
    for t in range(1, n):
        e = rho * e + innov * rng.normal()
        out[t] = scale * e
    return out


def with_gmt_noise(trajectory: Trajectory, scale: float, seed: int = 0) -> Trajectory:
    """``trajectory`` plus :func:`gmt_noise`; returned unchanged at scale 0.

    Kind, baseline and start year are kept. The noise is added to every
    year of the input, ΔT or absolute alike.
    """
    if float(scale) == 0.0:
        return trajectory
    noise = gmt_noise(len(trajectory), scale, seed)
    name = f"{trajectory.name}+noise{float(scale):g}x" if trajectory.name else f"noise{float(scale):g}x"
    return trajectory.replace(values=trajectory.values + noise, name=name)


def estimate_gmt_variability(
    temperature_dir: str | Path,
    *,
    smoothing_years: float = 8.0,
    trim: int = 10,
    scenarios: tuple[str, ...] = ("ssp126", "ssp245", "ssp370", "ssp585"),
):
    """Per-model interannual sd and lag-1 autocorrelation of library GMT.

    For each model and SSP, the historical (1850-2014) and SSP (2015-2100)
    GMT are joined, isolated missing years interpolated, a Gaussian smooth
    (``smoothing_years`` standard deviation) subtracted and ``trim`` years
    dropped at each end. Returns a DataFrame (model, sigma, rho, n_series),
    each value the mean over the model's SSPs; the module constants are the
    medians of its columns.
    """
    import pandas as pd
    from scipy.ndimage import gaussian_filter1d

    from .naming import SCENARIOS

    names = [getattr(s, "name", s) for s in SCENARIOS]
    rows = []
    for path in sorted(Path(temperature_dir).glob("GTS_*.txt")):
        raw = np.genfromtxt(path, missing_values="NA", filling_values=np.nan)
        model = path.stem.split("_", 1)[1].rsplit("_", 2)[0]
        hist = raw[names.index("historical"), :165]
        sds, rhos = [], []
        for scen in scenarios:
            fut = raw[names.index(scen), 165:251]
            series = np.concatenate([hist, fut])
            bad = ~np.isfinite(series)
            if bad.all() or bad.sum() > 2:
                continue
            if bad.any():
                x = np.arange(series.size)
                series = series.copy()
                series[bad] = np.interp(x[bad], x[~bad], series[~bad])
            resid = (series - gaussian_filter1d(series, smoothing_years, mode="nearest"))[trim:-trim]
            sds.append(resid.std(ddof=1))
            rhos.append(np.corrcoef(resid[:-1], resid[1:])[0, 1])
        if sds:
            rows.append({"model": model, "sigma": float(np.mean(sds)),
                         "rho": float(np.mean(rhos)), "n_series": len(sds)})
    return pd.DataFrame(rows)
