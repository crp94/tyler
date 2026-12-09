"""int16 quantisation of indicator values (the web explorer's lookup codec).

The same quantiser as the TYLER web explorer's lookup arrays, so the opt-in ``mmap-i16`` store backend
(:meth:`tyler.io.gdl.IndicatorStore.build_mmap_i16`) uses the same
per-indicator ``scale`` / ``offset`` on the same data::

    value = offset + scale * code        code: int16, code == -32768 -> NaN

``code`` spans [-32767, 32767]; the round-trip error is <= scale / 2 for every
value inside ``[lo, hi]`` (the quantisation is computed from the data, so all
stored values are).

Choice of ``scale``: the 5th
percentile over (model, region) cells of the historical 1850-1900
interannual SD divided by 8, never finer than the full-range step, coarsened
by x1.25 until the gzip of the (rows x regions) code matrix is below
:data:`BUDGET_BYTES`.
"""

from __future__ import annotations

import warnings
import zlib

import numpy as np

__all__ = [
    "NAN_CODE", "CODE_MIN", "CODE_MAX", "HEADROOM", "BUDGET_BYTES",
    "quantisation", "encode", "decode", "hist_sigma",
]

NAN_CODE = -32768
CODE_MIN, CODE_MAX = -32767, 32767
HEADROOM = 0.05
#: gzip size target of one (rows x regions) code matrix
BUDGET_BYTES = 1_900_000


def _gz_size(codes: np.ndarray) -> int:
    return len(zlib.compress(codes.tobytes(order="C"), 6))


def encode(values: np.ndarray, q: dict) -> np.ndarray:
    """float -> int16 codes (NaN -> -32768), little-endian."""
    v = np.asarray(values, dtype=np.float64)
    codes = np.rint((v - q["offset"]) / q["scale"])
    codes = np.clip(codes, CODE_MIN, CODE_MAX)
    return np.where(np.isfinite(v), codes, NAN_CODE).astype("<i2")


def decode(codes: np.ndarray, q: dict) -> np.ndarray:
    c = np.asarray(codes).astype(np.int64)
    out = q["offset"] + q["scale"] * c.astype(np.float64)
    return np.where(c == NAN_CODE, np.nan, out)


def quantisation(values: np.ndarray, lower: float | None, upper: float | None,
                 sigma: np.ndarray | None = None, budget: int | None = None) -> dict:
    """Quantisation record of one indicator."""
    budget = BUDGET_BYTES if budget is None else budget
    v_all = np.asarray(values, dtype=np.float64)
    v = v_all[np.isfinite(v_all)]
    if v.size == 0:
        dmin = dmax = None
        lo, span = float(lower or 0.0), 1.0
    else:
        dmin, dmax = float(v.min()), float(v.max())
        span = dmax - dmin
        pad = HEADROOM * span if span > 0 else max(abs(dmax) * HEADROOM, 1e-3)
        lo = dmin - pad
        if lower is not None and dmin >= lower:
            lo = max(lo, float(lower))
        span = max((dmax + pad) - lo, 1e-9)
    full = span / (CODE_MAX - CODE_MIN)
    sig = np.asarray(sigma if sigma is not None else [], dtype=np.float64)
    p5 = float(np.percentile(sig, 5)) if sig.size else None
    med = float(np.median(sig)) if sig.size else None
    scale = max(full, p5 / 8.0) if p5 else full
    q = {"lo": lo}

    def fill(scale_: float) -> dict:
        q.update(scale=scale_, offset=lo + CODE_MAX * scale_)
        return q

    if v.size:
        while _gz_size(encode(v_all, fill(scale))) > budget:
            scale *= 1.25
    fill(scale)
    return {
        "scale": scale, "offset": q["offset"], "lo": lo, "hi": lo + (CODE_MAX - CODE_MIN) * scale,
        "data_min": dmin, "data_max": dmax, "nan_code": NAN_CODE,
        "max_abs_error": scale / 2,
        "sigma_median": med, "sigma_p5": p5,
        "error_over_sigma_median": None if not med else scale / 2 / med,
        "error_over_sigma_p5": None if not p5 else scale / 2 / p5,
        "precision_limited_by_budget": bool(p5 and scale > max(full, p5 / 8.0) * 1.0001),
    }


def hist_sigma(rows, cube: np.ndarray, indicators) -> dict[str, np.ndarray]:
    """Per indicator: interannual SDs of the (model, region) cells over hist 1850-1900.

    ``rows``: (model, scenario_label, year) per first-axis row of ``cube``
    (rows x regions x indicators). Historical interannual sigma per indicator.
    """
    rows = list(rows)
    out: dict[str, list] = {k: [] for k in indicators}
    for model in sorted({r[0] for r in rows}):
        sel = np.flatnonzero([(r[0] == model and r[1] == "hist" and 1850 <= r[2] <= 1900)
                              for r in rows])
        if sel.size < 3:
            continue
        block = cube[sel].astype(np.float64)
        d = np.diff(block, axis=0) / np.sqrt(2.0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            sd = np.nanstd(d, axis=0)
        for i, k in enumerate(indicators):
            out[k].append(sd[:, i])
    res = {}
    for k, parts in out.items():
        v = np.concatenate(parts) if parts else np.empty(0)
        res[k] = v[np.isfinite(v) & (v > 0)]
    return res
