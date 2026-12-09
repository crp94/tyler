"""Anomaly lookup for model-relative indicators.

Some indicators are defined against each climate model's *own* historical
climate (``IndicatorSpec.model_relative``): SPEI-6 drought durations
calibrated per model over 1981-2010 (``spei_6_dur_x``), heatwave and
extreme-precipitation sums above per-model tx90 / precipitation thresholds
(``HW``, ``HW3``, ``PEXT`` and their ``*_rob_ref`` variants). Looking up the
**absolute** value of donor model m* at (s*, y*) and handing it to another
model's trajectory mixes calibrations: a donor whose reference climate
happens to put many months below its own SPEI threshold carries that
calibration into every prediction it donates.

``model_relative_lookup`` selects the convention:

``"absolute"``
    the legacy lookup (raw donor values; v1.0-v1.3 numbers).
``"anomaly"``
    for every model_relative indicator k with reference period P_k::

        value = donor(m*, s*, y*) - ref(m*, region, k) + anchor(region, k)
        ref(m, region, k)   = mean of m's ``historical`` rows over P_k
        anchor(region, k)   = mean over the DONOR POOL of ref(m, region, k)

    (equal weight per donor model; NaN donors skipped per cell). The pool is
    the donor library only -- in LOMO the held-out model (and its family in
    leave-one-family-out mode) is never part of it, and a lookup of any
    non-donor model through the view raises (leakage guard). Re-anchored
    values are clipped at the registry bounds (``IndicatorSpec.lower`` /
    ``upper``) and the clipped cells counted (:attr:`ModelRelativeStore.clip_counts`).
    Cells whose donor has no reference mean become NaN (counted in
    :attr:`ModelRelativeStore.missing_reference`). Indicators that are not
    model_relative pass through untouched.

Default: :func:`tyler.indicator_sets.default_model_relative_lookup` --
``"anomaly"`` for sets that flag model_relative indicators, except
``legacy_gdl9`` which pins ``"absolute"`` (reproducibility of the published
runs; its PEXT/HW are flagged but stay absolute unless asked).

The mechanism is a read-only *store view* (:class:`ModelRelativeStore`):
every method that reads donor values through ``store.lookup`` (TYLER
projections and cube builders, nearest-year, stitches, the climatology and
donor-mean references, the MESMER / pattern-scaling / two-timescale fits)
sees the same re-anchored values. Methods that already apply the v1.1
donor-anomaly correction over *every* indicator (``anomaly_correction=True``
of TylerMethod / TylerBlendMethod / StitchesMethod) are handed the absolute
view (:func:`absolute_view`): their 1995-2014 donor-anomaly offsets already
remove the per-model calibration, and composing both would only add a
clipping artefact. MESMER-X also fits on absolute values (its per-donor
location offsets and per-model hurdle terms absorb the calibration, and a
re-anchor would destroy the exact-zero mass its hurdle families model).
"""

from __future__ import annotations

import logging
import threading
import warnings
import weakref
from typing import Iterable, Mapping

import numpy as np
import pandas as pd

from . import fastpath
from .errors import ConfigurationError, DataError
from .indicator_sets import (
    MODEL_RELATIVE_LOOKUPS,
    IndicatorSet,
    default_model_relative_lookup,
    indicator_set_of,
    indicators_of,
)
from .naming import resolve_model

__all__ = [
    "MODEL_RELATIVE_LOOKUPS",
    "ModelRelativeStore",
    "resolve_model_relative_lookup",
    "model_relative_view",
    "absolute_view",
    "base_store",
    "lookup_token",
    "effective_lookup_token",
    "model_relative_spec",
    "clear_offset_memo",
]

logger = logging.getLogger(__name__)

#: Scenario whose rows define the per-model reference means.
REFERENCE_SCENARIO = "historical"

ANCHOR_RULE = (
    "value - ref(donor, region, k) + anchor(region, k); ref = mean of the donor's "
    "historical rows over k's reference_period; anchor = mean over donor models "
    "(equal weight, NaN skipped) of ref; donors only; clipped at registry bounds"
)


#: base store -> {memo key: (ref, anchor, offset, regions)}. Reference means /
#: anchors depend only on the base store's data and QC regime, the mode, the
#: donor pool, the reference periods and the region list, so views built for
#: the same pool (one per ``run_method`` call) share them. The key carries the
#: store's partition stamp, so a re-ingest under the same path is a miss.
_OFFSET_MEMO: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()
_OFFSET_LOCK = threading.Lock()


def _offset_memo_key(view: "ModelRelativeStore") -> tuple | None:
    base = view._base
    stamp_fn = getattr(base, "_store_stamp", None)
    if stamp_fn is None:
        return None
    mmap_stamp = None
    store_dir = getattr(base, "store_dir", None)
    if store_dir is not None:
        from .io.gdl import MMAP_FILENAME, MMAP_META_FILENAME

        files = [store_dir / MMAP_FILENAME, store_dir / MMAP_META_FILENAME]
        mmap_stamp = tuple(
            (f.stat().st_size, f.stat().st_mtime_ns) if f.is_file() else None for f in files
        )
    return (
        view.mode,
        view.donors,
        view.model_relative_indicators,
        tuple(sorted(view.reference_periods.items())),
        tuple(map(str, base.regions())),
        getattr(base, "backend", None),
        getattr(base, "qc_zero_blocks", None),
        getattr(base, "qc_fill_rows", None),
        getattr(base, "qc_bin_sums", None),
        getattr(base, "qc_zero_fraction", None),
        stamp_fn(),
        mmap_stamp,
    )


def clear_offset_memo() -> None:
    """Drop every memoised reference-mean table (tests / long-lived processes)."""
    with _OFFSET_LOCK:
        _OFFSET_MEMO.clear()


def resolve_model_relative_lookup(
    mode: str | None, indicator_set: IndicatorSet | None = None
) -> str:
    """Validate ``mode``; ``None`` -> the indicator set's default."""
    if mode is None:
        return default_model_relative_lookup(indicator_set)
    mode = str(mode)
    if mode not in MODEL_RELATIVE_LOOKUPS:
        raise ConfigurationError(
            f"model_relative_lookup must be one of {MODEL_RELATIVE_LOOKUPS} or None, "
            f"got {mode!r}"
        )
    return mode


def _canon(model: str) -> str:
    try:
        return resolve_model(str(model)).key
    except KeyError:
        return str(model)


def base_store(store):
    """The underlying :class:`~tyler.io.gdl.IndicatorStore` of a (possibly wrapped) store."""
    while isinstance(store, ModelRelativeStore):
        store = store.base
    return store


class ModelRelativeStore:
    """Read-only view of an indicator store with the model-relative lookup convention.

    Delegates every attribute to the wrapped store; only :meth:`lookup`
    (and :meth:`lookup_mmap`) differ, and only in ``"anomaly"`` mode, and
    only in the model_relative columns. Reference means / anchors are
    computed lazily once per view (one bulk historical lookup per distinct
    reference period) from the **raw** store and the view's donor pool.
    """

    def __init__(self, store, donors: Iterable[str], mode: str | None = None) -> None:
        base = base_store(store)
        iset = indicator_set_of(base)
        self._base = base
        self.mode = resolve_model_relative_lookup(mode, iset)
        self.donors: tuple[str, ...] = tuple(sorted({_canon(d) for d in donors}))
        active = set(indicators_of(base))
        mr = tuple(k for k in iset.model_relative() if k in active)
        self.model_relative_indicators: tuple[str, ...] = (
            mr if self.mode == "anomaly" else ()
        )
        periods: dict[str, tuple[int, int]] = {}
        for k in self.model_relative_indicators:
            rp = iset[k].reference_period
            if rp is None:
                raise ConfigurationError(
                    f"indicator {k!r} is model_relative but has no reference_period "
                    f"in set {iset.name!r}; the anomaly lookup needs it (set it in the "
                    "indicator-set TOML, or use model_relative_lookup='absolute')"
                )
            periods[k] = (int(rp[0]), int(rp[1]))
        self.reference_periods: dict[str, tuple[int, int]] = periods
        self.bounds: dict[str, tuple[float, float]] = {
            k: iset[k].bounds for k in self.model_relative_indicators
        }
        if self.active and not self.donors:
            raise ConfigurationError("model_relative anomaly lookup needs a non-empty donor pool")
        self._ref: np.ndarray | None = None  # (n_donors, n_regions, n_mr)
        self._offset: np.ndarray | None = None
        self._regions: list[str] | None = None
        self.clip_counts: dict[str, int] = {k: 0 for k in self.model_relative_indicators}
        self.missing_reference: dict[str, int] = {k: 0 for k in self.model_relative_indicators}
        self.n_reanchored: int = 0

    # -- delegation -------------------------------------------------------------

    @property
    def base(self):
        return self._base

    def __getattr__(self, name: str):
        if name.startswith("__") or name in ("_base",):
            raise AttributeError(name)
        return getattr(self._base, name)

    def __getstate__(self):
        return self.__dict__

    def __setstate__(self, state):
        self.__dict__.update(state)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"ModelRelativeStore(mode={self.mode!r}, donors={len(self.donors)}, "
            f"indicators={list(self.model_relative_indicators)}, base={self._base!r})"
        )

    @property
    def active(self) -> bool:
        """True when lookups are re-anchored (anomaly mode with model_relative indicators)."""
        return bool(self.model_relative_indicators)

    @property
    def lookup_token(self) -> str:
        """Short tag for fit caches keyed on the store (values differ by mode)."""
        return "anomaly" if self.active else "absolute"

    def spec(self) -> dict:
        """JSON-able record of the convention (manifests / fingerprints)."""
        return {
            "mode": self.mode,
            "indicators": {k: list(v) for k, v in self.reference_periods.items()},
            "rule": ANCHOR_RULE if self.active else "absolute donor values",
        }

    # -- reference means ---------------------------------------------------------

    def _ensure(self) -> None:
        if self._offset is not None:
            return
        key = None
        if fastpath.enabled():
            try:
                key = _offset_memo_key(self)
            except (OSError, TypeError):
                key = None
            if key is not None:
                with _OFFSET_LOCK:
                    hit = _OFFSET_MEMO.get(self._base, {}).get(key)
                if hit is not None:
                    self._ref, self._anchor, self._offset, self._regions = hit
                    return
        self._compute_reference()
        if key is not None:
            entry = (self._ref, self._anchor, self._offset, self._regions)
            for arr in entry[:3]:
                arr.setflags(write=False)
            with _OFFSET_LOCK:
                try:
                    _OFFSET_MEMO.setdefault(self._base, {})[key] = entry
                except TypeError:  # base store not weak-referenceable
                    pass

    def _compute_reference(self) -> None:
        base = self._base
        regions = list(map(str, base.regions()))
        r_index = {r: i for i, r in enumerate(regions)}
        d_index = {d: i for i, d in enumerate(self.donors)}
        inds = list(self.model_relative_indicators)
        ref = np.full((len(self.donors), len(regions), len(inds)), np.nan, np.float64)
        # The reference climatology is part of the indicator definition: a
        # sparse-library view (IndicatorStore.with_hidden_years) anchors on its
        # full store, so hiding donor years never moves the anchors.
        base = getattr(base, "_full", None) or base
        mask = base.availability()
        by_period: dict[tuple[int, int], list[int]] = {}
        for j, k in enumerate(inds):
            by_period.setdefault(self.reference_periods[k], []).append(j)
        for (y0, y1), cols in sorted(by_period.items()):
            years = np.arange(y0, y1 + 1, dtype=np.int64)
            rows: list[tuple[str, str, int]] = []
            for d in self.donors:
                ok = mask.is_feasible(d, REFERENCE_SCENARIO, years)
                rows.extend((d, REFERENCE_SCENARIO, int(y)) for y in years[ok])
            if not rows:
                logger.warning(
                    "model_relative lookup: no historical rows of donors %s in %d-%d; "
                    "indicators %s are NaN after re-anchoring",
                    list(self.donors), y0, y1, [inds[j] for j in cols],
                )
                continue
            # exact values also behind an "mmap-i16" handle (anchors stay exact)
            lookup = getattr(base, "exact_lookup", base.lookup)
            lk = lookup(pd.DataFrame(rows, columns=["model", "scenario", "year"]))
            keys = [inds[j] for j in cols]
            means = lk.groupby(["model", "region"], sort=False)[keys].mean()
            mc = np.array([d_index.get(_canon(m), -1) for m in means.index.get_level_values(0)])
            rc = np.array([r_index.get(str(r), -1) for r in means.index.get_level_values(1)])
            ok = (mc >= 0) & (rc >= 0)
            vals = means.to_numpy(dtype=np.float64)
            for c_local, j in enumerate(cols):
                ref[mc[ok], rc[ok], j] = vals[ok, c_local]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            anchor = np.nanmean(ref, axis=0)  # (n_regions, n_mr)
        self._ref = ref
        self._anchor = anchor
        self._offset = anchor[None, :, :] - ref
        self._regions = regions

    def reference_means(self) -> pd.DataFrame:
        """Long ``model, region, indicator, ref`` (donor reference-period means)."""
        if not self.active:
            return pd.DataFrame(columns=["model", "region", "indicator", "ref"])
        self._ensure()
        d, r, i = np.meshgrid(
            np.arange(len(self.donors)), np.arange(len(self._regions)),
            np.arange(len(self.model_relative_indicators)), indexing="ij",
        )
        out = pd.DataFrame({
            "model": np.asarray(self.donors, dtype=object)[d.ravel()],
            "region": np.asarray(self._regions, dtype=object)[r.ravel()],
            "indicator": np.asarray(self.model_relative_indicators, dtype=object)[i.ravel()],
            "ref": self._ref.ravel(),
        })
        return out.dropna(subset=["ref"]).reset_index(drop=True)

    def anchors(self) -> pd.DataFrame:
        """Long ``region, indicator, anchor`` (donor-pool mean of the reference means)."""
        if not self.active:
            return pd.DataFrame(columns=["region", "indicator", "anchor"])
        self._ensure()
        r, i = np.meshgrid(
            np.arange(len(self._regions)), np.arange(len(self.model_relative_indicators)),
            indexing="ij",
        )
        out = pd.DataFrame({
            "region": np.asarray(self._regions, dtype=object)[r.ravel()],
            "indicator": np.asarray(self.model_relative_indicators, dtype=object)[i.ravel()],
            "anchor": self._anchor.ravel(),
        })
        return out.dropna(subset=["anchor"]).reset_index(drop=True)

    # -- lookups -------------------------------------------------------------------

    def _reanchor(self, frame: pd.DataFrame) -> pd.DataFrame:
        if not self.active or len(frame) == 0:
            return frame
        self._ensure()
        models = frame["model"].astype(str).to_numpy()
        d_index = {d: i for i, d in enumerate(self.donors)}
        uniq = pd.unique(models)
        foreign = sorted(m for m in uniq if _canon(m) not in d_index)
        if foreign:
            raise DataError(
                f"model_relative anomaly lookup: models {foreign} are not in the donor "
                f"pool {list(self.donors)}; a held-out model's values must never be "
                "re-anchored with its own reference (read truth from the raw store)"
            )
        code_of = {m: d_index[_canon(m)] for m in uniq}
        mc = np.fromiter((code_of[m] for m in models), dtype=np.int64, count=len(models))
        rc = pd.Categorical(frame["region"].astype(str), categories=self._regions).codes
        frame = frame.copy()
        inside = rc >= 0
        for j, k in enumerate(self.model_relative_indicators):
            col = frame[k]
            v = col.to_numpy(dtype=np.float64, copy=True)
            off = np.full(v.shape, np.nan)
            off[inside] = self._offset[mc[inside], rc[inside], j]
            finite = np.isfinite(v)
            self.missing_reference[k] += int((finite & ~np.isfinite(off)).sum())
            v = v + off
            lo, hi = self.bounds[k]
            fin = np.isfinite(v)
            n_clip = int((fin & ((v < lo) | (v > hi))).sum())
            self.clip_counts[k] += n_clip
            self.n_reanchored += int(fin.sum())
            v = np.clip(v, lo, hi)
            frame[k] = v.astype(col.dtype if col.dtype.kind == "f" else np.float64)
        return frame

    def _reanchor_dense(self, values: np.ndarray, models: np.ndarray, found: np.ndarray) -> None:
        """Array form of :meth:`_reanchor`, in place, with identical counters.

        ``values`` (keys, regions, active indicators) float32 from
        ``lookup_dense`` (regions in the base store's order), ``models`` the
        canonical model key per key, ``found`` the keys present in the store
        (only those are counted, exactly the rows a frame lookup returns).
        """
        if not self.active or not found.any():
            return
        self._ensure()
        d_index = {d: i for i, d in enumerate(self.donors)}
        fm = np.asarray(models, dtype=object)[found]
        uniq = pd.unique(fm)
        foreign = sorted(str(m) for m in uniq if _canon(m) not in d_index)
        if foreign:
            raise DataError(
                f"model_relative anomaly lookup: models {foreign} are not in the donor "
                f"pool {list(self.donors)}; a held-out model's values must never be "
                "re-anchored with its own reference (read truth from the raw store)"
            )
        code_of = {m: d_index[_canon(m)] for m in uniq}
        mc = np.fromiter((code_of[m] for m in fm), dtype=np.int64, count=fm.size)
        if list(map(str, self._base.regions())) != list(self._regions):
            raise DataError("model_relative: store regions changed since the reference means")
        inds = list(self._base.indicators)
        fi = np.flatnonzero(found)
        for j, k in enumerate(self.model_relative_indicators):
            col = inds.index(k)
            v = values[fi, :, col].astype(np.float64)
            off = self._offset[mc, :, j]
            finite = np.isfinite(v)
            self.missing_reference[k] += int((finite & ~np.isfinite(off)).sum())
            v = v + off
            lo, hi = self.bounds[k]
            fin = np.isfinite(v)
            self.clip_counts[k] += int((fin & ((v < lo) | (v > hi))).sum())
            self.n_reanchored += int(fin.sum())
            v = np.clip(v, lo, hi)
            values[fi, :, col] = v.astype(np.float32)

    def lookup_dense(self, models, scenarios, years) -> tuple[np.ndarray, np.ndarray]:
        """:meth:`IndicatorStore.lookup_dense` with the view's convention."""
        values, found = self._base.lookup_dense(models, scenarios, years)
        if self.active:
            keys = np.asarray([_canon(m) for m in models], dtype=object)
            self._reanchor_dense(values, keys, found)
        return values, found

    def dense_lookup_available(self) -> bool:
        fn = getattr(self._base, "dense_lookup_available", None)
        return bool(fn()) if callable(fn) else False

    def lookup(self, keys: pd.DataFrame) -> pd.DataFrame:
        return self._reanchor(self._base.lookup(keys))

    def lookup_mmap(self, keys: pd.DataFrame) -> pd.DataFrame:
        return self._reanchor(self._base.lookup_mmap(keys))

    # -- diagnostics ------------------------------------------------------------------

    def counters(self) -> dict[str, dict[str, int]]:
        """Snapshot of the cumulative clip / missing-reference counters."""
        return {
            "clipped": dict(self.clip_counts),
            "missing_reference": dict(self.missing_reference),
        }

    def diagnostics_since(self, before: Mapping[str, Mapping[str, int]]) -> dict:
        """``diag`` entries for the lookups made since ``before`` (:meth:`counters`)."""
        if not self.active:
            return {}
        now = self.counters()
        return {
            "model_relative_clipped": {
                k: float(now["clipped"][k] - before["clipped"].get(k, 0))
                for k in self.model_relative_indicators
            },
            "model_relative_missing_reference": {
                k: float(now["missing_reference"][k] - before["missing_reference"].get(k, 0))
                for k in self.model_relative_indicators
            },
        }


def model_relative_view(
    store, donors: Iterable[str] | None = None, mode: str | None = None
) -> ModelRelativeStore:
    """``store`` with the model-relative lookup convention for ``donors``.

    Idempotent: an existing view with the same donor pool and mode is
    returned as is (never re-anchored twice). ``mode=None`` keeps an
    existing view's mode (so a run-level ``"absolute"`` choice is not
    overridden by a set default further down the call stack) and otherwise
    takes the indicator set's default. ``donors=None`` keeps an existing
    view's pool and is an error for a raw store.
    """
    if isinstance(store, ModelRelativeStore):
        want_mode = store.mode if mode is None else resolve_model_relative_lookup(
            mode, indicator_set_of(store.base)
        )
        want_donors = (
            store.donors if donors is None else tuple(sorted({_canon(d) for d in donors}))
        )
        if want_mode == store.mode and want_donors == store.donors:
            return store
        return ModelRelativeStore(store.base, want_donors, want_mode)
    if donors is None:
        raise ConfigurationError("model_relative_view of a raw store needs the donor pool")
    return ModelRelativeStore(store, donors, mode)


def absolute_view(store) -> ModelRelativeStore:
    """A pass-through (``"absolute"``) view of ``store``'s base store."""
    if isinstance(store, ModelRelativeStore) and not store.active:
        return store
    base = base_store(store)
    donors = store.donors if isinstance(store, ModelRelativeStore) else ()
    return ModelRelativeStore(base, donors, "absolute")


def lookup_token(store) -> str:
    """``"anomaly"`` for an active view, else ``"absolute"`` (fit-cache key part)."""
    return getattr(store, "lookup_token", "absolute") if isinstance(
        store, ModelRelativeStore
    ) else "absolute"


def hidden_years_token(store) -> str:
    """Fit-cache key part of a sparse-library view (``""`` for a full store);
    see :meth:`tyler.io.gdl.IndicatorStore.with_hidden_years`."""
    return str(getattr(base_store(store), "hidden_years_token", "") or "")


def effective_lookup_token(store, donors: Iterable[str]) -> str:
    """:func:`lookup_token` of ``model_relative_view(store, donors)`` (raw stores resolved)."""
    return model_relative_view(store, donors).lookup_token


def model_relative_spec(store, mode: str | None = None) -> dict:
    """Effective convention for ``store`` (+ requested ``mode``), for manifests."""
    iset = indicator_set_of(base_store(store))
    eff = resolve_model_relative_lookup(
        mode if mode is not None else (store.mode if isinstance(store, ModelRelativeStore) else None),
        iset,
    )
    active = set(indicators_of(base_store(store)))
    mr = [k for k in iset.model_relative() if k in active]
    return {
        "mode": eff,
        "indicators": {
            k: (list(iset[k].reference_period) if iset[k].reference_period else None)
            for k in mr
        } if eff == "anomaly" else {},
    }
