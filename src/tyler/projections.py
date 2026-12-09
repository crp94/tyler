"""Ensemble-aware indicator projection: joining matched triples to the GDL store.

Replaces the legacy per-year retry loop with a single bulk
:meth:`~tyler.io.gdl.IndicatorStore.lookup` over the unique matched
(model, scenario, year) triples of an
:class:`~tyler.emulator.EmulationResult`, merged back onto the per-member
frame. When the emulation was run with the store's feasibility mask (the
default when a store is passed to :class:`~tyler.emulator.TylerEmulator`),
the join is lossless by construction; any missing triple therefore raises
:class:`~tyler.errors.DataError` instead of being silently dropped or
retried.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from .calibration import SplitConformalInterval
from .emulator import (
    EmulationResult,
    _read_frame_with_meta,
    _write_frame_with_meta,
)
from .errors import ConfigurationError, DataError
from .io.gdl import IndicatorStore
from .indicator_sets import LEGACY_GDL9, indicators_of
from .naming import resolve_scenario

__all__ = [
    "PROJECTION_COLUMNS",
    "IndicatorProjection",
    "apply_value_offsets",
    "project_indicators",
    "validate_value_offsets",
]

logger = logging.getLogger(__name__)

#: Column order of :attr:`IndicatorProjection.frame`.
PROJECTION_COLUMNS: tuple[str, ...] = (
    "member",
    "t_index",
    "year_input",
    "region",
    "indicator",
    "value",
)

_PROJECTION_META_KEY = b"tyler.projection"
_META_FORMAT = 1

_DEFAULT_QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)


def _quantile_label(q: float) -> str:
    """0.05 -> 'q05', 0.5 -> 'q50', 0.975 -> 'q97_5'."""
    pct = q * 100.0
    if abs(pct - round(pct)) < 1e-9:
        return f"q{int(round(pct)):02d}"
    return "q" + f"{pct:g}".replace(".", "_")


@dataclass
class IndicatorProjection:
    """Long per-member indicator projections for one emulation.

    ``frame`` holds one row per (member, input time step, region,
    indicator) with columns :data:`PROJECTION_COLUMNS`; ``value`` may be
    NaN where the source GDL cell is missing.
    """

    frame: pd.DataFrame
    input_name: str
    region_level: str

    def bands(
        self, q: Sequence[float] = _DEFAULT_QUANTILES
    ) -> pd.DataFrame:
        """Cross-member summary bands per (t_index, year_input, region, indicator).

        Returns one row per group with ``mean``, ``std`` (sample std,
        ``ddof=1``; NaN for single-member runs) and one column per
        requested quantile (linear interpolation, NaN values skipped),
        labelled ``q05``, ``q50``, ... via :func:`_quantile_label`.
        """
        quantiles = tuple(float(x) for x in q)
        if not quantiles:
            raise ConfigurationError("q must contain at least one quantile")
        if any(not 0.0 < x < 1.0 for x in quantiles):
            raise ConfigurationError("quantiles must lie strictly between 0 and 1")
        if len(set(quantiles)) != len(quantiles):
            raise ConfigurationError("quantiles must be unique")

        keys = ["t_index", "year_input", "region", "indicator"]
        # Fast vectorized path for uniform grids
        members = pd.unique(self.frame["member"])
        n_members = len(members)
        if n_members > 1 and len(self.frame) % n_members == 0:
            n_cells = len(self.frame) // n_members
            sorted_f = self.frame.sort_values(keys + ["member"])
            mem_col = sorted_f["member"].to_numpy()
            expected_mem = np.tile(np.sort(members), n_cells)
            if np.array_equal(mem_col, expected_mem):
                key_arr = sorted_f[keys].to_numpy()
                expected_keys = np.repeat(key_arr[::n_members], n_members, axis=0)
                if np.array_equal(key_arr, expected_keys):
                    vals_2d = sorted_f["value"].to_numpy(dtype=float).reshape(n_cells, n_members)
                    means = np.nanmean(vals_2d, axis=1)
                    stds = np.nanstd(vals_2d, axis=1, ddof=1)
                    quants_2d = np.nanpercentile(vals_2d, [x * 100.0 for x in quantiles], axis=1)

                    base_keys = sorted_f.iloc[::n_members][keys].reset_index(drop=True)
                    base_keys["mean"] = means
                    base_keys["std"] = stds
                    for idx, q_val in enumerate(quantiles):
                        base_keys[_quantile_label(q_val)] = quants_2d[idx]
                    return base_keys

        grouped = self.frame.groupby(keys, sort=True)["value"]
        stats = grouped.agg(["mean", "std"])
        quants = grouped.quantile(list(quantiles)).unstack()
        quants.columns = [_quantile_label(float(c)) for c in quants.columns]
        # Preserve the caller's quantile order.
        quants = quants[[_quantile_label(x) for x in quantiles]]
        return pd.concat([stats, quants], axis=1).reset_index()

    def conformal_bands(
        self,
        calibration: (
            SplitConformalInterval
            | dict[float, SplitConformalInterval]
            | dict[str, dict[float, SplitConformalInterval]]
            | dict[str, SplitConformalInterval]
        ),
    ) -> pd.DataFrame:
        """Cross-member median with split-conformal calibration bounds.

        For each alpha (and optionally per indicator), returns bounds
        ``median +- radius`` around the point prediction.
        """
        keys = ["t_index", "year_input", "region", "indicator"]
        base = (
            self.frame.groupby(keys, sort=True)["value"]
            .median()
            .reset_index()
            .rename(columns={"value": "median"})
        )

        is_per_indicator = False
        if isinstance(calibration, dict) and len(calibration) > 0:
            first_key = next(iter(calibration.keys()))
            if isinstance(first_key, str):
                is_per_indicator = True

        if is_per_indicator:
            per_ind_cals: dict[str, dict[float, SplitConformalInterval]] = {}
            all_alphas: set[float] = set()
            for ind, cal_entry in calibration.items():  # type: ignore[union-attr]
                if isinstance(cal_entry, SplitConformalInterval):
                    c_dict = {cal_entry.alpha: cal_entry}
                else:
                    c_dict = dict(cal_entry)
                per_ind_cals[str(ind)] = c_dict
                all_alphas.update(c_dict.keys())

            for alpha in sorted(all_alphas):
                pct = int(round((1.0 - alpha) * 100))
                base[f"conf_lo_{pct}"] = np.nan
                base[f"conf_hi_{pct}"] = np.nan
                base[f"conf_radius_{pct}"] = np.nan

            for ind, c_dict in per_ind_cals.items():
                ind_mask = (base["indicator"] == ind).to_numpy()
                if not ind_mask.any():
                    continue
                for alpha, cal in c_dict.items():
                    pct = int(round((1.0 - alpha) * 100))
                    rad = float(cal.radius)
                    base.loc[ind_mask, f"conf_lo_{pct}"] = (
                        base.loc[ind_mask, "median"] - rad
                    )
                    base.loc[ind_mask, f"conf_hi_{pct}"] = (
                        base.loc[ind_mask, "median"] + rad
                    )
                    base.loc[ind_mask, f"conf_radius_{pct}"] = rad
        else:
            if isinstance(calibration, SplitConformalInterval):
                cal_dict = {calibration.alpha: calibration}
            else:
                cal_dict = dict(calibration)  # type: ignore[arg-type]

            for alpha, cal in sorted(cal_dict.items()):
                pct = int(round((1.0 - alpha) * 100))
                rad = float(cal.radius)
                base[f"conf_lo_{pct}"] = base["median"] - rad
                base[f"conf_hi_{pct}"] = base["median"] + rad
                base[f"conf_radius_{pct}"] = rad
        return base

    def member_wide(self) -> pd.DataFrame:
        """Wide per-member frame: one column per indicator (for metric joins).

        Columns: ``member``, ``t_index``, ``region``, then the indicators:
        the legacy nine in their canonical order first, then any other
        indicator in first-appearance order of ``frame`` (store order).
        """
        wide = self.frame.pivot(
            index=["member", "t_index", "region"],
            columns="indicator",
            values="value",
        ).reset_index()
        wide.columns.name = None
        present = list(pd.unique(self.frame["indicator"].astype(str)))
        legacy = [ind for ind in LEGACY_GDL9.keys if ind in wide.columns]
        order = ["member", "t_index", "region"] + legacy + [
            ind for ind in present if ind not in legacy and ind in wide.columns
        ]
        return wide[order]

    def to_parquet(self, path: Path | str) -> None:
        """Write ``frame`` plus attrs into one parquet file."""
        payload = {
            "format": _META_FORMAT,
            "input_name": self.input_name,
            "region_level": self.region_level,
        }
        _write_frame_with_meta(self.frame, Path(path), _PROJECTION_META_KEY, payload)

    @classmethod
    def from_parquet(cls, path: Path | str) -> "IndicatorProjection":
        """Rebuild a projection written by :meth:`to_parquet`."""
        frame, payload = _read_frame_with_meta(Path(path), _PROJECTION_META_KEY)
        return cls(
            frame=frame,
            input_name=str(payload["input_name"]),
            region_level=str(payload["region_level"]),
        )


def project_indicators(
    result: EmulationResult,
    store: IndicatorStore,
    *,
    value_offsets: pd.DataFrame | None = None,
    model_relative_lookup: str | None = None,
    donors: Sequence[str] | None = None,
) -> IndicatorProjection:
    """Join an emulation's matched triples to the indicator store.

    One bulk ``store.lookup(result.triples())`` call resolves every
    unique (model, scenario, year) key; the indicator rows are then
    merged back onto ``result.frame`` (scenario names mapped to GDL
    labels for the join) and melted to one row per (member, t_index,
    region, indicator).

    Opt-in donor-anomaly bias correction: ``value_offsets`` is an
    optional long frame with columns ``model, region, indicator,
    offset`` (as produced by :func:`tyler.climatology.anomaly_offsets`);
    each projected value gets the offset of its matched donor model
    added — ``value + offset = value - donor_climatology +
    pool_mean_climatology``. Cells without an offset row are left
    uncorrected (offset 0). ``None`` (default) reproduces v1.0 output
    exactly.

    Model-relative indicators (:mod:`tyler.model_relative`):
    ``model_relative_lookup`` (``None`` = the store's indicator-set default,
    ``"absolute"`` for ``legacy_gdl9``) selects the lookup convention; in
    ``"anomaly"`` mode each model_relative value is the donor's anomaly
    against its own reference period re-anchored on the mean of the
    ``donors`` pool (default: ``result.donor_pool``, the emulating library,
    else the matched models). A store that already is a
    :class:`~tyler.model_relative.ModelRelativeStore` is used as is unless
    ``model_relative_lookup`` / ``donors`` are given. With ``value_offsets``
    the lookup is always absolute (those offsets already re-anchor every
    indicator).

    Raises
    ------
    DataError
        If any matched triple has no indicator rows in the store. This
        cannot happen when the emulation was run with this store's
        feasibility mask (``TylerEmulator(..., indicator_store=store)``);
        without the mask it flags exactly the candidates the legacy code
        papered over with its retry loop.
    """
    frame = result.frame

    labels: dict[str, str] = {}
    unmapped: list[str] = []
    for name in map(str, pd.unique(frame["scenario"])):
        label = resolve_scenario(name).gdl_label
        if label is None:
            unmapped.append(name)
        else:
            labels[name] = label
    if unmapped:
        raise DataError(
            f"Matched scenarios {sorted(unmapped)} have no indicator data in "
            "the GDL store; exclude them via config.active_scenarios or run "
            "the emulation with the indicator store attached"
        )

    from .model_relative import ModelRelativeStore, absolute_view, model_relative_view

    if value_offsets is not None:
        view = absolute_view(store)
    else:
        pool = donors
        if pool is None and not isinstance(store, ModelRelativeStore):
            pool = result.donor_pool
            if pool is None:
                pool = tuple(sorted(map(str, pd.unique(frame["model"]))))
        view = model_relative_view(store, pool, model_relative_lookup)
    lookup = view.lookup(result.triples()).rename(
        columns={"scenario": "scenario_gdl"}
    )
    lookup["year"] = lookup["year"].astype(np.int64)

    keyed = frame.assign(scenario_gdl=frame["scenario"].map(labels))
    join_cols = ["model", "scenario_gdl", "year"]

    want = keyed[join_cols].drop_duplicates()
    have = lookup[join_cols].drop_duplicates()
    probe = want.merge(have, on=join_cols, how="left", indicator=True)
    missing = probe[probe["_merge"] == "left_only"]
    if len(missing):
        listing = ", ".join(
            f"({row.model}, {row.scenario_gdl}, {row.year})"
            for row in missing.head(10).itertuples()
        )
        suffix = ", ..." if len(missing) > 10 else ""
        raise DataError(
            f"{len(missing)} matched (model, scenario, year) triples have no "
            f"indicator rows in the {store.region_level!r} store: {listing}"
            f"{suffix}. Run the emulation with indicator_store=store so its "
            "feasibility mask excludes these candidates before matching."
        )

    merged = keyed.merge(lookup, on=join_cols, how="inner")
    long = merged.melt(
        id_vars=["member", "t_index", "year_input", "region", "model"],
        value_vars=list(indicators_of(store)),
        var_name="indicator",
        value_name="value",
    )
    long["value"] = long["value"].astype(np.float64)
    if value_offsets is not None:
        long = apply_value_offsets(long, value_offsets)
    long = long.sort_values(
        ["member", "t_index", "region", "indicator"], ignore_index=True
    )[list(PROJECTION_COLUMNS)]

    logger.info(
        "Projected %r: %d member-steps -> %d indicator rows over %d regions (%s)",
        result.input_name,
        len(frame),
        len(long),
        long["region"].nunique(),
        store.region_level,
    )
    return IndicatorProjection(
        frame=long,
        input_name=result.input_name,
        region_level=store.region_level,
    )


def validate_value_offsets(value_offsets: pd.DataFrame) -> pd.DataFrame:
    """Check a ``model, region, indicator, offset`` frame; return those columns.

    Raises :class:`~tyler.errors.DataError` when a column is missing or a
    (model, region, indicator) key is duplicated — a left merge on
    duplicated keys would multiply the projection rows and silently
    inflate every ``bands()`` quantile.
    """
    required = {"model", "region", "indicator", "offset"}
    missing_cols = required - set(value_offsets.columns)
    if missing_cols:
        raise DataError(
            f"value_offsets frame missing columns {sorted(missing_cols)}"
        )
    keys = ["model", "region", "indicator"]
    offsets = value_offsets[keys + ["offset"]]
    duplicated = int(offsets.duplicated(subset=keys).sum())
    if duplicated:
        raise DataError(
            f"value_offsets has {duplicated} duplicate (model, region, "
            "indicator) rows; a left merge on them would multiply the "
            "projection rows and silently inflate every bands() quantile"
        )
    return offsets


#: What a projection cell without an anomaly offset becomes. ``"mask"`` (v1.3
#: default): NaN -- a donor with values but no reference-period climatology
#: for an indicator (e.g. a column missing from its historical run) cannot be
#: re-anchored, and passing its absolute value through would mix calibrations.
#: ``"zero"``: the pre-v1.3 convention (uncorrected pass-through), kept only to
#: reproduce legacy numbers.
MISSING_OFFSET_POLICIES = ("mask", "zero")


def apply_value_offsets(
    long: pd.DataFrame, value_offsets: pd.DataFrame, *, missing_offset: str = "mask"
) -> pd.DataFrame:
    """Add per-(model, region, indicator) offsets to a long value frame.

    The one guarded offset join shared by :func:`project_indicators` and
    other projection methods: the offsets are
    validated (:func:`validate_value_offsets`), joined with a left merge
    whose row count is asserted, a join that matches *no* row raises
    :class:`~tyler.errors.DataError` (offsets built at one region level and
    applied at another are otherwise indistinguishable from "no correction
    needed"), a partial match is logged, and unmatched cells become NaN
    (``missing_offset="mask"``, the default) or keep their uncorrected value
    (``"zero"``, legacy). ``long`` needs ``model``, ``region``, ``indicator``
    and ``value``.
    """
    if missing_offset not in MISSING_OFFSET_POLICIES:
        raise ValueError(
            f"missing_offset must be one of {MISSING_OFFSET_POLICIES}, got {missing_offset!r}"
        )
    offsets = validate_value_offsets(value_offsets)
    keys = ["model", "region", "indicator"]
    n_before = len(long)
    out = long.merge(offsets, on=keys, how="left")
    if len(out) != n_before:  # pragma: no cover - guaranteed by validation
        raise DataError("value_offsets join changed the projection row count")
    matched = out["offset"].notna()
    rate = float(matched.mean()) if n_before else 1.0
    if rate == 0.0:
        raise DataError(
            "value_offsets matched none of the projection rows; check that "
            "its (model, region, indicator) keys use the same region level "
            f"as this projection (e.g. {out['region'].iloc[0]!r})"
            if n_before
            else "value_offsets matched no rows"
        )
    if rate < 1.0:
        logger.warning(
            "value_offsets matched %.1f%% of projection rows; the "
            "remaining %d rows are %s",
            100.0 * rate,
            int((~matched).sum()),
            "masked (no reference climatology)" if missing_offset == "mask" else "left uncorrected",
        )
    fill = np.nan if missing_offset == "mask" else 0.0
    out["value"] = out["value"].astype(np.float64) + out["offset"].fillna(
        fill
    ).astype(np.float64)
    return out.drop(columns="offset")
