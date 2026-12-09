"""Donor climatologies and the opt-in donor-anomaly bias correction.

:func:`anomaly_offsets` produces the ``value_offsets`` accepted by
:func:`tyler.projections.project_indicators`: adding them to matched donor
values replaces each donor model's mean state by the pool-mean climatology
while keeping its trajectory. Off by default; the paper results use none.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .errors import ConfigurationError, DataError
from .indicator_sets import indicators_of
from .io.gdl import IndicatorStore
from .io.gts import EmulatorLibrary

__all__ = ["donor_climatologies", "anomaly_offsets"]


def donor_climatologies(
    library: EmulatorLibrary,
    store: IndicatorStore,
    reference_period: tuple[int, int] = (1995, 2014),
) -> pd.DataFrame:
    """Per-donor reference-period climatologies from the indicator store.

    For every model in ``library``, the mean of its ``historical``
    indicator rows over ``reference_period`` (inclusive, per (model, region, indicator), NaN cells skipped).
    Returns a long frame ``model, region, indicator, clim``; groups whose
    cells are all-NaN are dropped.
    """
    start, end = (int(reference_period[0]), int(reference_period[1]))
    if start > end:
        raise ConfigurationError(
            f"reference_period start must be <= end, got {reference_period}"
        )
    years = np.arange(start, end + 1, dtype=np.int64)
    mask = store.availability()
    rows: list[tuple[str, str, int]] = []
    for model_key in sorted(library.model_keys):
        feasible = mask.is_feasible(model_key, "historical", years)
        rows.extend((model_key, "historical", int(y)) for y in years[feasible])
    if not rows:
        raise DataError(
            f"No historical indicator rows in the {store.region_level!r} "
            f"store for models {sorted(library.model_keys)} within "
            f"{reference_period}"
        )
    keys = pd.DataFrame(rows, columns=["model", "scenario", "year"])
    lookup = store.lookup(keys)
    long = lookup.melt(
        id_vars=["model", "scenario", "year", "region"],
        value_vars=list(indicators_of(store)),
        var_name="indicator",
        value_name="value",
    )
    clim = (
        long.groupby(["model", "region", "indicator"], sort=True)["value"]
        .mean()
        .rename("clim")
        .reset_index()
        .dropna(subset=["clim"])
        .reset_index(drop=True)
    )
    clim["model"] = clim["model"].astype(str)
    clim["region"] = clim["region"].astype(str)
    clim["indicator"] = clim["indicator"].astype(str)
    return clim


def anomaly_offsets(
    library: EmulatorLibrary,
    store: IndicatorStore,
    reference_period: tuple[int, int] = (1995, 2014),
) -> pd.DataFrame:
    """Donor-anomaly correction offsets (opt-in bias correction).

    ``offset(model, region, indicator) = pool_mean_clim(region,
    indicator) - donor_clim(model, region, indicator)`` where donor
    climatologies come from :func:`donor_climatologies` and the pool
    mean weighs every *donor model* equally (mean over models of their
    climatologies, NaN models skipped per cell). Adding the offset to a
    matched donor value turns it into ``donor anomaly + pool-mean
    climatology`` — removing the donor model's mean-state bias while
    keeping its trajectory information.

    **Perfect-model hygiene:** the pool contains exactly the models of
    ``library`` — pass the *donor* library (e.g. ``library.exclude(
    holdout)``), never one containing the held-out model.

    Returns a long frame ``model, region, indicator, offset`` with one
    row per donor-climatology cell; cells absent here should be treated
    as offset 0 by consumers.
    """
    clim = donor_climatologies(library, store, reference_period)
    pool = (
        clim.groupby(["region", "indicator"], sort=True)["clim"]
        .mean()
        .rename("pool_mean")
        .reset_index()
    )
    out = clim.merge(pool, on=["region", "indicator"], how="left")
    out["offset"] = (out["pool_mean"] - out["clim"]).astype(np.float64)
    return out[["model", "region", "indicator", "offset"]]
