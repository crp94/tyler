"""Data loaders for surrogate fitting.

Two pipelines produce the same long DataFrame schema::

    iso3, climate_model, ssp, year, T, T_bar, T_lag1..3, T_lag5, T_lag10,
    EWMA_50, EWMA_80, EWMA_95, T_runmax, indicator, value

so that :func:`tyler.surrogate.fit.fit_dataset` is source-agnostic. The
path-state columns (EWMAs, running max, window means, cumulative
drawdown/up-moves, gradient volatility, leaky running max, time since
peak, discounted drawdown memory — see
:func:`tyler.surrogate.features.path_state_columns`) are parameter-free
recursions computed per (model, scenario) trajectory on the
historical-spliced series; the cumulative-exceedance columns (CE_*) embed
training-frozen thresholds and are therefore built later, per fit group,
inside :mod:`tyler.surrogate.fit`.

* :func:`load_gdl_dataset` joins the country-level GDL projections CSV
  with the ``GTS_*.txt`` GMT trajectories.
* :func:`load_emulator_dataset` reads JSON files written by the legacy
  ``LUTEmulator.get_country_projections`` (used for the paper's
  distillation experiment: surrogates fit on LUT-emulator outputs).
* :func:`load_store_dataset` (v1.3) reads an :class:`tyler.io.gdl.IndicatorStore`
  directly (e.g. the ISIMIP3b country store fetched by ``tyler fetch-data``,
  region level ``country``) -- registry-driven: the indicator columns come
  from the store's indicator set -- and joins the GMT table of a
  configurable GTS directory (default ``data/projections_temperatures_isimip3b``).

Unlike the former ``src/surrogate/data_sources.py`` (removed), this module owns no
GTS-parsing or naming knowledge of its own: file parsing comes from
:mod:`tyler.io.gts` and model/scenario/indicator naming from
:mod:`tyler.naming`. The legacy ``GTS_FILENAME_TO_MODEL`` dict is replaced
by the model registry (``{m.gts_stem: m.key for m in tyler.naming.MODELS}``,
applied via :func:`tyler.io.gts.discover_gts_files`).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from ..errors import DataError
from ..io.gdl import DEFAULT_QC_ZERO_FRACTION
from ..io.gts import GTS_FIRST_YEAR, discover_gts_files, glue_trajectory, load_gts_file
from ..indicator_sets import IndicatorSet, resolve_indicator_set
from ..naming import HIST_LABEL
from .features import (
    EXT_STATE_COLUMNS,
    STATE_LAGS,
    build_path_state_features,
    path_state_columns,
    running_mean,
)

logger = logging.getLogger(__name__)

#: Exact-zero block rule (same as tyler.io.gdl's load-time QC,
#: ``DEFAULT_QC_ZERO_FRACTION``): a (model, scenario, year, indicator) block
#: whose non-missing regions are exactly 0 in at least this fraction is a
#: fill artefact (e.g. ssp534 2015-2040 HW/RX/SPI), not data.
ZERO_BLOCK_FRACTION = DEFAULT_QC_ZERO_FRACTION


def _lagged(values: np.ndarray, k: int) -> np.ndarray:
    """Series lagged by ``k`` steps, padded with the first value."""
    if k == 0:
        return values
    if k >= len(values):
        return np.full_like(values, values[0])
    return np.concatenate(([values[0]] * k, values[:-k]))


def _segment_lagged(glued: np.ndarray, k: int) -> np.ndarray:
    """``_lagged`` applied per contiguous segment (see :func:`_path_features`)."""
    values = np.asarray(glued, dtype=float)
    valid = ~np.isnan(values)
    out = np.full(values.size, np.nan)
    edges = np.flatnonzero(np.diff(valid.astype(np.int8)))
    for start, stop in zip(np.r_[0, edges + 1], np.r_[edges + 1, values.size]):
        if valid[start]:
            out[start:stop] = _lagged(values[start:stop], k)
    return out


def _path_features(
    glued: np.ndarray, t_bar_window: int
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[int, np.ndarray]]:
    """Trailing means and path states, computed per contiguous segment.

    Every state here (T_bar, EWMAs, running maxima, cumulative drawdown,
    volatility, ...) is a recursion over the preceding years, so it must never
    run across a hole in the series. The previous implementation filled holes
    with ``ffill().bfill()`` and recursed over the resulting flat plateau,
    which silently injected fictitious history into every downstream feature.
    Splitting at the holes keeps each segment's states honest: they start
    fresh, with no carry-in, matching
    :func:`tyler.surrogate.features.cumulative_exceedance`'s convention.
    """
    values = np.asarray(glued, dtype=float)
    valid = ~np.isnan(values)
    state_names = tuple(path_state_columns(np.zeros(1)))
    t_bar = np.full(values.size, np.nan)
    states = {name: np.full(values.size, np.nan) for name in state_names}
    lags = {k: np.full(values.size, np.nan) for k in STATE_LAGS}
    # Contiguous runs of valid samples.
    edges = np.flatnonzero(np.diff(valid.astype(np.int8)))
    starts = np.r_[0, edges + 1]
    stops = np.r_[edges + 1, values.size]
    for start, stop in zip(starts, stops):
        if not valid[start]:
            continue
        segment = values[start:stop]
        # One convention for every state: the shared feature builder (the
        # segment already starts at the path's own first year, 1850 for GTS
        # paths, so no extra history is prepended here).
        feats = build_path_state_features(
            np.arange(segment.size), segment, t_bar_window=t_bar_window
        )
        t_bar[start:stop] = feats["T_bar"]
        for name in state_names:
            states[name][start:stop] = feats[name]
        for k in STATE_LAGS:
            lags[k][start:stop] = feats[f"T_lag{k}"]
    return t_bar, states, lags


def _iter_gmt_paths(temperature_dir: Path):
    """Yield ``(model_key, label, years, glued, path)`` per (model, scenario).

    ``glued`` is the scenario's own series spliced onto the historical
    (NaN where the scenario has no data of its own -- fitting rows come only
    from there); ``path`` additionally bridges ssp534's native pre-2040 gap
    from ssp585 and is the series every state recursion runs over (from
    1850, the first GTS year).
    """
    for model, gts_path in discover_gts_files(Path(temperature_dir)).values():
        scenarios = load_gts_file(gts_path)
        historical = scenarios["historical"]
        years = np.arange(GTS_FIRST_YEAR, GTS_FIRST_YEAR + len(historical))

        for scenario_name in scenarios:
            if scenario_name == "hist-natural":
                continue
            if scenario_name == "historical":
                glued = path = historical.copy()
                label = HIST_LABEL
            else:
                glued = glue_trajectory(historical, scenarios[scenario_name])
                # ssp534-over branches off ssp585 in 2040 and is native NaN
                # before it. Without this splice the pre-branch years stay NaN
                # and get carried forward as a flat plateau below, which
                # fabricates a +1.0..+1.6 degC one-year jump at the branch --
                # right at the first year of the E4 holdout period. Same rule
                # as the held-out-model input splice; keep them in step.
                path = glued
                if scenario_name == "ssp534" and "ssp585" in scenarios:
                    bridge = scenarios["ssp585"]
                    native = np.flatnonzero(~np.isnan(scenarios[scenario_name]))
                    if native.size:
                        pre = np.arange(glued.size) < int(native.min())
                        fill = pre & np.isnan(glued) & ~np.isnan(bridge)
                        path = np.where(fill, bridge, glued)
                label = scenario_name
            yield model.key, label, years, glued, path


def build_gmt_paths(temperature_dir: Path) -> pd.DataFrame:
    """Long ``(climate_model, ssp, year, T)`` table of the state-recursion paths.

    These are the 1850-spliced series (historical + scenario, ssp534 bridged
    from ssp585) over which every path state is computed. The fitter uses
    them so cumulative exceedance (whose threshold is only known per fit
    group) accumulates over the same history as every other state; the
    export uses them for initial states. Attached to
    :func:`load_gdl_dataset`'s result as ``df.attrs["gmt_paths"]``.
    """
    rows = []
    for key, label, years, _glued, path in _iter_gmt_paths(temperature_dir):
        ok = ~np.isnan(path)
        if not ok.any():
            continue
        rows.append(
            pd.DataFrame(
                {"climate_model": key, "ssp": label, "year": years[ok], "T": path[ok]}
            )
        )
    if not rows:
        raise DataError(f"No usable GTS trajectories found in {temperature_dir}")
    return pd.concat(rows, ignore_index=True)


def build_gmt_table(
    temperature_dir: Path,
    t_bar_window: int = 30,
) -> pd.DataFrame:
    """Build a long table ``(climate_model, ssp, year, T, T_bar, T_lag1..3,
    T_lag5, T_lag10, EWMA_50, EWMA_80, EWMA_95, T_runmax)``.

    Historical and SSPs are spliced together so ``T_bar`` (and the EWMA /
    running-max states) are continuous across the 2014/2015 boundary.
    Models are discovered through the :mod:`tyler.naming` registry;
    ``climate_model`` holds canonical keys (e.g. ``CAN_ESM5``) and the
    historical scenario is labelled with the GDL convention
    (:data:`tyler.naming.HIST_LABEL`, ``"hist"``).
    """
    rows: list[pd.DataFrame] = []
    for model_key, label, years, glued, path in _iter_gmt_paths(temperature_dir):
        # `mask` stays on the scenario's OWN years: the bridge supplies the
        # state recursions with real pre-branch history, but must not emit
        # fitting rows, or ssp534 would duplicate ssp585 rows under a second
        # label and contaminate the `--holdout-scenario ssp534` split.
        mask = ~np.isnan(glued)
        if not mask.any():
            continue
        t_bar, states, lags = _path_features(path, t_bar_window)
        rows.append(
            pd.DataFrame(
                {
                    "climate_model": model_key,
                    "ssp": label,
                    "year": years[mask],
                    "T": glued[mask],
                    "T_bar": t_bar[mask],
                    **{f"T_lag{k}": lags[k][mask] for k in STATE_LAGS},
                    **{name: col[mask] for name, col in states.items()},
                }
            )
        )

    if not rows:
        raise DataError(f"No usable GTS trajectories found in {temperature_dir}")
    return pd.concat(rows, ignore_index=True)


def _read_csv_maybe_double_quoted(path: Path) -> pd.DataFrame:
    """Read a CSV that may be double-CSV-encoded.

    Some GDL exports wrap each line in outer quotes with inner quotes
    doubled (RFC 4180 escaping applied to a CSV row that is itself a
    quoted field). We detect this by checking whether the obvious column
    names appear after a normal read; if not, we strip the outer quoting
    once and re-parse.
    """
    df = pd.read_csv(path)
    if "iso3" in df.columns or "year" in df.columns:
        return df

    import io

    text = Path(path).read_text()
    cleaned: list[str] = []
    for line in text.splitlines():
        if line.startswith('"') and line.endswith('"') and len(line) >= 2:
            line = line[1:-1].replace('""', '"')
        cleaned.append(line)
    return pd.read_csv(io.StringIO("\n".join(cleaned)))


#: Optional per-row columns passed through the melt when present
#: (synthetic-augmentation support; see tyler.surrogate.fit docstring).
PASSTHROUGH_COLUMNS: tuple[str, ...] = ("weight", "cv_group")


def load_gdl_country_csv(
    path: Path, indicator_set: "IndicatorSet | str | None" = None
) -> pd.DataFrame:
    """Read the country-level GDL projections CSV.

    Returns long rows with columns ``iso3, climate_model, ssp, year,
    indicator, value`` plus any of the optional ``weight`` / ``cv_group``
    columns present in the file (augmented-training CSVs carry both).
    ``indicator_set`` (default ``legacy_gdl9``) names the indicator columns;
    its metadata decides the fill-row sentinel and which indicators the
    zero-block rule may drop (:mod:`tyler.indicator_sets`).
    """
    iset = resolve_indicator_set(indicator_set)
    inds = iset.keys
    df = _read_csv_maybe_double_quoted(Path(path))
    required = {"year", "iso3", "model", "ssp"} | set(inds)
    missing = required - set(df.columns)
    if missing:
        raise DataError(f"GDL CSV missing columns: {sorted(missing)}")

    df = df.rename(columns={"model": "climate_model"})
    passthrough = [c for c in PASSTHROUGH_COLUMNS if c in df.columns]
    keep = ["year", "iso3", "climate_model", "ssp", *passthrough, *inds]
    df = df[keep].copy()
    df["year"] = df["year"].astype(int)
    # Fill rows are flagged on the wide frame but dropped only AFTER the
    # zero-block rule, which (as in tyler.io.gdl) counts the raw zeros.
    df["_fill_row"] = fill_row_mask(df, iset)
    long = df.melt(
        id_vars=["year", "iso3", "climate_model", "ssp", *passthrough, "_fill_row"],
        value_vars=list(inds),
        var_name="indicator",
        value_name="value",
    )
    n_melted = len(long)
    long = long.dropna(subset=["value"])
    n_nan = n_melted - len(long)
    if n_nan:
        # Includes the blocks the indicator-store QC (tyler.io.gdl) turns into
        # NaN at load time; dropped here so no fit ever sees a NaN target.
        logger.info("load_gdl_country_csv: dropped %d NaN-target rows", n_nan)
    n_before_blocks = len(long)
    long = drop_zero_blocks(long, indicators=iset.zero_block_keys())
    n_zero_block_rows = n_before_blocks - len(long)
    fill = long["_fill_row"].to_numpy(dtype=bool)
    if fill.any():
        logger.warning(
            "load_gdl_country_csv: dropped %d long rows of %d all-indicator-zero "
            "fill rows (TM == 0) in %d countries",
            int(fill.sum()), int(df["_fill_row"].sum()),
            int(long.loc[fill, "iso3"].nunique()),
        )
    out = long.loc[~fill].drop(columns="_fill_row")
    # Data-QC record, written by the surrogate runner next to its outputs
    # (data_qc.json) so every fit set states what was dropped.
    out.attrs["data_qc"] = {
        "source_csv": str(path),
        "indicator_set": iset.name,
        "n_wide_rows": int(len(df)),
        "fill_rows_wide": int(df["_fill_row"].sum()),
        "fill_rows_long_dropped": int(fill.sum()),
        "fill_row_countries": sorted(
            str(c) for c in df.loc[df["_fill_row"].to_numpy(bool), "iso3"].unique()
        ),
        "nan_target_long_dropped": int(n_nan),
        "zero_block_long_dropped": int(n_zero_block_rows),
        "zero_block_fraction": float(ZERO_BLOCK_FRACTION),
    }
    return out


def fill_row_mask(wide: pd.DataFrame, indicator_set: "IndicatorSet | str | None" = None) -> np.ndarray:
    """GDL fill rows of a *wide* indicator frame (one column per indicator).

    A fill row has every indicator exactly 0 (NaN entries ignored) and TM
    -- an absolute annual mean in degC -- exactly 0: the export's stand-in
    for a missing (region, year). Same rule as the fill-row QC of
    :class:`tyler.io.gdl.IndicatorStore`. On the country CSV these are
    197,145 of 1,048,575 rows (18.8 %) in 51 of 257 countries; every row of
    those 51 with a finite TM is a fill row (their other rows are all-NaN).
    """
    iset = resolve_indicator_set(indicator_set)
    sentinel = iset.fill_row_sentinel
    inds = [c for c in iset.keys if c in wide.columns]
    if wide.empty or sentinel is None or sentinel not in inds:
        return np.zeros(len(wide), dtype=bool)
    vals = wide[inds].to_numpy(dtype=np.float64)
    return ((vals == 0) | np.isnan(vals)).all(axis=1) & (
        wide[sentinel].to_numpy(dtype=np.float64) == 0
    )


def drop_fill_rows(wide: pd.DataFrame) -> pd.DataFrame:
    """Drop the :func:`fill_row_mask` rows of a wide indicator frame (logged)."""
    bad = fill_row_mask(wide)
    if not bad.any():
        return wide
    logger.warning("drop_fill_rows: dropped %d all-indicator-zero fill rows (TM == 0)",
                   int(bad.sum()))
    return wide.loc[~bad].copy()


def drop_zero_blocks(
    long: pd.DataFrame, threshold: float = ZERO_BLOCK_FRACTION, *, indicators=None
) -> pd.DataFrame:
    """Drop exact-zero fill blocks from a long indicator frame.

    A block is one (climate_model, ssp, year, indicator) cell across regions
    (``iso3``); it is dropped when ``n_zero > 0`` and at least ``threshold``
    of its non-missing regions are exactly 0 -- the same rule as
    :mod:`tyler.io.gdl`'s load-time QC, applied here as well so fits never
    train on zero-filled blocks even when reading an old CSV that predates
    that QC. Counts are logged per indicator.
    """
    if long.empty:
        return long
    keys = ["climate_model", "ssp", "year", "indicator"]
    is_zero = long["value"].eq(0.0)
    if indicators is not None:  # only zero-block-eligible indicators (set metadata)
        is_zero = is_zero & long["indicator"].isin(list(indicators))
    grp = is_zero.groupby([long[k] for k in keys], sort=False)
    n_zero = grp.transform("sum")
    n_cells = grp.transform("size")
    bad = (n_zero > 0) & (n_zero >= threshold * n_cells)
    if bad.any():
        dropped = long.loc[bad]
        n_blocks = dropped.groupby(keys, sort=False).ngroups
        per_ind = dropped.groupby("indicator").size().to_dict()
        logger.warning(
            "drop_zero_blocks: dropped %d rows in %d exact-zero blocks "
            "(>= %.0f%% of regions == 0); rows per indicator: %s",
            int(bad.sum()), n_blocks, 100 * threshold, per_ind,
        )
    return long.loc[~bad].copy()


def load_gdl_dataset(
    gdl_csv: Path,
    temperature_dir: Path,
    t_bar_window: int = 30,
    extra_gmt_csv: Path | None = None,
    indicator_set: "IndicatorSet | str | None" = None,
) -> pd.DataFrame:
    """Joined long table ready for :func:`tyler.surrogate.fit.fit_dataset`.

    ``extra_gmt_csv`` optionally appends synthetic GMT trajectories (same
    columns as :func:`build_gmt_table`) so indicator rows with synthetic
    ``ssp`` labels survive the inner join — used by the E4e augmented
    training arms.
    """
    indicators_long = load_gdl_country_csv(Path(gdl_csv), indicator_set)
    gmt = build_gmt_table(Path(temperature_dir), t_bar_window=t_bar_window)
    if extra_gmt_csv is not None:
        gmt = _append_extra_gmt(gmt, extra_gmt_csv)
    merged = indicators_long.merge(
        gmt,
        on=["climate_model", "ssp", "year"],
        how="inner",
        validate="many_to_one",
    )
    n_nan = int(merged["value"].isna().sum())
    if n_nan:  # defensive: the CSV reader already drops these
        logger.info("load_gdl_dataset: dropped %d NaN-target rows", n_nan)
        merged = merged.dropna(subset=["value"]).reset_index(drop=True)
    # The 1850-spliced paths the states were built on; the fitter reads them
    # so cumulative exceedance follows the same history (see fit_dataset).
    merged.attrs["gmt_paths"] = build_gmt_paths(Path(temperature_dir))
    if "data_qc" in indicators_long.attrs:
        merged.attrs["data_qc"] = indicators_long.attrs["data_qc"]
    return merged


def _append_extra_gmt(gmt: pd.DataFrame, extra_gmt_csv: Path) -> pd.DataFrame:
    """Append synthetic GMT rows (build_gmt_table schema). CSVs written
    before v1.3 lack the extended state columns (``SMAX``, ``RATE_*``);
    those are rebuilt per (model, scenario) trajectory from the rows' own T
    (no history splice: the synthetic paths carry none) and logged."""
    extra = pd.read_csv(extra_gmt_csv)
    missing = set(gmt.columns) - set(extra.columns)
    ext_missing = missing & set(EXT_STATE_COLUMNS)
    if missing - ext_missing:
        raise DataError(
            f"extra GMT csv {extra_gmt_csv} missing columns {sorted(missing)}"
        )
    if ext_missing:
        logger.info(
            "extra GMT csv %s predates the v1.3 states %s: rebuilt from T",
            extra_gmt_csv, sorted(ext_missing),
        )
        extra = extra.sort_values(["climate_model", "ssp", "year"]).reset_index(drop=True)
        for name in sorted(ext_missing):
            extra[name] = np.nan
        for _, idx in extra.groupby(["climate_model", "ssp"], sort=False).groups.items():
            idx = np.asarray(idx)
            cols = path_state_columns(extra.loc[idx, "T"].to_numpy(dtype=float))
            for name in ext_missing:
                extra.loc[idx, name] = cols[name]
    return pd.concat([gmt, extra[gmt.columns]], ignore_index=True)


#: Workspace GTS directory for ISIMIP3b stores (same 10 models / scenarios);
#: :func:`load_store_dataset` resolves its default through :func:`tyler.paths.gmt_dir`.
ISIMIP_TEMPERATURE_DIR = Path("data/projections_temperatures_isimip3b")


def load_store_dataset(
    stores_dir: Path,
    region_level: str = "country",
    temperature_dir: Path | None = None,
    t_bar_window: int = 30,
    indicator_set: "IndicatorSet | str | None" = None,
    countries=None,
    indicators=None,
    models=None,
    extra_gmt_csv: Path | None = None,
    backend: str = "parquet",
) -> pd.DataFrame:
    """Long fitting table straight from an :class:`~tyler.io.gdl.IndicatorStore`.

    ``stores_dir`` is the store's cache directory (the parent of
    ``<region_level>/``, e.g. ``~/.cache/tyler/stores/area`` with
    ``region_level="country"`` for the ISIMIP3b ISO3 regions).
    ``indicator_set`` (a name) asserts which set the store holds; the
    indicator columns always come from the store's own set (registry
    metadata), restricted to ``indicators`` when given. The store's
    load-time QC applies (zero blocks / fill rows / bin sums per the set's
    metadata); QC-masked cells arrive as NaN and are dropped here, so no fit
    ever trains on them. Rows are joined with :func:`build_gmt_table` of
    ``temperature_dir`` (scenario labels are the GDL labels both sides use)
    and carry the same attrs as :func:`load_gdl_dataset` (``gmt_paths``,
    ``data_qc``).
    """
    from ..io.gdl import IndicatorStore
    from ..paths import gmt_dir

    temperature_dir = gmt_dir(temperature_dir)
    store = IndicatorStore.open(
        Path(stores_dir), region_level, backend=backend,
        indicator_set=None if indicator_set is None else str(
            getattr(indicator_set, "name", indicator_set)
        ),
    )
    inds = list(store.indicators)
    if indicators is not None:
        wanted = [str(i) for i in indicators]
        unknown = sorted(set(wanted) - set(inds))
        if unknown:
            raise DataError(
                f"indicators {unknown} not in store set {store.stored_indicator_set.name!r}"
            )
        inds = [i for i in inds if i in set(wanted)]
    avail = store.availability()
    model_keep = None if models is None else {str(m) for m in models}
    keys = []
    for model, label in avail.pairs:
        if model_keep is not None and model not in model_keep:
            continue
        years = avail._years[(model, label)]
        keys.append(pd.DataFrame({"model": model, "scenario": label, "year": years}))
    if not keys:
        raise DataError(f"no (model, scenario) pairs in store {stores_dir}/{region_level}")
    wide = store.lookup(pd.concat(keys, ignore_index=True))
    if countries is not None:
        wide = wide[wide["region"].isin({str(c) for c in countries})]
    wide = wide.rename(
        columns={"region": "iso3", "model": "climate_model", "scenario": "ssp"}
    )
    long = wide.melt(
        id_vars=["climate_model", "ssp", "year", "iso3"],
        value_vars=inds, var_name="indicator", value_name="value",
    )
    n_melted = len(long)
    long = long.dropna(subset=["value"])
    long["year"] = long["year"].astype(int)
    long["climate_model"] = long["climate_model"].astype(str)
    long["ssp"] = long["ssp"].astype(str)
    long["iso3"] = long["iso3"].astype(str)
    gmt = build_gmt_table(Path(temperature_dir), t_bar_window=t_bar_window)
    if extra_gmt_csv is not None:
        gmt = _append_extra_gmt(gmt, extra_gmt_csv)
    merged = long.merge(
        gmt, on=["climate_model", "ssp", "year"], how="inner", validate="many_to_one"
    )
    n_unmatched = len(long) - len(merged)
    if n_unmatched:
        logger.info(
            "load_store_dataset: %d indicator rows without a GMT value dropped", n_unmatched
        )
    merged = merged.sort_values(
        ["climate_model", "ssp", "iso3", "indicator", "year"], ignore_index=True
    )
    merged.attrs["gmt_paths"] = build_gmt_paths(Path(temperature_dir))
    merged.attrs["data_qc"] = {
        "source_store": str(Path(stores_dir) / region_level),
        "indicator_set": store.stored_indicator_set.name,
        "indicators": inds,
        "n_long_rows": int(n_melted),
        "qc_nan_long_dropped": int(n_melted - len(long)),
        "no_gmt_long_dropped": int(n_unmatched),
        "temperature_dir": str(temperature_dir),
    }
    return merged


def load_emulator_dataset(
    json_paths: list[Path] | Path,
    t_bar_window: int = 30,
) -> pd.DataFrame:
    """Read one or more JSON files from ``get_country_projections`` and
    return the same long schema.

    Input schema (legacy LUT-emulator output)::

        {"emulation_results": {"climate_models": [...], "scenarios": [...],
                               "years": [...], "temperatures": [...]},
         "country_projections": {iso3: {t_index: {indicator: value}}}}

    ``T`` comes from ``emulation_results['temperatures']``; ``T_bar`` and
    the lags are computed per (model, scenario) over the full emulation
    sequence (which is taken as given by the emulator).
    """
    if isinstance(json_paths, (str, Path)):
        json_paths = [Path(json_paths)]
    else:
        json_paths = [Path(p) for p in json_paths]

    rows: list[pd.DataFrame] = []
    for path in json_paths:
        with open(path) as f:
            payload = json.load(f)
        emu = payload.get("emulation_results", payload.get("emulation_result"))
        proj = payload["country_projections"]
        if emu is None:
            raise DataError(f"{path.name}: missing 'emulation_results' block")

        climate_models = np.asarray(emu["climate_models"])
        ssps = np.asarray(emu["scenarios"])
        years = np.asarray(emu["years"], dtype=int)
        temps = np.asarray(emu["temperatures"], dtype=float)
        n = len(temps)

        # Per-(model, ssp) running mean + lags + state columns ordered by year
        order = np.lexsort((years, ssps, climate_models))
        inv = np.argsort(order)
        sorted_temps = temps[order]
        derived_names = (
            "T_bar", "T_lag1", "T_lag2", "T_lag3", "T_lag5", "T_lag10",
            *path_state_columns(np.zeros(1)).keys(),
        )
        derived = {name: np.empty(n, dtype=float) for name in derived_names}
        for (_, _), idx in (
            pd.DataFrame(
                {"climate_model": climate_models[order], "ssp": ssps[order]}
            )
            .groupby(["climate_model", "ssp"], sort=False)
            .groups.items()
        ):
            idx_arr = np.asarray(idx)
            local = sorted_temps[idx_arr]
            # Emulator trajectories carry no pre-start history: states start
            # at the trajectory's first year (history=None).
            feats = build_path_state_features(
                np.arange(local.size), local, t_bar_window=t_bar_window
            )
            for name in derived_names:
                derived[name][idx_arr] = feats[name]
        derived = {name: col[inv] for name, col in derived.items()}

        # Flatten the nested projections into parallel columns; one frame
        # per file. (The legacy loader built a one-row DataFrame per
        # (region, timestep, indicator) — cubic-scale overhead that made
        # full LUT outputs, ~1.6M records, impractically slow to load.)
        col_iso3: list[str] = []
        col_k: list[int] = []
        col_indicator: list[str] = []
        col_value: list[float] = []
        for iso3, by_idx in proj.items():
            for idx_str, indicators in by_idx.items():
                k = int(idx_str)
                if k >= n:
                    continue
                for indicator, value in indicators.items():
                    col_iso3.append(iso3)
                    col_k.append(k)
                    col_indicator.append(indicator)
                    col_value.append(float(value))
        if not col_iso3:
            continue
        k_arr = np.asarray(col_k, dtype=int)
        rows.append(
            pd.DataFrame(
                {
                    "iso3": col_iso3,
                    "climate_model": climate_models[k_arr].astype(str),
                    "ssp": ssps[k_arr].astype(str),
                    "year": years[k_arr].astype(int),
                    "T": temps[k_arr],
                    **{name: col[k_arr] for name, col in derived.items()},
                    "indicator": col_indicator,
                    "value": col_value,
                }
            )
        )
    if not rows:
        raise DataError("No rows loaded from emulator JSONs.")
    out = pd.concat(rows, ignore_index=True)
    out["ssp"] = out["ssp"].replace({"historical": HIST_LABEL})
    return out
