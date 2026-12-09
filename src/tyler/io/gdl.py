"""GDL indicator projections: chunked CSV ingest into a partitioned parquet store.

The GDL exports are one huge CSV per region level with columns
``year, <region>, ssp, model, PEXT, RR, TM, TVAR, WD, HW, RX, SPI, SPEI``
where ``<region>`` is ``gdlcode`` (subnational) or ``iso3`` (country).
Two data pathologies are handled here:

* **Double-CSV encoding.** Some exports wrap every physical line in outer
  quotes with inner quotes doubled (RFC 4180 escaping applied to a CSV row
  that is itself a quoted field). :class:`_DoubleQuoteRepairReader` undoes
  this lazily, line by line, so the 1.29 GB gdlcode file never has to be
  materialised as one string.
* **Excel truncation.** The country-level export was saved through Excel
  and cut at exactly :data:`EXCEL_ROW_LIMIT` data rows, silently dropping
  most ssp534 (overshoot) rows. Ingest detects this, logs a loud warning
  and records the flag plus per-(model, ssp) year coverage in the store
  metadata so downstream code can mask infeasible candidates.

The persistent layout under ``cache_dir/<region_level>/`` is a hive-style
parquet dataset partitioned by model (``model=CAN_ESM5/part-0.parquet``,
zstd) plus a ``_meta.json`` sidecar (see :meth:`IndicatorStore.ingest`).
"""

from __future__ import annotations

import copy
import csv
import hashlib
import io
import json
import logging
import os
import shutil
import uuid
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from dataclasses import dataclass, field
from typing import IO, Literal, Mapping, Sequence

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as pa_ds
import pyarrow.parquet as pq

from ..errors import ConfigurationError, DataError
from ..indicator_sets import (
    LEGACY_GDL9,
    IndicatorSet,
    resolve_indicator_set,
)
from ..naming import MODELS_BY_KEY, resolve_model, resolve_scenario

__all__ = [
    "IngestSource",
    "EXCEL_ROW_LIMIT",
    "META_FILENAME",
    "MMAP_FILENAME",
    "MMAP_META_FILENAME",
    "REGION_LEVELS",
    "DEFAULT_QC_ZERO_FRACTION",
    "QC_CACHE_FILENAME",
    "QC_REPORT_FILENAME",
    "FeasibilityMask",
    "IndicatorStore",
    "zero_block_report",
    "fill_row_report",
]

logger = logging.getLogger(__name__)

#: Number of data rows in a CSV truncated by Excel's sheet limit
#: (2**20 rows including the header). Tests monkeypatch this.
EXCEL_ROW_LIMIT = 1_048_575

#: Metadata sidecar filename. The leading underscore keeps it out of
#: pyarrow dataset discovery (default ``ignore_prefixes``).
META_FILENAME = "_meta.json"

#: Dense binary memory-mapped indicators store filename. Leading underscore
#: keeps it out of pyarrow dataset discovery.
MMAP_FILENAME = "_indicators.mmap"

#: Metadata sidecar filename for the memory-mapped store.
MMAP_META_FILENAME = "_mmap_meta.json"

#: Opt-in int16 quantised cube (``backend="mmap-i16"``, :meth:`IndicatorStore.build_mmap_i16`).
MMAP_I16_BACKEND = "mmap-i16"
MMAP_I16_FILENAME = "_indicators_i16.mmap"
MMAP_I16_META_FILENAME = "_mmap_i16_meta.json"
I16_NAN_CODE = -32768

#: Region levels a store can hold. Only the first two can be ingested from
#: CSV: ``gdlcode`` (GDL subnational units, ``gdlcode`` column) and ``country``
#: (one row per country, read from an ``iso3`` column -- the GDL country
#: export or a natively country-level dataset such as ISIMIP3b,
#: :mod:`tyler.io.isimip`). ``country_mean`` is the GDL-derived mean of a
#: gdlcode store's units per iso3 (:meth:`IndicatorStore.derive_country_mean`);
#: it is NOT the same quantity as a natively country-level ``country`` store.
REGION_LEVELS: tuple[str, ...] = ("gdlcode", "country", "country_mean")

#: Sidecar caches of the load-time QC scan / user-facing QC report CSV.
QC_CACHE_FILENAME = "_qc.json"
QC_REPORT_FILENAME = "_qc_report.csv"

#: A (model, scenario, year, indicator) block whose regions are at least this
#: fraction exactly 0 is treated as a fill-value artefact and masked to NaN.
DEFAULT_QC_ZERO_FRACTION = 0.99

#: Indicator whose exact 0 marks a fill row in the legacy GDL set (absolute
#: annual-mean degC: an exact 0.000 never occurs in real data -- 0 of 7.77 M
#: non-fill gdlcode rows). Set-specific: ``IndicatorSet.fill_row_sentinel``.
FILL_ROW_SENTINEL = LEGACY_GDL9.fill_row_sentinel

#: ``indicator`` label of the fill-row lines of
#: ``zero_block_report(..., include_fill_rows=True)`` / ``qc_report``.
FILL_ROW_INDICATOR = "ALL"

_QC_FILL_COLUMNS = ("model", "scenario", "year", "n_cells", "n_fill")

_QC_BLOCK_COLUMNS = (
    "model", "scenario", "year", "indicator", "n_cells", "n_zero", "zero_fraction",
)

#: Bin-sum QC table (one row per (model, scenario, year, partition) with at
#: least one row whose day-count bins do not sum to the days of the year;
#: partition ``ALL`` = the union over partitions, i.e. the masked rows).
_QC_BINSUM_COLUMNS = ("model", "scenario", "year", "partition", "n_cells", "n_bad")

#: ``kind`` of the QC report's "indicator mostly missing" lines: an indicator
#: NaN in at least this fraction of a (model, scenario)'s rows.
MISSING_INDICATOR_FRACTION = 0.5

_ID_COLUMNS = frozenset({"model", "scenario", "ssp", "year", "region"})

_INGEST_REGION_COLUMN: dict[str, str] = {"gdlcode": "gdlcode", "country": "iso3"}
_CHUNK_ROWS = 2_000_000
_FORMAT_VERSION = 1
_FINGERPRINT_BYTES = 1 << 20  # first/last 1 MB

def _store_schema(indicators) -> pa.Schema:
    """Parquet schema of a store holding ``indicators`` (ordered keys)."""
    return pa.schema(
        [
            ("region", pa.string()),
            ("ssp", pa.string()),
            ("year", pa.int16()),
            *[(name, pa.float32()) for name in indicators],
        ]
    )


#: Legacy (GDL nine) store schema; kept for back-compat.
_STORE_SCHEMA = _store_schema(LEGACY_GDL9.keys)

_PARTITIONING = pa_ds.partitioning(
    pa.schema([("model", pa.string())]), flavor="hive"
)

def _lookup_columns(indicators) -> tuple[str, ...]:
    return ("model", "scenario", "year", "region", *indicators)


#: Legacy (GDL nine) lookup columns; kept for back-compat.
_LOOKUP_COLUMNS = _lookup_columns(LEGACY_GDL9.keys)


def _value_columns(df: pd.DataFrame) -> list[str]:
    """Indicator columns of a lookup / store frame (everything but the ids)."""
    return [c for c in df.columns if c not in _ID_COLUMNS]


# ---------------------------------------------------------------------------
# double-CSV detection and streaming repair
# ---------------------------------------------------------------------------

def _sniff_double_quoted(path: Path) -> bool:
    """True if the file is double-CSV-encoded.

    In that encoding the whole header line parses as a *single* CSV field
    that still contains commas; a healthy header parses into many fields.
    """
    with open(path, encoding="utf-8", errors="replace", newline="") as fh:
        header = fh.readline().rstrip("\r\n")
    if not header:
        raise DataError(f"{path}: empty file")
    fields = next(csv.reader(io.StringIO(header)))
    return len(fields) == 1 and "," in fields[0]


def _repair_line(line: str) -> str:
    """Undo one level of RFC 4180 quoting on a physical line."""
    if len(line) >= 2 and line.startswith('"') and line.endswith('"'):
        return line[1:-1].replace('""', '"')
    return line


class _DoubleQuoteRepairReader(io.TextIOBase):
    """Read-only text stream that repairs double-CSV encoding on the fly.

    Wraps an open text file; every ``read(size)`` pulls blocks from the
    underlying stream, splits them into complete lines, strips the outer
    quotes and un-doubles inner quotes, and serves at most ``size``
    repaired characters. Memory stays bounded by ``block_chars`` plus the
    consumer's request size, so it can feed
    ``pandas.read_csv(..., chunksize=...)`` over multi-GB files.
    """

    def __init__(self, stream: IO[str], block_chars: int = 1 << 22) -> None:
        self._stream = stream
        self._block_chars = block_chars
        self._pending = ""  # trailing partial line of the last block
        self._chunks: deque[str] = deque()
        self._buffered = 0
        self._eof = False

    def readable(self) -> bool:  # pragma: no cover - trivial
        return True

    def _fill(self, target: int) -> None:
        while not self._eof and (target < 0 or self._buffered < target):
            block = self._stream.read(self._block_chars)
            if block == "":
                self._eof = True
                if self._pending:
                    line = _repair_line(self._pending.rstrip("\r"))
                    self._chunks.append(line + "\n")
                    self._buffered += len(line) + 1
                    self._pending = ""
                break
            block = self._pending + block
            lines = block.split("\n")
            self._pending = lines.pop()
            if lines:
                text = "\n".join(_repair_line(ln.rstrip("\r")) for ln in lines) + "\n"
                self._chunks.append(text)
                self._buffered += len(text)

    def read(self, size: int | None = -1) -> str:
        want = -1 if size is None or size < 0 else size
        self._fill(want)
        text = "".join(self._chunks)
        self._chunks.clear()
        if want < 0 or len(text) <= want:
            self._buffered = 0
            return text
        self._chunks.append(text[want:])
        self._buffered = len(text) - want
        return text[:want]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class IngestSource:
    """One CSV of a (possibly multi-file) store ingest.

    ``scenario``: fixed GDL scenario label for every row (e.g. ``"hist"`` for
    a historical-only file without an ``ssp`` column); ``None`` reads the
    ``ssp`` column, mapped through ``scenario_aliases`` (raw label -> GDL
    label, e.g. ``{"ssp534-over": "ssp534"}``).
    """

    path: Path
    scenario: str | None = None
    scenario_aliases: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "path", Path(self.path))
        object.__setattr__(self, "scenario_aliases", dict(self.scenario_aliases or {}))


def _read_header(path: Path, double_quoted: bool) -> list[str]:
    with open(path, encoding="utf-8", errors="replace", newline="") as fh:
        line = fh.readline().rstrip("\r\n")
    if double_quoted:
        line = _repair_line(line)
    return next(csv.reader(io.StringIO(line)))

def _fingerprint(path: Path) -> str:
    """sha256 over the first and last MB of the file, first 12 hex chars."""
    size = path.stat().st_size
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        digest.update(fh.read(_FINGERPRINT_BYTES))
        if size > _FINGERPRINT_BYTES:
            fh.seek(max(size - _FINGERPRINT_BYTES, 0))
            digest.update(fh.read(_FINGERPRINT_BYTES))
    return digest.hexdigest()[:12]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


#: ``_mmap_meta.json`` generation schema. Generations written before this
#: field (no ``mmap_schema``) are *legacy*: still opened (size-checked, with a
#: one-time warning) but carry no completion marker or source digest.
_MMAP_SCHEMA = 2

#: Max offending keys quoted in a duplicate-key error.
_DUP_REPORT = 10

#: Legacy mmap generations already warned about (one warning per path).
_LEGACY_MMAP_WARNED: set[str] = set()


def _partition_stamp(store_dir: Path) -> list[list]:
    """Sorted ``[relpath, size, mtime_ns]`` of the store's parquet partition
    files: the cheap source-generation stamp recorded with an mmap build."""
    out = []
    for f in sorted(Path(store_dir).glob("model=*/*.parquet")):
        st = f.stat()
        out.append([f.relative_to(store_dir).as_posix(), int(st.st_size), int(st.st_mtime_ns)])
    return out


def _partition_content_sha256(store_dir: Path) -> str:
    """Full-content sha256 of the parquet partitions -- the same digest the
    LOMO resume guard records as ``store_content_sha256``."""
    from .._fileutil import directory_content_sha256

    return directory_content_sha256(Path(store_dir), pattern="**/*.parquet")


def _fsync_path(path: Path) -> None:
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:  # pragma: no cover - platform-specific
        return
    try:
        os.fsync(fd)
    except OSError:  # pragma: no cover - e.g. directories on some filesystems
        pass
    finally:
        os.close(fd)


def _atomic_write_text(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` via a fsynced sibling temp file + rename."""
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}-{uuid.uuid4().hex[:8]}")
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _check_unique_keys(store_dir: Path) -> None:
    """Raise :class:`DataError` if any (model, scenario, year, region) key
    occurs more than once in the store's partitions.

    Every row of a model lives in that model's single partition, so checking
    each partition covers duplicates across CSV chunks and across sources.
    Rejected outright (conflicting or identical): the dense mmap cube can hold
    one value per key, so tolerating duplicates would make the two backends
    disagree (audit 2026-11-04, finding 3).
    """
    for part_dir in sorted(Path(store_dir).glob("model=*")):
        model = part_dir.name.split("=", 1)[1]
        frame = (
            pa_ds.dataset(part_dir, format="parquet")
            .to_table(columns=["ssp", "year", "region"])
            .to_pandas()
        )
        dup = frame.duplicated(keep=False)
        if dup.any():
            bad = (
                frame[dup].groupby(["ssp", "year", "region"], observed=True)
                .size().sort_index()
            )
            shown = ", ".join(
                f"({model}, {s}, {int(y)}, {r}) x{int(n)}"
                for (s, y, r), n in list(bad.items())[:_DUP_REPORT]
            )
            more = f" (+{len(bad) - _DUP_REPORT} more)" if len(bad) > _DUP_REPORT else ""
            raise DataError(
                f"duplicate (model, scenario, year, region) keys in the ingest "
                f"input: {len(bad)} key(s) occur more than once, e.g. {shown}{more}. "
                "Each key must appear exactly once (duplicates would make the "
                "parquet and mmap backends disagree); de-duplicate the source CSV(s)."
            )


def _publish_dir(staged: Path, live: Path) -> None:
    """Replace ``live`` by the complete directory ``staged``.

    The previous ``live`` is renamed aside first and only deleted after the
    new directory is in place; if the second rename fails the old one is
    renamed back. Both renames are within ``live.parent`` (same filesystem).
    A hard kill between the two renames leaves the old store intact at
    ``.<name>.old-*`` next to ``live`` (rename it back to recover).
    """
    old: Path | None = None
    if live.exists():
        old = live.with_name(f".{live.name}.old-{uuid.uuid4().hex[:8]}")
        os.replace(live, old)
    try:
        os.replace(staged, live)
    except BaseException:
        if old is not None and not live.exists():
            os.replace(old, live)
        raise
    _fsync_path(live.parent)
    if old is not None:
        shutil.rmtree(old, ignore_errors=True)


def _coverage_to_meta(
    coverage: Mapping[tuple[str, str], set[int]],
) -> dict[str, dict[str, dict]]:
    """Nest {(model, ssp): year-set} into JSON-able per-pair summaries.

    Contiguous year ranges store only min/max/n; ranges with holes also
    store the explicit sorted year list so the feasibility mask is exact.
    """
    out: dict[str, dict[str, dict]] = {}
    for (model, ssp), years in sorted(coverage.items()):
        ys = sorted(int(y) for y in years)
        entry: dict = {"min_year": ys[0], "max_year": ys[-1], "n_years": len(ys)}
        if len(ys) != ys[-1] - ys[0] + 1:
            entry["years"] = ys
        out.setdefault(model, {})[ssp] = entry
    return out


def _coverage_years(entry: Mapping) -> np.ndarray:
    if "years" in entry:
        return np.asarray(sorted(entry["years"]), dtype=np.int64)
    return np.arange(entry["min_year"], entry["max_year"] + 1, dtype=np.int64)


def _resolve_scenario_label(name: str) -> str | None:
    """Canonical name or GDL label -> GDL label (None for hist-natural)."""
    return resolve_scenario(str(name)).gdl_label


# ---------------------------------------------------------------------------
# load-time QC: zero-filled blocks and all-zero-TM regions
# ---------------------------------------------------------------------------

def _empty_block_report() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "model": pd.Series(dtype=str),
            "scenario": pd.Series(dtype=str),
            "year": pd.Series(dtype=np.int32),
            "indicator": pd.Series(dtype=str),
            "n_cells": pd.Series(dtype=np.int64),
            "n_zero": pd.Series(dtype=np.int64),
            "zero_fraction": pd.Series(dtype=float),
        }
    )


def _block_zero_table(
    df: pd.DataFrame, threshold: float, indicators: tuple[str, ...] | None = None
) -> pd.DataFrame:
    """Blocks of ``df`` (columns model, scenario, year, <indicators>) whose
    exact-zero fraction is ``>= threshold``, one row per (block, indicator).
    ``indicators``: the zero-block-eligible keys (default: the legacy nine)."""
    if indicators is None:
        indicators = LEGACY_GDL9.zero_block_keys()
    inds = [c for c in indicators if c in df.columns]
    if len(df) == 0 or not inds:
        return _empty_block_report()
    keys = [df["model"].astype(str), df["scenario"].astype(str), df["year"]]
    zeros = df[inds].eq(0)
    nz = zeros.groupby(keys, sort=True).sum()
    n = zeros.groupby(keys, sort=True).size()
    nz.index.names = ["model", "scenario", "year"]
    long = nz.reset_index().melt(
        id_vars=["model", "scenario", "year"], var_name="indicator", value_name="n_zero"
    )
    n_map = n.rename("n_cells").reset_index()
    n_map.columns = ["model", "scenario", "year", "n_cells"]
    long = long.merge(n_map, on=["model", "scenario", "year"], how="left")
    long["zero_fraction"] = long["n_zero"] / long["n_cells"].clip(lower=1)
    out = long[(long["n_zero"] > 0) & (long["zero_fraction"] >= threshold)]
    out = out.astype({"n_zero": np.int64, "n_cells": np.int64, "year": np.int32})
    return out[list(_QC_BLOCK_COLUMNS)].sort_values(
        ["model", "scenario", "year", "indicator"], ignore_index=True
    )


def _fill_row_mask(df: pd.DataFrame, indicator_set: IndicatorSet | None = None) -> np.ndarray:
    """Rows whose indicators are ALL exactly 0 (NaN entries ignored), with a
    finite, exactly-0 sentinel (legacy: TM) -- GDL fill rows for missing
    (region, year) data. A set without ``fill_row_sentinel`` has none."""
    iset = resolve_indicator_set(indicator_set)
    sentinel = iset.fill_row_sentinel
    inds = [c for c in iset.keys if c in df.columns]
    if len(df) == 0 or sentinel is None or sentinel not in inds:
        return np.zeros(len(df), dtype=bool)
    vals = df[inds].to_numpy(dtype=np.float64)
    zero_or_nan = (vals == 0) | np.isnan(vals)
    return zero_or_nan.all(axis=1) & (df[sentinel].to_numpy(dtype=np.float64) == 0)


def _days_in_year(years) -> np.ndarray:
    y = np.asarray(years, dtype=np.int64)
    leap = ((y % 4 == 0) & (y % 100 != 0)) | (y % 400 == 0)
    return np.where(leap, 366.0, 365.0)


def _bin_sum_masks(
    df: pd.DataFrame, indicator_set: IndicatorSet | None
) -> dict[str, np.ndarray]:
    """Per day-count partition of the set: rows whose finite member bins do not
    sum to the days of the calendar year (365/366, proleptic Gregorian) within
    ``indicator_set.days_tolerance``. Rows with any NaN member are not judged.
    Partitions with a member absent from ``df`` are skipped."""
    iset = resolve_indicator_set(indicator_set)
    out: dict[str, np.ndarray] = {}
    if len(df) == 0:
        return out
    days = None
    for part, keys in iset.partitions().items():
        if not all(k in df.columns for k in keys):
            continue
        if days is None:
            days = _days_in_year(df["year"].to_numpy())
        vals = df[list(keys)].to_numpy(dtype=np.float64)
        total = vals.sum(axis=1)
        out[part] = np.isfinite(total) & (np.abs(total - days) > iset.days_tolerance)
    return out


def _bin_sum_mask(df: pd.DataFrame, indicator_set: IndicatorSet | None) -> np.ndarray:
    """Union over partitions of :func:`_bin_sum_masks` (the rows to mask)."""
    masks = _bin_sum_masks(df, indicator_set)
    if not masks:
        return np.zeros(len(df), dtype=bool)
    return np.logical_or.reduce(list(masks.values()))


def _empty_binsum_report() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "model": pd.Series(dtype=str),
            "scenario": pd.Series(dtype=str),
            "year": pd.Series(dtype=np.int32),
            "partition": pd.Series(dtype=str),
            "n_cells": pd.Series(dtype=np.int64),
            "n_bad": pd.Series(dtype=np.int64),
        }
    )


def _bin_sum_table(df: pd.DataFrame, indicator_set: IndicatorSet | None) -> pd.DataFrame:
    """Blocks (model, scenario, year) with bin-sum violations, per partition
    and for their union (``partition == "ALL"``)."""
    masks = _bin_sum_masks(df, indicator_set)
    if not masks:
        return _empty_binsum_report()
    masks = {**masks, "ALL": np.logical_or.reduce(list(masks.values()))}
    if not masks["ALL"].any():
        return _empty_binsum_report()
    keys = [df["model"].astype(str).to_numpy(), df["scenario"].astype(str).to_numpy(),
            df["year"].to_numpy()]
    parts = []
    for name, bad in masks.items():
        if not bad.any():
            continue
        grp = pd.Series(bad).groupby(keys, sort=True)
        t = pd.DataFrame({"n_cells": grp.size(), "n_bad": grp.sum()}).reset_index()
        t.columns = ["model", "scenario", "year", "n_cells", "n_bad"]
        t = t[t["n_bad"] > 0]
        t.insert(3, "partition", name)
        parts.append(t)
    out = pd.concat(parts, ignore_index=True).astype(
        {"year": np.int32, "n_cells": np.int64, "n_bad": np.int64}
    )
    return out[list(_QC_BINSUM_COLUMNS)].sort_values(
        ["model", "scenario", "year", "partition"], ignore_index=True
    )


def _apply_fill_row_qc(df: pd.DataFrame, bad: np.ndarray | None = None) -> pd.DataFrame:
    """Set every indicator to NaN in fill rows (see :func:`_fill_row_mask`).

    ``bad`` is a precomputed mask; the load-time QC (:func:`_apply_load_qc`)
    computes it on the RAW values, before the zero-block rule can turn a
    fill row's TM into NaN (which would hide the row from the TM == 0 test).
    """
    bad = _fill_row_mask(df) if bad is None else np.asarray(bad, dtype=bool)
    if not bad.any():
        return df
    out = df.copy()
    for ind in _value_columns(out):
        vals = out[ind].to_numpy(dtype=np.float32).copy()
        vals[bad] = np.nan
        out[ind] = vals
    return out


def _empty_fill_report() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "model": pd.Series(dtype=str),
            "scenario": pd.Series(dtype=str),
            "year": pd.Series(dtype=np.int32),
            "n_cells": pd.Series(dtype=np.int64),
            "n_fill": pd.Series(dtype=np.int64),
        }
    )


def _fill_row_table(df: pd.DataFrame, indicator_set: IndicatorSet | None = None) -> pd.DataFrame:
    """Per (model, scenario, year) block: rows (``n_cells``) and fill rows
    (``n_fill``) of ``df``; only blocks with at least one fill row."""
    bad = _fill_row_mask(df, indicator_set)
    if not bad.any():
        return _empty_fill_report()
    keys = [df["model"].astype(str), df["scenario"].astype(str), df["year"]]
    grp = pd.Series(bad).groupby([k.to_numpy() for k in keys], sort=True)
    out = pd.DataFrame({"n_cells": grp.size(), "n_fill": grp.sum()}).reset_index()
    out.columns = list(_QC_FILL_COLUMNS)
    out = out[out["n_fill"] > 0].astype(
        {"n_cells": np.int64, "n_fill": np.int64, "year": np.int32}
    )
    return out.reset_index(drop=True)


def _fill_rows_as_blocks(fill: pd.DataFrame) -> pd.DataFrame:
    """Fill-row table in the zero-block report schema (indicator ``ALL``)."""
    if len(fill) == 0:
        return _empty_block_report()
    out = pd.DataFrame(
        {
            "model": fill["model"].astype(str),
            "scenario": fill["scenario"].astype(str),
            "year": fill["year"].astype(np.int32),
            "indicator": FILL_ROW_INDICATOR,
            "n_cells": fill["n_cells"].astype(np.int64),
            "n_zero": fill["n_fill"].astype(np.int64),
        }
    )
    out["zero_fraction"] = out["n_zero"] / out["n_cells"].clip(lower=1)
    return out[list(_QC_BLOCK_COLUMNS)].reset_index(drop=True)


def _apply_load_qc(
    df: pd.DataFrame, *, zero_blocks: bool, threshold: float, fill_rows: bool,
    indicator_set: IndicatorSet | None = None, bin_sums: bool = False,
) -> pd.DataFrame:
    """Load-time QC of a lookup frame: fill-row and bin-sum masks from the raw
    values, then the zero-block rule (its zero fractions count the raw zeros,
    fill rows included, so its decisions do not depend on the fill-row rule),
    then the fill / bin-sum rows to NaN (every indicator of the row: a
    model-year with missing days biases every daily-derived index, not only
    the bins)."""
    bad = _fill_row_mask(df, indicator_set) if fill_rows else None
    if bin_sums:
        bs = _bin_sum_mask(df, indicator_set)
        bad = bs if bad is None else (bad | bs)
    if zero_blocks:
        df = _apply_zero_block_qc(
            df, threshold, resolve_indicator_set(indicator_set).zero_block_keys()
        )
    if bad is not None:
        df = _apply_fill_row_qc(df, bad)
    return df


def _apply_zero_block_qc(
    df: pd.DataFrame, threshold: float, indicators: tuple[str, ...] | None = None
) -> pd.DataFrame:
    """Set indicator values to NaN in every zero-filled block of a lookup frame.

    ``df`` must contain *all* regions for each (model, scenario, year) key, as
    the store lookups guarantee. Partial zeros (below ``threshold``) are kept.
    """
    if len(df) == 0:
        return df
    keys = [
        df["model"].astype(str).to_numpy(),
        df["scenario"].astype(str).to_numpy(),
        df["year"].to_numpy(),
    ]
    out = df.copy()
    if indicators is None:
        indicators = LEGACY_GDL9.zero_block_keys()
    for ind in indicators:
        if ind not in out.columns:
            continue
        vals = out[ind].to_numpy(dtype=np.float32)
        frac = (vals == 0).astype(np.float64)
        frac = pd.Series(frac).groupby(keys).transform("mean").to_numpy()
        bad = frac >= threshold
        if bad.any():
            vals = vals.copy()
            vals[bad] = np.nan
            out[ind] = vals
    return out


def _missing_data_lines(df: pd.DataFrame, model_key: str, indicators) -> list[dict]:
    """Reported-only missing-data lines of one model partition (see
    :meth:`IndicatorStore.missing_data`)."""
    inds = [c for c in indicators if c in df.columns]
    if len(df) == 0 or not inds:
        return []
    out: list[dict] = []
    finite = np.isfinite(df[inds].to_numpy(dtype=np.float64))
    scen = df["scenario"].astype(str).to_numpy()
    reg = df["region"].astype(str).to_numpy()
    any_finite = pd.DataFrame({"s": scen, "r": reg, "f": finite.any(axis=1)}).groupby(["s", "r"])["f"].any()
    for (s_, r), ok in any_finite.items():
        if not ok:
            out.append({"kind": "all_nan_region", "model": model_key, "scenario": s_,
                        "indicator": "ALL", "region": r})
    nan_frac = pd.DataFrame(~finite, columns=inds).groupby(scen).mean()
    n_rows = pd.Series(scen).value_counts()
    for s_, row in nan_frac.iterrows():
        for ind, frac in row.items():
            if frac >= MISSING_INDICATOR_FRACTION:
                out.append({"kind": "missing_indicator", "model": model_key, "scenario": s_,
                            "indicator": ind, "n_cells": int(n_rows[s_]),
                            "n_zero": int(round(frac * n_rows[s_])),
                            "zero_fraction": float(frac), "region": ""})
    return out


def zero_block_report(
    store_or_frame: "IndicatorStore | pd.DataFrame",
    threshold: float | None = None,
    *,
    include_fill_rows: bool = False,
) -> pd.DataFrame:
    """Blocks where >= ``threshold`` of regions are exactly 0 for an indicator.

    Accepts an :class:`IndicatorStore` (scans every stored block; cached) or a
    long lookup frame with columns ``model, scenario, year, <indicators>``
    containing all regions of each block. Returns columns
    ``model, scenario, year, indicator, n_cells, n_zero, zero_fraction``.

    ``include_fill_rows=True`` appends one line per (model, scenario, year)
    holding fill rows (every indicator exactly 0, TM == 0; see
    :class:`IndicatorStore`), with ``indicator == "ALL"``, ``n_zero`` = the
    number of fill rows and ``zero_fraction`` = their share of the block.
    Off by default so the per-indicator table keeps its meaning.
    """
    if isinstance(store_or_frame, IndicatorStore):
        blocks = store_or_frame.qc_blocks(threshold)
        fill = store_or_frame.fill_rows() if include_fill_rows else None
    else:
        thr = DEFAULT_QC_ZERO_FRACTION if threshold is None else float(threshold)
        blocks = _block_zero_table(store_or_frame, thr)
        fill = _fill_row_table(store_or_frame) if include_fill_rows else None
    if fill is None or len(fill) == 0:
        return blocks
    return pd.concat([blocks, _fill_rows_as_blocks(fill)], ignore_index=True)


def fill_row_report(store_or_frame: "IndicatorStore | pd.DataFrame") -> pd.DataFrame:
    """Fill rows per (model, scenario, year): columns ``model, scenario,
    year, n_cells, n_fill`` (blocks without fill rows omitted).

    A fill row is a (model, scenario, year, region) row whose indicators
    are all exactly 0 (NaN entries ignored) with TM exactly 0 -- TM is an
    absolute annual mean in degC, so that is never real data.
    """
    if isinstance(store_or_frame, IndicatorStore):
        return store_or_frame.fill_rows()
    return _fill_row_table(store_or_frame)


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------

#: Year axis of :func:`hidden_year_draws` (one draw per calendar year).
_HIDDEN_Y0, _HIDDEN_NY = 1800, 600


def hidden_year_draws(replicate: int, model: str, label: str, years) -> np.ndarray:
    """Fixed uniform draws in [0, 1) for (``replicate``, ``model``, ``label``, year).

    One PCG64 stream per (replicate, model, GDL label), seeded from a SHA-256 of
    the three, drawing one number per calendar year of a fixed axis; so a
    triple's draw depends on nothing else (not on which years exist, the fold
    or the method). Used by :meth:`IndicatorStore.with_hidden_years`.
    """
    yrs = np.asarray(years, dtype=np.int64)
    digest = hashlib.sha256(f"tyler-hidden-years|{int(replicate)}|{model}|{label}".encode())
    rng = np.random.default_rng(int.from_bytes(digest.digest()[:8], "little"))
    axis = rng.random(_HIDDEN_NY)
    idx = yrs - _HIDDEN_Y0
    if idx.size and (idx.min() < 0 or idx.max() >= _HIDDEN_NY):
        raise DataError(f"hidden_year_draws: years outside {_HIDDEN_Y0}-{_HIDDEN_Y0 + _HIDDEN_NY - 1}")
    return axis[idx]


class FeasibilityMask:
    """Which (model, scenario, year) triples have indicator rows.

    Built from store metadata by :meth:`IndicatorStore.availability`.
    Scenario accepts canonical names (``historical``) and GDL labels
    (``hist``); models accept canonical keys and GTS stems.
    """

    def __init__(self, years_by_key: Mapping[tuple[str, str], np.ndarray]) -> None:
        self._years = {
            (str(m), str(s)): np.asarray(v, dtype=np.int64)
            for (m, s), v in years_by_key.items()
        }

    @property
    def pairs(self) -> tuple[tuple[str, str], ...]:
        """Sorted (model_key, scenario_gdl_label) pairs with any data."""
        return tuple(sorted(self._years))

    def is_feasible(self, model: str, scenario: str, years: np.ndarray) -> np.ndarray:
        """Boolean array: True where (model, scenario, year) is in the store.

        A scenario without indicator data (``hist-natural``) or a model
        absent from the store yields all-False rather than an error;
        unknown names raise ``KeyError`` from the naming registry.
        """
        years_arr = np.atleast_1d(np.asarray(years, dtype=np.int64))
        model_key = resolve_model(str(model)).key
        label = _resolve_scenario_label(scenario)
        if label is None:
            return np.zeros(years_arr.shape, dtype=bool)
        available = self._years.get((model_key, label))
        if available is None:
            return np.zeros(years_arr.shape, dtype=bool)
        return np.isin(years_arr, available)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"FeasibilityMask(n_pairs={len(self._years)})"


class IndicatorStore:
    """Partitioned parquet store of GDL climate-extreme indicators.

    Create with :meth:`ingest` (from CSV) or :meth:`derive_country_mean`
    (from a gdlcode store); reopen with :meth:`open`. Never construct
    directly.

    **Load-time QC** (``qc_zero_blocks=True``, default). The GDL export fills
    some (model, scenario, year) blocks with exact zeros instead of NaN
    (e.g. ssp534 2015-2040 for HW/RX/SPI). When at least ``qc_zero_fraction``
    (default 0.99) of the regions of a block are exactly 0 for an indicator,
    that indicator is returned as NaN for the block by :meth:`lookup` (both
    backends), hence also in truth extraction and :meth:`derive_country_mean`.
    The stored files are untouched. :meth:`availability` stays per
    (model, scenario, year): a year is dropped only if *every* indicator of
    the block is masked, so years whose TM etc. are valid remain usable.

    **Fill-row QC** (``qc_fill_rows``; default ``None`` = follow
    ``qc_zero_blocks``, i.e. on by default and off on the legacy
    ``qc_zero_blocks=False`` path). The gdlcode export also writes *fill
    rows*: a (model, scenario, year, region) row with every indicator
    exactly 0 (SPEI NaN where the model has none), including TM -- an
    absolute annual mean in degC, never exactly 0 in real data. On the
    production gdlcode CSV these are 200,830 rows (2.5 %): all finite rows
    of 45 small-island / coastal units and the historical rows of AUSr109
    and MUSr104 (whose SSP rows are NaN), i.e. exactly the all-zero-TM
    regions. The zero-block rule (>= 99 % of a block) cannot see them. The
    rule returns every indicator of such a row as NaN from :meth:`lookup`
    (both backends) and :meth:`derive_country_mean`; the fill mask is taken
    from the raw values and the zero-block rule's fractions still count the
    raw zeros, so the two rules do not interact. ``EmulatorConfig.frozen_v1_0``
    is a matcher preset and does NOT switch either rule off (the
    ``tyler-v1.0-frozen`` method is scored on QC'd data); to reproduce v1.0
    *data*, open the store with ``qc_zero_blocks=False`` (LOMO:
    ``LOMOConfig.store_qc=False``). gdlcode LOMO scores from before this rule
    are not comparable: the 47 fill regions were scored as truth = pred = 0. The
    rows are reported by :meth:`fill_rows`, :meth:`qc_report` (``kind ==
    "fill_row"``) and ``tyler doctor``. :meth:`availability` is per (model,
    scenario, year) and is unaffected (the other regions of the year are
    valid).
    """

    def __init__(
        self,
        store_dir: Path,
        meta: dict,
        backend: Literal["parquet", "mmap"] | str = "parquet",
        qc_zero_blocks: bool = True,
        qc_zero_fraction: float = DEFAULT_QC_ZERO_FRACTION,
        qc_fill_rows: bool | None = None,
        indicators: Sequence[str] | None = None,
        qc_bin_sums: bool | None = None,
    ) -> None:
        if not 0.0 < float(qc_zero_fraction) <= 1.0:
            raise ConfigurationError(
                f"qc_zero_fraction must be in (0, 1], got {qc_zero_fraction!r}"
            )
        self.qc_zero_blocks = bool(qc_zero_blocks)
        self.qc_fill_rows = bool(qc_zero_blocks if qc_fill_rows is None else qc_fill_rows)
        #: bin-sum QC (day-count partitions must sum to 365/366); default:
        #: follow ``qc_zero_blocks``. A no-op for sets without partitions.
        self.qc_bin_sums = bool(qc_zero_blocks if qc_bin_sums is None else qc_bin_sums)
        try:
            self._stored_set = resolve_indicator_set(meta.get("indicator_set"))
        except (KeyError, TypeError, ValueError) as exc:
            raise DataError(f"{store_dir}: invalid indicator_set record in meta: {exc}") from exc
        self._active_set = (
            self._stored_set if indicators is None
            else self._stored_set.subset([str(k) for k in indicators])
        )
        self.qc_zero_fraction = float(qc_zero_fraction)
        self._qc_cache: dict[float, tuple[pd.DataFrame, list[str]]] = {}
        self._fill_cache: pd.DataFrame | None = None
        self._extra_cache: dict[str, pd.DataFrame] | None = None
        self._avail_cache: tuple | None = None
        self._store_dir = Path(store_dir)
        self._meta = meta
        self._backend = str(backend).lower()
        self._ds: pa_ds.Dataset | None = None
        self._ds_stamp: tuple = ()
        self._mmap_meta: dict | None = None
        self._mmap_array: np.memmap | None = None
        self._mmap_stamp: tuple | None = None

    # -- construction -------------------------------------------------------

    @classmethod
    def ingest(
        cls,
        csv_path: Path | str,
        cache_dir: Path | str,
        region_level: str,
        backend: Literal["parquet", "mmap"] | str | None = None,
        build_mmap: bool = True,
        qc_zero_blocks: bool = True,
        qc_zero_fraction: float = DEFAULT_QC_ZERO_FRACTION,
        qc_fill_rows: bool | None = None,
        allow_unconfirmed_indicators: bool = False,
        indicator_set: "IndicatorSet | str | None" = None,
        qc_bin_sums: bool | None = None,
        overwrite: bool = True,
    ) -> "IndicatorStore":
        """Stream a GDL CSV into ``cache_dir/<region_level>/``.

        Reads in ~2M-row chunks (categorical model/ssp, float32
        indicators), repairing double-CSV encoding on the fly when
        detected, and writes one zstd parquet file per model partition.
        The ``_meta.json`` sidecar records: format version, region level,
        the indicator set (``indicator_set``: name + per-indicator metadata;
        default ``legacy_gdl9``), source path/size/fingerprint (sha256 of
        first+last MB, 12 hex chars), row count, sorted region list,
        per-(model, ssp) year coverage, an Excel-truncation flag and the
        ingest timestamp. Multi-file sources (split historical/projection
        files, scenario aliases): :meth:`ingest_sources`.
        """
        return cls.ingest_sources(
            [IngestSource(Path(csv_path))],
            cache_dir,
            region_level,
            backend=backend,
            build_mmap=build_mmap,
            qc_zero_blocks=qc_zero_blocks,
            qc_zero_fraction=qc_zero_fraction,
            qc_fill_rows=qc_fill_rows,
            allow_unconfirmed_indicators=allow_unconfirmed_indicators,
            indicator_set=indicator_set,
            qc_bin_sums=qc_bin_sums,
            unknown_columns="ignore",
            overwrite=overwrite,
        )

    @classmethod
    def ingest_sources(
        cls,
        sources: "Sequence[IngestSource]",
        cache_dir: Path | str,
        region_level: str,
        *,
        backend: Literal["parquet", "mmap"] | str | None = None,
        build_mmap: bool = True,
        qc_zero_blocks: bool = True,
        qc_zero_fraction: float = DEFAULT_QC_ZERO_FRACTION,
        qc_fill_rows: bool | None = None,
        allow_unconfirmed_indicators: bool = False,
        indicator_set: "IndicatorSet | str | None" = None,
        qc_bin_sums: bool | None = None,
        region_column: str | None = None,
        source_format: str = "gdl",
        extra_meta: Mapping | None = None,
        indicators: "Sequence[str] | str | None" = None,
        unknown_columns: Literal["error", "ignore"] = "error",
        overwrite: bool = True,
    ) -> "IndicatorStore":
        """Stream one or more CSVs into one store ``cache_dir/<region_level>/``.

        Each :class:`IngestSource` is read by column NAME (column order may
        differ between files; extra columns are ignored and logged, missing
        indicator columns raise). A source with ``scenario`` set (e.g.
        ``"hist"`` for a historical-only file without an ``ssp`` column) gets
        that label on every row; otherwise its ``ssp`` column is mapped
        through ``scenario_aliases`` (e.g. ``{"ssp534-over": "ssp534"}``)
        and must then hold GDL labels. A (model, ssp, year) key present in
        two sources raises (no silent overwrite).

        ``indicators``: ``None`` = every indicator of the set must be present;
        a list = that subset (in set order); ``"present"`` = the set's
        indicators found in EVERY source (an indicator present in only some
        sources is logged and left out). The store records the resulting
        subset as its indicator set. Columns that are neither ids nor
        indicators of the set raise unless ``unknown_columns="ignore"``
        (the legacy single-CSV :meth:`ingest` ignores them, as before).

        **Failure safety.** Every source header is validated before anything
        is written. The store is built in a sibling staging directory
        (``cache_dir/.<region_level>.staging-*``), checked (unique
        (model, scenario, year, region) keys, row count, re-open, mmap and QC
        sidecars), and only then swapped in for the live store; the previous
        store stays readable until the replacement is complete and is
        untouched by any failure. ``overwrite=False`` refuses to replace an
        existing store (``DataError``); the default ``True`` keeps the
        historical replace-on-ingest behaviour, which is now safe.

        Duplicate (model, scenario, year, region) keys -- within a CSV,
        across its chunks or across sources -- raise :class:`DataError`
        naming the keys (no store is published).
        """
        iset = resolve_indicator_set(indicator_set)
        cache_dir = Path(cache_dir)
        if region_level not in _INGEST_REGION_COLUMN:
            raise DataError(
                f"region_level must be one of {sorted(_INGEST_REGION_COLUMN)} "
                f"for ingest, got {region_level!r}"
            )
        sources = [s if isinstance(s, IngestSource) else IngestSource(Path(s)) for s in sources]
        if not sources:
            raise DataError("ingest: no sources")
        for src in sources:
            if not src.path.is_file():
                raise DataError(f"indicator CSV not found: {src.path}")
        # CSVs exported by tyler.data carry a .provenance.json sidecar (fail-closed guard); original GDL CSVs have none
        from .provenance import guard_csv_ingest

        provs = [
            guard_csv_ingest(src.path, allow_unconfirmed_indicators=allow_unconfirmed_indicators,
                             indicators=iset.keys)
            for src in sources
        ]
        pipeline_prov = next((p for p in provs if p is not None), None)
        region_col = region_column or _INGEST_REGION_COLUMN[region_level]

        # -- which indicators: full set, explicit subset, or those present ----------
        quoted = {src.path: _sniff_double_quoted(src.path) for src in sources}
        headers = {src.path: _read_header(src.path, quoted[src.path]) for src in sources}
        from .provenance import MARKER_COLUMN

        allowed_extra = {"year", region_col, "model", "ssp", MARKER_COLUMN, *iset.keys}
        for src in sources:
            unknown = [c for c in headers[src.path] if c not in allowed_extra]
            if unknown and unknown_columns == "error":
                raise DataError(
                    f"{src.path.name}: columns {unknown} are not indicators of set "
                    f"{iset.name!r} (known: {list(iset.keys)}); add them to an indicator-set "
                    "file (tyler/data/indicator_sets/*.toml) or pass unknown_columns='ignore'"
                )
        if isinstance(indicators, str) and indicators == "present":
            present = [k for k in iset.keys if all(k in headers[s_.path] for s_ in sources)]
            partial = [k for k in iset.keys if k not in present
                       and any(k in headers[s_.path] for s_ in sources)]
            if partial:
                logger.warning("ingest: indicators %s are present in only some sources; left out", partial)
            if not present:
                raise DataError(f"ingest: no indicator of set {iset.name!r} in every source")
            if present != list(iset.keys):
                iset = iset.subset(present)
        elif indicators is not None:
            iset = iset.subset([k for k in iset.keys if k in set(map(str, indicators))]) \
                if set(map(str, indicators)) <= set(iset.keys) else iset.subset(indicators)
        keys = iset.keys
        schema = _store_schema(keys)

        # -- validate every header before any file is touched -----------------
        for src in sources:
            header = headers[src.path]
            required = {"year", region_col, "model", *keys} | (
                {"ssp"} if src.scenario is None else set()
            )
            missing = required - set(header)
            if missing:
                raise DataError(
                    f"{src.path.name}: missing columns {sorted(missing)} for "
                    f"region_level={region_level!r}, indicator set {iset.name!r}"
                )
            if src.scenario is not None and "ssp" in header:
                raise DataError(
                    f"{src.path.name}: has an 'ssp' column but the source fixes "
                    f"scenario={src.scenario!r}"
                )

        live_dir = cache_dir / region_level
        if live_dir.exists():
            if not overwrite:
                raise DataError(
                    f"an indicator store already exists at {live_dir}; pass "
                    "overwrite=True (CLI: drop --no-overwrite) to replace it"
                )
            logger.info(
                "Rebuilding indicator store %s in a staging directory; the "
                "existing store is replaced only after the new one is complete",
                live_dir,
            )
        cache_dir.mkdir(parents=True, exist_ok=True)
        staging_root = cache_dir / f".{region_level}.staging-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        store_dir = staging_root / region_level
        store_dir.mkdir(parents=True)
        try:
            store = cls._ingest_into(
                sources, store_dir, staging_root, region_level, iset, keys, schema,
                region_col, quoted, headers, pipeline_prov, source_format, extra_meta,
                backend=backend, build_mmap=build_mmap, qc_zero_blocks=qc_zero_blocks,
                qc_zero_fraction=qc_zero_fraction, qc_fill_rows=qc_fill_rows,
                qc_bin_sums=qc_bin_sums,
            )
            _publish_dir(store_dir, live_dir)
        finally:
            shutil.rmtree(staging_root, ignore_errors=True)
        store = cls.open(
            cache_dir, region_level, backend=backend,
            qc_zero_blocks=qc_zero_blocks, qc_zero_fraction=qc_zero_fraction,
            qc_fill_rows=qc_fill_rows, qc_bin_sums=qc_bin_sums,
            allow_unconfirmed_indicators=pipeline_prov is not None,
        )
        if store.qc_zero_blocks or store.qc_fill_rows or store.qc_bin_sums:
            report = store.qc_report()
            n_blocks = int((report["kind"] == "zero_block").sum())
            n_dead = int((report["kind"] == "all_zero_tm_region").sum())
            n_fill = int(report.loc[report["kind"] == "fill_row", "n_zero"].sum())
            bs = report[(report["kind"] == "bin_sum") & (report["indicator"] == "ALL")]
            n_bin = int(bs["n_zero"].sum())
            n_missing = int(report["kind"].isin(("all_nan_region", "missing_indicator")).sum())
            if n_blocks or n_dead or n_fill or n_bin or n_missing:
                logger.warning(
                    "%s: QC masked %d zero-filled (model, scenario, year, "
                    "indicator) blocks, %d all-indicator-zero fill rows and %d "
                    "bin-sum-violating rows (%d model-years) to NaN at read time; "
                    "flagged %d all-zero-sentinel regions and %d missing-data "
                    "lines; see %s",
                    store.store_dir.name, n_blocks, n_fill, n_bin,
                    len(bs), n_dead, n_missing,
                    store.store_dir / QC_REPORT_FILENAME,
                )
        return store

    @classmethod
    def _ingest_into(
        cls, sources, store_dir: Path, staging_root: Path, region_level: str, iset,
        keys, schema, region_col: str, quoted, headers, pipeline_prov,
        source_format: str, extra_meta, *, backend, build_mmap: bool,
        qc_zero_blocks: bool, qc_zero_fraction: float, qc_fill_rows, qc_bin_sums,
    ) -> "IndicatorStore":
        """Write and verify a complete store in the (staging) ``store_dir``."""

        writers: dict[str, pq.ParquetWriter] = {}
        coverage: dict[tuple[str, str], set[int]] = {}
        regions: set[str] = set()
        seen_models: set[str] = set()
        seen_ssps: set[str] = set()
        n_rows = 0
        source_meta: list[dict] = []
        row_counts: list[int] = []
        source_owner: dict[tuple[str, str], Path] = {}

        try:
            for src in sources:
                csv_path = src.path
                double_quoted = quoted[csv_path]
                if double_quoted:
                    logger.info(
                        "%s: double-CSV encoding detected; repairing on the fly",
                        csv_path.name,
                    )
                header = headers[csv_path]
                needs_ssp = src.scenario is None
                required = {"year", region_col, "model", *keys} | ({"ssp"} if needs_ssp else set())
                ignored = [c for c in header if c not in required]
                if ignored:
                    logger.info("%s: ignoring columns %s", csv_path.name, ignored)
                usecols = [c for c in header if c in required]
                dtypes: dict[str, object] = {"year": np.int32, "model": "category"}
                if needs_ssp:
                    dtypes["ssp"] = str if src.scenario_aliases else "category"
                dtypes.update({name: np.float32 for name in keys})
                n_src = 0
                with open(csv_path, encoding="utf-8", newline="") as fh:
                    stream: IO[str] = (
                        _DoubleQuoteRepairReader(fh) if double_quoted else fh
                    )
                    try:
                        reader = pd.read_csv(
                            stream, chunksize=_CHUNK_ROWS, dtype=dtypes, usecols=usecols
                        )
                        for chunk in reader:
                            if needs_ssp:
                                if src.scenario_aliases:
                                    chunk["ssp"] = chunk["ssp"].astype(str).replace(
                                        dict(src.scenario_aliases)
                                    )
                            else:
                                chunk["ssp"] = src.scenario
                            chunk["ssp"] = chunk["ssp"].astype("category")
                            n_src += len(chunk)
                            cls._validate_labels(chunk, csv_path, seen_models, seen_ssps)
                            regions.update(map(str, chunk[region_col].unique()))
                            for (m, s_), years in (
                                chunk.groupby(["model", "ssp"], observed=True)["year"]
                                .unique()
                                .items()
                            ):
                                key = (str(m), str(s_))
                                ys = {int(y) for y in years}
                                if len(sources) > 1:
                                    owner = source_owner.setdefault(key, csv_path)
                                    if owner != csv_path and coverage.get(key, set()) & ys:
                                        raise DataError(
                                            f"(model, ssp) {key} years appear in both "
                                            f"{owner.name} and {csv_path.name}"
                                        )
                                coverage.setdefault(key, set()).update(ys)
                            for m, sub in chunk.groupby("model", observed=True):
                                key = str(m)
                                writer = writers.get(key)
                                if writer is None:
                                    part_dir = store_dir / f"model={key}"
                                    part_dir.mkdir()
                                    writer = writers[key] = pq.ParquetWriter(
                                        part_dir / "part-0.parquet",
                                        schema,
                                        compression="zstd",
                                    )
                                writer.write_table(_to_store_table(sub, region_col, keys, schema))
                            logger.info(
                                "%s: ingested %d rows so far", csv_path.name, n_rows + n_src
                            )
                    except (ValueError, pd.errors.ParserError) as exc:
                        raise DataError(f"Failed parsing {csv_path}: {exc}") from exc
                if n_src == 0:
                    raise DataError(f"{csv_path.name}: no data rows")
                n_rows += n_src
                row_counts.append(n_src)
                source_meta.append(
                    {
                        "path": str(csv_path.resolve()),
                        "size_bytes": csv_path.stat().st_size,
                        "sha256_first_last_mb_12": _fingerprint(csv_path),
                        "double_quote_repaired": double_quoted,
                        "n_rows": int(n_src),
                        "scenario": src.scenario,
                        "scenario_aliases": dict(src.scenario_aliases or {}),
                    }
                )
        finally:
            for writer in writers.values():
                writer.close()

        truncated = any(n == EXCEL_ROW_LIMIT for n in row_counts)
        if truncated:
            logger.warning(
                "%s: row count equals the Excel sheet limit (%d) - this export "
                "was almost certainly TRUNCATED by Excel and is missing the "
                "tail of the data (in the known country-level file: most "
                "ssp534 overshoot rows). Per-(model, ssp) year coverage is "
                "recorded in the store metadata; prefer the complete "
                "gdlcode-level CSV for ground-truthed experiments.",
                ", ".join(s.path.name for s, n in zip(sources, row_counts) if n == EXCEL_ROW_LIMIT),
                EXCEL_ROW_LIMIT,
            )

        meta = {
            "format_version": _FORMAT_VERSION,
            "region_level": region_level,
            "source_format": source_format,
            "indicator_set": iset.to_meta(),
            "source": {k: v for k, v in source_meta[0].items()
                       if k in ("path", "size_bytes", "sha256_first_last_mb_12", "double_quote_repaired")},
            **({"sources": source_meta} if len(source_meta) > 1 else {}),
            "n_rows": int(n_rows),
            "n_regions": len(regions),
            "regions": sorted(regions),
            "coverage": _coverage_to_meta(coverage),
            "excel_truncation_suspected": bool(truncated),
            "ingested_at": _utc_now(),
            "derived_from": None,
            **({"provenance": pipeline_prov} if pipeline_prov is not None else {}),
            **dict(extra_meta or {}),
        }
        # -- verify the staged store before it can be published ---------------
        _check_unique_keys(store_dir)
        n_written = sum(
            pq.ParquetFile(f).metadata.num_rows for f in store_dir.glob("model=*/*.parquet")
        )
        if n_written != n_rows:
            raise DataError(
                f"ingest: wrote {n_written} parquet rows but read {n_rows} CSV rows"
            )
        _atomic_write_text(store_dir / META_FILENAME, json.dumps(meta, indent=2))
        logger.info(
            "Ingested %d rows, %d regions, %d indicators (%s) -> %s",
            n_rows, len(regions), len(keys), iset.name, store_dir,
        )
        store = cls.open(
            staging_root, region_level, backend=backend,
            qc_zero_blocks=qc_zero_blocks, qc_zero_fraction=qc_zero_fraction,
            qc_fill_rows=qc_fill_rows, qc_bin_sums=qc_bin_sums,
            allow_unconfirmed_indicators=pipeline_prov is not None,  # ingest already passed the guard (or was explicitly allowed)
        )
        if build_mmap:
            store.build_mmap(overwrite=True)
            store.verify_mmap()
        if store.qc_zero_blocks or store.qc_fill_rows or store.qc_bin_sums:
            store.write_qc_report()
        return store

    @staticmethod
    def _validate_labels(
        chunk: pd.DataFrame,
        csv_path: Path,
        seen_models: set[str],
        seen_ssps: set[str],
    ) -> None:
        for m in map(str, chunk["model"].unique()):
            if m in seen_models:
                continue
            if m not in MODELS_BY_KEY:
                raise DataError(
                    f"{csv_path.name}: unknown model label {m!r}; expected "
                    f"canonical keys {sorted(MODELS_BY_KEY)}"
                )
            seen_models.add(m)
        for s in map(str, chunk["ssp"].unique()):
            if s in seen_ssps:
                continue
            try:
                label = _resolve_scenario_label(s)
            except KeyError:
                raise DataError(
                    f"{csv_path.name}: unknown ssp label {s!r}"
                ) from None
            if label != s:
                raise DataError(
                    f"{csv_path.name}: ssp column must use GDL labels "
                    f"(e.g. 'hist'), got {s!r}"
                )
            seen_ssps.add(s)

    @classmethod
    def open(
        cls,
        cache_dir: Path | str,
        region_level: str,
        backend: Literal["parquet", "mmap"] | str | None = None,
        qc_zero_blocks: bool = True,
        qc_zero_fraction: float = DEFAULT_QC_ZERO_FRACTION,
        allow_unconfirmed_indicators: bool = False,
        qc_fill_rows: bool | None = None,
        indicators: Sequence[str] | None = None,
        qc_bin_sums: bool | None = None,
        indicator_set: str | None = None,
    ) -> "IndicatorStore":
        """Open an existing store; raise :class:`DataError` if absent/invalid.

        ``indicators`` restricts the store to a subset of its indicator set
        (lookups return only those columns; QC still runs on the full rows).
        ``indicator_set`` (a name) asserts which set the store holds.

        Stores built by ``tyler.data`` carry ``meta["provenance"]``; opening one whose indicators are not
        confirmed definitions raises :class:`ConfigurationError` unless ``allow_unconfirmed_indicators=True``.

        ``qc_zero_blocks`` / ``qc_zero_fraction`` control the load-time
        zero-block QC, ``qc_fill_rows`` (default: same as ``qc_zero_blocks``)
        the fill-row QC (see the class docstring).
        """
        if region_level not in REGION_LEVELS:
            raise DataError(
                f"region_level must be one of {REGION_LEVELS}, got {region_level!r}"
            )
        store_dir = Path(cache_dir) / region_level
        meta_path = store_dir / META_FILENAME
        if not meta_path.is_file():
            raise DataError(
                f"No indicator store at {store_dir} (missing {META_FILENAME}); "
                "run IndicatorStore.ingest / tyler ingest first"
            )
        try:
            meta = json.loads(meta_path.read_text())
        except json.JSONDecodeError as exc:
            raise DataError(f"Corrupt {meta_path}: {exc}") from exc
        if meta.get("format_version") != _FORMAT_VERSION:
            raise DataError(
                f"{meta_path}: format_version {meta.get('format_version')!r} "
                f"!= expected {_FORMAT_VERSION}; re-ingest"
            )
        if meta.get("region_level") != region_level:
            raise DataError(
                f"{meta_path}: store holds region_level "
                f"{meta.get('region_level')!r}, requested {region_level!r}"
            )
        if not any(store_dir.glob("model=*/*.parquet")):
            raise DataError(f"{store_dir}: no model partitions found; re-ingest")
        if "provenance" in meta:  # present-but-empty/partial provenance fails closed (tyler.io.provenance)
            from .provenance import check_mixable

            _prov = meta["provenance"]
            # indicators actually in the store (recorded at ingest); without that record all nine must be confirmed
            _stored = resolve_indicator_set(meta.get("indicator_set"))
            check_mixable(_prov, (_prov.get("indicators_present") if isinstance(_prov, dict) else None) or list(_stored.keys),
                          allow_unconfirmed_indicators=allow_unconfirmed_indicators, what=f"indicator store {store_dir}")

        if backend is None:
            backend = os.environ.get("TYLER_STORE_BACKEND", "mmap")
        backend = str(backend).lower()
        if backend not in ("parquet", "mmap", MMAP_I16_BACKEND):
            raise ConfigurationError(
                f"backend must be 'parquet' or 'mmap' (or the opt-in 'mmap-i16'), got {backend!r}"
            )
        store = cls(
            store_dir, meta, backend=backend,
            qc_zero_blocks=qc_zero_blocks, qc_zero_fraction=qc_zero_fraction,
            qc_fill_rows=qc_fill_rows, indicators=indicators, qc_bin_sums=qc_bin_sums,
        )
        if indicator_set is not None and store.stored_indicator_set.name != str(indicator_set):
            raise ConfigurationError(
                f"{store_dir}: store holds indicator set "
                f"{store.stored_indicator_set.name!r}, config requests {indicator_set!r}"
            )
        return store

    # -- properties ----------------------------------------------------------

    @property
    def backend(self) -> str:
        return self._backend

    @property
    def store_dir(self) -> Path:
        return self._store_dir

    @property
    def region_level(self) -> str:
        return str(self._meta["region_level"])

    @property
    def meta(self) -> dict:
        """Store metadata (treat as read-only)."""
        return self._meta

    def regions(self) -> list[str]:
        """Sorted region identifiers (gdlcodes or iso3 codes)."""
        return list(self._meta["regions"])

    @property
    def indicator_set(self) -> IndicatorSet:
        """The active :class:`~tyler.indicator_sets.IndicatorSet` (the stored
        set, or the subset requested at :meth:`open`)."""
        return self._active_set

    @property
    def stored_indicator_set(self) -> IndicatorSet:
        """The full indicator set recorded in the store meta at ingest."""
        return self._stored_set

    @property
    def indicators(self) -> tuple[str, ...]:
        """Ordered indicator keys returned by :meth:`lookup` (the column
        order of every downstream cube's last axis)."""
        return self._active_set.keys

    # -- queries -------------------------------------------------------------

    def _dataset(self) -> pa_ds.Dataset:
        """The memoized parquet dataset, re-opened if the store changed on disk.

        A long-lived ``IndicatorStore`` handle used to keep serving the first
        dataset object it built, so a re-ingest under the same path was
        invisible to it and queries silently returned the old partitions.
        """
        stamp = self._store_stamp()
        if self._ds is None or stamp != self._ds_stamp:
            self._ds = pa_ds.dataset(
                self._store_dir, format="parquet", partitioning=_PARTITIONING
            )
            self._ds_stamp = stamp
        return self._ds

    def _store_stamp(self) -> tuple:
        """Cheap fingerprint of the partition files backing this store."""
        return tuple(
            sorted(
                (str(f.relative_to(self._store_dir)), f.stat().st_mtime_ns, f.stat().st_size)
                for f in self._store_dir.glob("model=*/*.parquet")
            )
        )

    # -- donor-year sparsity (sparse-library experiment) ----------------------

    def with_hidden_years(self, fraction: float, replicate: int = 0) -> "IndicatorStore":
        """View of this store with a random ``fraction`` of its (model, scenario,
        year) triples hidden from :meth:`availability` (sparse-library test).

        Each triple gets a fixed uniform draw ``u`` from ``replicate`` and its
        (model, GDL label, year) alone (:func:`hidden_year_draws`), and is hidden
        when ``u < fraction``; so the hidden sets are nested across fractions and
        identical for every method and fold. Every method reads its donor years
        through :meth:`availability` (analogue candidates, nearest-year and
        STITCHES archives, regression training rows), exactly like QC-dropped
        years. :meth:`reference_availability` keeps the full mask: it serves the
        per-model reference climatology of model-relative indicators, which is
        part of the indicator definition, not donor training data. Values are
        untouched; the view shares this store's data and caches.
        """
        f = float(fraction)
        if not 0.0 <= f < 1.0:
            raise ConfigurationError(f"hidden-year fraction must be in [0, 1), got {fraction!r}")
        base = getattr(self, "_full", None) or self
        if f == 0.0:
            return base
        views = base.__dict__.setdefault("_hidden_views", {})
        key = (f, int(replicate))
        if key in views:
            return views[key]
        view = copy.copy(base)
        view._full = base
        view._hidden = (f, int(replicate))
        view._avail_cache = None
        view._hidden_cache = None
        views[key] = view
        return view

    @property
    def hidden_years(self) -> tuple[float, int] | None:
        """``(fraction, replicate)`` of :meth:`with_hidden_years`, else ``None``."""
        return getattr(self, "_hidden", None)

    @property
    def hidden_years_token(self) -> str:
        """Fit-cache key part: ``""`` for a full store."""
        h = self.hidden_years
        return "" if h is None else f"hidden={h[0]!r}/r{h[1]}"

    def reference_availability(self) -> FeasibilityMask:
        """The feasibility mask without hidden years (see :meth:`with_hidden_years`)."""
        full = getattr(self, "_full", None)
        return (full or self).availability()

    def availability(self) -> FeasibilityMask:
        """Feasibility mask over (model, scenario, year), from metadata (minus the
        years hidden by :meth:`with_hidden_years`, if any)."""
        hidden = getattr(self, "_hidden", None)
        if hidden is None:
            return self._full_availability()
        if self._hidden_cache is not None:
            return self._hidden_cache
        full = self._full.availability()
        frac, rep = hidden
        years_by_key = {}
        for (m, lab), yrs in full._years.items():
            u = hidden_year_draws(rep, m, lab, yrs)
            years_by_key[(m, lab)] = yrs[u >= frac]
        self._hidden_cache = FeasibilityMask(years_by_key)
        return self._hidden_cache

    def _full_availability(self) -> FeasibilityMask:
        years_by_key = {
            (model, ssp): _coverage_years(entry)
            for model, per_ssp in self._meta["coverage"].items()
            for ssp, entry in per_ssp.items()
        }
        if self.qc_zero_blocks or self.qc_bin_sums:
            stamp = (self.qc_zero_fraction, self.qc_zero_blocks, self.qc_bin_sums,
                     self._store_stamp())
            if self._avail_cache is not None and self._avail_cache[0] == stamp:
                return self._avail_cache[1]
            drop: set[tuple[str, str, int]] = set()
            blocks = self.qc_blocks() if self.qc_zero_blocks else _empty_block_report()
            if len(blocks):
                # a year is dropped only when EVERY stored indicator is masked
                n_ind = len(self._stored_set)
                full = (
                    blocks.groupby(["model", "scenario", "year"])["indicator"]
                    .nunique()
                )
                drop.update((m, s_, int(y)) for (m, s_, y) in full[full >= n_ind].index)
            if self.qc_bin_sums:
                bs = self.bin_sum_blocks()
                whole = bs[(bs["partition"] == "ALL") & (bs["n_bad"] >= bs["n_cells"])]
                drop.update(
                    (str(m), str(s_), int(y))
                    for m, s_, y in whole[["model", "scenario", "year"]].itertuples(index=False)
                )
            for (m, s_, y) in drop:
                arr = years_by_key.get((m, s_))
                if arr is not None:
                    years_by_key[(m, s_)] = arr[arr != int(y)]
            mask = FeasibilityMask(years_by_key)
            self._avail_cache = (stamp, mask)
            return mask
        return FeasibilityMask(years_by_key)

    # -- quality control -----------------------------------------------------

    def _qc_scan(self, threshold: float) -> tuple[pd.DataFrame, list[str]]:
        """Scan the parquet partitions: zero blocks + all-zero-sentinel regions
        (+ fill rows, bin-sum violations and missing-data lines, cached in
        ``self._fill_cache`` / ``self._extra_cache``)."""
        cached = self._qc_cache.get(threshold)
        if cached is not None and self._fill_cache is not None and self._extra_cache is not None:
            return cached
        iset = self._stored_set
        has_parts = bool(iset.partitions())
        sidecar = self._store_dir / QC_CACHE_FILENAME
        if sidecar.is_file():
            try:
                payload = json.loads(sidecar.read_text())
                if abs(float(payload["zero_fraction"]) - threshold) < 1e-12:
                    blocks = pd.DataFrame(payload["blocks"])
                    if len(blocks) == 0:
                        blocks = _empty_block_report()
                    else:
                        blocks = blocks[list(_QC_BLOCK_COLUMNS)]
                    fill = pd.DataFrame(payload["fill_rows"])
                    fill = (
                        _empty_fill_report() if len(fill) == 0
                        else fill[list(_QC_FILL_COLUMNS)].astype(
                            {"year": np.int32, "n_cells": np.int64, "n_fill": np.int64}
                        )
                    )
                    # stores without day-count partitions never have bin-sum rows
                    bs = pd.DataFrame(payload["bin_sums"] if has_parts else payload.get("bin_sums", []))
                    bs = (
                        _empty_binsum_report() if len(bs) == 0
                        else bs[list(_QC_BINSUM_COLUMNS)].astype(
                            {"year": np.int32, "n_cells": np.int64, "n_bad": np.int64}
                        )
                    )
                    missing = pd.DataFrame(payload.get("missing", []))
                    res = (blocks, list(payload["all_zero_tm_regions"]))
                    self._qc_cache[threshold] = res
                    self._fill_cache = fill
                    self._extra_cache = {"bin_sums": bs, "missing": missing}
                    return res
            except (KeyError, ValueError, json.JSONDecodeError):
                pass
        parts: list[pd.DataFrame] = []
        fills: list[pd.DataFrame] = []
        binsums: list[pd.DataFrame] = []
        missing_rows: list[dict] = []
        tm_nonzero: dict[str, bool] = {}
        sentinel = iset.fill_row_sentinel
        zb_keys = iset.zero_block_keys()
        for part_dir in sorted(self._store_dir.glob("model=*")):
            model_key = part_dir.name.split("=", 1)[1]
            df = pa_ds.dataset(part_dir, format="parquet").to_table().to_pandas()
            df = df.rename(columns={"ssp": "scenario"})
            df["model"] = model_key
            parts.append(_block_zero_table(df, threshold, zb_keys))
            fills.append(_fill_row_table(df, iset))
            binsums.append(_bin_sum_table(df, iset))
            missing_rows.extend(_missing_data_lines(df, model_key, iset.keys))
            if sentinel is not None and sentinel in df.columns:
                tm = df[sentinel].to_numpy()
                nonzero = np.isfinite(tm) & (tm != 0)
                seen = pd.Series(np.isfinite(tm)).groupby(df["region"].astype(str).to_numpy()).any()
                nz = pd.Series(nonzero).groupby(df["region"].astype(str).to_numpy()).any()
                for reg in seen.index[seen.to_numpy()]:
                    tm_nonzero[reg] = tm_nonzero.get(reg, False) or bool(nz[reg])
        parts = [p for p in parts if len(p)]
        blocks = (
            pd.concat(parts, ignore_index=True) if parts else _empty_block_report()
        )
        zero_tm = sorted(r for r, ok in tm_nonzero.items() if not ok)
        fills = [f for f in fills if len(f)]
        fill = pd.concat(fills, ignore_index=True) if fills else _empty_fill_report()
        binsums = [b for b in binsums if len(b)]
        bs = pd.concat(binsums, ignore_index=True) if binsums else _empty_binsum_report()
        missing = pd.DataFrame(missing_rows)
        res = (blocks, zero_tm)
        self._qc_cache[threshold] = res
        self._fill_cache = fill
        self._extra_cache = {"bin_sums": bs, "missing": missing}
        try:
            sidecar.write_text(
                json.dumps(
                    {
                        "zero_fraction": threshold,
                        "blocks": json.loads(blocks.to_json(orient="records")),
                        "all_zero_tm_regions": zero_tm,
                        "fill_rows": json.loads(fill.to_json(orient="records")),
                        "bin_sums": json.loads(bs.to_json(orient="records")),
                        "missing": json.loads(missing.to_json(orient="records")) if len(missing) else [],
                    }
                )
            )
        except OSError:  # read-only store: cache in memory only
            pass
        return res

    def qc_blocks(self, threshold: float | None = None) -> pd.DataFrame:
        """Zero-filled blocks (see :func:`zero_block_report`) of this store."""
        thr = self.qc_zero_fraction if threshold is None else float(threshold)
        return self._qc_scan(thr)[0].copy()

    def fill_rows(self) -> pd.DataFrame:
        """Fill rows per (model, scenario, year) of this store (raw data,
        whatever ``qc_fill_rows``); see :func:`fill_row_report`."""
        self._qc_scan(self.qc_zero_fraction)
        return self._fill_cache.copy()

    def bin_sum_blocks(self) -> pd.DataFrame:
        """Bin-sum violations per (model, scenario, year, partition) of this
        store (raw data, whatever ``qc_bin_sums``): columns ``model, scenario,
        year, partition, n_cells, n_bad``; ``partition == "ALL"`` is the union
        (= the rows the bin-sum rule masks). Empty for sets without day-count
        partitions."""
        self._qc_scan(self.qc_zero_fraction)
        return self._extra_cache["bin_sums"].copy()

    def missing_data(self) -> pd.DataFrame:
        """Missing-data lines (never masked, only reported): ``all_nan_region``
        (a region with no finite value in a (model, scenario)) and
        ``missing_indicator`` (an indicator NaN in >= 50 % of a (model,
        scenario)'s rows)."""
        self._qc_scan(self.qc_zero_fraction)
        return self._extra_cache["missing"].copy()

    def all_zero_tm_regions(self) -> list[str]:
        """Regions whose fill-row sentinel (legacy: TM) is exactly 0 in every
        stored row (dead units). Empty for sets without a sentinel."""
        return list(self._qc_scan(self.qc_zero_fraction)[1])

    def qc_report(self) -> pd.DataFrame:
        """Combined QC report: masked zero blocks, fill rows (``kind ==
        "fill_row"``, one line per (model, scenario, year), ``indicator ==
        "ALL"``, ``n_zero`` = fill rows), bin-sum violations (``kind ==
        "bin_sum"``, ``indicator`` = partition or ``ALL``, ``n_zero`` = rows
        whose bins do not sum to 365/366; the ``ALL`` rows are masked when
        ``qc_bin_sums``), all-zero-sentinel regions and the reported-only
        missing-data lines (``all_nan_region``, ``missing_indicator``)."""
        blocks = self.qc_blocks().assign(kind="zero_block", region="")
        fill = _fill_rows_as_blocks(self.fill_rows()).assign(kind="fill_row", region="")
        bs = self.bin_sum_blocks()
        bs_frame = pd.DataFrame(
            {
                "kind": "bin_sum",
                "model": bs["model"].astype(str),
                "scenario": bs["scenario"].astype(str),
                "year": bs["year"].astype(np.int32),
                "indicator": bs["partition"].astype(str),
                "n_cells": bs["n_cells"].astype(np.int64),
                "n_zero": bs["n_bad"].astype(np.int64),
                "zero_fraction": bs["n_bad"] / bs["n_cells"].clip(lower=1),
                "region": "",
            }
        ) if len(bs) else pd.DataFrame()
        regs = pd.DataFrame(
            {"kind": "all_zero_tm_region", "region": self.all_zero_tm_regions()}
        )
        missing = self.missing_data()
        # producer-flagged approximate rows (kept, never masked; reported only)
        appr = pd.DataFrame(
            [
                {"kind": "approximate", "model": str(a["model"]), "scenario": str(a["scenario"]),
                 "year": int(y), "indicator": str(ind), "region": ""}
                for a in self._meta.get("qc_approximate", []) or []
                for y in a.get("years", [])
                for ind in a.get("indicators", [])
            ]
        )
        cols = ["kind", *_QC_BLOCK_COLUMNS, "region"]
        out = pd.concat(
            [f for f in (blocks, fill, bs_frame, regs, missing, appr) if len(f)] or [blocks, regs],
            ignore_index=True,
        )
        for c in cols:
            if c not in out.columns:
                out[c] = np.nan
        return out[cols]

    def write_qc_report(self, path: Path | str | None = None) -> Path:
        """Write :meth:`qc_report` as CSV (default ``<store>/_qc_report.csv``)."""
        path = Path(path) if path is not None else self._store_dir / QC_REPORT_FILENAME
        self.qc_report().to_csv(path, index=False)
        return path

    def build_mmap(self, overwrite: bool = False) -> Path:
        """Build or overwrite a memory-mapped binary dense cube of this store.

        Dense layout:
        (n_models, n_scenarios, n_years, n_regions, n_indicators) in float32.
        Coordinates and mappings are written to `_mmap_meta.json`.

        **Generations.** The new cube and its metadata are written to
        temporary files next to the live ones, flushed (fsync), size-checked
        and hashed, and only then published: the live ``_mmap_meta.json`` is
        removed, the binary renamed over ``_indicators.mmap`` and the new
        metadata renamed into place. An exception (or kill) at any point
        before the publish leaves the previous generation byte-for-byte
        untouched; one during the two-rename publish leaves a binary without
        metadata, which :meth:`lookup` treats as "no mmap" (parquet fallback)
        and the next ``build_mmap`` rebuilds. Readers holding the previous
        file open keep their (unlinked) inode.

        The metadata records ``complete``, the binary's size and sha256
        (``mmap_sha256``) and the source parquet generation
        (``source_partitions`` = (path, size, mtime) per partition,
        ``source_content_sha256`` = full parquet content digest, the same as
        the LOMO ``store_content_sha256``). :meth:`_get_mmap` refuses a
        generation that is incomplete, mis-sized or built from other parquet
        data. With ``overwrite=False`` an existing generation is kept only if
        it passes that check.
        """
        mmap_path = self._store_dir / MMAP_FILENAME
        meta_path = self._store_dir / MMAP_META_FILENAME
        if mmap_path.is_file() and meta_path.is_file() and not overwrite:
            try:
                self.verify_mmap()
                return mmap_path
            except DataError as exc:
                logger.warning("%s; rebuilding the mmap generation", exc)

        models = sorted(self._meta["coverage"].keys())
        scenarios = sorted(
            {
                ssp
                for per_ssp in self._meta["coverage"].values()
                for ssp in per_ssp.keys()
            }
        )
        min_year = min(
            entry["min_year"]
            for per_ssp in self._meta["coverage"].values()
            for entry in per_ssp.values()
        )
        max_year = max(
            entry["max_year"]
            for per_ssp in self._meta["coverage"].values()
            for entry in per_ssp.values()
        )
        years = list(range(min_year, max_year + 1))
        regions = self.regions()
        indicators = list(self._stored_set.keys)

        shape = (
            len(models),
            len(scenarios),
            len(years),
            len(regions),
            len(indicators),
        )
        expected_bytes = int(np.prod(shape, dtype=np.int64)) * np.dtype(np.float32).itemsize

        s_map = {s: i for i, s in enumerate(scenarios)}
        r_map = {r: i for i, r in enumerate(regions)}

        source_stamp = _partition_stamp(self._store_dir)
        source_sha = _partition_content_sha256(self._store_dir)
        generation = uuid.uuid4().hex
        # leading "_" keeps the temporaries out of pyarrow dataset discovery
        tmp_bin = self._store_dir / f"{MMAP_FILENAME}.tmp-{generation[:12]}"
        tmp_meta = self._store_dir / f"{MMAP_META_FILENAME}.tmp-{generation[:12]}"
        try:
            cube = np.memmap(tmp_bin, dtype=np.float32, mode="w+", shape=shape)
            cube[:] = np.nan
            for m_idx, model in enumerate(models):
                part_dir = self._store_dir / f"model={model}"
                if not part_dir.is_dir():
                    continue
                table = pa_ds.dataset(part_dir, format="parquet").to_table()
                df = table.to_pandas()
                for ssp, sub in df.groupby("ssp", observed=True):
                    s_idx = s_map.get(str(ssp))
                    if s_idx is None:
                        continue
                    y_indices = sub["year"].to_numpy(dtype=np.int32) - min_year
                    if len(y_indices) and (y_indices.min() < 0 or y_indices.max() >= len(years)):
                        raise DataError(
                            f"{self._store_dir}: ({model}, {ssp}) has years outside the "
                            f"recorded coverage {min_year}-{max_year}; re-ingest"
                        )
                    r_indices = np.array(
                        [r_map[r] for r in sub["region"].astype(str)],
                        dtype=np.int32,
                    )
                    lin = y_indices.astype(np.int64) * len(regions) + r_indices
                    if np.unique(lin).size != lin.size:
                        dup = sub.loc[pd.Series(lin, index=sub.index).duplicated(keep=False),
                                      ["year", "region"]].drop_duplicates().head(_DUP_REPORT)
                        raise DataError(
                            f"{self._store_dir}: duplicate (model, scenario, year, region) "
                            f"keys, e.g. {[(model, str(ssp), int(y), str(r)) for y, r in dup.itertuples(index=False)]}; "
                            "the dense cube holds one value per key -- re-ingest from "
                            "de-duplicated sources"
                        )
                    vals = sub[indicators].to_numpy(dtype=np.float32)
                    cube[m_idx, s_idx, y_indices, r_indices, :] = vals
            cube.flush()
            del cube
            _fsync_path(tmp_bin)

            size = tmp_bin.stat().st_size
            if size != expected_bytes:
                raise DataError(
                    f"{tmp_bin}: wrote {size} bytes, expected {expected_bytes} for shape {shape}"
                )
            from .._fileutil import file_sha256 as _file_sha256

            mmap_sha = _file_sha256(tmp_bin)
            if _partition_stamp(self._store_dir) != source_stamp:
                raise DataError(
                    f"{self._store_dir}: parquet partitions changed during build_mmap; retry"
                )
            mmap_meta = {
                "format_version": _FORMAT_VERSION,
                "mmap_schema": _MMAP_SCHEMA,
                "region_level": self.region_level,
                "models": models,
                "scenarios": scenarios,
                "min_year": min_year,
                "max_year": max_year,
                "regions": regions,
                "indicators": indicators,
                "shape": list(shape),
                "dtype": "float32",
                "created_at": _utc_now(),
                "generation": generation,
                "mmap_size_bytes": int(size),
                "mmap_sha256": mmap_sha,
                "source_partitions": source_stamp,
                "source_content_sha256": source_sha,
                "complete": True,
            }
            with open(tmp_meta, "w", encoding="utf-8") as fh:
                fh.write(json.dumps(mmap_meta, indent=2))
                fh.flush()
                os.fsync(fh.fileno())
            # publish: never leave (new binary, old metadata) or (old binary,
            # new metadata) visible together
            if meta_path.exists():
                meta_path.unlink()
            os.replace(tmp_bin, mmap_path)
            os.replace(tmp_meta, meta_path)
            _fsync_path(self._store_dir)
        finally:
            for tmp in (tmp_bin, tmp_meta):
                if tmp.exists():
                    tmp.unlink()

        self._mmap_array = None
        self._mmap_meta = None
        self._mmap_stamp = None
        logger.info(
            "Built mmap store at %s (shape=%s, size=%.1f MB, generation %s)",
            mmap_path,
            shape,
            mmap_path.stat().st_size / (1024 * 1024),
            generation[:12],
        )
        return mmap_path

    def _check_mmap_generation(self, meta: dict, mmap_path: Path, *, full: bool = False) -> str:
        """Raise :class:`DataError` unless ``meta`` describes a complete mmap
        generation built from this store's current parquet data.

        Returns ``"verified"`` or ``"legacy"`` (a ``_mmap_meta.json`` written
        before generations were recorded: only the layout and file size can
        be checked; it is accepted with a one-time warning).
        """
        where = mmap_path.parent / MMAP_META_FILENAME
        rebuild = "run IndicatorStore.build_mmap(overwrite=True) (or use backend='parquet')"
        if list(meta.get("indicators", [])) != list(self._stored_set.keys):
            raise DataError(
                f"{where}: mmap indicators do not match the store's indicator set "
                f"{self._stored_set.name!r}; {rebuild}"
            )
        try:
            shape = tuple(int(n) for n in meta["shape"])
        except (KeyError, TypeError, ValueError) as exc:
            raise DataError(f"{where}: invalid mmap shape record ({exc}); {rebuild}") from exc
        if str(meta.get("dtype", "float32")) != "float32":
            raise DataError(f"{where}: unsupported mmap dtype {meta.get('dtype')!r}; {rebuild}")
        cov = self._meta.get("coverage", {})
        layout_ok = (
            list(meta.get("models", [])) == sorted(cov.keys())
            and list(meta.get("regions", [])) == list(self._meta.get("regions", []))
            and len(shape) == 5
            and shape[0] == len(meta.get("models", []))
            and shape[1] == len(meta.get("scenarios", []))
            and shape[2] == int(meta.get("max_year", 0)) - int(meta.get("min_year", 0)) + 1
            and shape[3] == len(meta.get("regions", []))
            and shape[4] == len(meta.get("indicators", []))
        )
        if not layout_ok:
            raise DataError(
                f"{where}: mmap coordinates do not match the store metadata "
                f"(stale generation from another ingest); {rebuild}"
            )
        expected = int(np.prod(shape, dtype=np.int64)) * np.dtype(np.float32).itemsize
        actual = mmap_path.stat().st_size
        if actual != expected:
            raise DataError(
                f"{mmap_path}: {actual} bytes, expected {expected} for shape {shape} "
                f"(incomplete generation); {rebuild}"
            )
        if "mmap_schema" not in meta:
            key = str(mmap_path.resolve())
            if key not in _LEGACY_MMAP_WARNED:
                _LEGACY_MMAP_WARNED.add(key)
                logger.warning(
                    "%s: legacy mmap generation (no completion marker / source "
                    "digest); accepted after layout and size checks only. "
                    "build_mmap(overwrite=True) records a verifiable generation.",
                    where,
                )
            return "legacy"
        if meta.get("complete") is not True:
            raise DataError(f"{where}: mmap generation is not marked complete; {rebuild}")
        if int(meta.get("mmap_size_bytes", -1)) != actual:
            raise DataError(f"{where}: recorded mmap size != file size; {rebuild}")
        stamp = _partition_stamp(self._store_dir)
        recorded = [list(x) for x in meta.get("source_partitions", [])]
        if stamp != recorded:
            same_files = [x[:2] for x in stamp] == [x[:2] for x in recorded]
            if not same_files or (
                _partition_content_sha256(self._store_dir) != meta.get("source_content_sha256")
            ):
                raise DataError(
                    f"{where}: mmap generation {str(meta.get('generation'))[:12]} was built "
                    f"from different parquet partitions than the store now holds "
                    f"(stale); {rebuild}"
                )
            # same names, sizes and content; only mtimes moved (copied store)
        if full:
            from .._fileutil import file_sha256 as _file_sha256

            if _file_sha256(mmap_path) != meta.get("mmap_sha256"):
                raise DataError(f"{mmap_path}: content sha256 != recorded mmap_sha256; {rebuild}")
        return "verified"

    def verify_mmap(self, *, full: bool = False) -> str:
        """Check the store's mmap generation (see :meth:`build_mmap`).

        Raises :class:`DataError` if it is missing, incomplete, mis-sized or
        stale w.r.t. the parquet partitions. ``full=True`` also re-hashes the
        binary against the recorded ``mmap_sha256`` (reads the whole file).
        Returns ``"verified"`` or ``"legacy"``.
        """
        mmap_path = self._store_dir / MMAP_FILENAME
        meta_path = self._store_dir / MMAP_META_FILENAME
        if not mmap_path.is_file() or not meta_path.is_file():
            raise DataError(
                f"mmap store not found at {self._store_dir}; "
                "run IndicatorStore.build_mmap() first"
            )
        try:
            meta = json.loads(meta_path.read_text())
        except json.JSONDecodeError as exc:
            raise DataError(f"Corrupt {meta_path}: {exc}") from exc
        return self._check_mmap_generation(meta, mmap_path, full=full)

    def _get_mmap(self) -> tuple[np.memmap, dict]:
        mmap_path = self._store_dir / MMAP_FILENAME
        meta_path = self._store_dir / MMAP_META_FILENAME
        if not mmap_path.is_file() or not meta_path.is_file():
            raise DataError(
                f"mmap store not found at {self._store_dir}; "
                "run IndicatorStore.build_mmap() first"
            )
        b_st, m_st = mmap_path.stat(), meta_path.stat()
        stamp = (b_st.st_ino, b_st.st_size, b_st.st_mtime_ns, m_st.st_ino, m_st.st_mtime_ns)
        if (
            self._mmap_meta is None or self._mmap_array is None
            or getattr(self, "_mmap_stamp", None) != stamp
        ):
            self._mmap_meta = None
            self._mmap_array = None
            try:
                meta = json.loads(meta_path.read_text())
            except json.JSONDecodeError as exc:
                raise DataError(f"Corrupt {meta_path}: {exc}") from exc
            self._check_mmap_generation(meta, mmap_path)
            self._mmap_array = np.memmap(
                mmap_path, dtype=np.float32, mode="r", shape=tuple(meta["shape"])
            )
            self._mmap_meta = meta
            self._mmap_stamp = stamp
        return self._mmap_array, self._mmap_meta

    def lookup_mmap(self, keys: pd.DataFrame) -> pd.DataFrame:
        """Indicator rows for every region using the memory-mapped dense store."""
        required = {"model", "scenario", "year"}
        missing = required - set(keys.columns)
        if missing:
            raise DataError(f"lookup keys missing columns {sorted(missing)}")
        if len(keys) == 0:
            return _empty_lookup_frame(self.indicators)

        try:
            model_map = {
                m: resolve_model(str(m)).key for m in pd.unique(keys["model"])
            }
        except KeyError as exc:
            raise DataError(f"lookup keys: {exc.args[0]}") from None
        scenario_map: dict[object, str] = {}
        for s in pd.unique(keys["scenario"]):
            try:
                label = _resolve_scenario_label(s)
            except KeyError as exc:
                raise DataError(f"lookup keys: {exc.args[0]}") from None
            if label is None:
                raise DataError(
                    f"lookup keys: scenario {s!r} has no indicator data"
                )
            scenario_map[s] = label

        try:
            years_numeric = pd.to_numeric(keys["year"]).to_numpy()
        except (ValueError, TypeError) as exc:
            raise DataError(f"lookup keys: non-numeric 'year': {exc}") from exc
        if years_numeric.dtype.kind == "f":
            if not np.all(np.isfinite(years_numeric)) or np.any(
                years_numeric != np.floor(years_numeric)
            ):
                raise DataError("lookup keys: 'year' must be integral")
        years_int = years_numeric.astype(np.int32)

        triples = pd.DataFrame(
            {
                "model": keys["model"].map(model_map).astype(str).to_numpy(),
                "scenario": keys["scenario"].map(scenario_map).astype(str).to_numpy(),
                "year": years_int,
            }
        ).drop_duplicates(ignore_index=True)

        cube, meta = self._get_mmap()
        m_map = {m: i for i, m in enumerate(meta["models"])}
        s_map = {s: i for i, s in enumerate(meta["scenarios"])}
        min_y = int(meta["min_year"])
        max_y = int(meta["max_year"])
        regions = meta["regions"]
        indicators = meta["indicators"]
        n_regions = len(regions)
        n_indicators = len(indicators)

        feas = self.availability()
        valid_triples = []
        m_indices = []
        s_indices = []
        y_indices = []
        for row in triples.itertuples(index=False):
            m, s, y = row.model, row.scenario, int(row.year)
            if (
                m in m_map
                and s in s_map
                and min_y <= y <= max_y
                and feas.is_feasible(m, s, np.array([y]))[0]
            ):
                valid_triples.append((m, s, y))
                m_indices.append(m_map[m])
                s_indices.append(s_map[s])
                y_indices.append(y - min_y)

        n_found = len(valid_triples)
        if n_found < len(triples):
            logger.warning(
                "lookup: %d of %d requested (model, scenario, year) keys have "
                "no indicator rows; use availability() to pre-filter",
                len(triples) - n_found,
                len(triples),
            )

        if n_found == 0:
            return _empty_lookup_frame(self.indicators)

        sort_order = sorted(
            range(n_found),
            key=lambda idx: (valid_triples[idx][0], valid_triples[idx][1], valid_triples[idx][2]),
        )
        sorted_triples = [valid_triples[i] for i in sort_order]
        m_arr = np.array([m_indices[i] for i in sort_order], dtype=np.int32)
        s_arr = np.array([s_indices[i] for i in sort_order], dtype=np.int32)
        y_arr = np.array([y_indices[i] for i in sort_order], dtype=np.int32)

        slices = cube[m_arr, s_arr, y_arr, :, :]
        flat_vals = slices.reshape(-1, n_indicators)

        out_models = np.repeat([t[0] for t in sorted_triples], n_regions)
        out_scenarios = np.repeat([t[1] for t in sorted_triples], n_regions)
        out_years = np.repeat([t[2] for t in sorted_triples], n_regions).astype(np.int32)
        out_regions = np.tile(regions, n_found)

        out_dict: dict[str, object] = {
            "model": out_models,
            "scenario": out_scenarios,
            "year": out_years,
            "region": out_regions,
        }
        for idx, ind_name in enumerate(indicators):
            out_dict[ind_name] = flat_vals[:, idx]

        out_df = pd.DataFrame(out_dict)[list(_lookup_columns(indicators))]
        return self._finish_lookup(out_df)

    # -- dense array lookup (2026-11 fast path) ---------------------------------

    def dense_lookup_available(self) -> bool:
        """True when :meth:`lookup_dense` can serve this store (an mmap
        backend whose binary and metadata exist)."""
        if self._backend == "mmap":
            return (self._store_dir / MMAP_FILENAME).is_file() and (
                self._store_dir / MMAP_META_FILENAME
            ).is_file()
        if self._backend == MMAP_I16_BACKEND:
            return (self._store_dir / MMAP_I16_FILENAME).is_file() and (
                self._store_dir / MMAP_I16_META_FILENAME
            ).is_file()
        return False

    def _feasible_rows(
        self, models: np.ndarray, scenarios: np.ndarray, years: np.ndarray, meta: dict
    ) -> np.ndarray:
        """Vectorised :meth:`lookup_mmap` key filter: in the cube's coordinates
        and feasible under :meth:`availability` (one ``is_feasible`` call per
        distinct (model, scenario) pair)."""
        feas = self.availability()
        min_y, max_y = int(meta["min_year"]), int(meta["max_year"])
        mset, sset = set(meta["models"]), set(meta["scenarios"])
        ok = (years >= min_y) & (years <= max_y)
        pair = pd.MultiIndex.from_arrays([models, scenarios]) if len(models) else None
        if pair is None:
            return ok
        codes, uniq = pd.factorize(pair)
        for c, (m, s) in enumerate(uniq):
            sel = codes == c
            if m not in mset or s not in sset:
                ok[sel] = False
                continue
            ok[sel] &= feas.is_feasible(m, s, years[sel])
        return ok

    def lookup_dense(
        self, models, scenarios, years
    ) -> tuple[np.ndarray, np.ndarray]:
        """Array form of :meth:`lookup` for unique (model, scenario, year) keys.

        Returns ``(values, found)``: ``values`` (n_keys, n_regions,
        n_active_indicators) float32 in the order of :meth:`regions` and
        :attr:`indicators` (NaN for keys not found), ``found`` (n_keys,)
        bool. The values are exactly those of :meth:`lookup_mmap` (the same
        cube cells and the same load-time QC, done as array operations on
        the full stored indicator set: fill rows and bin-sum rows from the raw
        values -- the bin sums in the same float64 summation order --, then
        the zero-block fractions per key). ``mmap-i16``: the decoded int16
        cube (QC applied at build time). Keys must be unique.
        """
        n = len(models)
        try:
            m_key = {m: resolve_model(str(m)).key for m in set(models)}
        except KeyError as exc:
            raise DataError(f"lookup keys: {exc.args[0]}") from None
        s_label: dict = {}
        for s in set(scenarios):
            try:
                label = _resolve_scenario_label(s)
            except KeyError as exc:
                raise DataError(f"lookup keys: {exc.args[0]}") from None
            if label is None:
                raise DataError(f"lookup keys: scenario {s!r} has no indicator data")
            s_label[s] = label
        models = np.asarray([m_key[m] for m in models], dtype=object)
        scen = np.asarray([s_label[s] for s in scenarios], dtype=object)
        years = np.asarray(years, dtype=np.int64)
        i16 = self._backend == MMAP_I16_BACKEND
        cube, meta = self._get_mmap_i16() if i16 else self._get_mmap()
        act = [list(meta["indicators"]).index(k) for k in self.indicators]
        out = np.full((n, len(meta["regions"]), len(act)), np.nan, dtype=np.float32)
        found = self._feasible_rows(models, scen, years, meta) if n else np.zeros(0, bool)
        n_found = int(found.sum())
        if n_found < n:
            logger.warning(
                "lookup: %d of %d requested (model, scenario, year) keys have "
                "no indicator rows; use availability() to pre-filter",
                n - n_found, n,
            )
        if n_found == 0:
            return out, found
        m_map = {m: i for i, m in enumerate(meta["models"])}
        s_map = {s: i for i, s in enumerate(meta["scenarios"])}
        fi = np.flatnonzero(found)
        m_arr = np.fromiter((m_map[m] for m in models[fi]), dtype=np.int64, count=fi.size)
        s_arr = np.fromiter((s_map[s] for s in scen[fi]), dtype=np.int64, count=fi.size)
        y_arr = years[fi] - int(meta["min_year"])
        raw = np.asarray(cube[m_arr, s_arr, y_arr, :, :])
        if i16:
            out[fi] = self._decode_i16(raw[..., act], meta, act)
            return out, found
        raw = self._dense_qc(raw, years[fi])
        out[fi] = raw[..., act]
        return out, found

    def _dense_qc(self, raw: np.ndarray, years: np.ndarray) -> np.ndarray:
        """Load-time QC (:func:`_apply_load_qc`) of a (keys, regions, stored
        indicators) float32 block, in place; identical to the frame path."""
        iset = self._stored_set
        n, n_r, n_i = raw.shape
        flat = raw.reshape(n * n_r, n_i)
        bad = None
        if self.qc_fill_rows:
            sentinel = iset.fill_row_sentinel
            if sentinel is not None and sentinel in iset.keys:
                vals = flat.astype(np.float64)
                zero_or_nan = (vals == 0) | np.isnan(vals)
                bad = zero_or_nan.all(axis=1) & (vals[:, iset.keys.index(sentinel)] == 0)
            else:
                bad = np.zeros(n * n_r, dtype=bool)
        if self.qc_bin_sums:
            bs = np.zeros(n * n_r, dtype=bool)
            days = None
            for keys in iset.partitions().values():
                cols = [iset.keys.index(k) for k in keys]
                if days is None:
                    days = _days_in_year(np.repeat(years, n_r))
                # the frame path sums a (rows, k) float64 array that pandas
                # hands out as the transpose of a C-ordered (k, rows) block:
                # reproduce that memory layout so the summation order matches
                vals = np.ascontiguousarray(flat[:, cols].T, dtype=np.float64).T
                total = vals.sum(axis=1)
                bs |= np.isfinite(total) & (np.abs(total - days) > iset.days_tolerance)
            bad = bs if bad is None else (bad | bs)
        if self.qc_zero_blocks:
            thr = self.qc_zero_fraction
            for k in iset.zero_block_keys():
                if k not in iset.keys:
                    continue
                j = iset.keys.index(k)
                frac = (raw[:, :, j] == 0).astype(np.float64).mean(axis=1)
                hit = frac >= thr
                if hit.any():
                    raw[hit, :, j] = np.nan
        if bad is not None and bad.any():
            flat[bad, :] = np.nan
        return raw

    # -- int16 quantised backend (opt-in "mmap-i16") ------------------------------

    def _decode_i16(self, codes: np.ndarray, meta: dict, cols) -> np.ndarray:
        scale = np.asarray(meta["scale"], dtype=np.float64)[cols]
        offset = np.asarray(meta["offset"], dtype=np.float64)[cols]
        c = codes.astype(np.int64)
        vals = offset + scale * c.astype(np.float64)
        vals = np.where(c == I16_NAN_CODE, np.nan, vals)
        return vals.astype(np.float32)

    def i16_half_steps(self) -> np.ndarray:
        """Half the quantisation step per active indicator (the int16 bound)."""
        _, meta = self._get_mmap_i16()
        cols = [list(meta["indicators"]).index(k) for k in self.indicators]
        return np.asarray(meta["scale"], dtype=np.float64)[cols] / 2.0

    def _qc_record(self) -> dict:
        return {
            "qc_zero_blocks": self.qc_zero_blocks,
            "qc_fill_rows": self.qc_fill_rows,
            "qc_bin_sums": self.qc_bin_sums,
            "qc_zero_fraction": self.qc_zero_fraction,
        }

    def _source_mmap_record(self) -> dict:
        meta_path = self._store_dir / MMAP_META_FILENAME
        return {
            "mmap_meta_sha256": hashlib.sha256(meta_path.read_bytes()).hexdigest(),
            "mmap_size_bytes": int((self._store_dir / MMAP_FILENAME).stat().st_size),
        }

    def _get_mmap_i16(self) -> tuple[np.memmap, dict]:
        path = self._store_dir / MMAP_I16_FILENAME
        meta_path = self._store_dir / MMAP_I16_META_FILENAME
        rebuild = "run IndicatorStore.build_mmap_i16(overwrite=True) (or use backend='mmap')"
        if not path.is_file() or not meta_path.is_file():
            raise DataError(f"int16 cube not found at {self._store_dir}; {rebuild}")
        b_st, m_st = path.stat(), meta_path.stat()
        stamp = (b_st.st_ino, b_st.st_size, b_st.st_mtime_ns, m_st.st_ino, m_st.st_mtime_ns)
        cached = getattr(self, "_i16_cache", None)
        if cached is not None and cached[0] == stamp:
            return cached[1], cached[2]
        try:
            meta = json.loads(meta_path.read_text())
        except json.JSONDecodeError as exc:
            raise DataError(f"Corrupt {meta_path}: {exc}") from exc
        if meta.get("complete") is not True or meta.get("dtype") != "int16":
            raise DataError(f"{meta_path}: incomplete int16 generation; {rebuild}")
        if list(meta.get("indicators", [])) != list(self._stored_set.keys) or list(
            meta.get("regions", [])
        ) != list(self._meta.get("regions", [])):
            raise DataError(f"{meta_path}: int16 cube layout != store; {rebuild}")
        if meta.get("qc") != self._qc_record():
            raise DataError(
                f"{meta_path}: int16 cube was built with load-time QC {meta.get('qc')}, "
                f"this store handle uses {self._qc_record()} (the int16 cube stores "
                f"QC'd values); {rebuild} with the same QC settings"
            )
        if (self._store_dir / MMAP_META_FILENAME).is_file() and (
            meta.get("source_mmap") != self._source_mmap_record()
        ):
            raise DataError(
                f"{meta_path}: built from another float32 mmap generation (stale); {rebuild}"
            )
        shape = tuple(int(x) for x in meta["shape"])
        if path.stat().st_size != int(np.prod(shape)) * 2:
            raise DataError(f"{path}: size does not match shape {shape}; {rebuild}")
        arr = np.memmap(path, dtype="<i2", mode="r", shape=shape)
        self._i16_cache = (stamp, arr, meta)
        return arr, meta

    def build_mmap_i16(
        self, quant: Mapping[str, Mapping] | None = None, overwrite: bool = False
    ) -> Path:
        """Build the opt-in int16 quantised cube next to the float32 mmap.

        Opt-in lookup backend ``"mmap-i16"`` (``IndicatorStore.open(...,
        backend="mmap-i16")``): the same dense layout as the float32 cube,
        holding the load-time-QC'd values (this handle's QC settings,
        recorded in the metadata and required at open) encoded with the
        web explorer's int16 codec (:mod:`tyler.io.quantise`): per indicator
        ``value = offset + scale * code``, NaN = -32768, error <= scale/2.

        ``quant`` (``{indicator: {"scale", "offset", ...}}``, e.g. a
        previously exported codec) fixes the codec; by default it is
        computed with the codec's rule from this store's QC'd values over
        its coverage rows (sorted (model, scenario, year)) and the
        historical 1850-1900 interannual noise. Needs the float32 mmap
        (:meth:`build_mmap`). Build step::

            store = IndicatorStore.open(dir, "country")
            store.build_mmap()          # if absent
            store.build_mmap_i16()

        Peak memory ~ one indicator's (rows x regions) float64 column; the
        QC'd values are staged in a temporary file in the store directory.
        """
        from .quantise import NAN_CODE, encode, hist_sigma, quantisation

        path = self._store_dir / MMAP_I16_FILENAME
        meta_path = self._store_dir / MMAP_I16_META_FILENAME
        if path.is_file() and meta_path.is_file() and not overwrite:
            try:
                self._get_mmap_i16()
                return path
            except DataError as exc:
                logger.warning("%s; rebuilding the int16 cube", exc)
        cube, meta = self._get_mmap()
        shape = tuple(int(x) for x in meta["shape"])
        n_m, n_s, n_y, n_r, n_i = shape
        inds = list(meta["indicators"])
        min_y = int(meta["min_year"])
        s_map = {s: i for i, s in enumerate(meta["scenarios"])}
        blocks: list[tuple[int, int, np.ndarray]] = []  # (m_idx, s_idx, years)
        rows: list[tuple[str, str, int]] = []
        for m_idx, model in enumerate(meta["models"]):
            for ssp, entry in sorted(self._meta["coverage"].get(model, {}).items()):
                if ssp not in s_map:
                    continue
                yrs = _coverage_years(entry)
                yrs = yrs[(yrs >= min_y) & (yrs <= int(meta["max_year"]))]
                blocks.append((m_idx, s_map[ssp], yrs))
                rows.extend((model, ssp, int(y)) for y in yrs)
        order = sorted(range(len(rows)), key=lambda i: rows[i])
        n_rows = len(rows)
        gen = uuid.uuid4().hex[:12]
        stage = self._store_dir / f"_i16_stage.tmp-{gen}"
        tmp_bin = self._store_dir / f"{MMAP_I16_FILENAME}.tmp-{gen}"
        tmp_meta = self._store_dir / f"{MMAP_I16_META_FILENAME}.tmp-{gen}"
        try:
            staged = np.memmap(stage, dtype=np.float32, mode="w+", shape=(n_i, n_rows, n_r))
            r0 = 0
            for m_idx, s_idx, yrs in blocks:
                if yrs.size == 0:
                    continue
                block = np.asarray(cube[m_idx, s_idx, yrs - min_y, :, :])
                block = self._dense_qc(block, yrs)
                if np.isinf(block).any():
                    raise DataError(f"{self._store_dir}: infinite values cannot be quantised")
                staged[:, r0:r0 + yrs.size, :] = np.moveaxis(block, 2, 0)
                r0 += yrs.size
            staged.flush()
            perm = np.asarray(order, dtype=np.int64)
            sorted_rows = [rows[i] for i in order]
            records: dict[str, dict] = {}
            for j, k in enumerate(inds):
                if quant is not None:
                    records[k] = dict(quant[k])
                    continue
                col = np.asarray(staged[j])[perm]  # (rows, regions), codec row order
                sig = hist_sigma(sorted_rows, col[:, :, None], [k])[k]
                spec = self._stored_set[k]
                records[k] = quantisation(col, spec.lower, spec.upper, sig)
            out = np.memmap(tmp_bin, dtype="<i2", mode="w+", shape=shape)
            out[:] = NAN_CODE
            r0 = 0
            for m_idx, s_idx, yrs in blocks:
                if yrs.size == 0:
                    continue
                vals = np.asarray(staged[:, r0:r0 + yrs.size, :])  # (I, years, R)
                codes = np.stack(
                    [encode(vals[j], records[k]) for j, k in enumerate(inds)], axis=-1
                )
                out[m_idx, s_idx, yrs - min_y, :, :] = codes
                r0 += yrs.size
            out.flush()
            del out, staged
            _fsync_path(tmp_bin)
            i16_meta = {
                "format_version": _FORMAT_VERSION,
                "dtype": "int16",
                "codec": "value = offset + scale * code; code == -32768 -> NaN "
                         "(tyler.io.quantise)",
                "models": list(meta["models"]),
                "scenarios": list(meta["scenarios"]),
                "min_year": int(meta["min_year"]),
                "max_year": int(meta["max_year"]),
                "regions": list(meta["regions"]),
                "indicators": inds,
                "shape": list(shape),
                "scale": [float(records[k]["scale"]) for k in inds],
                "offset": [float(records[k]["offset"]) for k in inds],
                "quantisation": {k: {kk: vv for kk, vv in records[k].items()} for k in inds},
                "quant_source": "given" if quant is not None else "computed (tyler.io.quantise rule)",
                "qc": self._qc_record(),
                "source_mmap": self._source_mmap_record(),
                "created_at": _utc_now(),
                "complete": True,
            }
            _atomic_write_text(tmp_meta, json.dumps(i16_meta, indent=1, default=float))
            if meta_path.exists():
                meta_path.unlink()
            os.replace(tmp_bin, path)
            os.replace(tmp_meta, meta_path)
        finally:
            for tmp in (stage, tmp_bin, tmp_meta):
                if tmp.exists():
                    tmp.unlink()
        self._i16_cache = None
        return path

    def _frame_from_dense(self, keys: pd.DataFrame) -> pd.DataFrame:
        """:meth:`lookup` frame built from :meth:`lookup_dense` (``mmap-i16``)."""
        required = {"model", "scenario", "year"}
        missing = required - set(keys.columns)
        if missing:
            raise DataError(f"lookup keys missing columns {sorted(missing)}")
        if len(keys) == 0:
            return _empty_lookup_frame(self.indicators)
        try:
            models = [resolve_model(str(m)).key for m in keys["model"]]
            labels = []
            for s in keys["scenario"]:
                lab = _resolve_scenario_label(s)
                if lab is None:
                    raise DataError(f"lookup keys: scenario {s!r} has no indicator data")
                labels.append(lab)
        except KeyError as exc:
            raise DataError(f"lookup keys: {exc.args[0]}") from None
        years = pd.to_numeric(keys["year"]).to_numpy()
        if years.dtype.kind == "f" and (
            not np.all(np.isfinite(years)) or np.any(years != np.floor(years))
        ):
            raise DataError("lookup keys: 'year' must be integral")
        trip = pd.DataFrame(
            {"model": models, "scenario": labels, "year": years.astype(np.int32)}
        ).drop_duplicates(ignore_index=True).sort_values(
            ["model", "scenario", "year"], ignore_index=True
        )
        vals, found = self.lookup_dense(
            trip["model"].to_numpy(), trip["scenario"].to_numpy(),
            trip["year"].to_numpy(np.int64),
        )
        trip = trip[found].reset_index(drop=True)
        vals = vals[found]
        if len(trip) == 0:
            return _empty_lookup_frame(self.indicators)
        regions = self.regions()
        n_r = len(regions)
        out: dict[str, object] = {
            "model": np.repeat(trip["model"].to_numpy(dtype=str), n_r),
            "scenario": np.repeat(trip["scenario"].to_numpy(dtype=str), n_r),
            "year": np.repeat(trip["year"].to_numpy(np.int32), n_r),
            "region": np.tile(np.asarray(regions), len(trip)),
        }
        flat = vals.reshape(-1, vals.shape[-1])
        for j, k in enumerate(self.indicators):
            out[k] = flat[:, j]
        return pd.DataFrame(out)[list(_lookup_columns(self.indicators))]

    def exact_lookup(self, keys: pd.DataFrame) -> pd.DataFrame:
        """:meth:`lookup` on the exact (float32 / parquet) data, also for an
        ``mmap-i16`` handle (model-relative reference means stay exact)."""
        if self._backend == MMAP_I16_BACKEND:
            return self._lookup_backend(keys, "mmap")
        return self.lookup(keys)

    def _finish_lookup(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Load-time QC on the full stored rows, then the active columns."""
        frame = _apply_load_qc(
            frame, zero_blocks=self.qc_zero_blocks, threshold=self.qc_zero_fraction,
            fill_rows=self.qc_fill_rows, indicator_set=self._stored_set,
            bin_sums=self.qc_bin_sums,
        )
        cols = list(_lookup_columns(self.indicators))
        if list(frame.columns) != cols:
            frame = frame[cols]
        return frame

    def lookup(self, keys: pd.DataFrame) -> pd.DataFrame:
        """Indicator rows for every region, for each unique key.

        ``keys`` needs columns ``model``, ``scenario``, ``year``; models
        accept canonical keys or GTS stems, scenarios accept canonical
        names or GDL labels. Duplicate keys are collapsed. Returns columns
        ``model, scenario, year, region, *self.indicators`` (scenario as GDL
        label) sorted by key then region; only the requested model
        partitions are read (pyarrow filters). Keys without indicator
        rows are absent from the result (a warning is logged) - use
        :meth:`availability` to pre-filter.
        """
        return self._lookup_backend(keys, self._backend)

    def _lookup_backend(self, keys: pd.DataFrame, backend: str) -> pd.DataFrame:
        if backend == MMAP_I16_BACKEND:
            if self.dense_lookup_available():
                return self._frame_from_dense(keys)
            logger.warning(
                "mmap-i16 backend requested but %s not found in %s; "
                "falling back to the float32 mmap / parquet lookup",
                MMAP_I16_FILENAME, self._store_dir,
            )
            backend = "mmap"
        if backend == "mmap":
            mmap_path = self._store_dir / MMAP_FILENAME
            meta_path = self._store_dir / MMAP_META_FILENAME
            if mmap_path.is_file() and meta_path.is_file():
                return self.lookup_mmap(keys)
            logger.warning(
                "mmap backend requested but %s not found in %s; "
                "falling back to parquet lookup",
                MMAP_FILENAME,
                self._store_dir,
            )
        required = {"model", "scenario", "year"}
        missing = required - set(keys.columns)
        if missing:
            raise DataError(f"lookup keys missing columns {sorted(missing)}")
        if len(keys) == 0:
            return _empty_lookup_frame(self.indicators)

        try:
            model_map = {
                m: resolve_model(str(m)).key for m in pd.unique(keys["model"])
            }
        except KeyError as exc:
            raise DataError(f"lookup keys: {exc.args[0]}") from None
        scenario_map: dict[object, str] = {}
        for s in pd.unique(keys["scenario"]):
            try:
                label = _resolve_scenario_label(s)
            except KeyError as exc:
                raise DataError(f"lookup keys: {exc.args[0]}") from None
            if label is None:
                raise DataError(
                    f"lookup keys: scenario {s!r} has no indicator data"
                )
            scenario_map[s] = label

        try:
            years_numeric = pd.to_numeric(keys["year"]).to_numpy()
        except (ValueError, TypeError) as exc:
            raise DataError(f"lookup keys: non-numeric 'year': {exc}") from exc
        if years_numeric.dtype.kind == "f":
            if not np.all(np.isfinite(years_numeric)) or np.any(
                years_numeric != np.floor(years_numeric)
            ):
                raise DataError("lookup keys: 'year' must be integral")
        years_int = years_numeric.astype(np.int32)

        triples = pd.DataFrame(
            {
                "model": keys["model"].map(model_map).astype(str).to_numpy(),
                "scenario": keys["scenario"].map(scenario_map).astype(str).to_numpy(),
                "year": years_int,
            }
        ).drop_duplicates(ignore_index=True)

        filt = (
            pa_ds.field("model").isin(sorted(set(triples["model"])))
            & pa_ds.field("ssp").isin(sorted(set(triples["scenario"])))
            & pa_ds.field("year").isin(sorted(set(triples["year"].tolist())))
        )
        table = self._dataset().to_table(filter=filt)
        store_df = table.to_pandas().rename(columns={"ssp": "scenario"})
        store_df["model"] = store_df["model"].astype(str)
        store_df["scenario"] = store_df["scenario"].astype(str)
        store_df["year"] = store_df["year"].astype(np.int32)

        merged = triples.merge(
            store_df, on=["model", "scenario", "year"], how="inner"
        )
        n_found = len(
            merged[["model", "scenario", "year"]].drop_duplicates()
        )
        if n_found < len(triples):
            logger.warning(
                "lookup: %d of %d requested (model, scenario, year) keys have "
                "no indicator rows; use availability() to pre-filter",
                len(triples) - n_found,
                len(triples),
            )
        merged = merged.sort_values(
            ["model", "scenario", "year", "region"], ignore_index=True
        )
        out = merged[list(_lookup_columns(self._stored_set.keys))]
        return self._finish_lookup(out)

    # -- derivation ----------------------------------------------------------

    def derive_country_mean(
        self,
        cache_dir: Path | str,
        country_weighting: Literal["unweighted", "population"] = "unweighted",
        exclude_all_zero_tm: bool = True,
    ) -> "IndicatorStore":
        """Build a ``country_mean`` store from this gdlcode store.

        Regions become iso3 codes (first three characters of the gdlcode,
        uppercased); indicators are means over each country's gdlcodes (NaN
        cells skipped). ``country_weighting="unweighted"`` (default) is a
        plain region mean; ``"population"`` needs per-region weights in the
        store metadata (``meta["population_weights"]``: gdlcode -> weight)
        and otherwise raises :class:`DataError` - the GDL indicator exports
        carry no population column. Written with the same layout under
        ``cache_dir/country_mean/``; the metadata records the derivation.

        QC (with this store's ``qc_zero_blocks``): zero-filled blocks are
        masked to NaN before averaging, and (``exclude_all_zero_tm=True``)
        regions whose TM is 0 in every row (dead GDL units, ~3 % of regions)
        are excluded from the mean. A country whose regions are all excluded
        is dropped from the derived store (logged).
        """
        if country_weighting not in ("unweighted", "population"):
            raise ConfigurationError(
                "country_weighting must be 'unweighted' or 'population', "
                f"got {country_weighting!r}"
            )
        weights: dict[str, float] | None = None
        if country_weighting == "population":
            weights = self._meta.get("population_weights")
            if not weights:
                raise DataError(
                    "country_weighting='population' requires per-region "
                    "population weights (meta['population_weights']), which "
                    "this store does not carry (GDL indicator CSVs have no "
                    "population column); use 'unweighted'"
                )
        dead_regions: set[str] = (
            set(self.all_zero_tm_regions())
            if (exclude_all_zero_tm and self.qc_zero_blocks)
            else set()
        )
        if self.region_level != "gdlcode":
            raise DataError(
                "country_mean can only be derived from a 'gdlcode' store, "
                f"not {self.region_level!r}"
            )
        cache_dir = Path(cache_dir)
        out_dir = cache_dir / "country_mean"
        if out_dir.exists():
            logger.info("Overwriting existing indicator store at %s", out_dir)
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True)

        coverage: dict[tuple[str, str], set[int]] = {}
        regions: set[str] = set()
        aggregation: dict[str, str] = {}
        n_rows = 0
        stored_keys = self._stored_set.keys
        out_schema = _store_schema(stored_keys)
        for part_dir in sorted(self._store_dir.glob("model=*")):
            model_key = part_dir.name.split("=", 1)[1]
            df = pa_ds.dataset(part_dir, format="parquet").to_table().to_pandas()
            if self.qc_zero_blocks or self.qc_fill_rows or self.qc_bin_sums:
                tmp = df.rename(columns={"ssp": "scenario"})
                tmp["model"] = model_key
                tmp = _apply_load_qc(
                    tmp, zero_blocks=self.qc_zero_blocks,
                    threshold=self.qc_zero_fraction, fill_rows=self.qc_fill_rows,
                    indicator_set=self._stored_set, bin_sums=self.qc_bin_sums,
                )
                df = tmp.rename(columns={"scenario": "ssp"}).drop(columns="model")
                df["ssp"] = df["ssp"].astype(str)
            if dead_regions:
                keep = ~df["region"].astype(str).isin(dead_regions)
                n_dropped = int((~keep).sum())
                df = df[keep].copy()
                logger.info(
                    "country_mean: %s: excluded %d rows of all-zero-TM regions",
                    model_key, n_dropped,
                )
            raw_region = df["region"].astype(str)
            # The GDL export gives a country EITHER a single national-total row
            # (`XXXt`) OR a set of subnational rows (`XXXr###`) -- never both.
            # Truncating to three characters and averaging therefore yields two
            # DIFFERENT quantities in one column: a true national value for the
            # `XXXt` countries, and an unweighted (NOT population-weighted)
            # mean over subnational units for the rest. Record which, per
            # country, so downstream can tell them apart instead of pooling
            # them silently.
            is_total = raw_region.str[3:].str.lower().str.startswith("t")
            df["region"] = raw_region.str[:3].str.upper()
            for country, kind in (
                df.assign(_total=is_total)
                .groupby("region", observed=True)["_total"]
                .any()
                .items()
            ):
                aggregation[str(country)] = (
                    "national_total" if bool(kind) else "unweighted_subnational_mean"
                )
            if weights is None:
                agg = df.groupby(
                    ["region", "ssp", "year"], observed=True, as_index=False
                )[list(stored_keys)].mean()
            else:
                w = raw_region.loc[df.index].map(weights).astype(float)
                if w.isna().any():
                    raise DataError(
                        "population_weights missing for regions e.g. "
                        f"{sorted(set(raw_region.loc[df.index][w.isna()]))[:5]}"
                    )
                parts_ = []
                for ind in stored_keys:
                    ok = df[ind].notna()
                    num = (df[ind].where(ok, 0.0) * w).groupby(
                        [df["region"], df["ssp"], df["year"]], observed=True
                    ).sum()
                    den = w.where(ok, 0.0).groupby(
                        [df["region"], df["ssp"], df["year"]], observed=True
                    ).sum()
                    parts_.append((num / den.where(den > 0)).rename(ind))
                agg = pd.concat(parts_, axis=1).reset_index()
            out_part = out_dir / f"model={model_key}"
            out_part.mkdir()
            pq.write_table(
                pa.Table.from_pandas(
                    agg, schema=out_schema, preserve_index=False
                ),
                out_part / "part-0.parquet",
                compression="zstd",
            )
            n_rows += len(agg)
            regions.update(map(str, agg["region"].unique()))
            for s, years in (
                agg.groupby("ssp", observed=True)["year"].unique().items()
            ):
                coverage.setdefault((model_key, str(s)), set()).update(
                    int(y) for y in years
                )
            logger.info("country_mean: aggregated %s (%d rows)", model_key, len(agg))

        by_kind: dict[str, int] = {}
        for kind in aggregation.values():
            by_kind[kind] = by_kind.get(kind, 0) + 1
        if len(by_kind) > 1:
            logger.warning(
                "country_mean mixes aggregation semantics: %s. The "
                "'unweighted_subnational_mean' countries are NOT "
                "population-weighted national values and are not comparable "
                "with the 'national_total' ones; see "
                "meta['country_mean_aggregation'].",
                ", ".join(f"{v} {k}" for k, v in sorted(by_kind.items())),
            )

        meta = {
            "format_version": _FORMAT_VERSION,
            "region_level": "country_mean",
            "indicator_set": self._stored_set.to_meta(),
            "source": dict(self._meta["source"]),
            "n_rows": int(n_rows),
            "n_regions": len(regions),
            "regions": sorted(regions),
            # region -> "national_total" | "unweighted_subnational_mean"
            "country_mean_aggregation": dict(sorted(aggregation.items())),
            "coverage": _coverage_to_meta(coverage),
            "excel_truncation_suspected": bool(
                self._meta.get("excel_truncation_suspected", False)
            ),
            "ingested_at": _utc_now(),
            **({"provenance": self._meta["provenance"]} if "provenance" in self._meta else {}),
            "derived_from": {
                "region_level": "gdlcode",
                "store_dir": str(self._store_dir.resolve()),
                "n_source_rows": int(self._meta["n_rows"]),
                "derivation": (
                    f"{country_weighting} mean of gdlcode rows per iso3 "
                    "(= gdlcode[:3].upper())"
                ),
                "country_weighting": country_weighting,
                "excluded_all_zero_tm_regions": sorted(dead_regions),
                "qc_zero_blocks": self.qc_zero_blocks,
                "qc_zero_fraction": self.qc_zero_fraction,
                "qc_fill_rows": self.qc_fill_rows,
                "qc_bin_sums": self.qc_bin_sums,
            },
        }
        (out_dir / META_FILENAME).write_text(json.dumps(meta, indent=2))
        logger.info(
            "Derived country_mean store: %d rows, %d countries -> %s",
            n_rows,
            len(regions),
            out_dir,
        )
        return type(self).open(
            cache_dir, "country_mean", backend=self._backend,
            qc_zero_blocks=self.qc_zero_blocks,
            qc_zero_fraction=self.qc_zero_fraction,
            qc_fill_rows=self.qc_fill_rows,
            qc_bin_sums=self.qc_bin_sums,
            indicators=None if self._active_set is self._stored_set else self.indicators,
            # the derived store inherits this store's provenance; the caller already holds this (allowed) store
            allow_unconfirmed_indicators="provenance" in self._meta,
        )

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"IndicatorStore(region_level={self.region_level!r}, "
            f"n_rows={self._meta.get('n_rows')}, dir={str(self._store_dir)!r})"
        )


def _to_store_table(
    sub: pd.DataFrame, region_col: str, indicators=None, schema: pa.Schema | None = None
) -> pa.Table:
    """One ingest chunk group (single model) -> arrow table in store schema."""
    indicators = LEGACY_GDL9.keys if indicators is None else tuple(indicators)
    schema = _store_schema(indicators) if schema is None else schema
    frame = pd.DataFrame(
        {
            "region": sub[region_col].astype(str),
            "ssp": sub["ssp"].astype(str),
            "year": sub["year"],
        }
    )
    for name in indicators:
        frame[name] = sub[name]
    return pa.Table.from_pandas(frame, schema=schema, preserve_index=False)


def _empty_lookup_frame(indicators=None) -> pd.DataFrame:
    data: dict[str, pd.Series] = {
        "model": pd.Series(dtype=str),
        "scenario": pd.Series(dtype=str),
        "year": pd.Series(dtype=np.int32),
        "region": pd.Series(dtype=str),
    }
    for name in (LEGACY_GDL9.keys if indicators is None else indicators):
        data[name] = pd.Series(dtype=np.float32)
    return pd.DataFrame(data)
