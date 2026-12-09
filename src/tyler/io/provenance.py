"""Provenance metadata for pipeline-produced indicators and the hard mixing guard.

The GDL projections CSV is the reference donor source. Indicators computed by a separate gridded pipeline are
only *hypotheses* about the CSV definitions for some indicators, so they
must never silently be combined with the CSV donors. Everything pipeline-written carries
``{"source": "tyler.data", "pipeline_version": ..., "indicator_status": {IND: status}, "indicators_present": [...]}``;
only status ``"direct"`` (TM, WD) may be mixed. The guard FAILS CLOSED: any provenance that is present but empty,
partial (no version, no status map) or silent about an indicator counts as unconfirmed for that indicator.
Anything unconfirmed raises :class:`~tyler.errors.ConfigurationError` unless the caller passes
``allow_unconfirmed_indicators=True``. Source data (the original GDL CSVs) has NO pipeline provenance (``None``) and is
unaffected; CSV exports of pipeline output carry a ``<file>.provenance.json`` sidecar that ``tyler ingest`` honours. :meth:`tyler.io.gdl.IndicatorStore.open` applies the same check to
stores whose ``_meta.json`` carries a ``provenance`` entry (CSV-ingested stores have none).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Mapping

from ..errors import ConfigurationError
from .._fileutil import atomic_write

__all__ = ["SOURCE", "PIPELINE_VERSION", "CONFIRMED", "MARKER_COLUMN", "sidecar_path", "write_csv", "guard_csv_ingest", "make_provenance", "unconfirmed", "check_mixable", "assert_mixable",
           "write_parquet", "read_provenance", "read_parquet_checked"]

SOURCE = "tyler.data"
PIPELINE_VERSION = "tyler.data/1.2-ws3"
CONFIRMED = frozenset({"confirmed"})
_KEY = b"tyler_provenance"


def make_provenance(statuses: Mapping[str, str], **extra) -> dict:
    return {"source": SOURCE, "pipeline_version": PIPELINE_VERSION, "indicator_status": dict(statuses),
            "indicators_present": sorted(statuses), **extra}


def unconfirmed(prov: Mapping | None, used: Iterable[str] | None = None) -> list[str]:
    """Indicators of ``used`` whose status is not confirmed. ``None`` (source CSV data) -> []; present-but-incomplete
    provenance (empty, no version, no status map, indicator not in the map) -> unconfirmed (fail closed)."""
    if prov is None:
        return []
    st = prov.get("indicator_status") if isinstance(prov, Mapping) else None
    complete = isinstance(st, Mapping) and bool(prov.get("pipeline_version")) and prov.get("source") == SOURCE
    if used is not None:
        names = list(used)
    elif isinstance(prov, Mapping) and prov.get("indicators_present"):
        names = list(prov["indicators_present"])
    elif isinstance(st, Mapping) and st:
        names = list(st)
    else:
        names = ["*"]  # nothing declared: cannot be vouched for
    if not complete:
        return sorted(set(names))
    return sorted(n for n in names if st.get(n, "unknown") not in CONFIRMED)


def check_mixable(prov: Mapping | None, used: Iterable[str] | None = None, *, allow_unconfirmed_indicators: bool = False,
                  what: str = "dataset") -> None:
    bad = unconfirmed(prov, used)
    if bad and not allow_unconfirmed_indicators:
        raise ConfigurationError(
            f"refusing to use {what}: pipeline indicators {bad} are not confirmed definitions "
            "or carry incomplete provenance, and must not be mixed with GDL-CSV donors. Use only "
            "indicators with status 'confirmed', or pass allow_unconfirmed_indicators=True (tyler ingest: --allow-unconfirmed-indicators) explicitly.")


def assert_mixable(provenances: Iterable[Mapping | None], *, allow_unconfirmed_indicators: bool = False) -> None:
    """Refuse a donor set in which any member is pipeline data with unconfirmed/incomplete indicators."""
    for p in provenances:
        check_mixable(p, allow_unconfirmed_indicators=allow_unconfirmed_indicators, what="a pipeline dataset in a mixed donor set")


def sidecar_path(csv: Path) -> Path:
    csv = Path(csv)
    return csv.with_name(csv.name + ".provenance.json")


MARKER_COLUMN = "tyler_pipeline"


def _marker(prov: Mapping) -> str:
    import hashlib
    return f"{PIPELINE_VERSION}:{hashlib.sha256(json.dumps(dict(prov), sort_keys=True).encode()).hexdigest()[:16]}"


def write_csv(df, dst: Path, prov: Mapping) -> Path:
    """Write ``df`` as CSV with an IN-FILE marker column ``tyler_pipeline`` (``<version>:<hash of the provenance>``) plus the
    ``.provenance.json`` sidecar (both atomic; sidecar first). The marker survives copying the CSV without its sidecar, so the
    file is still recognised as pipeline output (and then refused, the provenance being unverifiable); a sidecar whose content
    does not match the marker is refused too. The extra column is ignored by ``tyler ingest``'s schema check."""
    atomic_write(sidecar_path(dst), lambda tmp: Path(tmp).write_text(json.dumps(dict(prov), indent=2)))
    out = df.copy()
    out[MARKER_COLUMN] = _marker(prov)
    return atomic_write(dst, lambda tmp: out.to_csv(tmp, index=False))


def _csv_header(csv: Path) -> list[str]:
    with open(csv, newline="") as fh:
        line = fh.readline().strip().replace('""', '"')
    return [c.strip().strip('"') for c in line.split(",")]


def guard_csv_ingest(csv: Path, *, allow_unconfirmed_indicators: bool = False,
                     indicators: Iterable[str] | None = None) -> dict | None:
    """Provenance of a CSV about to be ingested; ``None`` only for genuine source data (no marker column, no sidecar).

    Pipeline origin is detected from the FILE (marker column) as well as the sidecar. Marker without a matching sidecar, an
    unreadable or mismatching sidecar, or incomplete provenance fail closed. The check covers the indicators actually PRESENT
    (columns with at least one non-NaN value), not just those the sidecar lists. Returns the provenance to store in the
    store meta, with ``indicators_present`` set from the actual data. ``indicators``: the store's indicator keys
    (default: the legacy GDL nine, the schema of the pipeline's CSV export)."""
    from ..indicator_sets import LEGACY_GDL9
    INDICATORS = tuple(indicators) if indicators is not None else LEGACY_GDL9.keys
    csv = Path(csv)
    side = sidecar_path(csv)
    header = _csv_header(csv)
    marked = MARKER_COLUMN in header
    if not marked and not side.is_file():
        return None
    prov: dict = {}
    if side.is_file():
        try:
            loaded = json.loads(side.read_text())
            prov = loaded if isinstance(loaded, dict) else {}
        except json.JSONDecodeError:
            prov = {}
    if marked:
        import pandas as pd
        first = pd.read_csv(csv, usecols=[MARKER_COLUMN], nrows=1, dtype=str)[MARKER_COLUMN].iloc[0]
        if not prov or _marker(prov) != first:
            prov = {}  # sidecar missing or not the one written with this file: provenance unverifiable
    import pandas as pd
    cols = [c for c in INDICATORS if c in header]
    data = pd.read_csv(csv, usecols=cols) if cols else pd.DataFrame()
    present = [c for c in cols if data[c].notna().any()]
    if not prov and not allow_unconfirmed_indicators:
        raise ConfigurationError(f"pipeline CSV {csv}: provenance missing or not matching the in-file marker; refusing "
                                 "(pass --allow-unconfirmed-indicators to override)")
    check_mixable(prov, present, allow_unconfirmed_indicators=allow_unconfirmed_indicators, what=f"pipeline CSV {csv}")
    return {**prov, "indicators_present": present}


def write_parquet(df, dst: Path, prov: Mapping) -> Path:
    import pyarrow as pa
    import pyarrow.parquet as pq

    def _w(tmp):
        table = pa.Table.from_pandas(df, preserve_index=False)
        pq.write_table(table.replace_schema_metadata({**(table.schema.metadata or {}), _KEY: json.dumps(prov).encode()}), tmp)
    return atomic_write(dst, _w)


def read_provenance(path: Path) -> dict | None:
    import pyarrow.parquet as pq
    md = pq.read_schema(path).metadata or {}
    return json.loads(md[_KEY]) if _KEY in md else None


def read_parquet_checked(path: Path, indicators: Iterable[str] | None = None, *, allow_unconfirmed_indicators: bool = False):
    """Read a pipeline aggregate parquet, applying the mixing guard to the requested indicator columns."""
    import pandas as pd
    prov = read_provenance(path)
    if prov is None:
        raise ConfigurationError(f"{path} has no tyler.data provenance metadata; refusing to treat it as a pipeline file")
    check_mixable(prov, indicators, allow_unconfirmed_indicators=allow_unconfirmed_indicators, what=str(path))
    return pd.read_parquet(path)
