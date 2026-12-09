"""Where TYLER looks for its data.

Resolution order for every location: an explicit argument, then an
environment variable, then the TYLER data directory
(``$TYLER_DATA_DIR``, default ``~/.cache/tyler``), whose layout is the one
``tyler fetch-data`` writes::

    <data dir>/gmt/GTS_<MODEL>_1850_2300.txt      GMT library (one file per climate model)
    <data dir>/stores/area/country/...            area-weighted indicator store
    <data dir>/stores/popstatic/country/...       static-2015-population-weighted store
    <data dir>/raw/*.csv                          raw country indicator tables

A small sample (two climate models, a few countries and indicators) ships
inside the package; :func:`sample_gmt_dir` and :func:`sample_store_dir`
point at it so examples and tests run offline.
"""

from __future__ import annotations

import os
from pathlib import Path

__all__ = [
    "data_dir", "gmt_dir", "store_dir", "raw_dir", "sample_dir", "sample_gmt_dir", "sample_store_dir",
    "WEIGHTS",
]

ENV_DATA_DIR = "TYLER_DATA_DIR"
ENV_GMT_DIR = "TYLER_GMT_DIR"
ENV_STORE_DIR = "TYLER_STORE_DIR"
WEIGHTS = ("area", "popstatic")

#: Working-directory layout used by a source checkout that keeps the GMT
#: library under ``./data`` (checked before the data directory).
_WORKSPACE_GMT_DIR = Path("data") / "projections_temperatures_isimip3b"


def data_dir(explicit: Path | str | None = None) -> Path:
    """Root of the downloaded TYLER data (``$TYLER_DATA_DIR`` or ``~/.cache/tyler``)."""
    if explicit is not None:
        return Path(explicit).expanduser()
    env = os.environ.get(ENV_DATA_DIR)
    if env:
        return Path(env).expanduser()
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".cache"
    return base / "tyler"


def gmt_dir(explicit: Path | str | None = None) -> Path:
    """Directory holding the ``GTS_*.txt`` GMT library."""
    if explicit is not None:
        return Path(explicit).expanduser()
    env = os.environ.get(ENV_GMT_DIR)
    if env:
        return Path(env).expanduser()
    if _WORKSPACE_GMT_DIR.is_dir():
        return _WORKSPACE_GMT_DIR
    return data_dir() / "gmt"


def store_dir(weight: str = "area", explicit: Path | str | None = None) -> Path:
    """Cache directory of an indicator store (the parent of its ``country/`` level)."""
    if explicit is not None:
        return Path(explicit).expanduser()
    env = os.environ.get(ENV_STORE_DIR)
    if env:
        return Path(env).expanduser()
    if weight not in WEIGHTS:
        raise ValueError(f"weight must be one of {WEIGHTS}, got {weight!r}")
    return data_dir() / "stores" / weight


def raw_dir() -> Path:
    """Directory of the raw country indicator CSVs."""
    return data_dir() / "raw"


def sample_dir() -> Path:
    """The sample data shipped inside the package."""
    return Path(__file__).resolve().parent / "sample_data"


def sample_gmt_dir() -> Path:
    """GMT library of the bundled sample."""
    return sample_dir() / "gmt"


def sample_store_dir() -> Path:
    """Indicator store of the bundled sample (open with region level ``country``)."""
    return sample_dir() / "store"
