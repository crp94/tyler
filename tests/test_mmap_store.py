"""Tests for Option 5: Memory-mapped dense indicator store (np.memmap)."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tyler.config import EmulatorConfig
from tyler.emulator import EmulationResult
from tyler.errors import ConfigurationError
from tyler.io.gdl import MMAP_FILENAME, MMAP_META_FILENAME, IndicatorStore
from tyler.naming import INDICATORS
from tyler.projections import project_indicators

FIXTURES = Path(__file__).resolve().parent / "fixtures"
GDL_FIXTURE = FIXTURES / "gdl_tiny_gdlcode.csv"


@pytest.fixture(scope="module")
def gdl_store_dirs(tmp_path_factory):
    cache = tmp_path_factory.mktemp("gdl_mmap_cache")
    store = IndicatorStore.ingest(GDL_FIXTURE, cache, "gdlcode")
    store.build_mmap()
    return cache


def test_build_mmap_creates_files(gdl_store_dirs):
    store_dir = gdl_store_dirs / "gdlcode"
    assert (store_dir / MMAP_FILENAME).is_file()
    assert (store_dir / MMAP_META_FILENAME).is_file()
    assert (store_dir / MMAP_FILENAME).stat().st_size > 0


def test_mmap_lookup_bitwise_parity_with_parquet(gdl_store_dirs):
    store_parquet = IndicatorStore.open(gdl_store_dirs, "gdlcode", backend="parquet")
    store_mmap = IndicatorStore.open(gdl_store_dirs, "gdlcode", backend="mmap")

    assert store_parquet.backend == "parquet"
    assert store_mmap.backend == "mmap"

    # Multi-model, multi-scenario, multi-year query
    keys = pd.DataFrame(
        {
            "model": ["CAN_ESM5", "CanESM5", "UK_ESM1", "CAN_ESM5"],
            "scenario": ["historical", "hist", "ssp126", "ssp534"],
            "year": [1951, 1951, 2020, 2044],
        }
    )

    out_p = store_parquet.lookup(keys)
    out_m = store_mmap.lookup(keys)

    pd.testing.assert_frame_equal(out_p, out_m)


def test_mmap_lookup_preserves_nan_cells(gdl_store_dirs):
    store_parquet = IndicatorStore.open(gdl_store_dirs, "gdlcode", backend="parquet")
    store_mmap = IndicatorStore.open(gdl_store_dirs, "gdlcode", backend="mmap")

    keys = pd.DataFrame(
        {"model": ["CAN_ESM5"], "scenario": ["hist"], "year": [1950]}
    )

    out_p = store_parquet.lookup(keys)
    out_m = store_mmap.lookup(keys)

    pd.testing.assert_frame_equal(out_p, out_m)
    # Check that NaN cell is present in both
    row_m = out_m[out_m["region"] == "AFGr101"]
    assert np.isnan(row_m["SPEI"].iloc[0])


def test_mmap_lookup_empty_keys(gdl_store_dirs):
    store_mmap = IndicatorStore.open(gdl_store_dirs, "gdlcode", backend="mmap")
    out = store_mmap.lookup(pd.DataFrame({"model": [], "scenario": [], "year": []}))
    assert len(out) == 0
    assert list(out.columns) == ["model", "scenario", "year", "region", *INDICATORS]


def test_mmap_lookup_infeasible_keys_warn_and_absent(gdl_store_dirs, caplog):
    store_mmap = IndicatorStore.open(gdl_store_dirs, "gdlcode", backend="mmap")
    keys = pd.DataFrame(
        {"model": ["UK_ESM1"], "scenario": ["ssp534"], "year": [2040]}
    )
    with caplog.at_level(logging.WARNING, logger="tyler.io.gdl"):
        out = store_mmap.lookup(keys)
    assert len(out) == 0
    assert list(out.columns) == ["model", "scenario", "year", "region", *INDICATORS]
    assert any("no indicator rows" in r.message for r in caplog.records)


def test_mmap_fallback_when_file_missing(tmp_path_factory, caplog):
    cache = tmp_path_factory.mktemp("no_mmap_cache")
    # Ingest creates parquet store only, no mmap
    IndicatorStore.ingest(GDL_FIXTURE, cache, "gdlcode", build_mmap=False)
    store_mmap = IndicatorStore.open(cache, "gdlcode", backend="mmap")

    keys = pd.DataFrame(
        {"model": ["CAN_ESM5"], "scenario": ["hist"], "year": [1951]}
    )
    with caplog.at_level(logging.WARNING, logger="tyler.io.gdl"):
        out = store_mmap.lookup(keys)

    assert len(out) == 3
    assert any("falling back to parquet lookup" in r.message for r in caplog.records)


def test_env_var_store_backend(gdl_store_dirs, monkeypatch):
    monkeypatch.setenv("TYLER_STORE_BACKEND", "mmap")
    store = IndicatorStore.open(gdl_store_dirs, "gdlcode")
    assert store.backend == "mmap"

    monkeypatch.setenv("TYLER_STORE_BACKEND", "parquet")
    store2 = IndicatorStore.open(gdl_store_dirs, "gdlcode")
    assert store2.backend == "parquet"

    monkeypatch.setenv("TYLER_STORE_BACKEND", "invalid_backend")
    with pytest.raises(ConfigurationError, match="backend must be 'parquet' or 'mmap'"):
        IndicatorStore.open(gdl_store_dirs, "gdlcode")


def test_project_indicators_parity_with_mmap(gdl_store_dirs):
    store_parquet = IndicatorStore.open(gdl_store_dirs, "gdlcode", backend="parquet")
    store_mmap = IndicatorStore.open(gdl_store_dirs, "gdlcode", backend="mmap")

    frame = pd.DataFrame(
        {
            "member": [0, 0],
            "t_index": [0, 1],
            "year_input": [2020, 2021],
            "input_temp": [14.0, 14.1],
            "model": ["CAN_ESM5", "CAN_ESM5"],
            "scenario": ["ssp126", "ssp126"],
            "year": [2015, 2016],
            "matched_temp": [13.9, 14.0],
            "distance": [0.1, 0.1],
        }
    )
    res = EmulationResult(
        frame=frame,
        input_name="synthetic",
        n_members=1,
        config=EmulatorConfig(),
    )

    proj_parquet = project_indicators(res, store_parquet)
    proj_mmap = project_indicators(res, store_mmap)

    pd.testing.assert_frame_equal(proj_parquet.frame, proj_mmap.frame)
