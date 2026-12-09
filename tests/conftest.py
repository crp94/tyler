"""Shared pytest fixtures for the TYLER test suite."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

os.environ.setdefault("TYLER_KEEP_ALL_INDICATORS", "1")

FIXTURES = Path(__file__).resolve().parent / "fixtures"

#: Optional reference GMT library used by the bitwise parity tests against the
#: frozen golden matches (the CMIP6 GTS files the goldens were computed on).
#: Point ``TYLER_REFERENCE_GMT_DIR`` at it to run them; they skip otherwise.
REAL_TEMPERATURE_DIR = Path(os.environ.get("TYLER_REFERENCE_GMT_DIR", "/nonexistent"))


@pytest.fixture(scope="session")
def fixtures_dir() -> Path:
    return FIXTURES


@pytest.fixture(scope="session")
def real_temperature_dir() -> Path:
    if not REAL_TEMPERATURE_DIR.is_dir():
        pytest.skip("reference GMT library not available (set TYLER_REFERENCE_GMT_DIR)")
    return REAL_TEMPERATURE_DIR


@pytest.fixture(autouse=True)
def _isolated_tyler_data_dir(tmp_path_factory, monkeypatch):
    """Point the TYLER data directory at an empty temporary folder so no test
    reads (or writes) the user's ``~/.cache/tyler``."""
    monkeypatch.setenv("TYLER_DATA_DIR", str(tmp_path_factory.mktemp("tyler_data")))
    monkeypatch.delenv("TYLER_GMT_DIR", raising=False)
    monkeypatch.delenv("TYLER_STORE_DIR", raising=False)
