"""Public-release surface: data paths, the bundled sample, packaged configs,
``tyler fetch-data`` against a local registry and the CLI on fetched data."""

from __future__ import annotations

import hashlib
import json
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import tyler
from tyler import paths
from tyler.anchoring import config_for_anchor
from tyler.cli import main
from tyler.errors import DataError

SAMPLE_MODELS = ("CAN_ESM5", "GFDL_ESM4", "MRI_ESM2", "UK_ESM1")


def _overshoot_delta() -> tyler.Trajectory:
    years = np.arange(2015, 2101)
    dT = np.where(years <= 2060, 1.2 + 0.8 * np.clip((years - 2015) / 45, 0, 1),
                  2.0 - 0.6 * (years - 2060) / 40)
    return tyler.Trajectory.from_delta(dT, start_year=2015, name="overshoot")


# ------------------------------------------------------------------ paths


def test_data_dir_env_and_default(monkeypatch, tmp_path):
    monkeypatch.setenv("TYLER_DATA_DIR", str(tmp_path / "d"))
    assert paths.data_dir() == tmp_path / "d"
    assert paths.store_dir("popstatic") == tmp_path / "d" / "stores" / "popstatic"
    assert paths.raw_dir() == tmp_path / "d" / "raw"
    monkeypatch.delenv("TYLER_DATA_DIR")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assert paths.data_dir() == tmp_path / "xdg" / "tyler"
    assert paths.data_dir(tmp_path / "explicit") == tmp_path / "explicit"
    with pytest.raises(ValueError):
        paths.store_dir("bogus")


def test_gmt_dir_resolution(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # no workspace data/ folder here
    monkeypatch.setenv("TYLER_DATA_DIR", str(tmp_path / "d"))
    assert paths.gmt_dir() == tmp_path / "d" / "gmt"
    monkeypatch.setenv("TYLER_GMT_DIR", str(tmp_path / "g"))
    assert paths.gmt_dir() == tmp_path / "g"
    assert paths.gmt_dir(tmp_path / "x") == tmp_path / "x"


# ------------------------------------------------------------------ sample data


def test_sample_store_and_library_open():
    lib = tyler.EmulatorLibrary.load(paths.sample_gmt_dir())
    assert tuple(lib.model_keys) == SAMPLE_MODELS
    store = tyler.IndicatorStore.open(paths.sample_store_dir(), "country", backend="parquet")
    assert {"TX30", "TM", "HW", "RR"} <= set(store.indicators)
    assert len(store.regions()) == 12
    meta = json.loads((paths.sample_store_dir() / "country" / "_meta.json").read_text())
    assert "/" not in json.dumps([s.get("path", "") for s in meta.get("sources") or []]).strip('[]"')


def test_sample_emulation_is_deterministic_and_bounded():
    lib = tyler.EmulatorLibrary.load(paths.sample_gmt_dir())
    store = tyler.IndicatorStore.open(paths.sample_store_dir(), "country", backend="parquet")
    cfg = config_for_anchor(tyler.EmulatorConfig(), "per-donor")
    emu = tyler.TylerEmulator(lib, cfg, indicator_store=store, input_anchor="per-donor")
    traj = _overshoot_delta()
    a = tyler.project_indicators(emu.emulate(traj, seed=3), store).bands()
    b = tyler.project_indicators(emu.emulate(traj, seed=3), store).bands()
    pd.testing.assert_frame_equal(a, b)
    hot = a[(a["indicator"] == "TX30") & (a["region"] == "IND")]
    assert len(hot) == 86 and hot["q50"].between(0, 366).all()
    # warmer decades have more hot days than the 2015 start in a 2 K world
    assert hot.loc[hot["year_input"].between(2050, 2070), "q50"].mean() > hot.loc[
        hot["year_input"] <= 2020, "q50"].mean()


def test_packaged_ingest_config_resolves():
    from tyler.ingest_configs import is_packaged, resolve
    from tyler.io.isimip import IsimipDataConfig

    path = resolve("isimip3b_country51")
    assert path.is_file() and is_packaged(path)
    cfg = IsimipDataConfig.from_toml(path, data_dir=paths.raw_dir())
    assert cfg.indicator_set == "isimip3b_country51"
    assert cfg.scenario_aliases == {"ssp534-over": "ssp534"}
    assert len(cfg.approximate) == 11


# ------------------------------------------------------------------ fetch-data


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


@pytest.fixture
def local_registry(tmp_path) -> Path:
    """A registry whose 'gmt' and 'area' items are tarballs of the bundled sample."""
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    gmt_tar = bundle / "gmt.tar.gz"
    with tarfile.open(gmt_tar, "w:gz") as tar:
        for f in sorted(paths.sample_gmt_dir().glob("GTS_*.txt")):
            tar.add(f, arcname=f.name)
    store_tar = bundle / "store_area.tar"
    with tarfile.open(store_tar, "w") as tar:
        tar.add(paths.sample_store_dir() / "country", arcname="country")
    reg = {
        "record": {"title": "test"},
        "items": {
            "gmt": [{"name": gmt_tar.name, "url": gmt_tar.name, "sha256": _sha(gmt_tar),
                     "size": gmt_tar.stat().st_size}],
            "area": [{"name": store_tar.name, "url": store_tar.name, "sha256": _sha(store_tar),
                      "size": store_tar.stat().st_size}],
        },
    }
    path = bundle / "registry.json"
    path.write_text(json.dumps(reg))
    return path


def test_fetch_data_local_registry_and_cli_emulate(local_registry, tmp_path, monkeypatch, capsys):
    data = tmp_path / "data"
    monkeypatch.setenv("TYLER_DATA_DIR", str(data))
    monkeypatch.chdir(tmp_path)
    assert main(["fetch-data", "--what", "gmt", "area", "--registry", str(local_registry)]) == 0
    assert len(list((data / "gmt").glob("GTS_*.txt"))) == 4
    assert (data / "stores" / "area" / "country" / "_indicators.mmap").is_file()
    assert not (data / "downloads").exists()
    capsys.readouterr()

    traj = tmp_path / "dT.txt"
    np.savetxt(traj, _overshoot_delta().values)
    out = tmp_path / "run"
    rc = main(["emulate", "--trajectory", str(traj), "--start-year", "2015", "--delta",
               "--anchor", "per-donor", "--store", "area", "--seed", "1", "--output", str(out)])
    assert rc == 0
    bands = pd.read_parquet(out / "bands.parquet")
    assert set(bands["region"]) and bands["year_input"].min() == 2015
    prov = json.loads((out / "provenance.json").read_text())
    assert prov["tyler_version"] == tyler.__version__ and prov["anchor"] == "per-donor"


def test_fetch_data_rejects_corrupt_download(local_registry, tmp_path, monkeypatch):
    reg = json.loads(local_registry.read_text())
    reg["items"]["gmt"][0]["sha256"] = "0" * 64
    local_registry.write_text(json.dumps(reg))
    from tyler.data_fetch import fetch

    with pytest.raises(DataError, match="sha256 mismatch"):
        fetch("gmt", dest=tmp_path / "data", registry=local_registry, quiet=True)
    assert not list((tmp_path / "data").rglob("GTS_*.txt"))


def test_fetch_data_without_published_record_explains(tmp_path):
    from tyler.data_fetch import REGISTRY_FILE, fetch, load_registry

    reg = load_registry(REGISTRY_FILE)
    assert set(reg.items) == {"gmt", "area", "popstatic", "raw"}
    if all(f.url and f.sha256 for files in reg.items.values() for f in files):
        pytest.skip("the packaged registry is published")
    with pytest.raises(DataError, match="not published"):
        fetch("gmt", dest=tmp_path / "data", quiet=True)


def test_safe_extract_refuses_path_traversal(tmp_path):
    from tyler.data_fetch import _safe_extract

    evil = tmp_path / "evil.tar"
    payload = tmp_path / "x.txt"
    payload.write_text("x")
    with tarfile.open(evil, "w") as tar:
        tar.add(payload, arcname="../escape.txt")
    with pytest.raises(DataError, match="unsafe"):
        _safe_extract(evil, tmp_path / "out")
    assert not (tmp_path / "escape.txt").exists()
