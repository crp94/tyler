"""v1.2 WS1-H regression tests ported from the audit / programme probes.

* ``docs/audit_2026_09_28/probes.py``: anomaly-space exact/lattice key
  agreement and history recovery, real self-reconstruction donor-key
  agreement, lattice cache-key distinctness (the loop-area / conformal / M3 /
  fingerprint probes live in ``test_v12_metrics.py``).
* ``docs/v12_programme/probes/{leg_test,leg_test2,support}.py``: the
  cooling-donor share and archive cooling support diagnostics, now in
  :mod:`tyler.diagnostics`.

Backends are set explicitly per test, so the file is meaningful under
``TYLER_MATCHING_BACKEND=exact`` and ``=lattice``.  Exact-vs-lattice re-rank
recall on synthetic windows is already pinned by
``test_lattice_matcher.py::test_lattice_rerank_reproduces_exact_on_noisy_library``
and ``test_v12_matching.py`` (real-data recall); STITCHES realised-member
counts by ``test_v12_data_baselines.py::TestRealizedMembers``.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from tyler.config import EmulatorConfig
from tyler.diagnostics import (
    archive_cooling_support,
    cooling_donor_share,
    cooling_leg_mask,
    running_mean,
)
from tyler.emulator import TylerEmulator
from tyler.io.gts import EmulatorLibrary
from tyler.io.trajectories import Trajectory
from tyler.matching.lattice import StateLatticeIndex
from tyler.naming import SCENARIOS

_ROW_TO_NAME = {s.gts_row: s.name for s in SCENARIOS}
_STEMS = {"CAN_ESM5": "CanESM5", "UK_ESM1": "UKESM1-0-LL"}


def _write_gts(directory: Path, model_key: str, series: dict[str, dict[int, float]]) -> None:
    rows = []
    for row_idx in range(9):
        by_year = series.get(_ROW_TO_NAME[row_idx], {})
        rows.append(
            " ".join(
                repr(by_year[1850 + i]) if 1850 + i in by_year else "NA" for i in range(251)
            )
        )
    (directory / f"GTS_{_STEMS[model_key]}_1850_2300.txt").write_text("\n".join(rows) + "\n")


def _make_library(root: Path, per_model) -> EmulatorLibrary:
    data = root / "gts"
    data.mkdir()
    for key, series in per_model.items():
        _write_gts(data, key, series)
    return EmulatorLibrary.load(data, cache_dir=root / "cache")


# ------------------------------------------------------------ real data fixtures


def _real_dir_or_skip(real_temperature_dir: Path) -> Path:
    files = sorted(real_temperature_dir.glob("GTS_*.txt"))
    if not files:
        pytest.skip("no GTS files")
    with open(files[0], "rb") as fh:
        if fh.read(40).startswith(b"version https://git-lfs"):
            pytest.skip("GTS data are LFS pointers (run `git lfs pull`)")
    return real_temperature_dir


@pytest.fixture(scope="module")
def real_can(real_temperature_dir, tmp_path_factory) -> EmulatorLibrary:
    return EmulatorLibrary.load(
        _real_dir_or_skip(real_temperature_dir),
        models=["CAN_ESM5"],
        cache_dir=tmp_path_factory.mktemp("probe_cache"),
    )


@pytest.fixture(scope="module")
def real_full(real_temperature_dir, tmp_path_factory) -> EmulatorLibrary:
    return EmulatorLibrary.load(
        _real_dir_or_skip(real_temperature_dir),
        cache_dir=tmp_path_factory.mktemp("probe_cache_full"),
    )


_BASE = dict(n_samples=1, model_sampling="fixed", top_k=1)


# ------------------------------------------------- audit probe: anomaly recovery


def test_anomaly_space_exact_and_lattice_agree_and_recover_history(real_can):
    """Audit probe: 20-yr shifted (+0.5) CanESM5 history 1995-2014 in
    ``historical_anomaly`` space.  Pre-v1.2 the lattice silently matched in
    absolute space (20 key mismatches, 0 history years recovered)."""
    years, temps = real_can["CAN_ESM5"].series["historical"]
    m = (years >= 1995) & (years <= 2014)
    path = Trajectory(temps[m] + 0.5, start_year=1995, name="shifted history")
    cfg = EmulatorConfig(level_space="historical_anomaly", **_BASE)
    frames = {}
    for backend in ("exact", "lattice"):
        em = TylerEmulator(real_can, replace(cfg, matching_backend=backend))
        frames[backend] = em.emulate(path, seed=42).frame
    keys = ["scenario", "year"]
    a, b = frames["exact"], frames["lattice"]
    assert (a[keys].to_numpy() != b[keys].to_numpy()).any(axis=1).sum() == 0
    recovered = int((a["year"].to_numpy() == years[m]).sum())
    assert recovered >= 19  # recorded: 19 of 20 (probe_results.json)
    assert int((b["year"].to_numpy() == years[m]).sum()) == recovered


# ------------------------------------- audit probe: real self-reconstruction


def test_real_self_reconstruction_exact_and_lattice_donor_keys_identical(real_can):
    """Audit probe recorded 70 of 86 differing donor keys for the v1.1
    lattice; the v1.2 lattice is a certified proposer with exact re-rank."""
    years, values = real_can["CAN_ESM5"].series["ssp126"]
    m = (years >= 2015) & (years <= 2100)
    traj = Trajectory(values[m], start_year=2015, name="CanESM5 ssp126 self")
    cfg = EmulatorConfig(**_BASE)
    a = TylerEmulator(real_can, replace(cfg, matching_backend="exact")).emulate(traj, seed=42).frame
    b = TylerEmulator(real_can, replace(cfg, matching_backend="lattice")).emulate(traj, seed=42).frame
    assert len(a) == len(b) == 86
    keys = ["scenario", "year"]
    assert ((a[keys].to_numpy() == b[keys].to_numpy()).all(axis=1)).all()
    np.testing.assert_allclose(a["matched_temp"], b["matched_temp"], rtol=0, atol=1e-12)
    assert np.mean(np.abs(a["matched_temp"].to_numpy() - traj.values)) < 0.01  # exact MAE ~9e-4


# ------------------------------------------------ audit probe: cache-key distinctness


def test_lattice_distinct_configs_and_bounds_do_not_share_cache_path(real_can, tmp_path):
    cfg = EmulatorConfig()
    wl = real_can.window_library(cfg.window_size, cfg.spline_degree)
    lat1 = StateLatticeIndex(wl, cfg, cache_dir=tmp_path)
    lat2 = StateLatticeIndex(
        wl, replace(cfg, magnitude_weight=1.0, gradient_weight=0.0),
        cache_dir=tmp_path, t_min=10.0, t_max=20.0,
    )
    lat3 = StateLatticeIndex(wl, cfg, cache_dir=tmp_path, t_min=10.0, t_max=20.0)  # bounds only
    lat4 = StateLatticeIndex(wl, replace(cfg, magnitude_weight=1.0, gradient_weight=0.0), cache_dir=tmp_path)  # cfg only
    paths = [str(x._cache_paths("CAN_ESM5")[0]) for x in (lat1, lat2, lat3, lat4)]
    assert len(set(paths)) == 4
    assert str(lat1._cache_paths("CAN_ESM5")[0]) == str(
        StateLatticeIndex(wl, cfg, cache_dir=tmp_path)._cache_paths("CAN_ESM5")[0]
    )  # determinism


# ----------------------------------------------- cooling diagnostics: pure helpers


def test_running_mean_and_cooling_mask_hand_cases():
    np.testing.assert_allclose(running_mean([1.0, 2.0, 3.0, 4.0, 5.0], 3), [1.5, 2, 3, 4, 4.5])
    tent = np.concatenate([np.arange(0, 60), np.arange(60, 0, -1)]).astype(float)
    mask = cooling_leg_mask(tent, 21)
    assert not mask[:60].any()  # never before the smoothed peak
    assert mask[62:].all() and mask.sum() >= 55
    assert not cooling_leg_mask(np.arange(80.0), 21).any()  # monotone warming


# --------------------------------- cooling diagnostics: synthetic hand-computable


def _tent(first: int, last: int, peak_year: int = 2030, step: float = 0.02) -> dict[int, float]:
    return {y: round(14.0 + step * ((peak_year - 1950) - abs(y - peak_year)), 6) for y in range(first, last + 1)}


def _rise(first: int, last: int, step: float = 0.02) -> dict[int, float]:
    return {y: round(13.0 + step * (y - 1950), 6) for y in range(first, last + 1)}


@pytest.fixture(scope="module")
def tent_world(tmp_path_factory):
    """CAN_ESM5 (held out): symmetric tent peaking 2030 (hist + ssp585 2015-39 +
    ssp534 2040-2100).  UK_ESM1 donor: the same tent as hist + ssp126."""
    tent = _tent(1950, 2100)
    held = {
        "historical": {y: v for y, v in tent.items() if y <= 2014},
        "ssp585": {y: v for y, v in tent.items() if 2015 <= y <= 2039},
        "ssp534": {y: v for y, v in tent.items() if y >= 2040},
    }
    donor = {
        "historical": held["historical"],
        "ssp126": {y: v for y, v in tent.items() if y >= 2015},
    }
    return _make_library(tmp_path_factory.mktemp("tent"), {"CAN_ESM5": held, "UK_ESM1": donor})


def _syn_cfg() -> EmulatorConfig:
    return EmulatorConfig(
        matching_backend="exact", year_range=(1950, 2100), n_samples=1, top_k=1,
        model_sampling="fixed", active_scenarios=("historical", "ssp126", "ssp534", "ssp585"),
    )


def test_synthetic_archive_cooling_support_hand_computed(tent_world):
    sup = archive_cooling_support(tent_world, held_out=["CAN_ESM5"], tolerance=0.01)["CAN_ESM5"]
    n = sup["n_cooling_years"]
    assert n in (70, 69)  # 2031..2100 (2030 itself has slope 0 up to rounding)
    # Donor levels within 0.01 of a down-leg level L: its mirror on the up-leg
    # of ssp126 (cooling: no), the down-leg year itself (cooling: yes) and, when
    # the mirror year (2060 - y) is <= 2014 (i.e. y >= 2046), the donor
    # ``historical`` copy of the up-leg (cooling: no)  -> any 2|3, cooling 1.
    assert sup["median_any"] == 3.0 and sup["median_cooling"] == 1.0
    assert sup["frac_zero_cooling"] == 0.0
    exp = (15 * (1 / 2) + 55 * (1 / 3)) / 70
    assert sup["mean_cooling_share"] == pytest.approx(exp, abs=0.01)


def test_synthetic_cooling_donor_share_is_one_when_donor_cools(tent_world):
    res = cooling_donor_share(tent_world, _syn_cfg(), held_out=["CAN_ESM5"])
    assert res["n"] == res["n_cooling_years"]["CAN_ESM5"] > 60
    assert res["share"] == 1.0
    assert res["mean_abs_dt"] == pytest.approx(0.0, abs=5e-3)


def test_synthetic_cooling_donor_share_is_zero_when_donor_only_warms(tmp_path):
    tent = _tent(1950, 2100)
    held = {
        "historical": {y: v for y, v in tent.items() if y <= 2014},
        "ssp585": {y: v for y, v in tent.items() if 2015 <= y <= 2039},
        "ssp534": {y: v for y, v in tent.items() if y >= 2040},
    }
    rise = _rise(1950, 2100)  # 13.0 .. 16.0 covers the tent range 14.0 .. 15.6
    donor = {"historical": {y: v for y, v in rise.items() if y <= 2014},
             "ssp126": {y: v for y, v in rise.items() if y >= 2015}}
    lib = _make_library(tmp_path, {"CAN_ESM5": held, "UK_ESM1": donor})
    res = cooling_donor_share(lib, _syn_cfg(), held_out=["CAN_ESM5"])
    assert res["n"] > 60
    assert res["share"] == 0.0
    assert res["mean_abs_dt"] < 0.02  # still level-matched, just on the warming leg


# --------------------------------------- cooling diagnostics: real GTS (probe numbers)


_REAL_BASE = dict(
    matching_backend="exact", n_samples=1, top_k=1, model_sampling="fixed",
    year_range=(1950, 2100), window_size=3, magnitude_weight=0.75, gradient_weight=0.25,
)


@pytest.fixture(scope="module")
def real_shares(real_full):
    default = cooling_donor_share(real_full, EmulatorConfig(**_REAL_BASE))
    presmooth = cooling_donor_share(
        real_full,
        EmulatorConfig(**_REAL_BASE, gradient_presmooth=21, gradient_normalization="library_std"),
    )
    return default, presmooth


def test_real_default_w3_cooling_donor_share_near_archive_base_rate(real_full, real_shares):
    """Documented ~9% (PLAN: 8.8%).  Measured on this checkout with the v1.2
    default (spliced historical windows): see the printed value; band is loose."""
    default, _ = real_shares
    print(f"\ndefault W=3 cooling-donor share = {default['share']:.4f} (n={default['n']})")
    assert default["n"] > 500
    assert set(default["n_cooling_years"]) == {"CAN_ESM5", "CNRM_ESM2", "IPSL_CM6A", "MRI_ESM2", "UK_ESM1"}
    assert 0.03 <= default["share"] <= 0.20


def test_real_archive_cooling_support_is_thin_for_canesm5(real_full):
    sup = archive_cooling_support(real_full)
    assert set(sup) == {"CAN_ESM5", "CNRM_ESM2", "IPSL_CM6A", "MRI_ESM2", "UK_ESM1"}
    # CanESM5 runs hottest: ~half of its cooling-leg years have no cooling analogue
    assert sup["CAN_ESM5"]["frac_zero_cooling"] > 0.3
    for m in ("CNRM_ESM2", "IPSL_CM6A", "MRI_ESM2", "UK_ESM1"):
        assert sup[m]["median_cooling"] > 0
        assert 0.0 < sup[m]["mean_cooling_share"] < 0.3  # archive base rate ~10-15%


def test_real_presmoothed_normalised_gradient_raises_cooling_share(real_shares):
    default, presmooth = real_shares
    print(f"\npresmooth21+library_std cooling-donor share = {presmooth['share']:.4f}")
    assert presmooth["share"] > default["share"]
    assert presmooth["share"] > 0.15  # probe: 15-63%
