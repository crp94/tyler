"""Golden parity against the frozen legacy matcher.

``fixtures/golden_matches_w3.json`` was generated ONCE by running the
frozen legacy pipeline (``src.utils.check_and_precompute_splines`` +
``src.temperature_matcher.get_closest_temperature_spline_sequence``,
repo HEAD 9ba05a3) on copies of three real GTS files, for 10 diverse W=3
target windows from the Tavoni "D" trajectory x 3 models, plus two
engineered edge windows. Generation config: W=3, k=1, weights 0.75/0.25,
center weighting (strength 2.0), year_range (1950, 2100), no tolerance
band, 7 active scenarios (see the ``_generation`` block in the fixture).

Every ``expected`` entry is what the NEW matcher must return. For the 30
interior cases ``expected == legacy`` (full parity). The 2 edge cases
carry a ``reason`` documenting the divergence caused by the fixed
year-gate bug: the legacy gate ``start <= start_year <= end - W`` made
matched years at the range boundaries unreachable; the corrected gate
``start <= start_year + target_position <= end`` admits them.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tyler.io.gts import EmulatorLibrary
from tyler.matching.matcher import match_window
from tyler.matching.splines import file_content_hash
from tyler.naming import MODELS_BY_KEY

pytestmark = pytest.mark.usefixtures("real_temperature_dir")


@pytest.fixture(scope="module")
def golden(fixtures_dir):
    with open(fixtures_dir / "golden_matches_w3.json") as fh:
        return json.load(fh)


@pytest.fixture(scope="module")
def golden_library(golden, real_temperature_dir, tmp_path_factory):
    cfg = golden["_generation"]
    for model_key, expected_hash in cfg["gts_sha256_12"].items():
        stem = MODELS_BY_KEY[model_key].gts_stem
        path = real_temperature_dir / f"GTS_{stem}_1850_2300.txt"
        if file_content_hash(path) != expected_hash:
            pytest.skip(f"{path.name} differs from the file the fixture was built on")
    library = EmulatorLibrary.load(
        real_temperature_dir,
        models=tuple(cfg["gts_sha256_12"]),
        scenarios=tuple(cfg["config"]["active_scenarios"]),
        cache_dir=tmp_path_factory.mktemp("spline_cache"),
    )
    return library.window_library(
        cfg["config"]["window_size"], cfg["config"]["spline_degree"]
    )


def pytest_generate_tests(metafunc):
    if "case_index" in metafunc.fixturenames:
        fixture_path = Path(__file__).parent / "fixtures" / "golden_matches_w3.json"
        with open(fixture_path) as fh:
            ids = [c["case_id"] for c in json.load(fh)["cases"]]
        metafunc.parametrize("case_index", range(len(ids)), ids=ids)


def test_fixture_is_internally_consistent(golden):
    cases = golden["cases"]
    interior = [c for c in cases if c["reason"] is None]
    divergent = [c for c in cases if c["reason"] is not None]
    assert len(interior) == 30
    assert len(divergent) == 2
    for case in interior:
        assert case["expected"] == case["legacy"]
    for case in divergent:
        assert case["expected"] != case["legacy"]
        assert "year-gate" in case["reason"]


def test_golden_match(golden, golden_library, case_index):
    case = golden["cases"][case_index]
    cfg = golden["_generation"]["config"]
    result = match_window(
        np.asarray(case["window"], dtype=np.float64),
        case["target_position"],
        golden_library,
        case["model"],
        magnitude_weight=cfg["magnitude_weight"],
        gradient_weight=cfg["gradient_weight"],
        temporal_weighting=cfg["temporal_weighting"],
        center_weight_strength=cfg["center_weight_strength"],
        year_range=tuple(cfg["year_range"]),
        max_temperature_distance=cfg["max_temperature_distance"],
    )
    best = result.best()
    expected = case["expected"]
    assert best.model == case["model"]
    assert best.scenario == expected["scenario"], case["reason"]
    assert best.year == expected["year"], case["reason"]
    assert best.temperature == pytest.approx(expected["temperature"], abs=1e-9)
    # The two documented divergences are exact self-windows: the matcher
    # must recover them with (numerically) zero distance.
    if case["reason"] is not None:
        assert best.distance == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------- TYLER v1.2


@pytest.fixture(scope="module")
def frozen_windows(golden, real_temperature_dir, tmp_path_factory):
    """The window library a v1.2 emulator builds under the frozen v1.0 preset."""
    from tyler.config import EmulatorConfig
    from tyler.emulator import TylerEmulator

    cfg = golden["_generation"]
    for model_key, expected_hash in cfg["gts_sha256_12"].items():
        stem = MODELS_BY_KEY[model_key].gts_stem
        path = real_temperature_dir / f"GTS_{stem}_1850_2300.txt"
        if file_content_hash(path) != expected_hash:
            pytest.skip(f"{path.name} differs from the file the fixture was built on")
    library = EmulatorLibrary.load(
        real_temperature_dir,
        models=tuple(cfg["gts_sha256_12"]),
        scenarios=tuple(cfg["config"]["active_scenarios"]),
        cache_dir=tmp_path_factory.mktemp("spline_cache_frozen"),
    )
    frozen = EmulatorConfig.frozen_v1_0(
        active_scenarios=tuple(cfg["config"]["active_scenarios"])
    )
    emulator = TylerEmulator(library, frozen)
    assert emulator.effective_matching_backend == "exact"
    return emulator._windows


def test_frozen_preset_windows_are_the_golden_windows(golden_library, frozen_windows):
    assert frozen_windows.splice_historical is False
    for key in golden_library.model_keys:
        a, b = golden_library[key], frozen_windows[key]
        np.testing.assert_array_equal(a.raw, b.raw)
        np.testing.assert_array_equal(a.grad_coeffs, b.grad_coeffs)
        np.testing.assert_array_equal(a.start_year, b.start_year)
        np.testing.assert_array_equal(a.scenario_idx, b.scenario_idx)


def test_golden_match_under_frozen_preset(golden, frozen_windows, case_index):
    case = golden["cases"][case_index]
    cfg = golden["_generation"]["config"]
    best = match_window(
        np.asarray(case["window"], dtype=np.float64),
        case["target_position"],
        frozen_windows,
        case["model"],
        magnitude_weight=cfg["magnitude_weight"],
        gradient_weight=cfg["gradient_weight"],
        temporal_weighting=cfg["temporal_weighting"],
        center_weight_strength=cfg["center_weight_strength"],
        year_range=tuple(cfg["year_range"]),
        max_temperature_distance=cfg["max_temperature_distance"],
    ).best()
    expected = case["expected"]
    assert (best.scenario, best.year) == (expected["scenario"], expected["year"])
    assert best.temperature == pytest.approx(expected["temperature"], abs=1e-9)
