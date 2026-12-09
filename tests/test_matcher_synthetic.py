"""match_window semantics on tiny hand-built libraries.

Each library is written as a real GTS file (9 scenario rows, NA-filled)
into a tmp dir and loaded through EmulatorLibrary, so these tests
exercise the full parse -> windows -> splines -> match pipeline.
Isolated 3-year runs surrounded by NA give surgical control over which
candidate windows exist.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tyler.errors import MatchingError
from tyler.io.gts import EmulatorLibrary
from tyler.matching.matcher import Candidate, MatchSet, match_window
from tyler.naming import SCENARIOS_BY_NAME

N_COLS = 61  # years 1850-1910
MODEL = "CAN_ESM5"


def write_gts(directory: Path, series: dict[str, dict[int, float]]) -> Path:
    """Write a synthetic GTS file; series maps scenario -> {year: temp}."""
    rows = []
    for row_idx in range(9):
        name = next(s.name for s in SCENARIOS_BY_NAME.values() if s.gts_row == row_idx)
        by_year = series.get(name, {})
        rows.append(
            " ".join(
                repr(by_year[1850 + i]) if 1850 + i in by_year else "NA"
                for i in range(N_COLS)
            )
        )
    path = directory / "GTS_CanESM5_1850_2300.txt"
    path.write_text("\n".join(rows) + "\n")
    return path


def make_library(tmp_path: Path, series: dict[str, dict[int, float]]) -> EmulatorLibrary:
    data_dir = tmp_path / "gts"
    data_dir.mkdir()
    write_gts(data_dir, series)
    return EmulatorLibrary.load(data_dir, cache_dir=tmp_path / "cache")


def ramp(start_year: int, end_year: int, t0: float, step: float) -> dict[int, float]:
    return {y: t0 + step * (y - start_year) for y in range(start_year, end_year + 1)}


@pytest.fixture()
def ramp_library(tmp_path) -> EmulatorLibrary:
    """ssp126 = 0.1 degC/yr ramp 10->16 over 1850-1910; ssp585 = flat 12."""
    return make_library(
        tmp_path,
        {
            "ssp126": ramp(1850, 1910, 10.0, 0.1),
            "ssp585": {y: 12.0 for y in range(1850, 1911)},
        },
    )


def match3(library, window, **kwargs):
    defaults = dict(
        magnitude_weight=0.75,
        gradient_weight=0.25,
        temporal_weighting="center",
        center_weight_strength=2.0,
        max_temperature_distance=None,
    )
    defaults.update(kwargs)
    return match_window(
        np.asarray(window, dtype=float), 1, library.window_library(3, 1), MODEL, **defaults
    )


# ------------------------------------------------------------ known argmin


def test_exact_window_is_argmin(ramp_library):
    # ssp126 values at 1875-1877.
    target = [10.0 + 0.1 * (y - 1850) for y in (1875, 1876, 1877)]
    result = match3(ramp_library, target)
    best = result.best()
    assert (best.model, best.scenario, best.year) == (MODEL, "ssp126", 1876)
    assert best.temperature == pytest.approx(target[1])
    assert best.distance == pytest.approx(0.0, abs=1e-12)
    # Deterministic ascending order.
    assert np.all(np.diff(result.distances) >= 0)


def test_matchset_top_within_distances(ramp_library):
    target = [12.5, 12.6, 12.7]
    result = match3(ramp_library, target)
    assert isinstance(result.best(), Candidate)
    assert result.top(3) == list(result.candidates[:3])
    assert len(result.top(10**6)) == len(result)
    close = result.within(0.05)
    assert close and all(abs(c.temperature - 12.6) <= 0.05 for c in close)
    assert result.distances.shape == (len(result),)


def test_top_k_truncates_pool(ramp_library):
    target = [12.5, 12.6, 12.7]
    full = match3(ramp_library, target)
    truncated = match3(ramp_library, target, top_k=5)
    assert len(truncated) == 5
    assert truncated.candidates == full.candidates[:5]


# ------------------------------------------- year gate (off-by-one fixed)


def test_last_valid_window_is_matchable_regression(ramp_library):
    """The unique exact match sits in the last window of the year range.

    Legacy gate ``start <= start_year <= end - W`` admitted only
    start_year <= 1906 for year_range (1900, 1909), silently dropping
    the start_year=1908 window; the corrected matched-year gate keeps it.
    """
    target = [10.0 + 0.1 * (y - 1850) for y in (1908, 1909, 1910)]
    result = match3(ramp_library, target, year_range=(1900, 1909))
    best = result.best()
    assert (best.scenario, best.year) == ("ssp126", 1909)
    assert best.distance == pytest.approx(0.0, abs=1e-12)
    years = np.array([c.year for c in result])
    assert years.min() >= 1900 and years.max() == 1909


def test_year_gate_applies_to_matched_year_not_window_start(ramp_library):
    # Exact match at matched year 1900 comes from the window starting
    # 1899, i.e. one year before the range start.
    target = [10.0 + 0.1 * (y - 1850) for y in (1899, 1900, 1901)]
    result = match3(ramp_library, target, year_range=(1900, 1905))
    best = result.best()
    assert (best.scenario, best.year) == ("ssp126", 1900)
    assert best.distance == pytest.approx(0.0, abs=1e-12)
    assert all(1900 <= c.year <= 1905 for c in result)


def test_empty_year_range_raises_matching_error(ramp_library):
    with pytest.raises(MatchingError, match="No admissible"):
        # Data ends 1910: no window can match year 2050.
        match3(ramp_library, [12.0, 12.1, 12.2], year_range=(2050, 2060))


# ------------------------------------------------- gradient discrimination


@pytest.fixture()
def slope_library(tmp_path) -> EmulatorLibrary:
    """Two isolated 3-year windows, equal weighted-L1 to target [1,2,3].

    ssp245 ("up") holds [2,3,4]: per-year |diffs| (1,1,1), gradient
    identical to the target's. ssp119 ("down") holds [3,2,2]: |diffs|
    (2,0,1) -- the same uniform-weighted L1, bitwise -- but a wrong
    gradient.
    """
    return make_library(
        tmp_path,
        {
            "ssp245": {1870: 2.0, 1871: 3.0, 1872: 4.0},
            "ssp119": {1880: 3.0, 1881: 2.0, 1882: 2.0},
        },
    )


def test_gradient_weight_picks_matching_slope(slope_library):
    result = match3(
        slope_library,
        [1.0, 2.0, 3.0],
        temporal_weighting="uniform",
        magnitude_weight=0.75,
        gradient_weight=0.25,
    )
    assert result.best().scenario == "ssp245"
    assert len(result) == 2
    assert result.candidates[1].scenario == "ssp119"


def test_zero_gradient_weight_gives_level_tie_broken_deterministically(slope_library):
    result = match3(
        slope_library,
        [1.0, 2.0, 3.0],
        temporal_weighting="uniform",
        magnitude_weight=0.75,
        gradient_weight=0.0,
    )
    d = result.distances
    assert d[0] == d[1]  # exact level tie
    # Tie broken by scenario name: ssp119 < ssp245.
    assert [c.scenario for c in result] == ["ssp119", "ssp245"]


def test_same_scenario_tie_broken_by_year(tmp_path):
    lib = make_library(
        tmp_path,
        {
            "ssp119": {
                1870: 2.0, 1871: 3.0, 1872: 4.0,
                1890: 2.0, 1891: 3.0, 1892: 4.0,
            }
        },
    )
    result = match3(lib, [1.0, 2.0, 3.0])
    assert result.distances[0] == result.distances[1]
    assert [c.year for c in result] == [1871, 1891]


# --------------------------------------------------- W=1 unified semantics


def test_w1_equals_absolute_distance_matching(ramp_library):
    target_temp = 12.34
    wl = ramp_library.window_library(1)
    result = match_window(
        np.array([target_temp]),
        0,
        wl,
        MODEL,
        magnitude_weight=1.0,
        gradient_weight=0.0,
        max_temperature_distance=None,
    )
    # Brute-force reference over the raw series.
    mt = ramp_library[MODEL]
    brute = min(
        (
            (abs(t - target_temp), name, int(y), float(t))
            for name, (years, temps) in mt.series.items()
            for y, t in zip(years, temps)
        ),
        key=lambda item: (item[0], item[1], item[2]),
    )
    best = result.best()
    assert (best.scenario, best.year, best.temperature) == brute[1:]
    assert best.distance == pytest.approx(brute[0])


# ------------------------------------------------- tolerance band/fallback


def test_tolerance_band_prunes_far_candidates(ramp_library):
    target = [12.5, 12.6, 12.7]
    banded = match3(ramp_library, target, max_temperature_distance=0.5)
    assert all(abs(c.temperature - 12.6) <= 0.5 for c in banded)
    unbanded = match3(ramp_library, target, max_temperature_distance=None)
    assert len(banded) < len(unbanded)


def test_tolerance_fallback_keeps_single_closest(slope_library):
    # All candidate temperatures (2, 3) are > 2 degC from target 10.
    result = match3(slope_library, [10.0, 10.0, 10.0], max_temperature_distance=2.0)
    assert len(result) == 1
    assert result.best().temperature == pytest.approx(3.0)  # closest to 10
    assert result.within(2.0) == []  # fallback candidate is outside the band


# ------------------------------------------------------------- feasibility


class ScenarioYearVeto:
    """Feasibility stub: bans whole scenarios and/or (scenario, year) pairs."""

    def __init__(self, banned_scenarios=(), banned_years=()):
        self.banned_scenarios = set(banned_scenarios)
        self.banned_years = set(banned_years)

    def is_feasible(self, model_key, scenario_name, years):
        if scenario_name in self.banned_scenarios:
            return np.zeros(len(years), dtype=bool)
        return np.array(
            [(scenario_name, int(y)) not in self.banned_years for y in years]
        )


def test_feasibility_mask_excludes_scenario(ramp_library):
    target = [12.5, 12.6, 12.7]
    assert match3(ramp_library, target).best().scenario == "ssp126"
    result = match3(ramp_library, target, feasible=ScenarioYearVeto({"ssp126"}))
    assert {c.scenario for c in result} == {"ssp585"}
    # All ssp585 windows are identical: tie broken by earliest year.
    assert result.best().year == 1851


def test_feasibility_mask_excludes_single_year(ramp_library):
    target = [12.5, 12.6, 12.7]
    veto = ScenarioYearVeto(banned_years={("ssp126", 1876)})
    result = match3(ramp_library, target, feasible=veto)
    assert result.best().year != 1876
    assert ("ssp126", 1876) not in {(c.scenario, c.year) for c in result}


def test_feasibility_mask_can_empty_pool(slope_library):
    veto = ScenarioYearVeto({"ssp119", "ssp245"})
    with pytest.raises(MatchingError, match="No admissible"):
        match3(slope_library, [2.0, 3.0, 4.0], feasible=veto)


# ------------------------------------------------------------ MatchSet API


def test_matchset_requires_candidates():
    with pytest.raises(MatchingError):
        MatchSet([], target_temperature=12.0)


def test_matchset_sorts_candidates():
    c1 = Candidate(MODEL, "ssp126", 2000, 12.0, 0.5)
    c2 = Candidate(MODEL, "ssp119", 2010, 12.5, 0.1)
    ms = MatchSet([c1, c2], target_temperature=12.0)
    assert ms.best() is c2
    np.testing.assert_array_equal(ms.distances, [0.1, 0.5])
