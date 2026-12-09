from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from tyler.io.gts import EmulatorLibrary
from tyler.matching.matcher import match_window, match_windows_batch
from tyler.matching.windows import extract_window
try:
    from test_matcher_synthetic import ramp, make_library, MODEL
except ImportError:
    from .test_matcher_synthetic import ramp, make_library, MODEL


@pytest.fixture()
def sample_library(tmp_path: Path) -> EmulatorLibrary:
    return make_library(
        tmp_path,
        {
            "ssp126": ramp(1850, 1910, 10.0, 0.1),
            "ssp585": ramp(1850, 1910, 12.0, -0.05),
        },
    )


def test_batch_matcher_matches_single_window(sample_library: EmulatorLibrary):
    wlib = sample_library.window_library(3)
    target_series = np.array([10.5, 10.7, 10.9, 11.2, 11.5, 11.8])
    windows = [extract_window(target_series, t, 3) for t in range(len(target_series))]

    # Single-window loop
    single_results = [
        match_window(
            w,
            pos,
            wlib,
            MODEL,
            magnitude_weight=1.0,
            gradient_weight=0.0,
            top_k=5,
        )
        for w, pos in windows
    ]

    # Batch matching
    batch_results = match_windows_batch(
        windows,
        wlib,
        MODEL,
        magnitude_weight=1.0,
        gradient_weight=0.0,
        top_k=5,
    )

    assert len(batch_results) == len(single_results)
    for b_set, s_set in zip(batch_results, single_results):
        assert len(b_set) == len(s_set)
        assert np.isclose(b_set.target_temperature, s_set.target_temperature)
        for b_cand, s_cand in zip(b_set, s_set):
            assert b_cand.model == s_cand.model
            assert b_cand.scenario == s_cand.scenario
            assert b_cand.year == s_cand.year
            assert np.isclose(b_cand.temperature, s_cand.temperature)
            assert np.isclose(b_cand.distance, s_cand.distance)


def test_batch_matcher_with_offsets_and_gradients(sample_library: EmulatorLibrary):
    wlib = sample_library.window_library(3)
    target_series = np.array([11.0, 11.2, 11.5, 11.7])
    windows = [extract_window(target_series, t, 3) for t in range(len(target_series))]

    single_results = [
        match_window(
            w,
            pos,
            wlib,
            MODEL,
            magnitude_weight=1.0,
            gradient_weight=0.5,
            target_level_offset=0.2,
            candidate_level_offset=0.1,
            top_k=3,
        )
        for w, pos in windows
    ]

    batch_results = match_windows_batch(
        windows,
        wlib,
        MODEL,
        magnitude_weight=1.0,
        gradient_weight=0.5,
        target_level_offset=0.2,
        candidate_level_offset=0.1,
        top_k=3,
    )

    assert len(batch_results) == len(single_results)
    for b_set, s_set in zip(batch_results, single_results):
        assert len(b_set) == len(s_set)
        for b_cand, s_cand in zip(b_set, s_set):
            assert b_cand.scenario == s_cand.scenario
            assert b_cand.year == s_cand.year
            assert np.isclose(b_cand.distance, s_cand.distance)


def test_batch_matcher_empty():
    res = match_windows_batch([], None, "CAN_ESM5", magnitude_weight=1.0, gradient_weight=0.0)
    assert res == []
