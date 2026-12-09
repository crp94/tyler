"""Unit tests for tyler.metrics (M1-M5) on hand-computed synthetic cases."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from tyler.errors import ConfigurationError, DataError
from tyler.metrics import (
    collapse_ratio,
    coverage,
    crps_ensemble,
    crpss,
    equal_gmt_pairs,
    find_peak,
    gmt_match_metrics,
    hysteresis_delta,
    hysteresis_agreement,
    indicator_metrics,
    interval_from_members,
    loop_area,
    rank_histogram,
    skill_score,
    spread_error_ratio,
    temporal_consistency_metrics,
)

# ---------------------------------------------------------------------------
# M1 — GMT-match fidelity
# ---------------------------------------------------------------------------


def test_gmt_match_metrics_hand_computed():
    inp = np.array([1.0, 2.0, 3.0])
    mat = np.array([1.05, 2.3, 2.4])  # errors: +0.05, +0.3, -0.6
    m = gmt_match_metrics(inp, mat)
    assert m["n"] == 3.0
    assert m["mae"] == pytest.approx(0.95 / 3)
    assert m["rmse"] == pytest.approx(math.sqrt(0.4525 / 3))
    assert m["bias"] == pytest.approx(-0.25 / 3)
    assert m["max_abs_error"] == pytest.approx(0.6)
    assert m["frac_within_0.1"] == pytest.approx(1 / 3)
    assert m["frac_within_0.25"] == pytest.approx(1 / 3)
    assert m["frac_within_0.5"] == pytest.approx(2 / 3)


def test_gmt_match_metrics_perfect_and_validation():
    x = np.array([1.0, 1.5])
    m = gmt_match_metrics(x, x)
    assert m["mae"] == 0.0 and m["rmse"] == 0.0 and m["bias"] == 0.0
    assert m["frac_within_0.1"] == 1.0
    with pytest.raises(ValueError):
        gmt_match_metrics(np.array([1.0, 2.0]), np.array([1.0]))


# ---------------------------------------------------------------------------
# M2 — Temporal consistency
# ---------------------------------------------------------------------------

_SCENS = ["ssp126", "ssp126", "ssp245", "ssp245", "ssp126"]
_TEMPS = np.array([1.0, 1.1, 1.05, 1.2, 1.3])


def test_temporal_consistency_hand_computed():
    years = np.array([2000, 2003, 2001, 2001, 2005])
    m = temporal_consistency_metrics(years, _SCENS, _TEMPS)
    # year diffs: [3, -2, 0, 4]
    assert m["mean_abs_year_jump"] == pytest.approx(2.25)
    assert m["max_abs_year_jump"] == pytest.approx(4.0)
    # warming pairs (0,1), (2,3), (3,4): year diffs 3, 0, 4 -> no decreases
    assert m["monotonicity_violation_rate"] == pytest.approx(0.0)
    # 2 scenario switches over 4 consecutive pairs -> 5 per decade
    assert m["scenario_switches_per_decade"] == pytest.approx(5.0)
    # p = [0.6, 0.4] -> H = 0.9709505945 bits
    assert m["scenario_entropy_bits"] == pytest.approx(0.9709505945, abs=1e-9)
    assert m["n_steps"] == 5.0


def test_temporal_consistency_detects_violation_on_warming_segment_only():
    years = np.array([2000, 2003, 2001, 1999, 2005])
    # year diffs [3, -2, -2, 6]; warming mask [T, F, T, T] -> diffs [3, -2, 6]
    m = temporal_consistency_metrics(years, _SCENS, _TEMPS)
    assert m["monotonicity_violation_rate"] == pytest.approx(1 / 3)


def test_temporal_consistency_no_warming_gives_nan():
    temps = np.array([2.0, 1.5, 1.0])
    m = temporal_consistency_metrics(
        np.array([2050, 2040, 2030]), ["ssp126"] * 3, temps
    )
    assert math.isnan(m["monotonicity_violation_rate"])
    assert m["scenario_entropy_bits"] == pytest.approx(0.0)  # single scenario


def test_temporal_consistency_single_step():
    m = temporal_consistency_metrics(np.array([2050]), ["ssp126"], np.array([1.5]))
    assert math.isnan(m["mean_abs_year_jump"])
    assert math.isnan(m["scenario_switches_per_decade"])
    assert m["scenario_entropy_bits"] == 0.0


# ---------------------------------------------------------------------------
# M3 — Deterministic indicator skill
# ---------------------------------------------------------------------------


def _long_frame(region, years, values):
    return pd.DataFrame(
        {
            "region": region,
            "indicator": "TM",
            "year": years,
            "value": values,
        }
    )


def test_indicator_metrics_hand_computed():
    # R1: truth [1,2,3], pred [1.5,2.0,2.5] -> errors [0.5, 0, -0.5]
    # R2: constant truth, constant biased pred.
    pred = pd.concat(
        [
            _long_frame("R1", [2000, 2001, 2002], [1.5, 2.0, 2.5]),
            _long_frame("R2", [2000, 2001, 2002], [2.1, 2.1, 2.1]),
        ]
    )
    truth = pd.concat(
        [
            # extra truth year 2003 must be dropped by the inner join
            _long_frame("R1", [2000, 2001, 2002, 2003], [1.0, 2.0, 3.0, 4.0]),
            _long_frame("R2", [2000, 2001, 2002], [2.0, 2.0, 2.0]),
        ]
    )
    out = indicator_metrics(pred, truth).set_index("region")

    r1 = out.loc["R1"]
    assert r1["n"] == 3.0
    assert r1["mae"] == pytest.approx(1 / 3)
    assert r1["rmse"] == pytest.approx(math.sqrt(1 / 6))
    assert r1["bias"] == pytest.approx(0.0)
    assert r1["r2"] == pytest.approx(0.75)  # 1 - 0.5/2
    assert r1["pearson_r"] == pytest.approx(1.0)
    assert r1["nrmse"] == pytest.approx(math.sqrt(1 / 6))  # truth std (ddof=1) = 1

    r2 = out.loc["R2"]
    assert r2["rmse"] == pytest.approx(0.1)
    assert r2["bias"] == pytest.approx(0.1)
    assert math.isnan(r2["r2"])  # zero-variance truth
    assert math.isnan(r2["pearson_r"])
    assert math.isinf(r2["nrmse"]) and r2["nrmse"] > 0


def test_indicator_metrics_zero_variance_truth_perfect_pred_gives_nan_nrmse():
    pred = _long_frame("R1", [2000, 2001], [2.0, 2.0])
    truth = _long_frame("R1", [2000, 2001], [2.0, 2.0])
    out = indicator_metrics(pred, truth)
    assert math.isnan(out.loc[0, "nrmse"])  # 0 / 0
    assert out.loc[0, "rmse"] == 0.0


def test_indicator_metrics_no_overlap_raises():
    pred = _long_frame("R1", [2000], [1.0])
    truth = _long_frame("R9", [2000], [1.0])
    with pytest.raises(DataError):
        indicator_metrics(pred, truth)


def test_skill_score_edge_cases():
    assert skill_score(2.0, 4.0) == pytest.approx(0.5)
    assert skill_score(4.0, 4.0) == pytest.approx(0.0)
    assert math.isnan(skill_score(0.0, 0.0))
    # degenerate reference (exactly 0) -> nan, not -inf
    assert math.isnan(skill_score(1.0, 0.0))
    with pytest.raises(ValueError):
        skill_score(-1.0, 1.0)


# ---------------------------------------------------------------------------
# degenerate-reference guard (SKILL_EPS)
# ---------------------------------------------------------------------------


class TestDegenerateReferenceGuard:
    """A reference that is ~0 must yield NaN, never a fake -1e9 / -inf.

    Real LOMO grids produce SPI cells whose truth is numerically constant
    (float32 store values agreeing to ~7 digits): R^2 came out at -9e9 and
    poisoned every mean and ranking computed downstream.
    """

    def test_reference_is_degenerate_predicate(self):
        from tyler.metrics import SKILL_EPS, reference_is_degenerate

        assert reference_is_degenerate(1.0, 0.0)
        assert reference_is_degenerate(0.0, 0.0)
        assert reference_is_degenerate(1.0, 1e-12)  # would give skill = -1e12
        assert not reference_is_degenerate(1.0, 1.0)
        assert not reference_is_degenerate(2.0, 1.0)  # skill = -1: real, kept
        # the boundary is exactly 1/SKILL_EPS in score magnitude
        assert not reference_is_degenerate(1.0, 10 * SKILL_EPS)
        assert reference_is_degenerate(1.0, SKILL_EPS / 10)
        # NaN is not degenerate: it propagates as NaN through the quotient
        assert not reference_is_degenerate(float("nan"), 1.0)

    def test_skill_score_tiny_reference_is_nan_not_huge(self):
        assert math.isnan(skill_score(1.0, 1e-15))
        assert math.isnan(crpss(1.0, 1e-15))

    def test_r2_of_numerically_constant_truth_is_nan(self):
        # truth constant to float32 precision (what the store hands us), so
        # ss_tot ~ 1e-14 while the errors are O(1): the old code emitted
        # r2 ~ -1e14.
        truth_values = [2.0, 2.0 + 1e-7, 2.0 - 1e-7, 2.0]
        pred = _long_frame("R1", [2000, 2001, 2002, 2003], [3.0, 1.0, 3.0, 1.0])
        truth = _long_frame("R1", [2000, 2001, 2002, 2003], truth_values)
        out = indicator_metrics(pred, truth)
        assert math.isnan(out.loc[0, "r2"])
        # the honest error statistics are untouched
        assert out.loc[0, "rmse"] == pytest.approx(1.0, rel=1e-6)

    def test_bad_method_against_healthy_reference_keeps_its_negative_score(self):
        # a genuinely terrible method must NOT be masked as NaN
        assert skill_score(100.0, 1.0) == pytest.approx(-99.0)
        out = indicator_metrics(
            _long_frame("R1", [2000, 2001, 2002], [10.0, -10.0, 10.0]),
            _long_frame("R1", [2000, 2001, 2002], [1.0, 2.0, 3.0]),
        )
        assert out.loc[0, "r2"] < 0 and math.isfinite(out.loc[0, "r2"])


# ---------------------------------------------------------------------------
# M4 — Hysteresis on an analytic overshoot
# ---------------------------------------------------------------------------

# Symmetric triangle over 101 years: up 0 -> 1 (step 0.02) at i=50, back to 0.
_STEP = 0.02
_IDX = np.arange(101)
GMT_TRI = np.where(_IDX <= 50, _IDX, 100 - _IDX) * _STEP
_LAG = 5
# Pure lag: values[i] = gmt[i - LAG] (edge-held). At level L (away from the
# edges/peak): value_up = L - LAG*step, value_down = L + LAG*step, so
# delta(L) = 2*LAG*step = 0.2 exactly.
VALUES_LAG = GMT_TRI[np.maximum(_IDX - _LAG, 0)]
_LEVELS = np.array([0.2, 0.4, 0.6, 0.8])


def test_find_peak_triangle():
    assert find_peak(GMT_TRI) == 50


def test_find_peak_validation():
    with pytest.raises(ConfigurationError):
        find_peak(GMT_TRI, smooth_window=4)
    with pytest.raises(ValueError):
        find_peak(np.array([1.0, np.nan]))


def test_equal_gmt_pairs_triangle_indices():
    pairs = equal_gmt_pairs(GMT_TRI, levels=_LEVELS)
    np.testing.assert_allclose(pairs["level"], _LEVELS)
    np.testing.assert_allclose(pairs["idx_up"], _LEVELS / _STEP, atol=1e-9)
    np.testing.assert_allclose(pairs["idx_down"], 100 - _LEVELS / _STEP, atol=1e-9)


def test_equal_gmt_pairs_int_levels_interior():
    pairs = equal_gmt_pairs(GMT_TRI, levels=10)
    assert len(pairs) == 10
    assert (pairs["idx_down"] > pairs["idx_up"]).all()
    assert (pairs["level"] > 0).all() and (pairs["level"] < 1).all()


def test_equal_gmt_pairs_min_separation_filters_near_peak_levels():
    pairs = equal_gmt_pairs(GMT_TRI, levels=np.array([0.98]), min_separation=5)
    assert pairs.empty  # idx_down - idx_up = 2 < 5
    pairs = equal_gmt_pairs(GMT_TRI, levels=np.array([0.98]), min_separation=0)
    assert len(pairs) == 1


def test_hysteresis_delta_analytic_lag():
    pairs = equal_gmt_pairs(GMT_TRI, levels=_LEVELS)
    out = hysteresis_delta(VALUES_LAG, pairs)
    np.testing.assert_allclose(out["delta"], 2 * _LAG * _STEP, atol=1e-12)
    np.testing.assert_allclose(out["value_up"], _LEVELS - _LAG * _STEP, atol=1e-12)
    np.testing.assert_allclose(out["value_down"], _LEVELS + _LAG * _STEP, atol=1e-12)


def test_loop_area_sign_and_analytic_value():
    # Analytic parallelogram area with d = LAG*step: 2d - 1.5*d^2 = 0.185
    # (verified independently by summing the discrete trapezoid by hand).
    d = _LAG * _STEP
    area = loop_area(GMT_TRI, VALUES_LAG)
    assert area == pytest.approx(2 * d - 1.5 * d**2, abs=1e-12)
    assert area > 0  # lagging series: down leg exceeds up leg


def test_loop_area_zero_without_hysteresis():
    # A pure function of GMT encloses no area.
    assert loop_area(GMT_TRI, GMT_TRI) == pytest.approx(0.0, abs=1e-12)
    assert loop_area(GMT_TRI, GMT_TRI**2) == pytest.approx(0.0, abs=1e-12)


def test_loop_area_negative_for_leading_series():
    values_lead = GMT_TRI[np.minimum(_IDX + _LAG, 100)]
    assert loop_area(GMT_TRI, values_lead) < 0


def test_collapse_ratio_recovers_scale_factor():
    pairs = equal_gmt_pairs(GMT_TRI, levels=_LEVELS)
    truth = hysteresis_delta(VALUES_LAG, pairs)
    method = truth.copy()
    method["delta"] = 0.4 * method["delta"]
    assert collapse_ratio(method, truth) == pytest.approx(0.4)
    assert collapse_ratio(truth, truth) == pytest.approx(1.0)


def test_collapse_ratio_zero_denominator_guard():
    pairs = equal_gmt_pairs(GMT_TRI, levels=_LEVELS)
    truth = hysteresis_delta(GMT_TRI, pairs)  # deltas exactly 0
    method = hysteresis_delta(VALUES_LAG, pairs)
    assert math.isinf(collapse_ratio(method, truth))
    assert math.isnan(collapse_ratio(truth, truth))


def test_hysteresis_agreement_catches_wrong_direction_despite_amplitude():
    pairs = equal_gmt_pairs(GMT_TRI, levels=_LEVELS)
    truth = hysteresis_delta(VALUES_LAG, pairs)
    same = hysteresis_agreement(truth, truth)
    assert same["sign_agreement"] == pytest.approx(1.0)
    assert same["delta_rmse"] == pytest.approx(0.0)
    assert same["signed_amplitude_ratio"] == pytest.approx(1.0)

    reversed_loop = truth.copy()
    reversed_loop["delta"] *= -1
    wrong = hysteresis_agreement(reversed_loop, truth)
    assert wrong["sign_agreement"] == pytest.approx(0.0)
    assert wrong["delta_pearson_r"] == pytest.approx(-1.0)
    assert wrong["signed_amplitude_ratio"] == pytest.approx(-1.0)


def test_double_peak_handled_without_crashing():
    x = np.arange(120, dtype=float)
    gmt = np.interp(x, [0, 30, 60, 90, 119], [0.0, 1.0, 0.5, 1.2, 0.0])
    peak = find_peak(gmt)
    assert abs(peak - 90) <= 2  # global (higher) peak wins
    pairs = equal_gmt_pairs(gmt, levels=8)
    assert list(pairs.columns) == ["level", "idx_up", "idx_down"]
    assert not pairs.empty
    assert (pairs["idx_down"] > pairs["idx_up"]).all()
    assert np.isfinite(pairs.to_numpy()).all()
    out = hysteresis_delta(np.sqrt(1 + x), pairs)
    assert np.isfinite(out["delta"]).all()


def test_monotone_gmt_yields_empty_pairs():
    gmt = np.linspace(0.0, 2.0, 40)
    pairs = equal_gmt_pairs(gmt)
    assert pairs.empty
    assert list(pairs.columns) == ["level", "idx_up", "idx_down"]
    out = hysteresis_delta(gmt, pairs)
    assert out.empty and "delta" in out.columns
    assert math.isnan(collapse_ratio(out, out))


# ---------------------------------------------------------------------------
# M5 — Probabilistic skill
# ---------------------------------------------------------------------------


def test_crps_single_member_equals_mae_exactly():
    rng = np.random.default_rng(3)
    members = rng.normal(size=(1, 25))
    obs = rng.normal(size=25)
    np.testing.assert_array_equal(crps_ensemble(members, obs), np.abs(members[0] - obs))


def test_crps_two_members_hand_computed():
    members = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    obs = np.array([0.0, 0.5, 2.0])
    # term1 = [0.5, 0.5, 1.5]; fair spread term = |1-0| / (m(m-1)) = 0.5
    np.testing.assert_allclose(crps_ensemble(members, obs), [0.0, 0.0, 1.0], atol=1e-14)


def test_crps_fair_estimator_matches_pairwise_loop_and_beats_naive():
    rng = np.random.default_rng(11)
    members = rng.normal(size=(4, 6))
    obs = rng.normal(size=6)
    m = members.shape[0]
    term1 = np.abs(members - obs).mean(axis=0)
    pair = np.zeros(6)
    for i in range(m):
        for j in range(m):
            pair += np.abs(members[i] - members[j])
    fair = term1 - pair / (2 * m * (m - 1))
    naive = term1 - pair / (2 * m * m)
    got = crps_ensemble(members, obs)
    np.testing.assert_allclose(got, fair, atol=1e-12)
    assert np.all(got <= naive) and np.any(got < naive)


def test_crps_validation():
    with pytest.raises(ValueError):
        crps_ensemble(np.zeros(5), np.zeros(5))  # members not 2-D
    with pytest.raises(ValueError):
        crps_ensemble(np.zeros((3, 5)), np.zeros(4))  # length mismatch


def test_coverage_hand_computed_and_inclusive():
    lower = np.array([0.0, 0.0, 0.0])
    upper = np.array([1.0, 1.0, 1.0])
    obs = np.array([0.5, 2.0, 1.0])  # inside, outside, on the edge
    assert coverage(lower, upper, obs) == pytest.approx(2 / 3)


def test_interval_and_coverage_on_gaussian_ensemble():
    rng = np.random.default_rng(0)
    members = rng.normal(size=(99, 4000))
    obs = rng.normal(size=4000)
    lower, upper = interval_from_members(members, 0.9)
    assert lower.shape == upper.shape == (4000,)
    assert np.all(lower <= upper)
    assert coverage(lower, upper, obs) == pytest.approx(0.9, abs=0.05)


@pytest.mark.parametrize("bad_level", [0.0, 1.0, 1.5, -0.1, float("nan")])
def test_interval_invalid_level(bad_level):
    with pytest.raises(ConfigurationError):
        interval_from_members(np.zeros((3, 4)), bad_level)


def test_rank_histogram_hand_computed():
    members = np.array([[1.0], [3.0]])
    np.testing.assert_array_equal(rank_histogram(members, np.array([2.0])), [0, 1, 0])
    np.testing.assert_array_equal(rank_histogram(members, np.array([0.0])), [1, 0, 0])
    np.testing.assert_array_equal(rank_histogram(members, np.array([5.0])), [0, 0, 1])
    # v1.2: ties are broken uniformly at random over {0, 1, 2} (seeded), not
    # at the deterministic midpoint, which piled tied observations into the
    # central bin.
    ties = np.array([[2.0] * 30000, [2.0] * 30000])
    counts = rank_histogram(ties, np.full(30000, 2.0), seed=3)
    np.testing.assert_allclose(counts, 10000, rtol=0.05)
    np.testing.assert_array_equal(
        counts, rank_histogram(ties, np.full(30000, 2.0), seed=3)
    )


def test_rank_histogram_flat_for_calibrated_ensemble():
    rng = np.random.default_rng(42)
    members = rng.normal(size=(19, 20000))
    obs = rng.normal(size=20000)
    counts = rank_histogram(members, obs)
    assert counts.shape == (20,)
    assert counts.sum() == 20000
    np.testing.assert_allclose(counts, 1000, rtol=0.25)  # ~8 sigma slack


def test_spread_error_ratio_near_one_for_calibrated_ensemble():
    rng = np.random.default_rng(7)
    members = rng.normal(size=(50, 5000))
    obs = rng.normal(size=5000)
    assert spread_error_ratio(members, obs) == pytest.approx(1.0, abs=0.1)


def test_spread_error_ratio_guards():
    members = np.array([[0.0, 0.0], [2.0, 2.0]])
    obs = np.array([1.0, 1.0])  # ensemble mean is exact -> zero error
    assert math.isinf(spread_error_ratio(members, obs))
    flat = np.array([[1.0, 1.0], [1.0, 1.0]])
    assert math.isnan(spread_error_ratio(flat, obs))
    with pytest.raises(ValueError):
        spread_error_ratio(np.zeros((1, 2)), obs)


def test_crpss_scalar_and_array_inputs():
    assert crpss(0.5, 1.0) == pytest.approx(0.5)
    assert crpss(np.array([0.2, 0.4]), np.array([0.6, 0.6])) == pytest.approx(0.5)
    assert math.isnan(crpss(0.0, 0.0))
    # degenerate reference -> nan, not -inf
    assert math.isnan(crpss(1.0, 0.0))
