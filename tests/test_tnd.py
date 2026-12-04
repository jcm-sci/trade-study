"""Tests for test-negative design calculations (#247)."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
from scipy import stats
from scipy.stats.contingency import odds_ratio

from trade_study import (
    conditional_power,
    events_required,
    tnd_cases_required,
    tnd_efficacy_interval,
    tnd_power,
)


@pytest.mark.parametrize(
    "counts", [(10, 60, 120, 240), (0, 25, 40, 100), (25, 25, 10, 100), (3, 40, 2, 9)]
)
def test_interval_matches_scipy_conditional_odds_ratio(
    counts: tuple[int, int, int, int],
) -> None:
    a, n1, b, n0 = counts
    result = tnd_efficacy_interval(a, n1, b, n0, margin=0.2, confidence=0.9)
    reference = odds_ratio(np.array([[a, n1 - a], [b, n0 - b]]), kind="conditional")
    interval = reference.confidence_interval(confidence_level=0.9)
    assert result.odds_ratio == pytest.approx(float(reference.statistic))
    assert result.lower == pytest.approx(1 - float(interval.high))
    assert result.upper == pytest.approx(1 - float(interval.low))
    assert result.success == (result.lower > 0.2)


def test_interval_degenerate_margins_never_succeed() -> None:
    for counts in [(0, 30, 0, 90), (30, 30, 90, 90), (0, 0, 10, 20), (1, 5, 0, 0)]:
        result = tnd_efficacy_interval(*counts)
        assert math.isnan(result.estimate)
        assert not result.success
    with pytest.raises(ValueError, match="exceed"):
        tnd_efficacy_interval(6, 5, 0, 10)
    with pytest.raises(ValueError, match="margin"):
        tnd_efficacy_interval(1, 5, 3, 10, margin=1.0)


@pytest.mark.parametrize(
    ("cases", "controls", "margin"), [(12, 24, 0.0), (10, 35, 0.3)]
)
def test_power_equals_brute_force_enumeration(
    cases: int, controls: int, margin: float
) -> None:
    c, ve = 0.45, 0.75
    p1 = c * (1 - ve) / (1 - c + c * (1 - ve))
    brute = sum(
        stats.binom.pmf(a, cases, p1)
        * stats.binom.pmf(b, controls, c)
        * tnd_efficacy_interval(a, cases, b, controls, margin=margin).success
        for a, b in itertools.product(range(cases + 1), range(controls + 1))
    )
    exact = tnd_power(cases, controls, control_coverage=c, efficacy=ve, margin=margin)
    assert exact == pytest.approx(brute, abs=1e-9)


def test_power_agrees_with_monte_carlo() -> None:
    rng = np.random.default_rng(17)
    cases, controls, c, ve, reps = 30, 90, 0.5, 0.75, 600
    p1 = c * (1 - ve) / (1 - c + c * (1 - ve))
    hits = sum(
        tnd_efficacy_interval(
            int(rng.binomial(cases, p1)),
            cases,
            int(rng.binomial(controls, c)),
            controls,
        ).success
        for _ in range(reps)
    )
    exact = tnd_power(cases, controls, control_coverage=c, efficacy=ve)
    assert abs(hits / reps - exact) < 4 * math.sqrt(exact * (1 - exact) / reps)


@pytest.mark.parametrize(
    ("cases", "controls", "c", "margin"),
    [(20, 20, 0.5, 0.0), (40, 160, 0.3, 0.3), (60, 120, 0.8, 0.0), (15, 150, 0.1, 0.2)],
)
def test_type_one_error_at_the_margin_is_at_most_alpha(
    cases: int, controls: int, c: float, margin: float
) -> None:
    size = tnd_power(
        cases, controls, control_coverage=c, efficacy=margin, margin=margin
    )
    assert size <= 0.025 + 1e-12


def test_cases_required_is_stable_and_approaches_the_case_split_design() -> None:
    required = tnd_cases_required(0.8, control_coverage=0.5, controls_per_case=4)
    for cases in range(required, required + 11):
        assert tnd_power(cases, 4 * cases, control_coverage=0.5, efficacy=0.8) >= 0.9
    many = tnd_cases_required(0.8, control_coverage=0.5, controls_per_case=20)
    split = events_required(0.8, rho=1.0)
    assert split <= many < required
    assert many - split <= 0.15 * split + 1
    assert conditional_power(split, 0.8) >= 0.9


def test_cases_required_searches_up_to_a_limit_that_is_not_a_power_of_two() -> None:
    kwargs = {"control_coverage": 0.5, "controls_per_case": 2}
    assert tnd_cases_required(0.9, max_cases=24, **kwargs) == 21
    with pytest.raises(ValueError, match="No case count"):
        tnd_cases_required(0.9, max_cases=20, **kwargs)


def test_cases_required_validation() -> None:
    with pytest.raises(ValueError, match="controls_per_case"):
        tnd_cases_required(0.8, control_coverage=0.5, controls_per_case=0.0)
    with pytest.raises(ValueError, match="No case count"):
        tnd_cases_required(0.1, control_coverage=0.5, margin=0.3, max_cases=16)
