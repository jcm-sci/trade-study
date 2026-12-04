"""Tests for rare-event planning: rates, positives and precision (#248)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from trade_study import (
    AccrualPlan,
    expected_events_by_period,
    expected_relative_half_width,
    person_time_for_events,
    person_time_for_positives,
    proportion_interval,
    rate_interval,
    trials_for_positives,
    trials_for_relative_precision,
)


@pytest.mark.parametrize(
    ("events", "time"), [(0, 50.0), (1, 10.0), (7, 400.0), (60, 2.5)]
)
def test_rate_interval_matches_chi_square_formula(events: int, time: float) -> None:
    result = rate_interval(events, time, confidence=0.9)
    low = 0.0 if events == 0 else stats.chi2.ppf(0.05, 2 * events) / 2 / time
    high = stats.chi2.ppf(0.95, 2 * events + 2) / 2 / time
    assert result.low == pytest.approx(low)
    assert result.high == pytest.approx(high)
    assert result.estimate == pytest.approx(events / time)


@pytest.mark.parametrize("mean", [0.05, 0.7, 3.0, 12.0, 40.0])
def test_rate_interval_coverage_is_at_least_nominal(mean: float) -> None:
    time = 100.0
    rate = mean / time
    counts = np.arange(int(stats.poisson.isf(1e-12, mean)) + 2)
    covered = [
        (iv := rate_interval(int(k), time)).low <= rate <= iv.high for k in counts
    ]
    assert float(np.dot(stats.poisson.pmf(counts, mean), covered)) >= 0.95 - 1e-12


def test_person_time_round_trips_with_expected_accrual() -> None:
    total = person_time_for_events(78, 0.01, efficacy=0.7)
    plan = AccrualPlan(enrolled=round(total / 2))
    events = expected_events_by_period(plan, control_rate=0.01, efficacy=0.7, periods=2)
    assert events[-1] == pytest.approx(78.0)


def test_person_time_accounts_for_allocation_and_ascertainment() -> None:
    base = person_time_for_events(40, 0.02, efficacy=0.5, rho=2.0)
    # Treatment person-time 2T/3 has rate 0.01, control T/3 has rate 0.02.
    assert 0.02 * base / 3 + 0.01 * 2 * base / 3 == pytest.approx(40.0)
    halved = person_time_for_events(40, 0.02, efficacy=0.5, rho=2.0, ascertainment=0.5)
    assert halved == pytest.approx(2 * base)
    with pytest.raises(ValueError, match="ascertainment"):
        person_time_for_events(40, 0.02, ascertainment=0.0)


@pytest.mark.parametrize(
    ("p", "k", "assurance"), [(0.003, 10, 0.9), (0.05, 1, 0.95), (0.2, 25, 0.5)]
)
def test_trials_for_positives_is_the_binomial_boundary(
    p: float, k: int, assurance: float
) -> None:
    n = trials_for_positives(p, k, assurance=assurance)
    assert stats.binom.sf(k - 1, n, p) >= assurance
    assert stats.binom.sf(k - 1, n - 1, p) < assurance
    rng = np.random.default_rng(3)
    hits = np.mean(rng.binomial(n, p, size=20_000) >= k)
    assert hits >= assurance - 4 * np.sqrt(assurance * (1 - assurance) / 20_000)


def test_trials_for_positives_edges() -> None:
    assert trials_for_positives(0.1, 0) == 0
    assert trials_for_positives(1.0, 4) == 4
    with pytest.raises(ValueError, match="assurance"):
        trials_for_positives(0.1, 2, assurance=1.0)


def test_person_time_for_positives_meets_the_poisson_assurance() -> None:
    time = person_time_for_positives(0.004, 6, assurance=0.8)
    assert stats.poisson.sf(5, 0.004 * time) == pytest.approx(0.8)
    assert person_time_for_positives(0.004, 0) == pytest.approx(0.0)


@pytest.mark.parametrize("method", ["clopper-pearson", "wilson"])
def test_expected_relative_half_width_averages_over_outcomes(method: str) -> None:
    n, p = 60, 0.05
    brute = sum(
        stats.binom.pmf(k, n, p)
        * ((iv := proportion_interval(k, n, method=method)).high - iv.low)
        / 2
        for k in range(n + 1)
    )
    assert expected_relative_half_width(n, p, method=method) == pytest.approx(
        brute / p, rel=1e-9
    )
    assert expected_relative_half_width(
        6000, p, method=method
    ) < expected_relative_half_width(600, p, method=method)


def test_trials_for_relative_precision_meets_target() -> None:
    n = trials_for_relative_precision(0.003, 0.4)
    assert expected_relative_half_width(n, 0.003) <= 0.4
    assert expected_relative_half_width(n // 2, 0.003) > 0.4
    with pytest.raises(ValueError, match="relative_half_width"):
        trials_for_relative_precision(0.003, 0.0)
