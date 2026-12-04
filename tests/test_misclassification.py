"""Tests for imperfect-test helpers (#249)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from trade_study import (
    corrected_prevalence,
    observed_efficacy,
    proportion_interval,
    repeated_test_accuracy,
    tnd_observed_efficacy,
)


def test_corrected_prevalence_maps_the_binomial_interval() -> None:
    result = corrected_prevalence(30, 1000, sensitivity=0.9, specificity=0.99)
    interval = proportion_interval(30, 1000, method="clopper-pearson")
    assert result.estimate == pytest.approx((0.03 + 0.99 - 1) / 0.89)
    assert result.low == pytest.approx(max(0.0, (interval.low - 0.01) / 0.89))
    assert result.high == pytest.approx((interval.high - 0.01) / 0.89)
    assert not result.truncated


def test_corrected_prevalence_clips_below_the_false_positive_floor() -> None:
    result = corrected_prevalence(5, 1000, sensitivity=0.9, specificity=0.99)
    assert result.estimate == pytest.approx(0.0)
    assert result.low == pytest.approx(0.0)
    assert result.truncated
    with pytest.raises(ValueError, match="exceed 1"):
        corrected_prevalence(5, 100, sensitivity=0.5, specificity=0.5)


@pytest.mark.parametrize("prevalence", [0.0, 0.004, 0.03, 0.3])
def test_corrected_prevalence_coverage_inherits_the_apparent_coverage(
    prevalence: float,
) -> None:
    n, se, sp = 400, 0.85, 0.98
    apparent = prevalence * se + (1 - prevalence) * (1 - sp)
    counts = np.arange(n + 1)
    covered = [
        (r := corrected_prevalence(int(k), n, sensitivity=se, specificity=sp)).low
        <= prevalence
        <= r.high
        for k in counts
    ]
    assert float(np.dot(stats.binom.pmf(counts, n, apparent), covered)) >= 0.95 - 1e-12


def test_repeated_test_accuracy_rules() -> None:
    assert repeated_test_accuracy(0.9, 0.99, tests=2) == pytest.approx((0.81, 0.9999))
    assert repeated_test_accuracy(0.9, 0.99, tests=2, rule="any") == pytest.approx((
        0.99,
        0.9801,
    ))
    assert repeated_test_accuracy(0.9, 0.99, tests=1) == pytest.approx((0.9, 0.99))
    with pytest.raises(ValueError, match="rule"):
        repeated_test_accuracy(0.9, 0.99, rule="majority")


def test_observed_efficacy_identity_and_dilution() -> None:
    exact = observed_efficacy(0.7, 0.02, sensitivity=1.0, specificity=1.0)
    assert exact.observed == pytest.approx(0.7)
    assert exact.false_share == pytest.approx(0.0)
    noisy = observed_efficacy(0.7, 0.02, sensitivity=0.9, specificity=0.99)
    assert 0 < noisy.observed < 0.7
    worse = observed_efficacy(0.7, 0.02, sensitivity=0.9, specificity=0.98)
    assert worse.observed < noisy.observed
    assert worse.false_share > noisy.false_share


def test_observed_efficacy_matches_simulated_calls() -> None:
    rng = np.random.default_rng(11)
    n, risk, ve, se, sp = 400_000, 0.02, 0.6, 0.9, 0.995
    expected = observed_efficacy(ve, risk, sensitivity=se, specificity=sp)

    def calls(event_risk: float) -> float:
        events = rng.random(n) < event_risk
        positive = np.where(events, rng.random(n) < se, rng.random(n) > sp)
        return float(positive.mean())

    control, treated = calls(risk), calls((1 - ve) * risk)
    assert control == pytest.approx(expected.control_positive, rel=0.03)
    assert 1 - treated / control == pytest.approx(expected.observed, abs=0.03)


def test_tnd_observed_efficacy_identity_and_specificity_effect() -> None:
    perfect = tnd_observed_efficacy(
        0.8, 0.01, sensitivity=1.0, specificity=1.0, control_coverage=0.4
    )
    assert perfect == pytest.approx(0.8)
    values = [
        tnd_observed_efficacy(
            0.8, 0.01, sensitivity=0.95, specificity=sp, control_coverage=0.4
        )
        for sp in (0.9999, 0.999, 0.99)
    ]
    assert values[0] > values[1] > values[2] > 0


def test_tnd_observed_efficacy_matches_simulated_presenters() -> None:
    rng = np.random.default_rng(5)
    n, ve, pos, c = 2_000_000, 0.8, 0.02, 0.5
    accuracy = {"sensitivity": 0.9, "specificity": 0.995}
    case_share = c * (1 - ve) / (1 - c + c * (1 - ve))
    infected = rng.random(n) < pos
    vaccinated = np.where(infected, rng.random(n) < case_share, rng.random(n) < c)
    positive = np.where(
        infected,
        rng.random(n) < accuracy["sensitivity"],
        rng.random(n) > accuracy["specificity"],
    )
    table = np.array([
        [np.sum(positive & vaccinated), np.sum(positive & ~vaccinated)],
        [np.sum(~positive & vaccinated), np.sum(~positive & ~vaccinated)],
    ])
    simulated = 1 - (table[0, 0] * table[1, 1]) / (table[0, 1] * table[1, 0])
    expected = tnd_observed_efficacy(ve, pos, control_coverage=c, **accuracy)
    assert simulated == pytest.approx(expected, abs=0.02)
