"""Weighted ensembles in score and coverage_curve (issue #286)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from trade_study import coverage_curve, score


def _repeated(values: np.ndarray, counts: np.ndarray, axis: int) -> np.ndarray:
    return np.repeat(values, counts, axis=axis)


def test_importance_weights_recover_nominal_coverage() -> None:
    """Weighted N(0, 4) proposal draws cover N(0, 1) truth at the target level."""
    rng = np.random.default_rng(0)
    truth = rng.normal(size=2000)
    draws = rng.normal(0.0, 2.0, size=(2000, 1000))
    weights = np.exp(-0.375 * draws**2)
    assert score("coverage", draws, truth, level=0.9) > 0.99
    weighted = score("coverage", draws, truth, level=0.9, weights=weights)
    assert abs(weighted - 0.9) < 4 * np.sqrt(0.09 / 2000)
    levels, curve = coverage_curve(draws, truth, np.array([0.5, 0.9]), weights=weights)
    assert curve[1] == weighted
    assert np.all(np.abs(curve - levels) < 4 * np.sqrt(0.25 / 2000))


@pytest.mark.parametrize("metric", ["crps", "energy"])
def test_equal_and_integer_weights_match_unweighted_ensembles(metric: str) -> None:
    """Equal weights change nothing; integer weights repeat members."""
    pytest.importorskip("scoringrules")
    rng = np.random.default_rng(1)
    shape = (6, 9) if metric == "crps" else (6, 9, 3)
    axis = 1
    members = rng.normal(size=shape)
    truth = rng.normal(size=shape[:1] + shape[2:])
    counts = np.array([1, 3, 0, 2, 5, 1, 1, 0, 4])
    assert score(metric, members, truth, weights=np.full(9, 7.0)) == pytest.approx(
        score(metric, members, truth), rel=1e-12
    )
    assert score(metric, members, truth, weights=counts) == pytest.approx(
        score(metric, _repeated(members, counts, axis), truth), rel=1e-12
    )


@pytest.mark.parametrize("level", [0.0, 0.3, 0.5, 0.8, 0.9, 1.0])
def test_weighted_coverage_matches_inverted_cdf_of_repeated_members(
    level: float,
) -> None:
    """Integer weights agree with NumPy's inverted-CDF quantile of repeats."""
    rng = np.random.default_rng(2)
    members = rng.integers(-5, 6, size=(400, 8)).astype(float)  # many ties
    truth = rng.integers(-5, 6, size=400).astype(float)
    counts = np.array([0, 2, 1, 4, 0, 1, 5, 7])  # total 20
    repeated = _repeated(members, counts, 1)
    tail = (1 - level) / 2
    # exact ranks: shift by a fraction of one repeat to avoid roundoff at k/20
    lower = np.quantile(repeated, max(tail - 1e-9, 0.0), axis=1, method="inverted_cdf")
    upper = np.quantile(repeated, 1 - tail - 1e-9, axis=1, method="inverted_cdf")
    expected = np.mean((truth >= lower) & (truth <= upper))
    assert score("coverage", members, truth, level=level, weights=counts) == expected


def test_zero_weight_members_never_bound_an_interval() -> None:
    """The full-level interval spans only members with positive weight."""
    members = np.array([[-9.0, 0.0, 1.0, 9.0]])
    for truth, covered in ((-9.0, 0.0), (0.5, 1.0), (9.0, 0.0)):
        assert (
            score(
                "coverage", members, np.array([truth]), level=1.0, weights=[0, 1, 1, 0]
            )
            == covered
        )


def test_weights_are_scale_free_per_case_and_not_modified() -> None:
    """Rescaling cases, including to extreme magnitudes, changes nothing."""
    rng = np.random.default_rng(3)
    members, truth = rng.normal(size=(5, 7)), rng.normal(size=5)
    weights = rng.random((5, 7))
    before = weights.copy()
    base = score("crps", members, truth, weights=weights)
    factors = np.array([1e-300, 1e-3, 1.0, 1e3, 1e307])[:, None]
    assert score("crps", members, truth, weights=weights * factors) == pytest.approx(
        base, rel=1e-12
    )
    np.testing.assert_array_equal(weights, before)


def test_scalar_case_and_known_values() -> None:
    """One case without a leading axis matches hand calculation."""
    members = np.array([0.0, 1.0])
    # weights 3:1, truth 0: E|X-y| = 1/4, E|X-X'|/2 = 3/16
    assert score("crps", members, np.array(0.0), weights=[3, 1]) == pytest.approx(
        1 / 16
    )
    assert score(
        "energy", members[:, None], np.array([0.0]), weights=[3, 1]
    ) == pytest.approx(1 / 16)


def test_missing_members_are_not_hidden() -> None:
    """A NaN member leaves its case uncovered and its CRPS undefined."""
    members = np.array([[0.0, np.nan, 2.0], [0.0, 1.0, 2.0]])
    truth = np.array([1.0, 1.0])
    for weights in ([1, 1, 1], [1, 0, 1]):
        assert score("coverage", members, truth, weights=weights) == pytest.approx(0.5)
        assert np.isnan(score("crps", members, truth, weights=weights))


@pytest.mark.parametrize(
    ("weights", "message"),
    [
        ([1.0, 1.0], "shape"),
        (np.ones((3, 2)), "shape"),
        ([1.0, -1.0, 1.0], "nonnegative"),
        ([1.0, np.nan, 1.0], "finite"),
        ([1.0, np.inf, 1.0], "finite"),
        ([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0]], "positive total"),
    ],
)
def test_invalid_weights_are_refused(weights: Any, message: str) -> None:
    """Bad shapes, signs, nonfinite values and empty cases raise."""
    members, truth = np.zeros((2, 3)), np.zeros(2)
    with pytest.raises(ValueError, match=message):
        score("crps", members, truth, weights=weights)
    with pytest.raises(ValueError, match=message):
        coverage_curve(members, truth, weights=weights)


@pytest.mark.parametrize("metric", ["rmse", "mae", "wis", "interval", "brier", "other"])
def test_metrics_without_members_refuse_weights(metric: str) -> None:
    """Weights are never silently ignored."""
    with pytest.raises(ValueError, match="only supported"):
        score(metric, np.zeros((2, 3)), np.zeros(2), weights=np.ones(3))


def test_mismatched_truth_is_refused() -> None:
    """Weighted scoring does not broadcast truth over cases."""
    with pytest.raises(ValueError, match="incompatible"):
        score("crps", np.zeros((2, 3)), np.zeros(3), weights=np.ones(3))
    with pytest.raises(ValueError, match="incompatible"):
        score("energy", np.zeros((2, 3, 4)), np.zeros(2), weights=np.ones(3))
    with pytest.raises(ValueError, match="incompatible"):
        coverage_curve(np.zeros((2, 3)), np.zeros(1), weights=np.ones(3))


def test_documented_weighting_example() -> None:
    """The scoring page's example runs and shows the stated contrast."""
    page = Path(__file__).resolve().parents[1] / "docs/api/scoring.md"
    block = re.findall(r"```python\n(.*?)\n```", page.read_text(), re.DOTALL)[0]
    names: dict[str, Any] = {}
    exec(block, names)  # ruff: ignore[exec-builtin] -- trusted repository page
    assert names["ignored"] > 0.98
    assert abs(names["weighted"] - 0.9) < 0.05


@pytest.mark.parametrize("level", [95, 1 + 1e-9, -1e-9, np.nan])
def test_weighted_coverage_refuses_levels_outside_unit_interval(level: float) -> None:
    """A percentage passed as a level must not become a silent score."""
    members, truth = np.array([[0.0, 1.0, 2.0]]), np.array([1.0])
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        score("coverage", members, truth, level=level, weights=np.ones(3))
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        coverage_curve(members, truth, np.array([0.5, level]), weights=np.ones(3))


def test_full_level_keeps_tiny_positive_weights_at_both_ends() -> None:
    """The 100% interval spans every member with positive weight."""
    members = np.arange(5.0)[None]
    weights = [0.0, 1e-18, 1.0, 1e-18, 0.0]
    for truth, covered in ((0.0, 0), (1.0, 1), (3.0, 1), (4.0, 0)):
        value = score(
            "coverage", members, np.array([truth]), level=1.0, weights=weights
        )
        assert value == pytest.approx(covered)


@pytest.mark.parametrize("metric", ["crps", "energy", "coverage"])
def test_unequal_case_weights_match_cases_scored_alone(metric: str) -> None:
    """Weights are normalized within each case, not across cases."""
    rng = np.random.default_rng(4)
    shape = (5, 6, 2) if metric == "energy" else (5, 6)
    members = rng.normal(size=shape)
    truth = rng.normal(size=shape[:1] + shape[2:])
    counts = rng.integers(1, 40, size=(5, 6)) * np.array([[1], [2], [9], [30], [500]])
    alone = [
        score(metric, members[i], truth[i], level=0.6, weights=counts[i])
        for i in range(5)
    ]
    together = score(metric, members, truth, level=0.6, weights=counts)
    assert together == pytest.approx(np.mean(alone), rel=1e-12)


def test_weights_near_the_float_limit_do_not_overflow() -> None:
    """The sum of large valid weights exceeds the float range."""
    members, truth = np.array([[0.0, 1.0, 5.0]]), np.array([2.0])
    huge = score("crps", members, truth, weights=np.full(3, 1.7e308))
    assert huge == pytest.approx(score("crps", members, truth, weights=np.ones(3)))


def test_quantile_slack_is_only_roundoff() -> None:
    """A cumulative weight short of the level by 1e-9 does not reach it."""
    members = np.array([[0.0, 1.0, 2.0]])
    weights = [0.25 - 1e-9, 0.5 + 2e-9, 0.25 - 1e-9]
    assert score(
        "coverage", members, np.array([0.0]), level=0.5, weights=weights
    ) == pytest.approx(0.0)
