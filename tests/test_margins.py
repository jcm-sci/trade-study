"""Decision margins, stability radii and margin profiles (issue #272)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from trade_study import (
    Direction,
    Observable,
    PreferencePolicy,
    ResultsTable,
    WeightDomain,
    decision_margins,
    margin_profile,
    preference_regions,
    preference_sweep,
)

if TYPE_CHECKING:
    from collections.abc import Callable


def _minimize(k: int) -> list[Observable]:
    return [Observable(f"o{i}", Direction.MINIMIZE) for i in range(k)]


def _law(name: str, k: int) -> Callable[[np.random.Generator, int], np.ndarray]:
    """Independent sampler for a named law, to force Monte Carlo.

    Returns:
        Callable accepted as a custom preference law.
    """

    def draw(rng: np.random.Generator, n: int) -> np.ndarray:
        z = (
            rng.exponential(size=(n, k))
            if name == "simplex"
            else np.abs(rng.normal(size=(n, k)))
        )
        return z / z.sum(axis=1, keepdims=True)

    return draw


def test_hand_checked_margins_with_mixed_directions() -> None:
    """Margins use losses oriented by direction and weights summing to one."""
    observables = [
        Observable("cost", Direction.MINIMIZE),
        Observable("gain", Direction.MAXIMIZE),
    ]
    scores = [[1.0, 4.0], [2.0, 6.0], [0.0, 0.0]]
    # weights 1:1 -> losses -1.5, -2, 0; weights 9:1 -> 0.5, 1.2, 0
    report = decision_margins(scores, observables, [[2, 2], [9, 1]])
    np.testing.assert_allclose(report.weights, [[0.5, 0.5], [0.9, 0.1]])
    assert report.choice.tolist() == [1, 2]
    assert report.runner_up.tolist() == [0, 0]
    np.testing.assert_allclose(report.margin, [0.5, 0.5])
    np.testing.assert_allclose(report.radius, [0.25, 0.25])


def test_ties_single_and_no_eligible_alternatives() -> None:
    """Degenerate cases are explicit, not errors or arbitrary numbers."""
    obs = _minimize(2)
    tie = decision_margins([[1, 0], [1, 0], [2, 2]], obs, [1, 1])
    assert (tie.choice[0], tie.runner_up[0]) == (0, 1)
    assert tie.margin[0] == tie.radius[0] == 0
    single = decision_margins(
        [[1, 0], [0, 0], [np.nan, 0]], obs, [1, 1], feasible=[True, False, True]
    )
    assert (single.choice[0], single.runner_up[0]) == (0, -1)
    assert np.isinf(single.margin[0])
    assert np.isinf(single.radius[0])
    none = decision_margins([[np.nan, 0]], obs, [1, 1])
    assert (none.choice[0], none.runner_up[0]) == (-1, -1)
    assert np.isnan(none.margin[0])


def test_margin_matches_brute_force_and_ignores_common_offsets() -> None:
    """Large shared offsets cancel before weighting."""
    rng = np.random.default_rng(0)
    scores = rng.random((15, 4))
    weights = rng.dirichlet(np.ones(4), size=300)
    report = decision_margins(scores, _minimize(4), weights * 7)
    ordered = np.sort(weights @ scores.T, axis=1)
    np.testing.assert_allclose(report.margin, ordered[:, 1] - ordered[:, 0], atol=1e-14)
    shifted = decision_margins(scores + 1e6, _minimize(4), weights)
    np.testing.assert_array_equal(shifted.choice, report.choice)
    np.testing.assert_allclose(shifted.margin, report.margin, atol=1e-9)


def test_radius_is_safe_below_and_sharp_at_the_boundary() -> None:
    """No smaller error changes the choice; the adversarial one just above does."""
    rng = np.random.default_rng(1)
    obs = _minimize(3)
    for _ in range(100):
        scores = rng.random((6, 3))
        weight = rng.dirichlet(np.ones(3))
        base = decision_margins(scores, obs, weight)
        radius, best, second = base.radius[0], base.choice[0], base.runner_up[0]
        signs = rng.choice([-1.0, 1.0], size=(50, *scores.shape))
        worst = np.zeros_like(scores)
        worst[best], worst[second] = 1.0, -1.0
        for error in [*signs, worst]:
            below = decision_margins(scores + 0.999 * radius * error, obs, weight)
            assert below.choice[0] == best
        above = decision_margins(scores + 1.001 * radius * worst, obs, weight)
        assert above.choice[0] == second


@pytest.mark.parametrize(
    "weights",
    [[1.0], [[1.0, 2.0, 3.0]], [0.0, 0.0], [-1.0, 2.0], [np.nan, 1.0], [np.inf, 1.0]],
)
def test_invalid_weights_are_refused(weights: Any) -> None:
    """Shapes, signs and totals are checked."""
    with pytest.raises(ValueError, match=r"[Ww]eights"):
        decision_margins([[0, 1], [1, 0]], _minimize(2), weights)


@pytest.mark.parametrize("k", [2, 3])
@pytest.mark.parametrize("law", ["simplex", "sphere"])
@pytest.mark.parametrize("ranked", [False, True])
def test_exact_profile_matches_sampled_margins(k: int, law: str, *, ranked: bool):
    """Exact shares agree with an independent sampler, with a duplicate winner."""
    rng = np.random.default_rng(k)
    scores = rng.random((9, k))
    scores[4] = scores[scores.sum(axis=1).argmin()]
    domain = WeightDomain.ranked(list(range(k)), k) if ranked else None
    regions = preference_regions(scores, _minimize(k), domain=domain)
    thresholds = [0.0, 0.01, 0.05, 0.2, 0.7]
    exact = margin_profile(regions, thresholds, measure=law)
    sampled = margin_profile(regions, thresholds, measure=_law(law, k))
    assert exact.exact
    assert not sampled.exact
    assert sampled.measure == "custom"
    assert np.isnan(sampled.slope)
    error = np.maximum(sampled.standard_errors, 1e-5)
    assert np.all(np.abs(exact.probability - sampled.probability) < 4.5 * error)
    assert exact.probability[0] == pytest.approx(exact.tie_probability)
    assert np.all(np.diff(exact.probability) >= -1e-12)


def test_excluded_rows_keep_original_indices_and_lowest_index_ties() -> None:
    """Indices refer to the caller's rows, and tied runners-up take the lowest."""
    scores = [[0.0, 0.0], [np.nan, 0.0], [3.0, 3.0], [1.0, 1.0], [2.0, 2.0], [2.0, 2.0]]
    feasible = [False, True, True, True, True, True]
    report = decision_margins(scores, _minimize(2), [1, 1], feasible=feasible)
    assert (report.choice[0], report.runner_up[0]) == (3, 4)


def test_weights_are_not_modified_and_may_be_huge() -> None:
    """The caller's array is untouched, read-only input works, sums may overflow."""
    weights = np.array([[2.0, 2.0], [9.0, 1.0]])
    before = weights.copy()
    weights.setflags(write=False)
    report = decision_margins(np.eye(2), _minimize(2), weights)
    np.testing.assert_array_equal(weights, before)
    np.testing.assert_allclose(report.margin, [0.0, 0.8])
    huge = decision_margins(np.eye(2), _minimize(2), [1.7e308, 1.7e308])
    np.testing.assert_allclose(huge.weights, [[0.5, 0.5]])


def test_constant_margin_counts_at_its_own_threshold() -> None:
    """A margin equal to the threshold everywhere is included, however computed."""
    regions = preference_regions([[0.0, 0.0], [0.1, 0.1]], _minimize(2))
    for measure in ("simplex", "sphere", _law("simplex", 2)):
        profile = margin_profile(regions, [0.0999, 0.1], measure=measure)
        assert profile.probability.tolist() == [0.0, 1.0]


@pytest.mark.parametrize("penalty", [1e12, 1e16, 1e30])
def test_an_irrelevant_huge_score_does_not_blur_the_profile(penalty: float) -> None:
    """Roundoff is judged from the two alternatives compared, on both paths."""
    regions = preference_regions(
        [[0, 1], [1, 0], [penalty, penalty]], _minimize(2), n_samples=10
    )
    thresholds = [0, 0.1, 0.5]
    exact = margin_profile(regions, thresholds)
    np.testing.assert_allclose(exact.probability, thresholds, atol=1e-9)
    assert exact.slope == pytest.approx(1.0)
    sampled = margin_profile(
        regions, thresholds, measure=_law("simplex", 2), n_samples=40_000
    )
    np.testing.assert_allclose(sampled.probability, thresholds, atol=0.012)


def test_sampler_scale_does_not_scale_margins() -> None:
    """Weights from a custom sampler are used as proportions."""
    regions = preference_regions(np.eye(2), _minimize(2))
    scaled = margin_profile(
        regions, [0.2], measure=lambda rng, n: 10 * rng.dirichlet([1.0, 1.0], size=n)
    )
    p = 0.2
    assert abs(scaled.probability[0] - p) < 4.5 * scaled.standard_errors[0]
    assert scaled.standard_errors[0] == pytest.approx(
        np.sqrt(p * (1 - p) / 200_000), rel=0.05
    )


@pytest.mark.parametrize(
    ("scores", "ranked", "slope"),
    [
        ([[0, 0], [0, 1]], False, 1.0),  # tie where the second weight is 0
        ([[0, 0, 0], [0, 0, 1], [0, 1, 0]], False, 4.0),
        ([[0, 1], [1, 0]], True, 1.0),  # tie at the edge of a ranked domain
        ([[0, 1], [0.5, 0.5], [1, 0]], False, 2.0),  # optimal at one point only
    ],
)
def test_slope_with_shared_score_values(
    scores: list[list[float]], slope: float, *, ranked: bool
) -> None:
    """Ties on boundaries and non-neighbouring runners-up count."""
    k = len(scores[0])
    domain = WeightDomain.ranked(list(range(k)), k) if ranked else None
    regions = preference_regions(scores, _minimize(k), domain=domain)
    assert margin_profile(regions, [0.1]).slope == pytest.approx(slope)


@pytest.mark.parametrize("k", [2, 3])
@pytest.mark.parametrize("law", ["simplex", "sphere"])
def test_slope_matches_finite_differences_on_integer_scores(k: int, law: str) -> None:
    """Shared values, duplicates and boundary ties occur throughout."""
    rng = np.random.default_rng(10 * k)
    for case in range(40):
        scores = rng.integers(0, 4, size=(6, k)).astype(float)
        domain = WeightDomain.ranked(list(range(k)), k) if case % 2 else None
        regions = preference_regions(scores, _minimize(k), domain=domain)
        profile = margin_profile(regions, [1e-6], measure=law)
        step = (profile.probability[0] - profile.tie_probability) / 1e-6
        # a tie at a single corner adds a term of order t, here near 1e-6
        assert profile.slope == pytest.approx(step, rel=1e-3, abs=1e-4)


@pytest.mark.parametrize("k", [2, 3])
@pytest.mark.parametrize("law", ["simplex", "sphere"])
def test_slope_is_the_derivative_at_zero(k: int, law: str) -> None:
    """The facet formula matches a finite difference, with and without a tie."""
    scores = np.vstack([np.eye(k), np.full(k, 0.3), np.full(k, 0.3)])
    for rows in (scores[:-1], scores):
        regions = preference_regions(rows, _minimize(k))
        profile = margin_profile(regions, [1e-6], measure=law)
        step = (profile.probability[0] - profile.tie_probability) / 1e-6
        assert profile.slope == pytest.approx(step, rel=1e-4)
        assert profile.slope > 0
        assert (profile.tie_probability > 0) == (len(rows) == len(scores))


def test_runner_up_dominated_by_the_choice_still_limits_the_margin() -> None:
    """An alternative that is never optimal can still be the runner-up."""
    regions = preference_regions([[0.0, 0.0], [0.1, 0.1], [0.1, 0.3]], _minimize(2))
    profile = margin_profile(regions, [0.05, 0.1001])
    np.testing.assert_allclose(profile.probability, [0.0, 1.0])


def test_dirichlet_profile_and_many_objectives_are_sampled() -> None:
    """Other laws and more objectives report errors and no slope."""
    regions = preference_regions(np.eye(4), _minimize(4), n_samples=1000)
    first = margin_profile(regions, [0.1], n_samples=20_000)
    assert (first.exact, first.n_samples) == (False, 20_000)
    assert first.standard_errors[0] > 0
    again = margin_profile(regions, [0.1], n_samples=20_000)
    np.testing.assert_array_equal(first.probability, again.probability)
    two = preference_regions(np.eye(2), _minimize(2))
    beta = margin_profile(two, [0.2], measure=[2.0, 2.0])
    # |2w - 1| <= 0.2 under Beta(2, 2)
    assert abs(beta.probability[0] - 0.296) < 4 * beta.standard_errors[0]
    assert beta.measure == "dirichlet"


def test_single_alternative_never_has_a_small_margin() -> None:
    """With no competitor the margin is infinite everywhere."""
    regions = preference_regions([[1.0, 2.0]], _minimize(2))
    profile = margin_profile(regions, [0.0, 1e9])
    assert profile.probability.tolist() == [0.0, 0.0]
    assert profile.slope == 0


def test_invalid_profile_arguments_are_refused() -> None:
    """Thresholds, sample counts and empty region sets are checked."""
    regions = preference_regions(np.eye(2), _minimize(2))
    for thresholds in ([], [-0.1], [np.nan], [[0.1]]):
        with pytest.raises(ValueError, match="thresholds"):
            margin_profile(regions, thresholds)
    with pytest.raises(ValueError, match="n_samples"):
        margin_profile(regions, [0.1], n_samples=0)
    empty = preference_regions([[np.nan, 1.0]], _minimize(2))
    with pytest.raises(ValueError, match="eligible"):
        margin_profile(empty, [0.1])


def test_sweep_margins_agree_with_decision_margins() -> None:
    """The sweep property reports margins in its own normalized units."""
    obs = _minimize(2)
    scores = np.array([[0.0, 1.0], [1.0, 0.0], [0.4, 0.4]])
    weights = [[1.0, 1.0], [1.0, 3.0]]
    policy = PreferencePolicy(
        [dict(zip(("o0", "o1"), w, strict=True)) for w in weights], "none"
    )
    configs = [{"d": i} for i in range(3)]
    table = ResultsTable(configs, scores, ["o0", "o1"])
    sweep = preference_sweep(table, obs, policy=policy)
    expected = decision_margins(scores, obs, weights).margin
    np.testing.assert_allclose(sweep.margins, expected)
    one = preference_sweep(
        ResultsTable(configs[:1], scores[:1], ["o0", "o1"]), obs, policy=policy
    )
    assert np.all(np.isinf(one.margins))
    none = preference_sweep(
        ResultsTable(configs[:1], np.full((1, 2), np.nan), ["o0", "o1"]),
        obs,
        policy=policy,
    )
    assert np.all(np.isnan(none.margins))


def test_documented_example() -> None:
    """The margins page runs and supports its stated reading."""
    page = Path(__file__).resolve().parents[1] / "docs/api/margins.md"
    block = re.findall(r"```python\n(.*?)\n```", page.read_text(), re.DOTALL)[0]
    names: dict[str, Any] = {}
    exec(block, names)  # ruff: ignore[exec-builtin] -- trusted repository page
    assert names["report"].choice.tolist() == [3, 0]
    np.testing.assert_allclose(names["report"].radius, [0.005, 0.042], atol=1e-12)
    assert 0 < names["profile"].probability[0] < names["profile"].probability[1] < 1
