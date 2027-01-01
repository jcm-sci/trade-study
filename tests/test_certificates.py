"""Tests for decision certificates from interval bounds."""

from __future__ import annotations

import dataclasses
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from scipy import stats

from trade_study import (
    ContrastBounds,
    Direction,
    Observable,
    ResultsTable,
    WeightDomain,
    certify_absolute_dominance,
    certify_choice,
    certify_regions,
    contrast_bounds,
    gaussian_selection,
    preference_regions,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray

MIXED = [
    Observable("cost", Direction.MINIMIZE),
    Observable("delay", Direction.MINIMIZE),
    Observable("cover", Direction.MAXIMIZE),
]
NAMES = [o.name for o in MIXED]
RANKED = WeightDomain.ranked([2, 0], 3)


def _known(scores: NDArray[np.float64], width: float = 0.0) -> ContrastBounds:
    return ContrastBounds.from_intervals(
        scores - width, scores + width, NAMES, confidence=1.0
    )


def _rows(results: ResultsTable, n_reps: int) -> ResultsTable:
    """Keep the first replicates, as at an interim look.

    Returns:
        The results of these replicates.
    """
    keep = [i for i, row in enumerate(results.metadata) if row["rep"] < n_reps]
    return ResultsTable(
        configs=[results.configs[i] for i in keep],
        scores=results.scores[keep],
        observable_names=results.observable_names,
        metadata=[results.metadata[i] for i in keep],
    )


@pytest.mark.parametrize("domain", [None, RANKED], ids=["simplex", "ranked"])
def test_known_scores_give_the_true_regret(domain: WeightDomain | None) -> None:
    """Bounds without width give the largest regret over a dense set of weights."""
    rng = np.random.default_rng(1)
    scores = rng.normal(size=(6, 3))
    losses = scores * [1, 1, -1]
    weights = np.vstack([np.eye(3), rng.dirichlet(np.ones(3), 20_000)])
    if domain is not None:
        weights = weights[weights[:, 2] >= weights[:, 0]]
    weighted = weights @ losses.T
    regrets = (weighted - weighted.min(axis=1, keepdims=True)).max(axis=0)
    regions = preference_regions(scores, MIXED, domain=domain)
    for i, regret in enumerate(regrets):
        found = certify_choice(_known(scores), MIXED, i, domain=domain)
        assert regret - 1e-12 <= found.regret <= regret + 0.05
        np.testing.assert_array_equal(found.dominates, regions.dominates[i])
        at = found.limiting_weight @ (losses[i] - losses[found.limiting])
        assert found.regret == pytest.approx(at)
        tight = certify_choice(
            _known(scores), MIXED, i, domain=domain, epsilon=found.regret
        )
        assert tight.certified
        assert tight.unresolved == ()


def test_known_scores_certify_every_cell() -> None:
    """Without uncertainty the whole partition is certified without tolerance."""
    for epsilon in (0.0, 0.2):
        scores = np.random.default_rng(2).normal(size=(8, 3))
        regions = preference_regions(scores, MIXED, epsilon=epsilon)
        found = certify_regions(_known(scores), MIXED, regions)
        np.testing.assert_array_equal(found.certified, regions.potentially_optimal)
        np.testing.assert_array_equal(found.near_optimal_set, regions.near_optimal_set)
        losses = regions.losses @ found.witnesses[found.near_optimal_set].T
        regret = losses[found.near_optimal_set].diagonal() - losses.min(axis=0)
        assert np.all(regret <= epsilon + 1e-9)
        for cell, certificate in zip(regions.cells, found.cells, strict=True):
            assert (certificate is None) == (len(cell) == 0)


def test_wider_contrasts_weaken_the_certificate() -> None:
    """The regret grows with the width, and the open comparisons are listed."""
    scores = np.random.default_rng(3).normal(size=(5, 3))
    found = [certify_choice(_known(scores, w), MIXED, 2) for w in (0.0, 0.1, 0.5)]
    regrets = [c.regret for c in found]
    assert regrets == sorted(regrets)
    for narrow, wide in pairwise(found):
        assert set(narrow.unresolved) <= set(wide.unresolved)
        assert np.all(narrow.contrasts <= wide.contrasts)
    last = found[-1]
    assert last.unresolved[0] == last.limiting
    assert list(last.contrasts[list(last.unresolved)]) == sorted(
        last.contrasts[list(last.unresolved)], reverse=True
    )


@pytest.mark.parametrize("method", ["ellipsoid", "gaussian"])
def test_region_bound_covers_its_interior(method: str) -> None:
    """No weight in a region has a larger bound than the certificate reports."""
    fixture = gaussian_selection(3, 3, seed=5, objective_correlation=-0.4)
    bounds = contrast_bounds(fixture.sample(40, seed=6), method=method)  # type: ignore[arg-type]
    rng = np.random.default_rng(7)
    observables = list(fixture.observables)
    regions = preference_regions(fixture.means, observables)
    for i, cell in enumerate(regions.cells):
        if not len(cell):
            continue
        whole = certify_regions(bounds, observables, regions).cells[i]
        assert whole is not None
        for weight in rng.dirichlet(np.ones(len(cell)), 40) @ cell:
            for (a, b), pair in bounds._pairs.items():  # ruff: ignore[private-member-access]
                if i in {a, b}:
                    low, high = pair.weighted(weight)
                    bound = high if i == a else -low
                    assert bound <= whole.contrasts[b if i == a else a] + 1e-12


def _monitor(method: str, run: int) -> tuple[bool, bool, bool]:
    """Look four times at a study, and choose the weights from the results.

    The first two alternatives are almost equal. The third is better than both by a
    little more than the tolerance, in every objective.

    Returns:
        Whether a certificate was ever wrong for the first alternative over a region
        that was chosen from the results, or for any cell of the estimated partition;
        and whether the best alternative was certified at the last look.
    """
    epsilon = 0.3
    means = np.zeros((3, 3))
    means[2] = -epsilon - 1e-6
    fixture = dataclasses.replace(
        gaussian_selection(3, 3, seed=0, objective_correlation=0.5), means=means
    )
    observables = list(fixture.observables)
    results = fixture.sample(120, seed=run)
    wrong = [False, False]
    for look in (15, 30, 60, 120):
        seen = _rows(results, look)
        bounds = contrast_bounds(seen, method=method, confidence=0.8)  # type: ignore[arg-type]
        scores = seen.scores.reshape(3, look, 3).mean(axis=1)
        order = np.argsort(scores[0] - scores[2])
        narrow = WeightDomain.ranked([int(k) for k in order], 3)
        choice = certify_choice(bounds, observables, 0, domain=narrow, epsilon=epsilon)
        wrong[0] |= choice.certified
        regions = preference_regions(scores, observables, epsilon=epsilon)
        wrong[1] |= bool(
            certify_regions(bounds, observables, regions).certified[:2].any()
        )
    best = certify_choice(bounds, observables, 2, epsilon=epsilon)
    return wrong[0], wrong[1], best.certified


@pytest.mark.parametrize("method", ["ellipsoid", "gaussian"])
def test_false_certificates_while_monitoring(method: str) -> None:
    """Errors stay below the nominal 20% when the weights follow the results."""
    choice, cells, best = np.mean([_monitor(method, run) for run in range(40)], axis=0)
    assert choice <= 0.2
    assert cells <= 0.2
    assert best > 0.8


@pytest.mark.parametrize("method", ["ellipsoid", "gaussian"])
def test_error_rate_when_one_objective_decides(method: str) -> None:
    """A single wrong objective gives a false certificate, but not too often."""
    fixture = dataclasses.replace(
        gaussian_selection(2, 2, seed=0), means=np.array([[0.3, 0.3], [0.0, 0.0]])
    )
    observables = list(fixture.observables)
    corners = [
        WeightDomain(np.array([row]), np.zeros(1)) for row in ([1.0, 0.0], [0.0, 1.0])
    ]
    wrong = 0
    runs = 150
    for run in range(runs):
        results = fixture.sample(60, seed=run)
        found = [
            certify_choice(
                contrast_bounds(_rows(results, look), method=method, confidence=0.6),  # type: ignore[arg-type]
                observables,
                0,
                domain=corner,
                epsilon=0.3 - 1e-6,
            ).certified
            for look in (10, 20, 30, 45, 60)
            for corner in corners
        ]
        wrong += any(found)
    assert 0 < wrong / runs <= 0.4


def test_rounded_zero_weight_with_an_infinite_bound() -> None:
    """A weight of zero with a rounding error does not turn into certainty."""
    domain = WeightDomain(
        np.array([[0.1, 0, 0], [1.4, -0.6, 0.8], [0.5, 0.6, -1.8]]),
        np.array([0, 0.3, 0.45]),
    )
    low = np.array([[-np.inf, 5.0, 5.0], [-np.inf, 0.0, 0.0]])
    high = np.array([[np.inf, 5.0, 5.0], [np.inf, 0.0, 0.0]])
    observables = [Observable(name, Direction.MINIMIZE) for name in NAMES]
    bounds = ContrastBounds.from_intervals(low, high, NAMES, confidence=0.9)
    found = certify_choice(bounds, observables, 0, domain=domain, epsilon=1.0)
    assert found.regret == pytest.approx(5.0)
    assert not found.certified
    assert not found.dominates.any()


def test_slack_ignores_objectives_without_weight() -> None:
    """A huge difference in an excluded objective does not hide a real one."""
    scores = np.array([[1e12, 0.5, 0.5], [0.0, 0.0, 0.0]])
    observables = [Observable(name, Direction.MINIMIZE) for name in NAMES]
    domain = WeightDomain(np.array([[1.0, 0.0, 0.0]]), np.zeros(1))
    found = certify_choice(_known(scores), observables, 0, domain=domain, epsilon=0.1)
    assert not found.certified


def test_infeasible_alternatives_are_not_compared() -> None:
    """An excluded alternative neither gets a certificate nor prevents one."""
    scores = np.array([[0.0, 0.0, 9.0], [1.0, 2.0, 1.0], [2.0, 1.0, 1.0]])
    mask = np.array([False, True, True])
    regions = preference_regions(scores, MIXED, feasible=mask)
    found = certify_regions(_known(scores), MIXED, regions)
    np.testing.assert_array_equal(found.certified, mask)
    np.testing.assert_array_equal(found.near_optimal_set, mask)
    choice = certify_choice(_known(scores), MIXED, 1, feasible=mask, epsilon=1.0)
    assert choice.certified
    assert np.isnan(choice.contrasts[0])
    alone = certify_choice(
        _known(scores), MIXED, 1, feasible=mask & [False, True, False]
    )
    assert alone.certified
    assert alone.limiting is None


def test_constant_objective_is_never_certified() -> None:
    """Nothing is known about a difference that has not varied, if it has weight."""
    fixture = gaussian_selection(2, 3, seed=1)
    results = fixture.sample(30, seed=2)
    results.scores[:, 2] = 1.0
    names = results.observable_names
    observables = [Observable(name, Direction.MINIMIZE) for name in names]
    bounds = contrast_bounds(results)
    assert certify_choice(bounds, observables, 0, epsilon=1e6).regret == np.inf
    without = WeightDomain(np.array([[0.0, 0.0, 1.0]]), np.array([0.0]))
    found = certify_choice(bounds, observables, 0, domain=without, epsilon=1e6)
    assert found.certified


def test_invalid_arguments() -> None:
    """Inputs that do not fit together are refused."""
    scores = np.zeros((3, 3))
    bounds = _known(scores)
    for kwargs, message in (
        ({"alternative": 3}, "below 3"),
        ({"feasible": np.array([False, True, True])}, "feasible one"),
        ({"feasible": [1, 1, 1]}, "boolean"),
        ({"alternative": -1}, "below 3"),
        ({"epsilon": -1.0}, "epsilon"),
        ({"epsilon": np.nan}, "epsilon"),
        ({"observables": MIXED[::-1]}, "in this order"),
        ({"domain": WeightDomain.simplex(2)}, "columns"),
        ({"domain": WeightDomain(np.eye(3), np.zeros(3))}, "empty"),
    ):
        arguments = {"observables": MIXED, "alternative": 0} | kwargs
        with pytest.raises(ValueError, match=message):
            certify_choice(bounds, **arguments)  # type: ignore[arg-type]
    for args, message in (
        ((scores, scores - 1, NAMES, 0.9), "contain a number"),
        ((scores + np.inf, scores + np.inf, NAMES, 0.9), "contain a number"),
        ((scores - np.inf, scores - np.inf, NAMES, 0.9), "contain a number"),
        ((scores * np.nan, scores, NAMES, 0.9), "missing"),
        ((scores, scores, NAMES[:2], 0.9), "shape"),
        ((scores, scores, ["a", "a", "b"], 0.9), "different"),
        ((scores, scores, NAMES, 1.1), "confidence"),
    ):
        with pytest.raises(ValueError, match=message):
            ContrastBounds.from_intervals(*args[:3], confidence=args[3])
    with pytest.raises(ValueError, match="2 alternatives, and bounds have 3"):
        certify_regions(bounds, MIXED, preference_regions(np.eye(3)[:2], MIXED))
    results = gaussian_selection(2, 2, seed=0).sample(3, seed=0)
    with pytest.raises(ValueError, match="two observables"):
        contrast_bounds(results, results.observable_names[:1])
    with pytest.raises(ValueError, match="confidence"):
        contrast_bounds(results, confidence=1.0)


def test_absolute_dominance_of_known_scores_is_that_of_the_regions() -> None:
    """Without uncertainty both functions answer the same question."""
    rng = np.random.default_rng(300)
    found = 0
    for k in (2, 3, 4):
        obs = [
            Observable(f"o{j}", Direction.MAXIMIZE if j == 1 else Direction.MINIMIZE)
            for j in range(k)
        ]
        names = [o.name for o in obs]
        for domain in (None, WeightDomain.ranked(list(range(k)), k)):
            scores = rng.uniform(size=(8, k)).round(1)
            known = ContrastBounds.from_intervals(scores, scores, names, confidence=1.0)
            actual = certify_absolute_dominance(known, obs, domain=domain)
            regions = preference_regions(scores, obs, domain=domain)
            np.testing.assert_array_equal(actual, regions.absolute_dominates)
            found += actual.sum()
            mask = np.arange(8) % 2 == 0
            part = certify_absolute_dominance(known, obs, domain=domain, feasible=mask)
            np.testing.assert_array_equal(part, actual & mask[:, None] & mask)
    assert found > 10


def test_absolute_dominance_is_stronger_than_dominance() -> None:
    """An alternative can be better at every weight, but not at different weights."""
    obs = [Observable(name, Direction.MINIMIZE) for name in ("a", "b")]
    scores = np.array([[0.0, 2.0], [1.0, 3.0]])
    known = ContrastBounds.from_intervals(scores, scores, ["a", "b"], confidence=1.0)
    assert certify_choice(known, obs, 0).dominates[1]
    assert not certify_absolute_dominance(known, obs).any()
    narrow = WeightDomain(np.array([[1.0, 0.0], [-1.0, 0.0]]), np.array([0.6, -0.4]))
    assert certify_absolute_dominance(known, obs, domain=narrow).tolist() == [
        [False, True],
        [False, False],
    ]


def test_absolute_dominance_ignores_objectives_without_weight() -> None:
    """Infinite bounds matter only for objectives that have weight."""
    obs = [
        Observable("loss", Direction.MINIMIZE),
        Observable("gain", Direction.MAXIMIZE),
    ]
    low = np.array([[0.1, 0.8], [0.5, 0.1]])
    high = np.array([[0.3, 0.9], [0.6, 0.4]])
    only_loss = WeightDomain(np.array([[0.0, 1.0]]), np.array([0.0]))
    for end, expected in ((high[0, 0], True), (0.5, False), (np.inf, False)):
        upper = high.copy()
        upper[0, 0] = end
        bounds = ContrastBounds.from_intervals(
            low, upper, ["loss", "gain"], confidence=0.9
        )
        actual = certify_absolute_dominance(bounds, obs, domain=only_loss)
        assert bool(actual[0, 1]) is expected
        assert not actual[1].any()
    low[0, 1], high[1, 1] = -np.inf, np.inf
    unknown = ContrastBounds.from_intervals(low, high, ["loss", "gain"], confidence=0.9)
    assert certify_absolute_dominance(unknown, obs, domain=only_loss)[0, 1]
    assert not certify_absolute_dominance(unknown, obs).any()


def test_absolute_dominance_with_intervals_matches_a_brute_force() -> None:
    """The unfavourable end depends on the direction of each objective."""
    obs = [
        Observable("loss", Direction.MINIMIZE),
        Observable("gain", Direction.MAXIMIZE),
    ]
    names = ["loss", "gain"]
    only_gain = WeightDomain(np.array([[1.0, 0.0]]), np.array([0.0]))
    for low, high, expected in (
        ([[0.0, 0.0], [0.0, 0.1]], [[0.1, 0.9], [0.1, 0.2]], False),
        ([[0.0, 0.7], [0.0, 0.1]], [[0.1, 0.9], [0.1, 0.2]], True),
    ):
        bounds = ContrastBounds.from_intervals(
            np.array(low), np.array(high), names, confidence=0.9
        )
        actual = certify_absolute_dominance(bounds, obs, domain=only_gain)
        assert actual.tolist() == [[False, expected], [False, False]]
    rng = np.random.default_rng(302)
    found = 0
    for _ in range(30):
        lower = rng.uniform(size=(6, 2))
        upper = lower + rng.uniform(0.0, 0.2, size=(6, 2))
        ends = np.sort(rng.uniform(size=2))
        domain = WeightDomain(
            np.array([[1.0, 0.0], [-1.0, 0.0]]), np.array([ends[1], -ends[0]])
        )
        weights = np.stack([ends, 1 - ends])
        worst = np.column_stack([upper[:, 0], -lower[:, 1]]) @ weights
        best = np.column_stack([lower[:, 0], -upper[:, 1]]) @ weights
        bounds = ContrastBounds.from_intervals(lower, upper, names, confidence=0.9)
        actual = certify_absolute_dominance(bounds, obs, domain=domain)
        expected = worst.max(axis=1)[:, None] < best.min(axis=1)[None]
        np.testing.assert_array_equal(actual, expected)
        found += actual.sum()
    assert found > 50


def test_absolute_dominance_is_rarely_wrong_for_regions_chosen_from_results() -> None:
    """The region with the most favourable estimates is chosen in every study."""
    obs = [Observable(name, Direction.MINIMIZE) for name in ("a", "b")]
    means = np.array([[0.5, 0.5], [0.5, 0.5], [0.52, 0.48]])
    edges = np.linspace(0.0, 1.0, 11)
    domains = [
        WeightDomain(np.array([[1.0, 0.0], [-1.0, 0.0]]), np.array([b, -a]))
        for a, b in pairwise(edges)
    ]
    sd, confidence = 0.1, 0.6
    half = sd * stats.norm.isf((1 - confidence) / (2 * means.size))
    rng = np.random.default_rng(3)
    wrong = 0
    for _ in range(300):
        seen = rng.normal(means, sd)
        bounds = ContrastBounds.from_intervals(
            seen - half, seen + half, ["a", "b"], confidence=confidence
        )
        claims = [certify_absolute_dominance(bounds, obs, domain=d) for d in domains]
        truths = [_truly_dominates(means, d) for d in domains]
        wrong += any(np.any(c & ~t) for c, t in zip(claims, truths, strict=True))
    assert 0 < wrong <= 0.4 * 300


def _truly_dominates(
    means: NDArray[np.float64], domain: WeightDomain
) -> NDArray[np.bool_]:
    weights = np.linspace(-domain.rhs[1], domain.rhs[0], 50)
    losses = means @ np.stack([weights, 1 - weights])
    return np.asarray(losses.max(axis=1)[:, None] < losses.min(axis=1)[None])


def test_absolute_dominance_refuses_bounds_on_differences() -> None:
    """These bounds do not compare alternatives at different weights."""
    fixture = gaussian_selection(3, 2, seed=1)
    obs = list(fixture.observables)
    bounds = contrast_bounds(fixture.sample(20, seed=1))
    with pytest.raises(ValueError, match="different weights"):
        certify_absolute_dominance(bounds, obs)
    scores = np.zeros((2, 2))
    known = ContrastBounds.from_intervals(
        scores, scores, [o.name for o in obs], confidence=1.0
    )
    with pytest.raises(ValueError, match="columns"):
        certify_absolute_dominance(known, obs, domain=WeightDomain.simplex(3))
    with pytest.raises(ValueError, match="feasible"):
        certify_absolute_dominance(known, obs, feasible=[1, 0])


def test_documented_example() -> None:
    """The example certifies its choice, and every certified set is true."""
    page = Path(__file__).parents[1] / "docs" / "api" / "certificates.md"
    code = page.read_text(encoding="utf-8").split("```python\n")[1].split("```")[0]
    scope: dict[str, Any] = {}
    exec(compile(code, str(page), "exec"), scope)  # ruff: ignore[exec-builtin]
    assert scope["statement"]["certified"]
    truth = scope["fixture"].truth(epsilon=0.3).regions
    assert np.all(truth.near_optimal_set[scope["partition"].near_optimal_set])
