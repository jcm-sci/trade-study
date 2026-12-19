"""Preference-region decomposition: exact geometry, laws, ties and dominance."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from trade_study import (
    Direction,
    Observable,
    PreferenceRegions,
    WeightDomain,
    preference_regions,
)


def _obs(k: int) -> list[Observable]:
    return [Observable(f"f{j}", Direction.MINIMIZE) for j in range(k)]


def _brute(
    losses: np.ndarray, w: np.ndarray, epsilon: float = 0.0
) -> dict[str, np.ndarray]:
    u = w @ losses.T
    best = u.min(axis=1, keepdims=True)
    weak = u <= best
    return {
        "probability": np.bincount(u.argmin(axis=1), minlength=len(losses)) / len(w),
        "strict": (weak & (weak.sum(1, keepdims=True) == 1)).mean(0),
        "weak": weak.mean(0),
        "near": (u - best <= epsilon).mean(0),
    }


def _sphere(rng: np.random.Generator, n: int, k: int) -> np.ndarray:
    z = np.abs(rng.standard_normal((n, k)))
    return z / z.sum(axis=1, keepdims=True)


def _within(estimate: np.ndarray, exact: np.ndarray, n: int) -> None:
    se = np.sqrt(np.clip(exact * (1 - exact), 1e-12, None) / n)
    assert np.all(np.abs(estimate - exact) <= 5 * se + 1e-12)


def test_two_objectives_match_closed_form_breakpoints() -> None:
    rng = np.random.default_rng(0)
    for _ in range(20):
        y = rng.normal(size=(6, 2))
        regions = preference_regions(y, _obs(2))
        assert regions.exact
        # loss along w = (t, 1 - t) is y1 + t (y0 - y1); the lower envelope
        # changes winner where two lines cross on [0, 1]
        crossings = {0.0, 1.0}
        for i, j in itertools.combinations(range(6), 2):
            slope = (y[i, 0] - y[i, 1]) - (y[j, 0] - y[j, 1])
            if slope:
                crossings.add(float((y[j, 1] - y[i, 1]) / slope))
        grid = np.array(sorted(t for t in crossings if 0 <= t <= 1))
        mids = (grid[:-1] + grid[1:]) / 2
        winners = (np.c_[mids, 1 - mids] @ y.T).argmin(axis=1)
        expected = np.zeros(6)
        np.add.at(expected, winners, np.diff(grid))
        np.testing.assert_allclose(regions.probability, expected, atol=1e-12)
        for facet in regions.facets:
            t = facet.vertices[0, 0]
            diff = y[facet.first] - y[facet.second]
            assert abs(diff @ [t, 1 - t]) < 1e-12
            assert any(abs(t - g) < 1e-12 for g in grid)


def test_three_objective_probabilities_agree_with_monte_carlo() -> None:
    rng = np.random.default_rng(1)
    y = rng.normal(size=(9, 3))
    regions = preference_regions(y, _obs(3))
    np.testing.assert_allclose(regions.probability.sum(), 1.0, atol=1e-12)
    n = 1_000_000
    brute = _brute(y, rng.dirichlet(np.ones(3), size=n))
    _within(brute["probability"], regions.probability, n)


def test_cells_partition_domain_and_adjacency_is_symmetric() -> None:
    rng = np.random.default_rng(2)
    y = rng.normal(size=(10, 3))
    regions = preference_regions(y, _obs(3))
    assert regions.probability.sum() == pytest.approx(1.0, abs=1e-12)
    pairs = {(f.first, f.second) for f in regions.facets}
    order = rng.permutation(10)
    permuted = preference_regions(y[order], _obs(3))
    mapped = {
        tuple(sorted((int(order[f.first]), int(order[f.second]))))
        for f in permuted.facets
    }
    assert pairs == mapped
    for facet in regions.facets:
        for index in (facet.first, facet.second):
            a, b = regions.cell_halfspaces(index)
            assert np.all(facet.vertices @ a.T <= b + 1e-9)
        assert facet.size > 0
        assert facet.gap == pytest.approx(
            np.linalg.norm((np.eye(3) - 1 / 3) @ (y[facet.first] - y[facet.second]))
        )
    # every vertex of a cell satisfies its halfspace description
    for index, cell in enumerate(regions.cells):
        if len(cell):
            a, b = regions.cell_halfspaces(index)
            assert np.all(cell @ a.T <= b + 1e-9)
            np.testing.assert_allclose(cell.sum(axis=1), 1.0)


def test_simplex_and_sphere_share_geometry_but_not_probabilities() -> None:
    rng = np.random.default_rng(3)
    y = rng.normal(size=(7, 3))
    flat = preference_regions(y, _obs(3), measure="simplex")
    round_ = preference_regions(y, _obs(3), measure="sphere")
    assert flat.measure == "simplex"
    assert round_.measure == "sphere"
    np.testing.assert_array_equal(flat.potentially_optimal, round_.potentially_optimal)
    assert [(f.first, f.second) for f in flat.facets] == [
        (f.first, f.second) for f in round_.facets
    ]
    for a, b in zip(flat.cells, round_.cells, strict=True):
        np.testing.assert_array_equal(a, b)
    assert not np.allclose(flat.probability, round_.probability)
    n = 1_000_000
    _within(_brute(y, _sphere(rng, n, 3))["probability"], round_.probability, n)
    two = rng.normal(size=(5, 2))
    exact2 = preference_regions(two, _obs(2), measure="sphere")
    _within(_brute(two, _sphere(rng, n, 2))["probability"], exact2.probability, n)


def test_monte_carlo_laws_and_higher_dimensions() -> None:
    rng = np.random.default_rng(4)
    y = rng.normal(size=(8, 4))
    regions = preference_regions(y, _obs(4), n_samples=100_000, seed=5)
    assert not regions.exact
    assert regions.n_samples == 100_000
    brute = _brute(y, rng.dirichlet(np.ones(4), size=400_000))
    se = regions.standard_errors["probability"]
    assert np.all(np.abs(regions.probability - brute["probability"]) <= 6 * se + 3e-3)
    # potentially optimal agrees with Monte Carlo winners (which are a subset)
    assert set(np.flatnonzero(brute["probability"] > 0)) <= set(
        np.flatnonzero(regions.potentially_optimal)
    )
    alpha = np.array([2.0, 1.0, 1.0, 0.5])
    dirichlet = preference_regions(y, _obs(4), measure=alpha, n_samples=50_000)
    assert dirichlet.measure == "dirichlet"
    custom = preference_regions(
        y[:, :3],
        _obs(3),
        measure=lambda g, n: g.dirichlet(np.ones(3), size=n),
        n_samples=200_000,
    )
    exact = preference_regions(y[:, :3], _obs(3))
    assert custom.measure == "custom"
    assert np.all(
        np.abs(custom.probability - exact.probability)
        <= 5 * custom.standard_errors["probability"] + 1e-3
    )


@pytest.mark.parametrize(
    ("epsilon", "near"),
    [(0.0, [0.0, 1.0]), (0.49, [0.0, 1.0]), (0.5, [1.0, 1.0])],
)
def test_sampled_comparisons_preserve_small_loss_differences(
    epsilon: float, near: list[float]
) -> None:
    base = float(2**52)
    scores = [[base + 1, base], [base, base]]
    regions = preference_regions(
        scores,
        _obs(2),
        measure=lambda _rng, n: np.tile([0.5, 0.5], (n, 1)),
        epsilon=epsilon,
        n_samples=4,
    )
    np.testing.assert_array_equal(regions.probability, [0.0, 1.0])
    np.testing.assert_array_equal(regions.probability_strict, [0.0, 1.0])
    np.testing.assert_array_equal(regions.probability_weak, [0.0, 1.0])
    np.testing.assert_array_equal(regions.near_optimal, near)


def test_sampled_comparisons_handle_ties_and_exclusions() -> None:
    base = float(2**52)
    scores = [
        [base - 10, base - 10],
        [base + 100, base + 100],
        [base + 1, base],
        [base, base],
        [base, base],
    ]
    regions = preference_regions(
        scores,
        _obs(2),
        feasible=[False, True, True, True, True],
        measure=lambda _rng, n: np.tile([[0.5, 0.5], [0.0, 1.0]], (n // 2, 1)),
        n_samples=4,
    )
    np.testing.assert_array_equal(regions.probability, [0.0, 0.0, 0.5, 0.5, 0.0])
    np.testing.assert_array_equal(regions.probability_strict, [0.0] * 5)
    np.testing.assert_array_equal(regions.probability_weak, [0.0, 0.0, 0.5, 1.0, 1.0])
    np.testing.assert_array_equal(regions.near_optimal, regions.probability_weak)


def test_ranked_domain_dominance_matches_linear_programs() -> None:
    linprog = pytest.importorskip("scipy.optimize").linprog
    rng = np.random.default_rng(6)
    domain = WeightDomain.ranked([0, 1, 2], 3)
    for _ in range(10):
        y = rng.normal(size=(6, 3))
        regions = preference_regions(y, _obs(3), domain=domain)
        a_ub = np.vstack([domain.matrix])
        for i, j in itertools.permutations(range(6), 2):
            worst = linprog(
                -(y[i] - y[j]),
                A_ub=a_ub,
                b_ub=domain.rhs,
                A_eq=np.ones((1, 3)),
                b_eq=[1.0],
                bounds=[(0, None)] * 3,
            )
            assert regions.dominates[i, j] == (-worst.fun <= 1e-9)
            high = linprog(
                -y[i], A_ub=a_ub, b_ub=domain.rhs, A_eq=np.ones((1, 3)), b_eq=[1.0]
            )
            low = linprog(
                y[j], A_ub=a_ub, b_ub=domain.rhs, A_eq=np.ones((1, 3)), b_eq=[1.0]
            )
            assert regions.absolute_dominates[i, j] == (-high.fun < low.fun - 1e-9)
        # potential optimality equals LP feasibility of each cell
        for i in range(6):
            a, b = regions.cell_halfspaces(i)
            feasible = linprog(
                np.zeros(3),
                A_ub=a,
                b_ub=b,
                A_eq=np.ones((1, 3)),
                b_eq=[1.0],
                bounds=[(None, None)] * 3,
            )
            assert regions.potentially_optimal[i] == (feasible.status == 0)
        # the ranked domain is a sixth of the simplex
        n = 400_000
        w = rng.dirichlet(np.ones(3), size=n)
        w = w[(w[:, 0] >= w[:, 1]) & (w[:, 1] >= w[:, 2])]
        _within(_brute(y, w)["probability"], regions.probability, len(w))
        assert np.all(regions.domain_vertices @ domain.matrix.T <= 1e-12)
        dominated = np.any(regions.dominates & ~regions.dominates.T, axis=0)
        np.testing.assert_array_equal(regions.undominated, ~dominated)


def test_duplicates_bracket_every_tie_breaking_rule() -> None:
    y = np.array([
        [-0.25, -0.25, -0.25],
        [-0.25, -0.25, -0.25],
        [-0.6, 0.5, 0.3],
        [0.4, -0.5, 0.2],
        [0.3, 0.4, -0.6],
    ])
    regions = preference_regions(y, _obs(3))
    assert regions.duplicates == [(0, 1)]
    assert regions.probability_strict[0] == regions.probability_strict[1] == 0
    assert regions.probability_weak[0] == pytest.approx(regions.probability_weak[1])
    reverse = preference_regions(y[::-1], _obs(3)).probability[::-1]
    for rule in (regions.probability, reverse):
        assert np.all(regions.probability_strict <= rule + 1e-12)
        assert np.all(rule <= regions.probability_weak + 1e-12)
    assert regions.probability[0] > 0
    assert reverse[1] == pytest.approx(regions.probability[0])
    assert not any({0, 1} == {f.first, f.second} for f in regions.facets)
    np.testing.assert_allclose(regions.probability.sum(), 1.0)


def test_near_optimal_regions_are_continuous_through_a_tie() -> None:
    base = np.array([[0.2, 0.2, 0.2], [0.2, 0.2, 0.2], [-0.6, 0.5, 0.3]])
    direction = np.array([1.0, -1.0, 0.5])
    values = []
    tied = []
    for s in (-1e-3, -1e-6, 0.0, 1e-6, 1e-3):
        y = base.copy()
        y[1] += s * direction
        regions = preference_regions(y, _obs(3), epsilon=0.1)
        values.append(regions.near_optimal[0])
        tied.append(regions.probability[0])
    assert max(values) - min(values) < 2e-3
    assert max(tied) - min(tied) > 0.1
    rng = np.random.default_rng(7)
    y = rng.normal(size=(6, 3))
    regions = preference_regions(y, _obs(3), epsilon=0.25)
    n = 1_000_000
    brute = _brute(y, rng.dirichlet(np.ones(3), size=n), 0.25)
    _within(brute["near"], regions.near_optimal, n)
    assert regions.near_optimal.sum() > 1
    assert np.all(regions.near_optimal >= regions.probability_weak - 1e-12)
    assert np.all(regions.near_optimal_set >= regions.potentially_optimal)
    mc = preference_regions(y, _obs(3), epsilon=0.25, measure=np.ones(3))
    assert np.all(
        np.abs(mc.near_optimal - regions.near_optimal)
        <= 5 * mc.standard_errors["near_optimal"] + 1e-3
    )


def test_directions_feasibility_and_exclusions() -> None:
    obs = [
        Observable("cost", Direction.MINIMIZE),
        Observable("accuracy", Direction.MAXIMIZE),
    ]
    scores = np.array([[1.0, 0.9], [2.0, 0.99], [np.nan, 1.0], [0.0, 2.0]])
    feasible = np.array([True, True, True, False])
    regions = preference_regions(scores, obs, feasible=feasible)
    np.testing.assert_array_equal(regions.eligible, [True, True, False, False])
    assert regions.probability[2:].tolist() == [0.0, 0.0]
    assert len(regions.cells[2]) == 0
    assert not regions.dominates[:, 2:].any()
    assert not regions.undominated[2:].any()
    np.testing.assert_allclose(regions.losses[0], [1.0, -0.9])
    assert regions.probability.sum() == pytest.approx(1.0)
    with pytest.raises(ValueError, match="eligible"):
        regions.cell_halfspaces(2)


def test_rescaling_an_objective_changes_cells() -> None:
    y = np.array([[0.0, 1.0], [1.0, 0.0]])
    scaled = y * [10.0, 1.0]
    before = preference_regions(y, _obs(2)).probability
    after = preference_regions(scaled, _obs(2)).probability
    assert not np.allclose(before, after)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"scores": [[1.0, 2.0, 3.0]]}, "shape"),
        ({"epsilon": -1.0}, "epsilon"),
        ({"measure": "uniform"}, "measure"),
        ({"measure": [1.0, -1.0]}, "concentration"),
        ({"feasible": [1, 0]}, "boolean"),
        (
            {"domain": WeightDomain(np.array([[1.0, -1.0], [-1.0, 1.0]]), np.zeros(2))},
            "interior",
        ),
        ({"domain": WeightDomain.simplex(3)}, "columns"),
    ],
)
def test_invalid_inputs_are_refused(kwargs: dict[str, object], match: str) -> None:
    arguments: dict[str, object] = {"scores": [[0.0, 1.0], [1.0, 0.0]]}
    arguments.update(kwargs)
    scores = arguments.pop("scores")
    with pytest.raises(ValueError, match=match):
        preference_regions(scores, _obs(2), **arguments)  # type: ignore[arg-type]


def test_weight_domain_validation_and_ranked_rows() -> None:
    with pytest.raises(ValueError, match="distinct"):
        WeightDomain.ranked([0, 0], 3)
    with pytest.raises(ValueError, match="matrix"):
        WeightDomain(np.ones((2, 3)), np.ones(3))
    with pytest.raises(ValueError, match="finite"):
        WeightDomain(np.array([[np.inf, 0.0]]), np.zeros(1))
    assert WeightDomain.simplex(4).matrix.shape == (0, 4)
    assert isinstance(preference_regions([[0.0, 1.0]], _obs(2)), PreferenceRegions)


def test_documented_workflow_executes() -> None:
    """The complete example on the API page runs and matches its prose."""
    import re
    from pathlib import Path
    from typing import Any

    page = Path(__file__).resolve().parents[1] / "docs/api/regions.md"
    (block,) = re.findall(r"```python\n(.*?)\n```", page.read_text(), re.DOTALL)
    namespace: dict[str, Any] = {}
    exec(block, namespace)  # ruff: ignore[exec-builtin] -- trusted repository page
    regions, ranked = namespace["regions"], namespace["ranked"]
    assert regions.exact
    assert ranked.exact
    assert regions.probability.sum() == pytest.approx(1.0)
    assert ranked.probability.sum() == pytest.approx(1.0)
    assert np.all(regions.near_optimal >= regions.probability_weak - 1e-12)
    assert namespace["summary"]["neighbours"]


@pytest.mark.parametrize(
    ("scores", "probability", "strict", "pairs"),
    [
        # tiny but nonzero comparison rows are kept and normalised
        ([[0.0, 1e-10], [1e-10, 0.0]], [0.5, 0.5], [0.5, 0.5], [(0, 1)]),
        # signed zeros are the same loss, so these are duplicates
        ([[0.0, 1.0], [-0.0, 1.0]], [1.0, 0.0], [0.0, 0.0], []),
        # an unrelated poor alternative cannot create false dominance
        ([[0.0, 0.0], [2.0, -1.0], [1e9, 1e9]], [2 / 3, 1 / 3, 0.0], None, [(0, 1)]),
        # a cell 4e-9 wide is still full-dimensional, with both boundaries
        (
            [[0.0, 1.0], [1.0, 0.0], [0.499999998, 0.499999998]],
            [0.499999998, 0.499999998, 4e-9],
            None,
            [(0, 2), (1, 2)],
        ),
        # the boundary test is scaled by the actual normal, not floored at 1
        ([[0.0, 1e-9], [1e-9, 0.0]], [0.5, 0.5], None, [(0, 1)]),
    ],
)
def test_tolerances_are_scale_free(
    scores: list[list[float]],
    probability: list[float],
    strict: list[float] | None,
    pairs: list[tuple[int, int]],
) -> None:
    regions = preference_regions(np.array(scores), _obs(2))
    np.testing.assert_allclose(regions.probability, probability, rtol=1e-6, atol=1e-15)
    if strict is not None:
        np.testing.assert_allclose(regions.probability_strict, strict, atol=1e-15)
    assert [(f.first, f.second) for f in regions.facets] == pairs


def test_results_are_invariant_to_common_scale_and_offset() -> None:
    rng = np.random.default_rng(8)
    y = rng.normal(size=(8, 3))
    base = preference_regions(y, _obs(3))
    for scale, offset in ((1e-9, 0.0), (1e9, 0.0), (1.0, 1e6), (1e-6, -3e3)):
        moved = preference_regions(y * scale + offset, _obs(3))
        np.testing.assert_allclose(moved.probability, base.probability, atol=1e-9)
        np.testing.assert_array_equal(moved.dominates, base.dominates)
        np.testing.assert_array_equal(moved.undominated, base.undominated)
        assert [(f.first, f.second) for f in moved.facets] == [
            (f.first, f.second) for f in base.facets
        ]


def test_ill_conditioned_vertex_solves_are_rejected_not_admitted() -> None:
    # two nearly parallel domain rows meet outside the simplex near
    # (0.5, 0.501, -0.001); that point must not become a vertex
    domain = WeightDomain(
        np.array([[1.0, 0.0, 0.0], [1.0, 1e-11, 0.0]]),
        np.array([0.5, 0.50000000000501]),
    )
    regions = preference_regions(np.eye(3), _obs(3), domain=domain)
    assert regions.domain_vertices.min() >= -1e-12
    for cell in regions.cells:
        assert cell.min(initial=0.0) >= -1e-12
    rng = np.random.default_rng(9)
    n = 1_000_000
    w = rng.dirichlet(np.ones(3), size=n)
    w = w[w[:, 0] <= 0.5]
    _within(_brute(np.eye(3), w)["probability"], regions.probability, len(w))


def test_sampling_respects_tiny_domain_rows() -> None:
    # 1e-14 w0 <= 2.5e-15 is the domain w0 <= 0.25
    domain = WeightDomain(np.array([[1e-14, 0.0]]), np.array([2.5e-15]))
    scores = [[0.0, 1.0], [1.0, 0.0]]
    for measure in ("simplex", np.ones(2)):
        regions = preference_regions(scores, _obs(2), domain=domain, measure=measure)
        np.testing.assert_allclose(regions.probability, [0.0, 1.0], atol=1e-12)


def test_constraints_are_reduced_against_the_simplex() -> None:
    # (1e12 + 1) w0 + 1e12 w1 <= 1e12 + 0.25 is w0 <= 0.25 on the simplex
    domain = WeightDomain(np.array([[1e12 + 1, 1e12]]), np.array([1e12 + 0.25]))
    scores = [[0.0, 1.0], [1.0, 0.0]]
    for measure in ("simplex", np.ones(2)):
        regions = preference_regions(scores, _obs(2), domain=domain, measure=measure)
        np.testing.assert_allclose(regions.probability, [0.0, 1.0], atol=1e-12)
    np.testing.assert_allclose(
        sorted(regions.domain_vertices[:, 0]), [0.0, 0.25], atol=1e-12
    )


def test_boundaries_with_large_offsets_match_breakpoints() -> None:
    # per-alternative offsets give loss differences a large constant part;
    # boundaries must still be found where the lower envelope changes
    rng = np.random.default_rng(10)
    for _ in range(10):
        y = rng.normal(size=(5, 2)) + rng.normal(scale=0.3, size=(5, 1)) + 1e6
        regions = preference_regions(y, _obs(2))
        t = np.linspace(0, 1, 200_001)
        winners = (np.c_[t, 1 - t] @ y.T).argmin(axis=1)
        changes = {
            tuple(sorted(pair))
            for pair in itertools.pairwise(winners)
            if pair[0] != pair[1]
        }
        assert {(f.first, f.second) for f in regions.facets} == changes
