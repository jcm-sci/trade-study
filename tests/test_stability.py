"""Decision changes and regret between two score tables (issue #273)."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from trade_study import (
    Direction,
    Observable,
    ResultsTable,
    WeightDomain,
    decision_stability,
    gaussian_selection,
    replicate_stability,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from trade_study import DecisionStability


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
            else np.abs(rng.standard_normal((n, k)))
        )
        return np.asarray(z / z.sum(axis=1, keepdims=True))

    return draw


def _table(draws: np.ndarray, reps: list[int] | None = None) -> ResultsTable:
    """Build a replicated table from scores of shape (R, N, K).

    Returns:
        One row per replicate and alternative.
    """
    r, n, k = draws.shape
    labels = list(range(r)) if reps is None else reps
    return ResultsTable(
        configs=[{"alternative": i} for _ in range(r) for i in range(n)],
        scores=draws.reshape(r * n, k),
        observable_names=[f"o{i}" for i in range(k)],
        metadata=[{"design_point": i, "rep": rep} for rep in labels for i in range(n)],
    )


def test_hand_checked_change_and_regret() -> None:
    """The boundary moves from w0 = 1/2 to 1/4 and regret is 1 - 2 w0 between."""
    report = decision_stability([[0, 1], [1, 0]], [[0, 1], [3, 0]], _minimize(2))
    assert report.exact
    assert report.change_probability == pytest.approx(0.25)
    assert report.mean_regret == pytest.approx(0.0625)
    assert report.worst_regret == pytest.approx(0.5)
    np.testing.assert_allclose(report.worst_weights, [0.25, 0.75])
    (change,) = report.changes
    assert (change.reference, change.other) == (1, 0)
    np.testing.assert_allclose(np.sort(change.vertices[:, 0]), [0.25, 0.5])
    assert change.regret == pytest.approx(report.mean_regret)


@pytest.mark.parametrize("k", [2, 3, 4])
def test_identical_tables_agree_exactly(k: int) -> None:
    """Ties and duplicates included, a table never disagrees with itself."""
    rng = np.random.default_rng(k)
    for scores in (rng.normal(size=(6, k)), rng.integers(0, 3, size=(7, k)) * 1.0):
        report = decision_stability(scores, scores, _minimize(k), n_samples=2000)
        assert report.change_probability == 0
        assert report.mean_regret == 0
        assert report.worst_regret == 0
        assert report.changes == []


@pytest.mark.parametrize("k", [2, 3])
@pytest.mark.parametrize("law", ["simplex", "sphere"])
@pytest.mark.parametrize("ranked", [False, True])
def test_exact_averages_match_sampling(k: int, law: str, *, ranked: bool) -> None:
    """Geometry and independent sampling give the same averages."""
    rng = np.random.default_rng(20 + k)
    mask = np.array([True, True, True, True, True, False])
    domain = WeightDomain.ranked(list(range(k)), k) if ranked else None
    changed, infeasible = [], []
    for _ in range(8):
        reference = rng.normal(size=(6, k))
        other = reference + 0.5 * rng.normal(size=(6, k))
        exact, sampled = (
            decision_stability(
                reference,
                other,
                _minimize(k),
                feasible=mask,
                domain=domain,
                measure=measure,
                n_samples=20_000,
            )
            for measure in (law, _law(law, k))
        )
        assert exact.exact
        assert not sampled.exact
        for name, error in sampled.standard_errors.items():
            np.testing.assert_allclose(
                getattr(exact, name),
                getattr(sampled, name),
                rtol=0,
                atol=4.5 * error + 1e-12 if math.isfinite(error) else 0,
            )
        assert exact.worst_regret == sampled.worst_regret
        changed.append(0 < exact.change_probability < 1)
        infeasible.append(0 < exact.infeasible_probability < 1)
    assert sum(changed) >= 3
    assert any(infeasible)


@pytest.mark.parametrize("k", [2, 3, 4])
def test_worst_regret_bounds_a_fine_grid(k: int) -> None:
    """The worst case is attained, and no grid weight exceeds it."""
    rng = np.random.default_rng(40 + k)
    steps = {2: 2000, 3: 60, 4: 24}[k]
    axes = np.stack(np.meshgrid(*[np.arange(steps + 1)] * (k - 1)), axis=-1)
    grid = axes.reshape(-1, k - 1)
    grid = grid[grid.sum(axis=1) <= steps]
    w = np.column_stack([grid, steps - grid.sum(axis=1)]) / steps
    for _ in range(5):
        reference = rng.normal(size=(5, k))
        other = reference + 0.6 * rng.normal(size=(5, k))
        report = decision_stability(reference, other, _minimize(k), n_samples=10)
        losses = w @ reference.T
        chosen = (w @ other.T).argmin(axis=1)
        regret = losses[np.arange(len(w)), chosen] - losses.min(axis=1)
        assert regret.max() <= report.worst_regret + 1e-12
        # moving one grid cell changes a weighted loss by at most this much
        spacing = 2 * k * np.ptp(reference) / steps
        assert report.worst_regret <= regret.max() + spacing
        at = reference @ report.worst_weights
        attained = [
            at[j] - at.min()
            for j in range(5)
            if other[j] @ report.worst_weights
            <= (other @ report.worst_weights).min() + 1e-12
        ]
        assert max(attained) == pytest.approx(report.worst_regret)


@pytest.mark.parametrize("measure", ["simplex", [1.0, 1.0]])
def test_infeasible_choices_are_counted_separately(measure: Any) -> None:
    """A choice the reference excludes costs infinity on its own region only."""
    reference = [[0, 1], [1, 0], [0.2, 0.2]]
    other = [[0, 1], [3, 0], [0.4, 0.4]]
    report = decision_stability(
        reference,
        other,
        _minimize(2),
        feasible=[True, True, False],
        measure=measure,
        n_samples=100_000,
    )
    # the other table picks alternative 2 for w0 between 0.4 / 3 and 0.6
    tolerance = 0.0 if report.exact else 0.008
    assert report.infeasible_probability == pytest.approx(
        0.6 - 0.4 / 3, abs=tolerance + 1e-9
    )
    assert report.mean_regret == math.inf
    assert report.worst_regret == math.inf
    assert report.feasible_mean_regret == 0
    assert report.feasible_worst_regret == 0
    assert {c.regret for c in report.changes} == {math.inf}


def test_a_table_without_choices_is_always_wrong() -> None:
    """No recommendation at all is reported, not averaged away."""
    for measure in ("simplex", [2.0, 1.0]):
        report = decision_stability(
            [[0, 1], [1, 0]],
            [[np.nan, 1], [1, 0]],
            _minimize(2),
            other_feasible=[True, False],
            measure=measure,
            n_samples=100,
        )
        assert report.change_probability == pytest.approx(1)
        assert report.infeasible_probability == pytest.approx(1)
        assert math.isnan(report.feasible_mean_regret)
        assert math.isnan(report.feasible_worst_regret)
        assert {c.other for c in report.changes} == {-1}


def test_regret_is_averaged_over_feasible_choices_only() -> None:
    """Finite regret is conditional when some choices are infeasible."""
    reference = [[0, 1], [1, 0], [0.2, 0.2]]
    other = [[0, 1], [3, 0], [0.7, 0.7]]
    # the other table picks 1 below w0 = 0.7 / 3, excluded 2 up to 0.3, then 0;
    # the reference picks 1 up to 0.5, so regret is 1 - 2 w0 on (0.3, 0.5)
    infeasible = 0.3 - 0.7 / 3
    exact, sampled = (
        decision_stability(
            reference,
            other,
            _minimize(2),
            feasible=[True, True, False],
            measure=measure,
            n_samples=50_000,
        )
        for measure in ("simplex", [1.0, 1.0])
    )
    assert exact.infeasible_probability == pytest.approx(infeasible)
    assert exact.change_probability == pytest.approx(0.2 + infeasible)
    assert exact.feasible_mean_regret == pytest.approx(0.04 / (1 - infeasible))
    assert exact.feasible_worst_regret == pytest.approx(0.4)
    assert exact.mean_regret == exact.worst_regret == math.inf
    finite = [c.regret for c in exact.changes if math.isfinite(c.regret)]
    assert finite == [pytest.approx(0.04)]
    for name, error in sampled.standard_errors.items():
        assert abs(getattr(exact, name) - getattr(sampled, name)) < 4.5 * error


def test_standard_errors_describe_repeated_sampling() -> None:
    """Reported errors match the spread over independent seeds."""
    # the other table picks excluded 2 on half the weights and 0 on the rest,
    # where regret is uniform on (0, 1)
    runs = [
        decision_stability(
            [[0, 1], [1, 0], [0.2, 0.2]],
            [[1, 0], [9, 9], [0, 1]],
            _minimize(2),
            feasible=[True, True, False],
            measure=[1.0, 1.0],
            n_samples=1000,
            seed=seed,
        )
        for seed in range(400)
    ]
    for name in runs[0].standard_errors:
        spread = np.std([getattr(run, name) for run in runs], ddof=1)
        reported = np.mean([run.standard_errors[name] for run in runs])
        assert spread == pytest.approx(reported, rel=0.15)


@pytest.mark.parametrize("penalty", [1e6, 1e10, 1e12])
def test_large_penalties_do_not_corrupt_the_worst_case(penalty: float) -> None:
    """A huge score in one objective neither hides nor invents regret."""
    hidden = decision_stability(
        [[0, penalty], [0.5, 0]], [[9, 9], [0.5, 0]], _minimize(2)
    )
    assert hidden.worst_regret == pytest.approx(0.5)
    np.testing.assert_allclose(hidden.worst_weights, [1, 0])
    invented = decision_stability(
        [[0, 0], [1, 1]],
        [[0, 0], [0.05, penalty]],
        _minimize(2),
        feasible=[True, False],
    )
    assert invented.worst_regret == 0
    assert invented.change_probability == 0


@pytest.mark.parametrize("penalty", [1e6, 1e8, 1e10])
def test_large_scores_keep_every_corner_with_many_objectives(penalty: float) -> None:
    """Nearly parallel boundaries do not lose the corner with the worst regret."""
    reference = np.array([
        [-1.228, -1.382, -0.461, 1.089],
        [-0.882, 0.349, 1.836, -1.505],
        [0.458, -0.581, -0.075, 1.729],
        [penalty, -0.754, -0.795, -1.257],
    ])
    other = np.array([
        [-1.357, -1.511, -0.092, 2.057],
        [-1.352, 0.502, 1.033, -1.897],
        [0.852, -0.101, 0.579, 2.017],
        [0.117, 0.109, penalty, -1.33],
    ])
    report = decision_stability(reference, other, _minimize(4), n_samples=10)
    # the other table's last alternative wins on the face w2 = 0; there its
    # boundaries with 0 and 1 in (w0, w1, w3) bound the largest w0
    face = [0, 1, 3]
    corners = []
    rows = [*np.eye(3), *(other[:3, face] - other[3, face])]
    for i in range(6):
        for j in range(i):
            system = np.array([rows[i], rows[j], np.ones(3)])
            if abs(np.linalg.det(system)) > 1e-9:
                w = np.linalg.solve(system, [0, 0, 1])
                if min(row @ w for row in rows) > -1e-12:
                    corners.append(w)
    regret = [
        (reference[3, face] @ w) - (reference[:, face] @ w).min() for w in corners
    ]
    assert report.worst_regret == pytest.approx(max(regret), rel=1e-5)


def test_duplicates_share_one_choice() -> None:
    """A duplicated winner is counted once, under its lowest index."""
    report = decision_stability(
        [[0, 1], [1, 0], [1, 0]], [[0, 1], [3, 0], [3, 0]], _minimize(2)
    )
    assert [(c.reference, c.other) for c in report.changes] == [(1, 0)]
    assert report.change_probability == pytest.approx(0.25)
    twin = decision_stability([[0, 1], [1, 0]], [[1, 1], [1, 1]], _minimize(2))
    assert {c.other for c in twin.changes} == {0}
    assert twin.change_probability == pytest.approx(0.5)


def test_directions_and_table_order_matter() -> None:
    """Maximized objectives are oriented, and the reference judges regret."""
    observables = [
        Observable("o0", Direction.MINIMIZE),
        Observable("o1", Direction.MAXIMIZE),
    ]
    flipped = decision_stability([[0, -1], [1, 0]], [[0, -1], [3, 0]], observables)
    assert flipped.mean_regret == pytest.approx(0.0625)
    reverse = decision_stability([[0, -1], [3, 0]], [[0, -1], [1, 0]], observables)
    assert reverse.change_probability == pytest.approx(0.25)
    assert reverse.worst_regret == pytest.approx(1.0)


def test_corners_of_regions_are_distinct() -> None:
    """Clipping leaves no repeated corners, and changes add up."""
    rng = np.random.default_rng(3)
    scores = rng.normal(size=(8, 3))
    report = decision_stability(
        scores, scores + 0.4 * rng.normal(size=(8, 3)), _minimize(3)
    )
    for change in report.changes:
        assert len(change.vertices) >= 3
        assert len(np.unique(change.vertices.round(9), axis=0)) == len(change.vertices)
    total = sum(c.probability for c in report.changes)
    assert total == pytest.approx(report.change_probability)
    probabilities = [c.probability for c in report.changes]
    assert probabilities == sorted(probabilities, reverse=True)


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"other": [[0, 1]]}, "same alternatives"),
        ({"feasible": [False, False]}, "eligible alternative"),
        ({"n_samples": 0}, "n_samples"),
        ({"domain": WeightDomain.simplex(3)}, "columns"),
    ],
)
def test_invalid_comparisons_are_refused(change: dict[str, Any], match: str) -> None:
    """Mismatched inputs raise instead of being broadcast."""
    arguments: dict[str, Any] = {"other": [[0, 1], [1, 0]], **change}
    with pytest.raises(ValueError, match=match):
        decision_stability([[0, 1], [1, 0]], observables=_minimize(2), **arguments)


def test_gaussian_replicates_match_the_analytic_change_probability() -> None:
    """Two alternatives with Gaussian noise change as the normal law predicts."""
    fixture = gaussian_selection(
        2, 2, seed=4, noise_sd=0.5, alternative_correlation=0.0
    )
    x, y = np.polynomial.legendre.leggauss(200)
    w0 = (x + 1) / 2
    w = np.column_stack([w0, 1 - w0])
    gap = np.abs(w @ (fixture.means[0] - fixture.means[1]))
    spread = np.sqrt(2 * np.einsum("ij,jk,ik->i", w, fixture.covariance, w))
    tails = [math.erfc(z / math.sqrt(2)) / 2 for z in gap / spread]
    analytic = float(y / 2 @ np.array(tails))
    report = replicate_stability(
        fixture.means, fixture.sample(2000, seed=1), fixture.observables
    )
    error = report.standard_errors["change_probability"]
    assert abs(report.estimates["change_probability"] - analytic) < 4 * error
    assert 0 < error < 0.2 * analytic


def test_bootstrap_means_approach_the_reference() -> None:
    """Averaging replicates makes decisions steadier than single replicates."""
    fixture = gaussian_selection(4, 2, seed=2, noise_sd=0.8)
    sample = fixture.sample(60, seed=5)
    single = replicate_stability(fixture.means, sample, fixture.observables)
    boot = replicate_stability(fixture.means, sample, fixture.observables, n_boot=100)
    assert len(single.comparisons) == 60
    assert len(boot.comparisons) == boot.n_boot == 100
    assert (
        boot.estimates["feasible_mean_regret"]
        < 0.5 * single.estimates["feasible_mean_regret"]
    )


@pytest.mark.parametrize("n_boot", [0, 25])
def test_replicated_references_are_matched_by_rep(n_boot: int) -> None:
    """Shared noise cancels only when the same replicates are compared."""
    rng = np.random.default_rng(8)
    draws = rng.normal(size=(12, 5, 2))
    forward = _table(draws)
    order = list(rng.permutation(12))
    shuffled = _table(draws[order], reps=[int(r) for r in order])
    report = replicate_stability(shuffled, forward, _minimize(2), n_boot=n_boot)
    assert report.paired
    assert report.estimates["change_probability"] == 0
    assert report.estimates["feasible_worst_regret"] == 0


def test_incomplete_replicates_are_left_out_and_counted() -> None:
    """A replicate missing in either table is not compared."""
    draws = np.random.default_rng(9).normal(size=(4, 3, 2))
    full = _table(draws)
    partial = ResultsTable(
        configs=full.configs[:-1],
        scores=full.scores[:-1],
        observable_names=full.observable_names,
        metadata=full.metadata[:-1],
    )
    report = replicate_stability(full, partial, _minimize(2))
    assert report.reps == [0, 1, 2]
    assert report.n_incomplete == 1
    assert report.design_points == [0, 1, 2]


def test_errors_and_design_points_follow_their_definitions() -> None:
    """Fixed scores follow sorted design points; errors are standard errors."""
    draws = np.random.default_rng(12).normal(size=(5, 3, 2))
    table = _table(draws)
    renamed = ResultsTable(
        configs=table.configs,
        scores=table.scores,
        observable_names=table.observable_names,
        metadata=[
            {**meta, "design_point": 30 - 10 * meta["design_point"]}
            for meta in table.metadata
        ],
    )
    report = replicate_stability(draws[0][::-1], renamed, _minimize(2))
    assert report.design_points == [10, 20, 30]
    assert report.comparisons[0].change_probability == 0
    values = [c.change_probability for c in report.comparisons]
    assert report.standard_errors["change_probability"] == pytest.approx(
        np.std(values, ddof=1) / np.sqrt(5)
    )


def test_draws_use_independent_weight_samples() -> None:
    """Identical replicates still differ through their Monte Carlo weights."""
    # the choices differ for exactly a quarter of the weights
    report = replicate_stability(
        [[0, 1], [1, 0]],
        _table(np.repeat([[[0.0, 1.0], [3.0, 0.0]]], 6, axis=0)),
        _minimize(2),
        measure=[1.0, 1.0],
        n_samples=200,
    )
    assert len({c.change_probability for c in report.comparisons}) > 1


def test_infinite_regret_does_not_hide_the_finite_draws() -> None:
    """Draws with infeasible choices are counted, and the rest are averaged."""
    draws = np.array([[[0, 1], [3, 0], [9, 9]], [[0, 1], [1, 0], [-9, -9]]], float)
    report = replicate_stability(
        [[0, 1], [1, 0], [0, 0]],
        _table(draws),
        _minimize(2),
        feasible=[True, True, False],
    )
    assert report.n_infeasible == 1
    assert report.estimates["infeasible_probability"] == pytest.approx(0.5)
    assert report.estimates["feasible_mean_regret"] == pytest.approx(0.0625)
    assert math.isnan(report.standard_errors["feasible_mean_regret"])


def test_columns_are_selected_by_name_and_seeds_reproduce() -> None:
    """Extra or reordered columns do not shift scores; sampling is repeatable."""
    draws = np.random.default_rng(10).normal(size=(3, 4, 2))
    plain = _table(draws)
    wide = ResultsTable(
        configs=plain.configs,
        scores=np.column_stack([
            plain.scores[:, 1],
            np.zeros(len(plain.scores)),
            plain.scores[:, 0],
        ]),
        observable_names=["o1", "extra", "o0"],
        metadata=plain.metadata,
    )

    def run(table: ResultsTable) -> list[DecisionStability]:
        return replicate_stability(
            draws[0],
            table,
            _minimize(2),
            n_boot=4,
            measure=[2.0, 1.0],
            n_samples=500,
        ).comparisons

    first, second = run(plain), run(wide)
    assert [c.mean_regret for c in first] == [c.mean_regret for c in second]


def test_invalid_replicated_tables_are_refused() -> None:
    """Missing identities, unpaired replicates and other designs are errors."""
    draws = np.zeros((2, 2, 2))
    table = _table(draws)
    bare = ResultsTable(table.configs, table.scores, table.observable_names)
    repeated = _table(draws, reps=[0, 0])
    mixed: Any = [0, "a"]
    unpaired = gaussian_selection(3, 2, seed=0).sample(4, seed=1, paired=False)
    cases: list[tuple[Any, ResultsTable, list[Observable], str]] = [
        (draws[0], bare, _minimize(2), "design_point and rep"),
        (draws[0], repeated, _minimize(2), "repeated"),
        (draws[0], _table(draws, reps=mixed), _minimize(2), "sortable"),
        (draws[0], table, _minimize(3), "every observable"),
        (_table(np.zeros((2, 3, 2))), table, _minimize(2), "same design points"),
        (
            np.zeros((3, 2)),
            unpaired,
            gaussian_selection(3, 2, seed=0).observables,
            "No replicate",
        ),
    ]
    for reference, other, observables, match in cases:
        with pytest.raises(ValueError, match=match):
            replicate_stability(reference, other, observables)
    with pytest.raises(ValueError, match="n_boot"):
        replicate_stability(draws[0], table, _minimize(2), n_boot=-1)


def test_documented_example() -> None:
    """The stability page runs and supports its stated numbers."""
    page = Path(__file__).resolve().parents[1] / "docs/api/stability.md"
    block = re.findall(r"```python\n(.*?)\n```", page.read_text(), re.DOTALL)[0]
    names: dict[str, Any] = {}
    exec(block, names)  # ruff: ignore[exec-builtin] -- trusted repository page
    report = names["report"]
    assert {reference for reference, _ in names["where"]} == {2}
    assert round(report.change_probability, 2) == pytest.approx(0.15)
    assert round(report.worst_regret, 3) == pytest.approx(0.033)
    assert round(report.mean_regret, 4) == pytest.approx(0.0025)
