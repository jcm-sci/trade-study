"""Sampling until a decision is certified."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from trade_study import (
    CertificationGoal,
    Direction,
    Observable,
    ReplicationPolicy,
    SamplingLook,
    SequentialEvaluationError,
    WeightDomain,
    certify_choice,
    confidence_sequence,
    run_until_certified,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from trade_study import CertifiedRun

MEANS = np.array([[0.36, 0.68], [0.42, 0.47], [0.63, 0.46], [0.52, 0.31], [0.6, 0.6]])


class _World:
    """Bounded noise, of which a part is common to all alternatives."""

    def __init__(
        self,
        means: NDArray[np.float64],
        seed: int = 0,
        *,
        common: float = 0.9,
        amplitude: float = 0.25,
    ) -> None:
        self.means, self.seed, self.common = means, seed, common
        self.amplitude = amplitude

    def generate(self, config: dict[str, Any], *, rep: int = 0) -> tuple[None, Any]:
        k = self.means.shape[1]
        i = config["a"]
        common = np.random.default_rng([self.seed, rep, 999]).uniform(-1, 1, k)
        own = np.random.default_rng([self.seed, rep, i]).uniform(-1, 1, k)
        noise = self.common * common + (1 - self.common) * own
        return None, self.means[i] + self.amplitude * noise


class _Scorer:
    def score(self, truth: Any, observations: Any, config: Any) -> dict[str, float]:
        del truth, config
        return {f"o{j}": float(value) for j, value in enumerate(observations)}


def _observables(k: int = 2, *, maximize: int | None = None) -> list[Observable]:
    return [
        Observable(f"o{j}", Direction.MAXIMIZE if j == maximize else Direction.MINIMIZE)
        for j in range(k)
    ]


def _run(
    means: NDArray[np.float64] = MEANS,
    *,
    seed: int = 0,
    common: float = 0.9,
    amplitude: float = 0.25,
    policy: dict[str, Any] | None = None,
    observables: list[Observable] | None = None,
    **goal: Any,
) -> CertifiedRun:
    observables = observables or _observables(means.shape[1])
    settings = {
        "min_reps": 2,
        "max_reps": 3000,
        "max_evaluations": 20000,
        "confidence": 0.9,
        "interval": "betting",
    }
    return run_until_certified(
        _World(means, seed, common=common, amplitude=amplitude),
        _Scorer(),
        [{"a": i} for i in range(len(means))],
        observables,
        goal=CertificationGoal(**({"epsilon": 0.25} | goal)),
        policy=ReplicationPolicy(
            {o.name: (0.0, 1.0) for o in observables}, **(settings | (policy or {}))
        ),
    )


def _true_regret(
    means: NDArray[np.float64], alternative: int, vertices: NDArray[np.float64]
) -> float:
    return float((vertices @ (means[alternative] - means).T).max())


@pytest.mark.parametrize("sampling", ["individual", "paired", "joint"])
@pytest.mark.parametrize("target", ["choice", "partition"])
def test_run_stops_with_a_certificate_that_the_data_support(
    sampling: str, target: str
) -> None:
    """The result can be checked from its own bounds and the true means."""
    run = _run(sampling=sampling, target=target)
    assert run.certified
    assert run.stopping_reason == "certified"
    assert sum(run.replicates) == len(run.results.scores) == run.cost
    assert run.looks[-1].replicates == run.replicates
    assert len(run.looks) > 1
    assert all(look.regret > 0.25 for look in run.looks[:-1])
    if target == "choice":
        assert run.regions is None
        assert run.certificate.certified
        assert run.certificate.regret == pytest.approx(run.looks[-1].regret)
        assert run.certificate.alternative == run.looks[-1].alternative
        regret = _true_regret(
            MEANS, run.certificate.alternative, run.certificate.vertices
        )
        assert regret <= run.certificate.regret
    else:
        assert run.regions is not None
        cells = [cell for cell in run.regions.cells if cell is not None]
        assert all(cell.certified for cell in cells)
        assert max(cell.regret for cell in cells) == pytest.approx(run.looks[-1].regret)
        for cell in cells:
            regret = _true_regret(MEANS, cell.alternative, cell.vertices)
            assert regret <= cell.regret


def test_intervals_are_those_of_the_replicates() -> None:
    """Means and differences use the confidence sequence with a divided error."""
    observables = _observables()
    run = _run(sampling="individual")
    i, j = run.certificate.alternative, run.certificate.limiting
    assert j is not None
    rows = np.array([m["design_point"] for m in run.results.metadata])
    weight = run.certificate.limiting_weight
    ends = [
        confidence_sequence(
            run.results.scores[rows == a],
            method="betting",
            bounds=(0, 1),
            confidence=1 - 0.1 / 5,  # divided again between objectives
        )
        for a in (i, j)
    ]
    assert weight @ (ends[0].upper[-1] - ends[1].lower[-1]) == pytest.approx(
        run.certificate.regret
    )

    run = _run(sampling="paired")
    i, j = run.certificate.alternative, run.certificate.limiting
    assert j is not None
    rows = np.array([m["design_point"] for m in run.results.metadata])
    shared = min(run.replicates[i], run.replicates[j])
    scores = [run.results.scores[rows == a][:shared] for a in (i, j)]
    sequence = confidence_sequence(
        scores[0] - scores[1],
        method="betting",
        bounds=(-1, 1),
        confidence=1 - 0.1 / 10,
    )
    assert run.certificate.limiting_weight @ sequence.upper[-1] == pytest.approx(
        run.certificate.regret
    )
    again = certify_choice(run.bounds, observables, i, epsilon=0.25)
    assert again.regret == pytest.approx(run.certificate.regret)


def test_targeted_sampling_needs_fewer_replicates() -> None:
    """Replicates go to the alternatives in the comparison that decides."""
    for sampling in ("individual", "paired"):
        targeted = [_run(seed=s, sampling=sampling) for s in range(2)]
        equal = [_run(seed=s, sampling=sampling, allocation="equal") for s in range(2)]
        assert all(run.certified for run in (*targeted, *equal))
        assert sum(r.cost for r in targeted) < 0.8 * sum(r.cost for r in equal)
        assert all(max(r.replicates) - min(r.replicates) <= 1 for r in equal)


def test_wrong_certificates_are_rare_also_with_refinement() -> None:
    """Ask for certificates with low confidence, and let results choose the region."""

    def refine(look: SamplingLook) -> WeightDomain | None:
        first = look.limiting_weight[0] > 0.5
        sign = 1.0 if first else -1.0
        return WeightDomain(np.array([[sign, 0.0]]), np.array([sign * 0.5]))

    wrong, certified = 0, 0
    for seed in range(40):
        rng = np.random.default_rng([8, seed])
        means = 0.5 + rng.uniform(-0.1, 0.1, (3, 2))
        run = _run(
            means,
            seed=seed,
            policy={"confidence": 0.5, "max_evaluations": 900},
            epsilon=0.05,
            refine=refine,
            sampling="paired",
        )
        certified += run.certified
        if run.certified:
            regret = _true_regret(
                means, run.certificate.alternative, run.certificate.vertices
            )
            wrong += regret > 0.05
    assert certified >= 30
    assert wrong <= 20


def test_refinement_narrows_the_region_and_keeps_the_data() -> None:
    """A region given during the run applies from that look on."""
    seen: list[SamplingLook] = []
    half = WeightDomain.ranked([0, 1], 2)

    def refine(look: SamplingLook) -> WeightDomain | None:
        seen.append(look)
        return half if look.evaluations == 40 else None

    run = _run(refine=refine)
    assert run.certified
    np.testing.assert_array_equal(run.domain.matrix, half.matrix)
    assert run.certificate.vertices[:, 0].min() == pytest.approx(0.5)
    at = next(look for look in run.looks if look.evaluations == 40)
    assert at.domain.matrix.shape == (1, 2)
    assert [look.evaluations for look in run.looks] == list(
        range(10, 10 + len(run.looks))
    )
    assert run.cost < _run().cost
    assert max(look.evaluations for look in seen) < run.looks[-1].evaluations


def test_refinement_must_return_a_region() -> None:
    """Empty or unsuitable regions stop the run."""
    nothing = WeightDomain(np.array([[1.0, 1.0]]), np.array([0.5]))
    with pytest.raises(ValueError, match="leaves no weights"):
        _run(refine=lambda _look: nothing)
    with pytest.raises(ValueError, match="columns"):
        _run(refine=lambda _look: WeightDomain.simplex(3))
    with pytest.raises(TypeError, match="WeightDomain"):
        _run(refine=lambda _look: "half")


def test_costs_direct_the_sampling() -> None:
    """A cheaper alternative gets more replicates, and costs are counted."""
    costs = [1.0, 1.0, 1.0, 6.0, 1.0]
    run, plain = _run(costs=costs), _run()
    assert run.cost == pytest.approx(np.dot(costs, run.replicates))
    # Without costs, alternative 3 is among the two sampled most.
    assert plain.replicates[3] > 0.8 * max(plain.replicates)
    assert run.replicates[3] < 0.5 * max(run.replicates)
    assert run.cost < np.dot(costs, _run(allocation="equal").replicates)
    joint = _run(sampling="joint", joint_cost=2.0)
    assert len(set(joint.replicates)) == 1
    assert joint.cost == pytest.approx(2.0 * joint.replicates[0])


def test_common_random_numbers_help_paired_sampling() -> None:
    """Differences have less noise if the alternatives share most of it.

    The possible differences have twice the range of the scores, so this helps only if
    the noise and not the range decides on the width of the intervals.
    """
    close = np.array([[0.5, 0.52], [0.52, 0.5]])

    def cost(sampling: str, common: float) -> float:
        run = _run(
            close, sampling=sampling, common=common, epsilon=0.08, amplitude=0.48
        )
        assert run.certified
        return run.cost

    shared = cost("paired", 1.0)
    assert shared < 0.8 * cost("paired", 0.0)
    assert shared < 0.8 * cost("individual", 1.0)


def test_maximized_objectives_and_three_objectives() -> None:
    """Directions are those of the observables."""
    flipped = MEANS.copy()
    flipped[:, 1] = 1 - flipped[:, 1]
    run = _run(flipped, observables=_observables(maximize=1))
    assert run.certified
    regret = _true_regret(MEANS, run.certificate.alternative, run.certificate.vertices)
    assert regret <= run.certificate.regret <= 0.25 + 1e-12
    assert run.looks[-1].regret == pytest.approx(run.certificate.regret)
    three = np.column_stack([MEANS, MEANS[::-1, 0]])
    run = _run(three, epsilon=0.3, target="partition")
    assert run.certified


@pytest.mark.parametrize("sampling", ["individual", "paired", "joint"])
def test_budgets_end_the_run_without_a_certificate(sampling: str) -> None:
    """Runs that are too short say so, and never exceed a budget."""
    run = _run(epsilon=0.0, sampling=sampling, policy={"max_evaluations": 47})
    assert not run.certified
    assert run.stopping_reason == "budget_exhausted"
    assert 40 <= sum(run.replicates) <= 47
    assert not run.certificate.certified
    run = _run(epsilon=0.0, sampling=sampling, policy={"max_reps": 7})
    assert run.stopping_reason == "max_reps"
    assert run.replicates == (7,) * 5


def test_every_alternative_is_sampled_again() -> None:
    """A positive gap is enough for a certificate, also after an unlucky start."""
    run = _run(sampling="individual", epsilon=0.0, policy={"max_evaluations": 1000})
    assert min(run.replicates) >= 15
    for index, look in enumerate(run.looks[9::10]):
        later = run.looks[10 * (index + 1)].replicates
        fewest = look.replicates.index(min(look.replicates))
        assert later[fewest] == look.replicates[fewest] + 1


def test_rows_record_how_they_were_sampled() -> None:
    """Rows record their alternative, replicate and reason."""
    run = _run(policy={"min_reps": 3})
    kinds = [m["allocation"] for m in run.results.metadata]
    assert kinds.count("initial") == 15
    assert set(kinds) == {"initial", "targeted", "exploration"}
    for goal in ({"allocation": "equal"}, {"sampling": "joint"}):
        kinds = {m["allocation"] for m in _run(**goal).results.metadata}
        assert kinds == {"initial", *goal.values()}
    for i, n in enumerate(run.replicates):
        reps = [m["rep"] for m in run.results.metadata if m["design_point"] == i]
        assert reps == list(range(n))
    assert len(run.summary.scores) == 5


@pytest.mark.parametrize(
    ("goal", "match"),
    [
        ({"epsilon": -1.0}, "epsilon"),
        ({"target": "front"}, "target"),
        ({"sampling": "pairs"}, "sampling"),
        ({"allocation": "fixed"}, "allocation"),
        ({"domain": WeightDomain.simplex(3)}, "columns"),
        ({"domain": WeightDomain(np.array([[1.0, 1.0]]), np.array([0.5]))}, "empty"),
        ({"costs": [1.0]}, "costs"),
        ({"costs": [1.0, 1.0, 1.0, 1.0, 0.0]}, "costs"),
        ({"joint_cost": 2.0}, "joint_cost"),
        ({"sampling": "joint", "joint_cost": 0.0}, "joint_cost"),
        ({"sampling": "joint", "joint_cost": 2.0, "costs": [1.0] * 5}, "not both"),
        ({"costs": 5}, "costs"),
        ({"costs": "abcde"}, "costs"),
    ],
)
def test_invalid_goals_are_refused(goal: dict[str, Any], match: str) -> None:
    """Each message names the field."""
    with pytest.raises(ValueError, match=match):
        _run(**goal)


@pytest.mark.parametrize(
    "policy",
    [
        {"interval": "hoeffding"},
        {"allocation": "fixed", "max_reps": 10},
        {"equivalence": {"o0": 0.1}},
    ],
)
def test_policies_without_meaning_here_are_refused(policy: dict[str, Any]) -> None:
    """Stopping at a time that depends on the results needs suitable intervals."""
    with pytest.raises(ValueError, match="certificate needs interval"):
        _run(policy=policy)


def test_simulators_and_failures() -> None:
    """Paired sampling needs replicate numbers, and failures keep their rows."""

    class NoRep:
        def generate(self, config: dict[str, Any]) -> tuple[None, Any]:
            return None, MEANS[config["a"]]

    class Fails(_World):
        def generate(self, config: dict[str, Any], *, rep: int = 0) -> tuple[None, Any]:
            if rep == 4:
                msg = "no result"
                raise RuntimeError(msg)
            return super().generate(config, rep=rep)

    def run(world: Any, grid: int = 5, **options: Any) -> CertifiedRun:
        return run_until_certified(
            world,
            _Scorer(),
            [{"a": i} for i in range(grid)],
            _observables(),
            goal=CertificationGoal(0.1, sampling="paired"),
            policy=ReplicationPolicy(
                {"o0": (0.0, 1.0), "o1": (0.0, 1.0)}, interval="betting"
            ),
            **options,
        )

    with pytest.raises(ValueError, match="accepts rep"):
        run(NoRep())
    with pytest.raises(RuntimeError, match="no result"):
        run(Fails(MEANS))
    with pytest.raises(SequentialEvaluationError) as caught:
        run(Fails(MEANS), capture_failure=True)
    assert caught.value.failure.failed_rep == 4
    with pytest.raises(TypeError, match="boolean"):
        run(Fails(MEANS), capture_failure=1)
    with pytest.raises(ValueError, match="two alternatives"):
        run(_World(MEANS), grid=1)


class _Fixed(_World):
    """Scores without noise."""

    def generate(self, config: dict[str, Any], *, rep: int = 0) -> tuple[None, Any]:
        del rep
        return None, self.means[config["a"]]


def _fixed_run(
    means: NDArray[np.float64],
    observables: list[Observable] | None = None,
    policy: dict[str, Any] | None = None,
    **goal: Any,
) -> CertifiedRun:
    observables = observables or _observables(means.shape[1])
    settings = {"max_reps": 900, "max_evaluations": 5000, "interval": "betting"}
    return run_until_certified(
        _Fixed(means),
        _Scorer(),
        [{"a": i} for i in range(len(means))],
        observables,
        goal=CertificationGoal(**goal),
        policy=ReplicationPolicy(
            {o.name: (0.0, 1.0) for o in observables}, **(settings | (policy or {}))
        ),
    )


def _returned_certificates(run: CertifiedRun) -> bool:
    if run.regions is None:
        return run.certificate.certified
    return all(cell is None or cell.certified for cell in run.regions.cells)


def test_certified_is_what_the_returned_certificates_say() -> None:
    """Equal alternatives and bounds on the tolerance do not make them differ."""
    equal = np.array([
        [0.7, 0.1, 0.3],
        [0.3, 0.1, 0.3],
        [0.3, 0.1, 0.3],
        [0.1, 0.7, 0.1],
        [0.3, 0.3, 0.1],
    ])
    observables = [
        Observable(f"o{j}", Direction.MAXIMIZE if j else Direction.MINIMIZE)
        for j in range(3)
    ]
    for epsilon in (0.0493, 0.0495, 0.0496):
        run = _fixed_run(
            equal,
            observables,
            {"min_reps": 200},
            epsilon=epsilon,
            target="partition",
            sampling="paired",
        )
        assert run.certified == _returned_certificates(run)
    for target in ("choice", "partition"):
        for epsilon in (0.475, 0.314, 0.297, 0.289, 0.284):
            plain = _run(MEANS[:2], epsilon=epsilon, allocation="equal", target=target)
            assert plain.certified
            assert _returned_certificates(plain)
            last = plain.looks[-1].evaluations
            short = _run(
                MEANS[:2],
                epsilon=epsilon,
                allocation="equal",
                target=target,
                policy={"max_evaluations": last - 1},
            )
            assert not short.certified
            assert not _returned_certificates(short)


def test_a_bound_on_the_tolerance_up_to_rounding_is_enough() -> None:
    """The run stops at the first look whose certificate holds."""
    full = _run(MEANS[:2], epsilon=0.0, allocation="equal", policy={"max_reps": 300})
    above = [
        look
        for look in full.looks
        if 0 < look.regret - round(look.regret, 3) < 1e-13 and look.regret < 0.6
    ]
    assert above
    for look in above[:: max(1, len(above) // 4)]:
        run = _run(MEANS[:2], epsilon=round(look.regret, 3), allocation="equal")
        assert run.certified
        assert run.looks[-1].evaluations <= look.evaluations


def test_a_partition_of_a_narrow_region_is_certified() -> None:
    """Regions with little or no interior need no sampled weights."""
    means = np.random.default_rng(0).uniform(0.2, 0.8, (3, 4))
    centre, half = np.full(3, 0.25), np.eye(4)[:3]
    for width in (0.01, 0.0005, 0.0):
        domain = WeightDomain(
            np.vstack([half, -half]), np.concatenate([centre + width, width - centre])
        )
        run = _fixed_run(means, domain=domain, target="partition", epsilon=0.2)
        assert run.certified
        assert run.regions is not None
        np.testing.assert_allclose(
            np.vstack([c.vertices for c in run.regions.cells if c is not None]),
            0.25,
            atol=3 * width + 1e-9,
        )


def test_partitions_that_are_too_large_are_refused_before_sampling() -> None:
    """A limit that is found later would lose the replicates."""
    means = np.random.default_rng(0).uniform(0.2, 0.8, (200, 4))
    with pytest.raises(ValueError, match="Use fewer alternatives"):
        _fixed_run(means, target="partition", epsilon=0.2)
    run = _fixed_run(means, epsilon=0.2, policy={"max_evaluations": 405})
    assert run.stopping_reason == "budget_exhausted"


def test_refinement_may_return_the_same_region_at_every_look() -> None:
    """Repeated and implied constraints are left out."""
    region = WeightDomain.ranked([0, 1, 2], 3)
    three = np.column_stack([MEANS, MEANS[::-1, 0]])
    run = _run(three, refine=lambda _look: region)
    assert run.certified
    np.testing.assert_array_equal(run.domain.matrix, region.matrix)

    def rescaled(look: SamplingLook) -> WeightDomain:
        size = float(look.evaluations)
        return WeightDomain(region.matrix * size, region.rhs * size)

    assert len(_run(three, refine=rescaled).domain.rhs) == len(region.rhs)

    def narrower(look: SamplingLook) -> WeightDomain:
        return WeightDomain(
            np.array([[1.0, 0.0, 0.0]]), np.array([0.5 + 1 / look.evaluations])
        )

    run = _run(three, refine=narrower)
    assert len(run.looks) > 20
    assert len(run.domain.rhs) == 1


@pytest.mark.parametrize("bound", [0.49, 0.5 - 1e-9])
def test_refinement_by_a_similar_constraint_is_kept(bound: float) -> None:
    """Only constraints that are the same up to rounding are left out."""
    row = np.array([[1.0, 0.0]])
    run = _run(
        domain=WeightDomain(row, np.array([0.5])),
        refine=lambda _look: WeightDomain(row, np.array([bound])),
    )
    assert run.certificate.vertices[:, 0].max() == pytest.approx(bound, abs=1e-12)


def test_refinement_by_an_impossible_constant_constraint_is_refused() -> None:
    """It differs from a constant constraint that holds, however small it is."""
    zero, tiny = np.zeros((1, 2)), np.full((1, 2), 1e-13)
    domain = WeightDomain(zero, np.array([0.0]))
    assert _run(domain=domain, refine=lambda _look: domain).certified
    with pytest.raises(ValueError, match="leaves no weights"):
        _run(domain=domain, refine=lambda _look: WeightDomain(tiny, np.array([0.0])))


def test_refinement_keeps_the_region_of_the_goal() -> None:
    """Sampling continues for the weights that are in both regions."""
    low = WeightDomain(np.array([[1.0, 0.0]]), np.array([0.6]))
    high = WeightDomain(np.array([[-1.0, 0.0]]), np.array([-0.3]))
    run = _run(domain=low, refine=lambda _look: high, epsilon=0.1)
    weights = np.sort(run.certificate.vertices[:, 0])
    np.testing.assert_allclose(weights, [0.3, 0.6])


def test_partition_with_a_maximized_objective() -> None:
    """Each cell holds the weights at which its alternative is the best."""
    flipped = MEANS.copy()
    flipped[:, 1] = 1 - flipped[:, 1]
    run = _run(
        flipped, observables=_observables(maximize=1), target="partition", epsilon=0.1
    )
    assert run.certified
    assert run.regions is not None
    for cell in run.regions.cells:
        if cell is not None:
            regret = _true_regret(MEANS, cell.alternative, cell.vertices)
            assert regret <= cell.regret + 1e-12


def test_documented_example() -> None:
    """The documented run samples the plans that decide, and its choice is right."""
    page = Path(__file__).parents[1] / "docs" / "api" / "targeted.md"
    code = page.read_text(encoding="utf-8").split("```python\n")[1].split("```")[0]
    scope: dict[str, Any] = {}
    exec(compile(code, str(page), "exec"), scope)  # ruff: ignore[exec-builtin]
    decision = scope["decision"]
    assert decision["certified"]
    assert decision["plan"] == 1
    assert min(decision["replicates"][1:3]) > 3 * decision["replicates"][0]
    vertices = scope["run"].certificate.vertices
    assert _true_regret(scope["MEANS"], 1, vertices) <= 0.1
