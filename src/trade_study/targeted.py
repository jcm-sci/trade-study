"""Sampling until a decision is certified.

Replicates go to the comparisons that prevent a certificate, and sampling stops as soon
as the certificate holds. The intervals hold at every number of replicates at once, so
neither the choice of the next alternative nor the time of stopping invalidates them.
"""

from __future__ import annotations

import operator
from copy import deepcopy
from dataclasses import dataclass
from itertools import combinations
from typing import TYPE_CHECKING, Any, Literal, cast, get_args

import numpy as np

from .certificates import (
    ContrastBounds,
    DecisionCertificate,
    RegionCertificates,
    _check_epsilon,
    certify_choice,
    certify_regions,
)
from .protocols import Direction
from .regions import WeightDomain, _Geometry, _vertices, preference_regions
from .runner import _generate_accepts_rep
from .sequences import _interval_stream
from .sequential import (
    ReplicationPolicy,
    _Allocation,
    _evaluate,
    _FailureCapture,
    _raw_results,
    _snapshot_policy,
    _time_uniform_intervals,
    _validate,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from numpy.typing import NDArray

    from .protocols import Observable, ResultsTable, Scorer, Simulator
    from .sequences import SequenceMethod, _IntervalStream

_Target = Literal["choice", "partition"]
_Sampling = Literal["individual", "paired", "joint"]
_Share = Literal["targeted", "equal"]
# One action in this many goes to the alternative with the fewest replicates.
_EXPLORE = 10


@dataclass(frozen=True)
class SamplingLook:
    """State of a run after an action, before the next one is chosen.

    Attributes:
        evaluations: Simulator evaluations so far.
        cost: Cost of these evaluations.
        replicates: Replicates of each alternative.
        alternative: For the target ``"choice"``, the alternative with the smallest
            certified regret. For ``"partition"``, the one whose cell has the largest.
        regret: This regret.
        limiting: The alternative with the largest bound in the comparison.
        limiting_weight: The weight at which the bound is largest.
        domain: Region of the weights.
    """

    evaluations: int
    cost: float
    replicates: tuple[int, ...]
    alternative: int
    regret: float
    limiting: int
    limiting_weight: NDArray[np.float64]
    domain: WeightDomain


@dataclass(frozen=True)
class CertificationGoal:
    """What to certify, and how to sample for it.

    Attributes:
        epsilon: Tolerated regret, in weighted-loss units.
        domain: Region of the weights; all weights by default.
        target: ``"choice"`` stops when one alternative is certified for the whole
            region. ``"partition"`` stops when every cell of the partition by the mean
            scores is certified.
        sampling: ``"individual"`` uses an interval for the mean of each alternative.
            ``"paired"`` uses intervals for the differences between alternatives on
            the same replicates; this is better if the simulator gives alternatives the
            same random inputs in the same replicate. ``"joint"`` does the same, and
            every action replicates all alternatives.
        allocation: ``"targeted"`` samples the alternatives of the comparison with the
            largest bound. ``"equal"`` samples all alternatives in turn.
        costs: Cost of a replicate of each alternative; one by default.
        joint_cost: Cost of an action of ``"joint"`` sampling. Default: the sum of
            ``costs``.
        refine: Optional function that is called after every look without a certificate.
            It may return a further region. Sampling continues for the weights that are
            in both regions.
    """

    epsilon: float
    domain: WeightDomain | None = None
    target: Literal["choice", "partition"] = "choice"
    sampling: Literal["individual", "paired", "joint"] = "individual"
    allocation: Literal["targeted", "equal"] = "targeted"
    costs: Sequence[float] | None = None
    joint_cost: float | None = None
    refine: Callable[[SamplingLook], WeightDomain | None] | None = None


@dataclass(frozen=True, eq=False)
class CertifiedRun:
    """Replicates and the certificate that they support.

    Attributes:
        results: One row for each replicate.
        summary: Mean scores of each alternative.
        bounds: Bounds on the differences. They may be used for other certificates at
            the same confidence.
        certificate: Certificate of the alternative with the smallest certified regret
            over the final region.
        regions: For the target ``"partition"``, the certificates of its cells.
        certified: Whether the goal was reached.
        stopping_reason: ``"certified"``, ``"max_reps"`` or ``"budget_exhausted"``.
        replicates: Replicates of each alternative.
        cost: Cost of all replicates.
        domain: Final region of the weights.
        looks: State after every action.
        goal: Goal of the run.
        policy: Policy of the run.
    """

    results: ResultsTable
    summary: ResultsTable
    bounds: ContrastBounds
    certificate: DecisionCertificate
    regions: RegionCertificates | None
    certified: bool
    stopping_reason: Literal["certified", "max_reps", "budget_exhausted"]
    replicates: tuple[int, ...]
    cost: float
    domain: WeightDomain
    looks: tuple[SamplingLook, ...]
    goal: CertificationGoal
    policy: ReplicationPolicy


class _MeanBounds:
    """Intervals for the mean of each alternative."""

    def __init__(
        self,
        allocation: _Allocation,
        observables: list[Observable],
        policy: ReplicationPolicy,
    ) -> None:
        self._allocation, self._observables = allocation, observables
        self._policy = policy
        self._ends = np.zeros((0, 0, 2))

    def update(self) -> NDArray[np.float64]:
        """Take the new replicates.

        Returns:
            Lower and upper bounds of the differences, shape ``(2, N, N, K)``.
        """
        self._ends = _time_uniform_intervals(
            self._allocation, self._observables, self._policy
        )
        low, high = self._ends[..., 0], self._ends[..., 1]
        return np.stack([low[:, None] - high[None], high[:, None] - low[None]])

    def choose(
        self, pair: tuple[int, int], weight: NDArray[np.float64]
    ) -> dict[int, float]:
        """Rate each alternative by its part of the width of the comparison.

        Returns:
            The expected gain from one more replicate, up to a common factor.
        """
        widths = (self._ends[..., 1] - self._ends[..., 0]) @ weight
        return {i: widths[i] / len(self._allocation.trials[i]) for i in pair}

    def bounds(self) -> ContrastBounds:
        """Return the bounds for certificates."""
        return ContrastBounds(
            n_alternatives=len(self._ends),
            observables=tuple(o.name for o in self._observables),
            confidence=self._policy.confidence,
            anytime=True,
            method=self._policy.interval,
            _intervals=np.moveaxis(self._ends, 2, 0),
        )


class _DifferenceBounds:
    """Intervals for the differences between alternatives on the same replicates."""

    def __init__(
        self,
        allocation: _Allocation,
        observables: list[Observable],
        policy: ReplicationPolicy,
    ) -> None:
        self._allocation, self._observables = allocation, observables
        self._policy = policy
        n, k = len(allocation.trials), len(observables)
        self._pairs = list(combinations(range(n), 2))
        self._counts = dict.fromkeys(self._pairs, 0)
        error = (1.0 - policy.confidence) / (len(self._pairs) * k)
        limits = [policy.score_bounds[o.name] for o in observables]
        self._streams: dict[tuple[int, int], list[_IntervalStream]] = {
            pair: [
                _interval_stream(
                    cast("SequenceMethod", policy.interval),
                    (low - high, high - low),
                    error,
                )
                for low, high in limits
            ]
            for pair in self._pairs
        }
        self._ends = np.zeros((2, n, n, k))

    def update(self) -> NDArray[np.float64]:
        """Take the replicates that both alternatives of a pair now have.

        Returns:
            Lower and upper bounds of the differences, shape ``(2, N, N, K)``.
        """
        trials = self._allocation.trials
        for pair in self._pairs:
            first, second = pair
            shared = min(len(trials[first]), len(trials[second]))
            for rep in range(self._counts[pair], shared):
                a, b = trials[first][rep].scores, trials[second][rep].scores
                for j, item in enumerate(self._observables):
                    lower, upper = self._streams[pair][j].add(
                        float(a[item.name]) - float(b[item.name])
                    )
                    self._ends[:, first, second, j] = lower, upper
                    self._ends[:, second, first, j] = -upper, -lower
            self._counts[pair] = shared
        return self._ends

    def choose(
        self, pair: tuple[int, int], weight: NDArray[np.float64]
    ) -> dict[int, float]:
        """Rate only the alternative with fewer replicates, or both if equal.

        Returns:
            One for each alternative that the pair needs for its next replicate.
        """
        del weight
        counts = {i: len(self._allocation.trials[i]) for i in pair}
        return {i: 1.0 for i in pair if counts[i] == min(counts.values())}

    def bounds(self) -> ContrastBounds:
        """Return the bounds for certificates."""
        return ContrastBounds(
            n_alternatives=len(self._allocation.trials),
            observables=tuple(o.name for o in self._observables),
            confidence=self._policy.confidence,
            anytime=True,
            method=self._policy.interval,
            _contrasts=self._ends.copy(),
        )


@dataclass(frozen=True)
class _Assessment:
    """The comparison that decides on the goal."""

    alternative: int
    regret: float
    limiting: int
    weight: NDArray[np.float64]
    certified: bool


class _Run:
    """Mutable state of one run."""

    def __init__(
        self,
        world: Simulator,
        scorer: Scorer,
        grid: list[dict[str, Any]],
        observables: list[Observable],
        policy: ReplicationPolicy,
        goal: CertificationGoal,
        capture: _FailureCapture | None,
    ) -> None:
        n, k = len(grid), len(observables)
        self._world, self._scorer, self._grid = world, scorer, grid
        self._observables, self._policy, self._goal = observables, policy, goal
        self._signs = np.array([
            1.0 if o.direction == Direction.MINIMIZE else -1.0 for o in observables
        ])
        self._costs = np.ones(n) if goal.costs is None else np.asarray(goal.costs)
        self._joint = goal.sampling == "joint"
        self._joint_cost = (
            float(self._costs.sum()) if goal.joint_cost is None else goal.joint_cost
        )
        self.domain = WeightDomain.simplex(k) if goal.domain is None else goal.domain
        self._corners = _corners(self.domain)
        self.allocation = _Allocation(
            [[] for _ in grid], [""] * n, ["not_assessed"] * n, failure_capture=capture
        )
        kind = _MeanBounds if goal.sampling == "individual" else _DifferenceBounds
        self.intervals = kind(self.allocation, observables, policy)
        self.cost = 0.0
        self.looks: list[SamplingLook] = []

    def _sample(self, alternatives: Sequence[int]) -> None:
        for index in alternatives:
            _evaluate(
                self.allocation,
                self._world,
                self._scorer,
                self._grid[index],
                index,
                self._policy,
            )
            row = self.allocation.trials[index][-1].metadata
            if row["allocation"] != "initial":
                row["allocation"] = self._goal.allocation
            if not self._joint:
                self.cost += float(self._costs[index])
        if self._joint:
            self.cost += self._joint_cost

    def _assess(self, differences: NDArray[np.float64]) -> _Assessment:
        """Find the comparison that decides, with bounds on loss differences.

        Returns:
            For a choice, the alternative with the smallest regret; for a partition,
            the cell with the largest.
        """
        upper = (differences * self._signs).max(axis=0)
        if self._goal.target == "choice":
            return self._over(range(len(upper)), upper, [self._corners] * len(upper))
        means = np.array([
            [
                np.mean([trial.scores[o.name] for trial in rows])
                for o in self._observables
            ]
            for rows in self.allocation.trials
        ])
        cells = _Geometry.build(
            means * self._signs, np.ones(len(means), dtype=bool), self.domain, 0.0
        ).cells
        owners = [i for i, cell in enumerate(cells) if len(cell)]
        return self._over(owners, upper, [cells[i] for i in owners])

    def _over(
        self,
        owners: Sequence[int],
        upper: NDArray[np.float64],
        cells: Sequence[NDArray[np.float64]],
    ) -> _Assessment:
        found = []
        for i, vertices in zip(owners, cells, strict=True):
            values = np.maximum(vertices, 0.0) @ upper[i].T
            values[:, i] = -np.inf
            row, other = np.unravel_index(int(values.argmax()), values.shape)
            found.append((float(values[row, other]), i, int(other), vertices[row]))
        pick = min if self._goal.target == "choice" else max
        value, i, other, weight = pick(found, key=operator.itemgetter(0))
        return _Assessment(
            i, max(value, 0.0), other, weight, value <= self._goal.epsilon
        )

    def look(self) -> bool:
        """Update the bounds and let the caller refine the region.

        Returns:
            Whether the goal is reached.
        """
        differences = self.intervals.update()
        state = self._assess(differences)
        self._record(state)
        if state.certified or self._goal.refine is None:
            return state.certified
        further = self._goal.refine(self.looks[-1])
        if further is None:
            return False
        self._restrict(further)
        state = self._assess(differences)
        self.looks.pop()
        self._record(state)
        return state.certified

    def _record(self, state: _Assessment) -> None:
        self.state = state
        self.looks.append(
            SamplingLook(
                evaluations=self.allocation.evaluations,
                cost=self.cost,
                replicates=tuple(map(int, self.allocation.counts)),
                alternative=state.alternative,
                regret=state.regret,
                limiting=state.limiting,
                limiting_weight=state.weight,
                domain=self.domain,
            )
        )

    def _restrict(self, further: WeightDomain) -> None:
        if not isinstance(further, WeightDomain):
            msg = "refine must return a WeightDomain or None"
            raise TypeError(msg)
        if further.matrix.shape[1] != len(self._observables):
            msg = "Weight domain columns must match the observables"
            raise ValueError(msg)
        self.domain = WeightDomain(
            np.vstack([self.domain.matrix, further.matrix]),
            np.concatenate([self.domain.rhs, further.rhs]),
        )
        try:
            self._corners = _corners(self.domain)
        except ValueError as error:
            msg = "The region returned by refine leaves no weights"
            raise ValueError(msg) from error

    def _next(self) -> list[int] | None:
        """Choose the alternatives of the next action.

        Returns:
            Their indices, or None if all have the largest number of replicates.
        """
        counts = self.allocation.counts
        open_ = [i for i, n in enumerate(counts) if n < self._policy.max_reps]
        if not open_:
            return None
        if self._joint:
            return open_
        fewest = [min(open_, key=lambda i: (counts[i], i))]
        # Without this, an alternative that is never compared might never be certified.
        if self._goal.allocation == "equal" or len(self.looks) % _EXPLORE == 0:
            return fewest
        gains = self.intervals.choose(
            (self.state.alternative, self.state.limiting), self.state.weight
        )
        gains = {i: gain / self._costs[i] for i, gain in gains.items() if i in open_}
        if not gains:
            return fewest
        if self._goal.sampling == "paired":
            return sorted(gains)
        return [max(gains, key=lambda i: gains[i])]

    def run(self) -> Literal["certified", "max_reps", "budget_exhausted"]:
        """Sample until the goal is reached or the budget is used.

        Returns:
            Why sampling stopped.
        """
        everyone = range(len(self._grid))
        for _ in range(self._policy.min_reps):
            self._sample(everyone)
        while not self.look():
            action = self._next()
            if action is None:
                return "max_reps"
            left = self._policy.max_evaluations - self.allocation.evaluations
            if len(action) > left:
                return "budget_exhausted"
            self._sample(action)
        return "certified"


def _corners(domain: WeightDomain) -> NDArray[np.float64]:
    k = domain.matrix.shape[1]
    corners = _vertices(
        np.vstack([-np.eye(k), domain.matrix]),
        np.concatenate([np.zeros(k), domain.rhs]),
    )
    if not len(corners):
        msg = "Weight domain is empty"
        raise ValueError(msg)
    return corners


def _check_goal(goal: CertificationGoal, n: int, k: int) -> CertificationGoal:
    """Check a goal and detach it from the caller.

    Returns:
        The goal with costs as a tuple.

    Raises:
        ValueError: If a field is invalid.
    """
    _check_epsilon(goal.epsilon)
    for value, allowed, name in (
        (goal.target, _Target, "target"),
        (goal.sampling, _Sampling, "sampling"),
        (goal.allocation, _Share, "allocation"),
    ):
        if value not in get_args(allowed):
            msg = f"{name} must be one of {get_args(allowed)}, got {value!r}"
            raise ValueError(msg)
    if goal.domain is not None and goal.domain.matrix.shape[1] != k:
        msg = "Weight domain columns must match the observables"
        raise ValueError(msg)
    costs = None
    if goal.costs is not None:
        costs = tuple(float(cost) for cost in goal.costs)
        if len(costs) != n or not all(np.isfinite(c) and c > 0 for c in costs):
            msg = "costs must be one positive finite number for each alternative"
            raise ValueError(msg)
    if goal.joint_cost is not None and (
        goal.sampling != "joint"
        or not (np.isfinite(goal.joint_cost) and goal.joint_cost > 0)
    ):
        msg = "joint_cost must be positive and needs sampling='joint'"
        raise ValueError(msg)
    return CertificationGoal(
        epsilon=float(goal.epsilon),
        domain=goal.domain,
        target=goal.target,
        sampling=goal.sampling,
        allocation=goal.allocation,
        costs=costs,
        joint_cost=goal.joint_cost,
        refine=goal.refine,
    )


def run_until_certified(
    world: Simulator,
    scorer: Scorer,
    grid: list[dict[str, Any]],
    observables: list[Observable],
    *,
    goal: CertificationGoal,
    policy: ReplicationPolicy,
    capture_failure: bool = False,
) -> CertifiedRun:
    """Replicate the alternatives that matter until a decision is certified.

    After every action the bounds of all comparisons are updated. If the goal is not
    reached, the next replicate goes to the comparison with the largest bound. One
    action in ten goes to the alternative with the fewest replicates.

    Args:
        world: Simulator, as in :func:`~trade_study.run_sequential`. For ``"paired"``
            and ``"joint"`` sampling it must accept ``rep`` and give all alternatives
            the same random inputs for the same ``rep``.
        scorer: Scorer with finite values within the declared bounds.
        grid: Alternatives.
        observables: Objectives with directions; ``Observable.weight`` is ignored.
        goal: What to certify, and how to sample.
        policy: Score bounds, budget and confidence. ``interval`` must be ``"betting"``
            or ``"stitched"``, because sampling stops at a time that depends on the
            results. ``equivalence`` and fixed allocation have no meaning here.
        capture_failure: As in :func:`~trade_study.run_sequential`.

    Returns:
        The replicates, the bounds and the certificate. If the budget is used first,
        ``certified`` is false, and the certificate has the regret that was reached.

    Raises:
        ValueError: If the goal, the policy or a score is invalid.
        TypeError: If ``capture_failure`` is not boolean.

    Notes:
        At the stated confidence, all bounds hold at all looks together, for every
        weight. This needs independent replicates with a fixed mean, and the declared
        score bounds. It does not depend on the rules for sampling and stopping or on
        ``refine``, which may all use the results.
    """
    if not isinstance(capture_failure, bool):
        msg = "capture_failure must be boolean"
        raise TypeError(msg)
    grid, observables = list(grid), list(observables)
    if len(grid) < 2 or len(observables) < 2:
        msg = "A certificate needs at least two alternatives and two observables"
        raise ValueError(msg)
    _validate(policy, observables, [], len(grid))
    if (
        policy.interval == "hoeffding"
        or policy.allocation == "fixed"
        or policy.equivalence
    ):
        msg = (
            "Sampling for a certificate needs interval='betting' or 'stitched', "
            "adaptive allocation and no equivalence"
        )
        raise ValueError(msg)
    policy = _snapshot_policy(policy)
    goal = _check_goal(goal, len(grid), len(observables))
    if goal.sampling != "individual" and not _generate_accepts_rep(world):
        msg = f"{goal.sampling} sampling needs a simulator that accepts rep"
        raise ValueError(msg)
    capture = (
        _FailureCapture(deepcopy(grid), deepcopy(observables), [])
        if capture_failure
        else None
    )
    run = _Run(world, scorer, grid, observables, policy, goal, capture)
    reason = run.run()
    bounds = run.intervals.bounds()
    results = _raw_results(run.allocation, observables)
    summary = results.aggregate_replicates()
    certificates = [
        certify_choice(bounds, observables, i, domain=run.domain, epsilon=goal.epsilon)
        for i in range(len(grid))
    ]
    regions = None
    if goal.target == "partition":
        regions = certify_regions(
            bounds,
            observables,
            preference_regions(
                summary.scores, observables, domain=run.domain, epsilon=goal.epsilon
            ),
        )
    return CertifiedRun(
        results=results,
        summary=summary,
        bounds=bounds,
        certificate=min(certificates, key=lambda c: c.regret),
        regions=regions,
        certified=reason == "certified",
        stopping_reason=reason,
        replicates=tuple(map(int, run.allocation.counts)),
        cost=run.cost,
        domain=run.domain,
        looks=tuple(run.looks),
        goal=goal,
        policy=policy,
    )
