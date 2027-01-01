"""Sampling until a decision is certified.

Replicates go to the comparisons that prevent a certificate, and sampling stops as soon
as the certificate holds. The intervals hold at every number of replicates at once, so
neither the choice of the next alternative nor the time of stopping invalidates them.
"""

from __future__ import annotations

import math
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
    _certificate,
    _certify_cells,
    _check_epsilon,
)
from .protocols import Direction
from .regions import (
    _MAX_SYSTEMS,
    WeightDomain,
    _cell_vertices,
    _dominance,
    _duplicate_groups,
    _keep_rows,
    _reduce,
    _vertices,
)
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
# Looks this close to the tolerance, relative to the bounds, get a full certificate.
_NEAR = 1e-9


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
        joint_cost: Cost of an action of ``"joint"`` sampling, instead of ``costs``.
            Default: the sum of ``costs``.
        refine: Optional function that is called after every look without a certificate.
            It may return a further region. Sampling continues for the weights that are
            in both regions. An error in this function, or a region that leaves no
            weights, ends the run and its replicates are lost.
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
        results: One row for each replicate. ``metadata["allocation"]`` is its reason:
            ``"initial"``, ``"targeted"``, ``"exploration"``, ``"equal"`` or
            ``"joint"``.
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
    near: bool


@dataclass(frozen=True)
class _Conclusion:
    """What the run returns if it ends at a look."""

    certified: bool
    bounds: ContrastBounds
    certificate: DecisionCertificate
    regions: RegionCertificates | None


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
        self._cells = [self._corners] * n
        self._sums = np.zeros((n, k))
        self.allocation = _Allocation(
            [[] for _ in grid], [""] * n, ["not_assessed"] * n, failure_capture=capture
        )
        kind = _MeanBounds if goal.sampling == "individual" else _DifferenceBounds
        self.intervals = kind(self.allocation, observables, policy)
        self.cost = 0.0
        self.looks: list[SamplingLook] = []

    def _sample(self, alternatives: Sequence[int], reason: str) -> None:
        for index in alternatives:
            _evaluate(
                self.allocation,
                self._world,
                self._scorer,
                self._grid[index],
                index,
                self._policy,
            )
            trial = self.allocation.trials[index][-1]
            self._sums[index] += [trial.scores[o.name] for o in self._observables]
            trial.metadata["allocation"] = reason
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
        losses = self._sums / self.allocation.counts[:, None] * self._signs
        everyone = np.ones(len(losses), dtype=bool)
        twins = _duplicate_groups(losses, everyone)
        strictly = _dominance(losses, everyone, self._corners)[1]
        keep = _keep_rows(everyone, strictly, twins)
        self._cells = [
            _cell_vertices(losses, self.domain, i, keep, twins, 0.0)
            for i in range(len(losses))
        ]
        owners = [i for i, cell in enumerate(self._cells) if len(cell)]
        return self._over(owners, upper, [self._cells[i] for i in owners])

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
        margin = _NEAR * (1.0 + float(np.abs(upper).max()))
        return _Assessment(
            i, max(value, 0.0), other, weight, value <= self._goal.epsilon + margin
        )

    def conclude(self) -> _Conclusion:
        """Certify with the same bounds, cells and rules that are returned.

        Returns:
            The certificates, and whether they reach the goal.
        """
        bounds = self.intervals.bounds()
        everyone = np.ones(len(self._grid), dtype=bool)
        epsilon = self._goal.epsilon
        certificate = min(
            (
                _certificate(bounds, self._signs, i, self._corners, epsilon, everyone)
                for i in range(len(everyone))
            ),
            key=lambda c: (not c.certified, c.regret),
        )
        if self._goal.target == "choice":
            return _Conclusion(certificate.certified, bounds, certificate, None)
        regions = _certify_cells(
            bounds, self._signs, self._cells, self.domain, epsilon, everyone
        )
        certified = all(cell is None or cell.certified for cell in regions.cells)
        return _Conclusion(certified, bounds, certificate, regions)

    def look(self) -> bool:
        """Update the bounds and let the caller refine the region.

        Returns:
            Whether the goal is reached.
        """
        differences = self.intervals.update()
        state = self._assess(differences)
        self._record(state)
        if state.near and self.conclude().certified:
            return True
        further = (
            None if self._goal.refine is None else self._goal.refine(self.looks[-1])
        )
        if further is None or not self._restrict(further):
            return False
        state = self._assess(differences)
        self.looks.pop()
        self._record(state)
        return state.near and self.conclude().certified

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

    def _restrict(self, further: WeightDomain) -> bool:
        """Keep only the weights in the further region.

        Returns:
            Whether the region changed.

        Raises:
            TypeError: If it is not a region.
            ValueError: If it has other objectives or leaves no weights.
        """
        if not isinstance(further, WeightDomain):
            msg = "refine must return a WeightDomain or None"
            raise TypeError(msg)
        if further.matrix.shape[1] != len(self._observables):
            msg = "Weight domain columns must match the observables"
            raise ValueError(msg)
        known = set(_keys(self.domain))
        new = [i for i, key in enumerate(_keys(further)) if key not in known]
        if not new:
            return False
        domain = WeightDomain(
            np.vstack([self.domain.matrix, further.matrix[new]]),
            np.concatenate([self.domain.rhs, further.rhs[new]]),
        )
        try:
            corners = _corners(domain)
        except _EmptyRegionError as error:
            msg = "The region returned by refine leaves no weights"
            raise ValueError(msg) from error
        self.domain, self._corners = _binding(domain, corners), corners
        if self._goal.target == "partition":
            _check_size(self.domain, len(self._grid))
        return True

    def _next(self) -> tuple[list[int], str] | None:
        """Choose the alternatives of the next action.

        Returns:
            Their indices and the reason, or None if all have the largest number of
            replicates.
        """
        counts = self.allocation.counts
        open_ = [i for i, n in enumerate(counts) if n < self._policy.max_reps]
        if not open_:
            return None
        if self._joint:
            return open_, "joint"
        fewest = [min(open_, key=lambda i: (counts[i], i))]
        # Without this, an alternative that is never compared might never be certified.
        if self._goal.allocation == "equal":
            return fewest, "equal"
        if len(self.looks) % _EXPLORE == 0:
            return fewest, "exploration"
        gains = self.intervals.choose(
            (self.state.alternative, self.state.limiting), self.state.weight
        )
        gains = {i: gain / self._costs[i] for i, gain in gains.items() if i in open_}
        if not gains:
            return fewest, "exploration"
        paired = self._goal.sampling == "paired"
        best = sorted(gains) if paired else [max(gains, key=lambda i: gains[i])]
        return best, "targeted"

    def run(self) -> Literal["certified", "max_reps", "budget_exhausted"]:
        """Sample until the goal is reached or the budget is used.

        Returns:
            Why sampling stopped.
        """
        everyone = range(len(self._grid))
        for _ in range(self._policy.min_reps):
            self._sample(everyone, "initial")
        while not self.look():
            action = self._next()
            if action is None:
                return "max_reps"
            left = self._policy.max_evaluations - self.allocation.evaluations
            if len(action[0]) > left:
                return "budget_exhausted"
            self._sample(*action)
        return "certified"


class _EmptyRegionError(ValueError):
    """No weights satisfy the constraints."""


def _corners(domain: WeightDomain) -> NDArray[np.float64]:
    k = domain.matrix.shape[1]
    corners = _vertices(
        np.vstack([-np.eye(k), domain.matrix]),
        np.concatenate([np.zeros(k), domain.rhs]),
    )
    if not len(corners):
        msg = "Weight domain is empty"
        raise _EmptyRegionError(msg)
    return corners


def _keys(domain: WeightDomain) -> list[bytes]:
    """Describe each constraint independently of its scale.

    Returns:
        Equal values for constraints that hold for the same weights.
    """
    keys = []
    for i in range(len(domain.rhs)):
        a, b, holds = _reduce(domain.matrix[[i]], domain.rhs[[i]])
        # A constraint with equal coefficients holds for all weights or for none.
        row = np.column_stack([a, b]) if len(a) else np.array([float(holds)])
        # Adding zero turns a negative zero into a positive one.
        keys.append((np.round(row, 12) + 0.0).tobytes())
    return keys


def _binding(domain: WeightDomain, corners: NDArray[np.float64]) -> WeightDomain:
    """Leave out the constraints that hold with a margin everywhere in the region.

    Returns:
        The same region. Without this, a long run with many refinements would have
        more and more constraints.
    """
    keep = []
    for i in range(len(domain.rhs)):
        a, b, _ = _reduce(domain.matrix[[i]], domain.rhs[[i]])
        if len(a) and float((corners @ a[0]).max()) >= b[0] - 1e-9:
            keep.append(i)
    return WeightDomain(domain.matrix[keep], domain.rhs[keep])


def _check_size(domain: WeightDomain, n: int) -> None:
    """Refuse a partition whose cells could not be computed at a later look.

    Raises:
        ValueError: If there are too many alternatives for this number of objectives.
    """
    k = domain.matrix.shape[1]
    systems = math.comb(k + len(domain.rhs) + n - 1, k - 1)
    if systems > _MAX_SYSTEMS:
        msg = (
            f"A partition of {n} alternatives with {k} objectives may need {systems} "
            f"vertex systems (limit {_MAX_SYSTEMS}). Use fewer alternatives or "
            "target='choice'"
        )
        raise ValueError(msg)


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
        msg = "costs must be one positive finite number for each alternative"
        if goal.joint_cost is not None:
            msg = "Set costs or joint_cost, but not both"
            raise ValueError(msg)
        try:
            costs = tuple(float(cost) for cost in goal.costs)
        except (TypeError, ValueError) as error:
            raise ValueError(msg) from error
        if len(costs) != n or not all(np.isfinite(c) and c > 0 for c in costs):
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
    if goal.target == "partition":
        _check_size(run.domain, len(grid))
    reason = run.run()
    end = run.conclude()
    results = _raw_results(run.allocation, observables)
    summary = results.aggregate_replicates()
    return CertifiedRun(
        results=results,
        summary=summary,
        bounds=end.bounds,
        certificate=end.certificate,
        regions=end.regions,
        certified=end.certified,
        stopping_reason=reason,
        replicates=tuple(map(int, run.allocation.counts)),
        cost=run.cost,
        domain=run.domain,
        looks=tuple(run.looks),
        goal=goal,
        policy=policy,
    )
