"""How often, where and at what cost two score tables lead to different choices.

``decision_stability`` compares the weighted choices of two tables of scores for
the same alternatives over a whole weight domain. ``replicate_stability`` repeats
that comparison for replicate or bootstrap draws.
"""

from __future__ import annotations

import math
import operator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from .margins import _best, _clip
from .protocols import ResultsTable
from .regions import (
    _EPS,
    _FEASIBLE,
    WeightDomain,
    _affine_rank,
    _domain_weights,
    _exact_measure,
    _extent,
    _Geometry,
    _losses,
    _ordered,
    _sampler,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

    from numpy.typing import ArrayLike, NDArray

    from .protocols import Observable
    from .regions import _WeightSampler

# separates bootstrap resampling from the seeds of the individual comparisons
_BOOTSTRAP_STREAM = (1,)


@dataclass(frozen=True)
class DecisionChange:
    """One pair of different choices and the weights where it occurs.

    Attributes:
        reference: Alternative chosen from the reference table.
        other: Alternative chosen from the other table; -1 when that table has
            no eligible alternative.
        probability: Preference probability of this pair.
        regret: Contribution of this pair to the mean regret, infinite when
            ``other`` is excluded from the reference table.
        vertices: Corners of the region, shape ``(v, K)``. Empty when
            probabilities are Monte Carlo estimates.
    """

    reference: int
    other: int
    probability: float
    regret: float
    vertices: NDArray[np.float64]


@dataclass(frozen=True)
class DecisionStability:
    """Disagreement between the choices of two score tables.

    Regret is the weighted loss of the other table's choice minus that of the
    reference table's choice, both read from the reference table. A choice that is
    infeasible or not finite in the reference table has infinite regret.

    Attributes:
        observable_names: Objective names in column order.
        change_probability: Preference probability that the choices differ.
        infeasible_probability: Preference probability that the other table's
            choice has infinite regret.
        mean_regret: Mean regret over the preference law; infinite when
            ``infeasible_probability`` is positive.
        worst_regret: Largest regret over the domain.
        worst_weights: A weight vector where ``worst_regret`` occurs.
        feasible_mean_regret: Mean regret where it is finite; NaN when it never
            is.
        feasible_worst_regret: Largest finite regret; NaN when there is none.
        standard_errors: Monte Carlo standard errors of ``change_probability``,
            ``infeasible_probability`` and ``feasible_mean_regret`` (zeros when
            exact).
        changes: Pairs of different choices, most probable first.
        measure: Preference law: ``simplex``, ``sphere``, ``dirichlet`` or
            ``custom``.
        exact: Whether probabilities and mean regret are computed from the
            geometry rather than by Monte Carlo. Worst-case regret always is.
        n_samples: Accepted Monte Carlo weights (0 when exact).
    """

    observable_names: list[str]
    change_probability: float
    infeasible_probability: float
    mean_regret: float
    worst_regret: float
    worst_weights: NDArray[np.float64]
    feasible_mean_regret: float
    feasible_worst_regret: float
    standard_errors: dict[str, float]
    changes: list[DecisionChange]
    measure: str
    exact: bool
    n_samples: int


@dataclass(frozen=True)
class ReplicateStability:
    """Decision stability over replicate or bootstrap draws.

    Attributes:
        design_points: Design point of each alternative, in the index order used
            by the comparisons.
        reps: Replicates used: those with a row for every design point, and for
            both tables when paired.
        n_incomplete: Replicates left out because a row was missing.
        paired: Whether the reference was replicated and matched by ``rep``.
        n_boot: Bootstrap draws; 0 when each draw is one replicate.
        comparisons: One comparison per draw.
        n_infeasible: Draws with a positive ``infeasible_probability``.
        estimates: Means over draws of ``change_probability``,
            ``infeasible_probability``, ``feasible_mean_regret`` and
            ``feasible_worst_regret``. Undefined regrets are left out; the mean
            is NaN when all are undefined.
        standard_errors: Monte Carlo standard errors of those means; NaN for
            fewer than two draws.
    """

    design_points: list[Any]
    reps: list[Any]
    n_incomplete: int
    paired: bool
    n_boot: int
    comparisons: list[DecisionStability]
    n_infeasible: int
    estimates: dict[str, float]
    standard_errors: dict[str, float]


@dataclass(frozen=True)
class _Table:
    """Losses of one table with the optimality cells of its alternatives."""

    losses: NDArray[np.float64]
    eligible: NDArray[np.bool_]
    corners: NDArray[np.float64]
    cells: list[tuple[int, NDArray[np.float64]]]

    @classmethod
    def build(
        cls,
        losses: NDArray[np.float64],
        eligible: NDArray[np.bool_],
        domain: WeightDomain,
    ) -> _Table:
        """Find each cell once, giving shared cells to the lowest index.

        Returns:
            Table with its nonempty cells. Without an eligible alternative the
            whole domain belongs to index -1.
        """
        geometry = _Geometry.build(losses, eligible, domain, 0.0)
        shadow = {i for group in geometry.duplicates for i in group[1:]}
        cells = [
            (i, cell)
            for i, cell in enumerate(geometry.cells)
            if len(cell) and i not in shadow
        ]
        if not np.any(eligible):
            cells = [(-1, geometry.corners)]
        return cls(losses, eligible, geometry.corners, cells)

    def rivals(self, index: int) -> NDArray[np.float64]:
        """Return the loss differences of every other eligible alternative."""
        if index < 0:
            return np.zeros((0, self.losses.shape[1]))
        others = self.eligible.copy()
        others[index] = False
        return np.asarray(self.losses[others] - self.losses[index], dtype=float)


def _integral(
    points: NDArray[np.float64], slope: NDArray[np.float64], law: str
) -> float:
    """Integrate ``w @ slope`` over a cell for ``K <= 3``, unnormalised.

    Gauss-Legendre quadrature is exact for the simplex law and accurate to
    roundoff for the smooth sphere density.

    Returns:
        Integral in the units of ``_exact_measure``.
    """
    k = points.shape[1]
    x, y = np.polynomial.legendre.leggauss(24)
    x, y = (x + 1) / 2, y / 2
    if k == 2:
        i, j = _extent(points)
        w = points[i] + x[:, None] * (points[j] - points[i])
        mass = y * float(np.linalg.norm(points[j] - points[i]))
    else:
        poly = _ordered(points)
        u, v = np.repeat(x, len(x)), np.tile(x, len(x))
        # collapse the unit square onto each triangle of a fan
        square = np.outer(y, y).ravel() * u
        nodes, masses = [], []
        for t in range(1, len(poly) - 1):
            near, far = poly[t] - poly[0], poly[t + 1] - poly[0]
            nodes.append(poly[0] + np.outer(u * (1 - v), near) + np.outer(u * v, far))
            masses.append(square * np.linalg.norm(np.cross(near, far)))
        w, mass = np.vstack(nodes), np.concatenate(masses)
    if law == "sphere":
        mass /= math.sqrt(k) * np.linalg.norm(w, axis=1) ** k
    return float(mass @ (w @ slope))


def _distinct(points: NDArray[np.float64]) -> NDArray[np.float64]:
    """Drop corners repeated by clipping, keeping their order.

    Returns:
        Corners that differ by more than the vertex tolerance.
    """
    gaps = np.abs(points[:, None] - points[None]).max(axis=-1)
    repeated = np.tril(gaps <= _FEASIBLE, k=-1).any(axis=1)
    return np.asarray(points[~repeated], dtype=float)


def _overlaps(
    reference: _Table, other: _Table
) -> Iterator[tuple[int, int, NDArray[np.float64]]]:
    """Intersect the full cells of two tables for ``K <= 3``.

    Yields:
        Reference choice, other choice and the corners of their shared region.
    """
    k = reference.losses.shape[1]
    rivals = [(j, other.rivals(j)) for j, _ in other.cells]
    for i, cell in reference.cells:
        if _affine_rank(cell) < k - 1:
            continue
        full = cell[list(_extent(cell))] if k == 2 else _ordered(cell)
        for j, differences in rivals:
            points = full
            lowest = (differences @ full.T).min(axis=1, initial=np.inf)
            for difference in differences[lowest < 0]:
                points = _clip(points, points @ difference)
                if not len(points):
                    break
            points = _distinct(points)
            if len(points) >= k and _affine_rank(points) == k - 1:
                yield i, j, points


def _exact_changes(
    reference: _Table, other: _Table, law: str
) -> tuple[list[DecisionChange], float, tuple[float, float]]:
    """Measure every region of disagreement for ``K <= 3``.

    Returns:
        Changes, infeasible probability, and the finite regret with no square.
    """
    total = _exact_measure(reference.corners, law)
    changes = []
    infeasible = regret = 0.0
    for i, j, points in _overlaps(reference, other):
        if i == j:
            continue
        probability = _exact_measure(points, law) / total
        if j >= 0 and reference.eligible[j]:
            slope = reference.losses[j] - reference.losses[i]
            lost = max(_integral(points, slope, law) / total, 0.0)
            regret += lost
        else:
            lost = math.inf
            infeasible += probability
        changes.append(DecisionChange(i, j, probability, lost, points))
    return changes, infeasible, (regret, 0.0)


def _sampled_changes(
    reference: _Table,
    other: _Table,
    batches: Iterator[NDArray[np.float64]],
) -> tuple[list[DecisionChange], float, tuple[float, float], int]:
    """Estimate every pair of different choices from sampled weights.

    Returns:
        Changes, infeasible probability, mean finite regret with its square, and
        accepted weights.
    """
    n = len(reference.losses)
    # the last column holds an absent choice
    counts, lost = np.zeros((2, n, n + 1))
    squares, accepted = 0.0, 0
    kept = np.flatnonzero(reference.eligible)
    candidates = np.flatnonzero(other.eligible)
    for sample in batches:
        w = sample / sample.sum(axis=1, keepdims=True)
        i = kept[_best(reference.losses[kept], w)]
        j = (
            candidates[_best(other.losses[candidates], w)]
            if len(candidates)
            else np.full(len(w), n)
        )
        regret = np.full(len(w), np.inf)
        known = np.append(reference.eligible, False)[j]
        gap = reference.losses[j[known]] - reference.losses[i[known]]
        regret[known] = np.maximum(np.einsum("ij,ij->i", w[known], gap), 0.0)
        np.add.at(counts, (i, j), 1)
        np.add.at(lost, (i, j), regret)
        squares += float((regret[known] ** 2).sum())
        accepted += len(w)
    changes = [
        DecisionChange(
            int(i),
            int(j) if j < n else -1,
            float(counts[i, j] / accepted),
            float(lost[i, j] / accepted),
            reference.corners[:0],
        )
        for i, j in zip(*np.nonzero(counts), strict=True)
        if i != j
    ]
    return (
        changes,
        math.fsum(c.probability for c in changes if math.isinf(c.regret)),
        (float(lost[np.isfinite(lost)].sum()) / accepted, squares / accepted),
        accepted,
    )


@dataclass(frozen=True)
class _Average:
    """Averages over a preference law; see :class:`DecisionStability`."""

    changes: list[DecisionChange]
    changed: float
    infeasible: float
    regret: float
    errors: dict[str, float]
    accepted: int

    @classmethod
    def build(
        cls,
        changes: list[DecisionChange],
        infeasible: float,
        sums: tuple[float, float],
        accepted: int,
    ) -> _Average:
        """Condition the regret on feasible choices and attach sampling errors.

        ``sums`` holds the total finite regret and its square, per accepted weight
        or, with no accepted weights, per unit of exact probability.

        Returns:
            Averages with zero errors when exact.
        """
        changed = min(math.fsum(c.probability for c in changes), 1.0)
        infeasible = min(infeasible, 1.0)
        # an exact share within roundoff of 1 leaves no feasible preferences
        share = 1.0 - infeasible if infeasible < 1.0 - _FEASIBLE else 0.0
        mean = sums[0] / share if share else math.nan
        errors = [0.0, 0.0, 0.0]
        if accepted:
            spread = max(sums[1] / share - mean**2, 0.0) if share else math.nan
            errors = [
                math.sqrt(changed * (1 - changed) / accepted),
                math.sqrt(infeasible * share / accepted),
                math.sqrt(spread / (share * accepted)) if share else math.nan,
            ]
        names = ("change_probability", "infeasible_probability", "feasible_mean_regret")
        return cls(
            sorted(changes, key=lambda c: -c.probability),
            changed,
            infeasible,
            mean,
            dict(zip(names, errors, strict=True)),
            accepted,
        )


def _tie(differences: NDArray[np.float64], w: NDArray[np.float64]) -> NDArray[Any]:
    """Bound the error of weighted differences at computed corners.

    A corner solves equations scaled by their largest coefficient, so its error is
    a few units in the last place of the largest score difference, even in an
    objective that has no weight there.

    Returns:
        One tolerance per difference and corner.
    """
    size = np.abs(differences)
    return np.asarray(
        _FEASIBLE * (size @ w.T)
        + 16 * _EPS * size.max(axis=1, initial=0.0, keepdims=True)
    )


def _worst(
    reference: _Table, other: _Table
) -> tuple[float, NDArray[np.float64], float]:
    """Maximise regret over the domain, exactly for any ``K``.

    Within a cell of the other table regret is a maximum of linear functions, so
    it is largest at a corner of the cell.

    Returns:
        Worst regret, a weight where it occurs, and the worst finite regret.
    """
    worst, finite = -math.inf, math.nan
    where = reference.corners[0]
    for j, cell in other.cells:
        w = np.where(cell > 4 * _EPS, cell, 0.0)
        w /= w.sum(axis=1, keepdims=True)
        # enumeration has a slack relative to the largest score, so very large
        # scores can admit corners where this alternative does not win
        rivals = other.rivals(j)
        w = w[np.all(rivals @ w.T >= -_tie(rivals, w), axis=0)]
        if not len(w):
            continue
        if j < 0 or not reference.eligible[j]:
            regret = np.full(len(w), np.inf)
        else:
            gaps = -reference.rivals(j)
            values = gaps @ w.T
            values[values <= _tie(gaps, w)] = 0.0
            regret = values.max(axis=0, initial=0.0)
            finite = float(np.fmax(finite, regret.max()))
        top = int(regret.argmax())
        if regret[top] > worst:
            worst, where = float(regret[top]), w[top]
    return worst, where.copy(), finite


def decision_stability(  # ruff: ignore[too-many-arguments] -- keyword-only law and Monte Carlo controls
    reference: ArrayLike,
    other: ArrayLike,
    observables: list[Observable],
    *,
    feasible: ArrayLike | None = None,
    other_feasible: ArrayLike | None = None,
    domain: WeightDomain | None = None,
    measure: str | ArrayLike | _WeightSampler = "simplex",
    n_samples: int = 200_000,
    seed: int = 0,
) -> DecisionStability:
    """Compare the weighted choices of two score tables over a weight domain.

    Each table chooses the alternative with the smallest weighted loss, as in
    :func:`preference_regions`. The reference table then judges both choices, so
    pass the more trusted table first.

    Args:
        reference: Scores used to judge the choices, shape ``(N, K)``, in units
            the caller has made comparable. No normalization is applied.
        other: Scores of the same alternatives in the same order and units.
        observables: Objectives with directions, one per column.
            ``Observable.weight`` is ignored.
        feasible: Optional boolean mask for the reference table.
        other_feasible: Optional boolean mask for the other table. It is not
            copied from ``feasible``: a table that misses a constraint can choose
            an infeasible alternative.
        domain: Weight polytope; the whole simplex by default.
        measure: Preference law on the domain, as in :func:`preference_regions`.
        n_samples: Accepted Monte Carlo weights when probabilities are not
            exact.
        seed: Monte Carlo seed.

    Returns:
        Probability of a different choice, mean and worst-case regret, and the
        regions where the choices differ.

    Raises:
        ValueError: If shapes, the domain or the law are invalid, the reference
            table has no eligible alternative, or there are too many alternatives
            and objectives to enumerate the corners of the regions.

    Notes:
        Probabilities and mean regret come from the geometry for two or three
        objectives under the simplex and sphere laws. Worst-case regret does for
        any number of objectives; it includes ties at single weights, whichever
        way they are broken.

        Alternatives with identical scores in a table share one choice, the
        lowest index.

        Mark failed alternatives as infeasible instead of giving them a penalty
        score. If one competitive alternative has scores more than about ``1e10``
        times larger than others, the corners of its region are lost to roundoff
        and the worst-case regret can be wrong.

    Examples:
        >>> from trade_study import Direction, Observable
        >>> obs = [
        ...     Observable("a", Direction.MINIMIZE),
        ...     Observable("b", Direction.MINIMIZE),
        ... ]
        >>> report = decision_stability([[0, 1], [1, 0]], [[0, 1], [3, 0]], obs)
        >>> round(report.change_probability, 6), round(report.worst_regret, 6)
        (0.25, 0.5)
        >>> round(report.mean_regret, 6)
        0.0625
    """
    if n_samples < 1:
        msg = "n_samples must be positive"
        raise ValueError(msg)
    k = len(observables)
    domain = WeightDomain.simplex(k) if domain is None else domain
    if domain.matrix.shape[1] != k:
        msg = "Weight domain columns must match the observables"
        raise ValueError(msg)
    first = _Table.build(*_losses(reference, observables, feasible), domain)
    second = _Table.build(*_losses(other, observables, other_feasible), domain)
    if first.losses.shape != second.losses.shape:
        msg = "Both tables must score the same alternatives"
        raise ValueError(msg)
    if not np.any(first.eligible):
        msg = "Regret requires an eligible alternative in the reference table"
        raise ValueError(msg)
    law, sampler = _sampler(measure, k)
    exact = k <= 3 and law in {"simplex", "sphere"}
    if exact:
        average = _Average.build(*_exact_changes(first, second, law), 0)
    else:
        batches = _domain_weights(domain, sampler, n_samples, seed)
        average = _Average.build(*_sampled_changes(first, second, batches))
    worst, where, finite = _worst(first, second)
    return DecisionStability(
        observable_names=[o.name for o in observables],
        change_probability=average.changed,
        infeasible_probability=average.infeasible,
        mean_regret=math.inf if average.infeasible > 0 else average.regret,
        worst_regret=worst,
        worst_weights=where,
        feasible_mean_regret=average.regret,
        feasible_worst_regret=finite,
        standard_errors=average.errors,
        changes=average.changes,
        measure=law,
        exact=exact,
        n_samples=average.accepted,
    )


def _by_rep(
    table: ResultsTable, observables: list[Observable]
) -> tuple[list[Any], dict[Any, dict[Any, NDArray[np.float64]]]]:
    """Index score rows by replicate and design point.

    Returns:
        Design points in sorted order, and scores keyed by rep then design point.

    Raises:
        ValueError: If identities are missing, repeated or not sortable, or an
            observable is absent.
    """
    names = [o.name for o in observables]
    if len(table.metadata) != len(table.scores) or not all(
        "rep" in meta and "design_point" in meta for meta in table.metadata
    ):
        msg = "Replicated tables need design_point and rep metadata on every row"
        raise ValueError(msg)
    if set(names) - set(table.observable_names):
        msg = "Replicated tables must hold every observable"
        raise ValueError(msg)
    columns = [table.observable_names.index(name) for name in names]
    rows: dict[Any, dict[Any, NDArray[np.float64]]] = {}
    for scores, meta in zip(table.scores, table.metadata, strict=True):
        held = rows.setdefault(meta["rep"], {})
        if meta["design_point"] in held:
            msg = "A design point is repeated within one replicate"
            raise ValueError(msg)
        held[meta["design_point"]] = np.asarray(scores, dtype=float)[columns]
    try:
        sorted(rows)
        points = sorted({p for held in rows.values() for p in held})
    except TypeError as error:
        msg = "design_point and rep values must each be of one sortable type"
        raise ValueError(msg) from error
    return points, rows


@dataclass(frozen=True)
class _Draws:
    """Score draws of one or two tables over the same replicates."""

    points: list[Any]
    reps: list[Any]
    n_incomplete: int
    scores: list[NDArray[np.float64]]

    @classmethod
    def build(
        cls,
        tables: list[ResultsTable],
        observables: list[Observable],
        n_boot: int,
        seed: int,
    ) -> _Draws:
        """Match replicates across tables and resample them together.

        Returns:
            Scores of shape ``(draws, N, K)`` for each table.

        Raises:
            ValueError: If design points differ or no replicate is complete.
        """
        indexed = [_by_rep(table, observables) for table in tables]
        points = indexed[0][0]
        if any(other != points for other, _ in indexed):
            msg = "Both tables must cover the same design points"
            raise ValueError(msg)
        rows = [table for _, table in indexed]
        seen = {rep for table in rows for rep in table}
        reps = sorted(
            rep for rep in seen if all(len(t.get(rep, ())) == len(points) for t in rows)
        )
        if not reps:
            msg = "No replicate has a row for every design point"
            raise ValueError(msg)
        scores = [np.array([[t[r][p] for p in points] for r in reps]) for t in rows]
        if n_boot:
            stream = np.random.SeedSequence(seed, spawn_key=_BOOTSTRAP_STREAM)
            picks = np.random.default_rng(stream).integers(
                len(reps), size=(n_boot, len(reps))
            )
            scores = [np.array([s[p].mean(axis=0) for p in picks]) for s in scores]
        return cls(points, reps, len(seen) - len(reps), scores)


def _summarize(
    comparisons: list[DecisionStability],
) -> tuple[dict[str, float], dict[str, float]]:
    estimates, errors = {}, {}
    for name in (
        "change_probability",
        "infeasible_probability",
        "feasible_mean_regret",
        "feasible_worst_regret",
    ):
        values = np.array([getattr(c, name) for c in comparisons])
        values = values[~np.isnan(values)]
        estimates[name] = float(values.mean()) if len(values) else math.nan
        errors[name] = (
            float(values.std(ddof=1) / math.sqrt(len(values)))
            if len(values) > 1
            else math.nan
        )
    return estimates, errors


def replicate_stability(  # ruff: ignore[too-many-arguments] -- keyword-only law and Monte Carlo controls
    reference: ArrayLike | ResultsTable,
    other: ResultsTable,
    observables: list[Observable],
    *,
    n_boot: int = 0,
    feasible: ArrayLike | None = None,
    other_feasible: ArrayLike | None = None,
    domain: WeightDomain | None = None,
    measure: str | ArrayLike | _WeightSampler = "simplex",
    n_samples: int = 20_000,
    seed: int = 0,
) -> ReplicateStability:
    """Repeat :func:`decision_stability` over replicate or bootstrap draws.

    By default each replicate of ``other`` is one draw, which shows how decisions
    made from a single replicate would vary. With ``n_boot``, each draw averages a
    resample of whole replicates, which shows how decisions made from the replicate
    mean would vary.

    Args:
        reference: Either fixed scores, shape ``(N, K)`` with rows in the sorted
            order of the design points of ``other``, or a replicated table. A
            replicated reference is matched to ``other`` by ``rep`` and the same
            replicates are used, or resampled, for both.
        other: Replicated results with ``design_point`` and ``rep`` metadata, as
            written by :func:`run_grid`.
        observables: Objectives with directions. Table columns are selected by
            name.
        n_boot: Bootstrap draws; 0 compares single replicates.
        feasible: Optional mask for the reference, in design-point order.
        other_feasible: Optional mask for ``other``, in design-point order.
        domain: Weight polytope; the whole simplex by default.
        measure: Preference law on the domain, as in :func:`preference_regions`.
        n_samples: Accepted Monte Carlo weights per draw when probabilities are
            not exact.
        seed: Seed of the resampling and of any Monte Carlo weights.

    Returns:
        One comparison per draw, with means and their Monte Carlo errors.

    Raises:
        ValueError: If identities, shapes or design points disagree, no replicate
            is complete, or a draw leaves the reference without an eligible
            alternative.

    Notes:
        Standard errors describe the finite number of draws. For bootstrap draws
        they shrink with ``n_boot`` and are not the uncertainty from the number of
        replicates; the spread of ``comparisons`` shows that.

        A score that is not finite excludes its alternative from every draw that
        contains that replicate, so with ``n_boot`` one failed replicate can exclude
        an alternative from most draws.

        When a noisy reference replicate judges the choices, its noise enters the
        regret. Pass fixed scores to judge against one table.
    """
    n_boot = operator.index(n_boot)
    if n_boot < 0:
        msg = "n_boot must be nonnegative"
        raise ValueError(msg)
    tables, fixed = [other], None
    if isinstance(reference, ResultsTable):
        tables.append(reference)
    else:
        fixed = reference
    draws = _Draws.build(tables, observables, n_boot, seed)
    # separate seeds keep weight-sampling error independent between draws
    seeds = np.random.SeedSequence(seed).generate_state(len(draws.scores[0]))
    comparisons = [
        decision_stability(
            draws.scores[1][d] if fixed is None else fixed,
            scores,
            observables,
            feasible=feasible,
            other_feasible=other_feasible,
            domain=domain,
            measure=measure,
            n_samples=n_samples,
            seed=int(seeds[d]),
        )
        for d, scores in enumerate(draws.scores[0])
    ]
    estimates, errors = _summarize(comparisons)
    return ReplicateStability(
        design_points=draws.points,
        reps=draws.reps,
        n_incomplete=draws.n_incomplete,
        paired=len(tables) > 1,
        n_boot=n_boot,
        comparisons=comparisons,
        n_infeasible=sum(c.infeasible_probability > 0 for c in comparisons),
        estimates=estimates,
        standard_errors=errors,
    )
