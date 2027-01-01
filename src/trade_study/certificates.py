"""Statements about a choice that hold at a stated confidence.

Interval bounds on the differences between alternatives are combined with a region of
objective weights. The result is an upper bound on the regret of an alternative: the
largest weighted loss that choosing it can cost at any weight of the region. All
statements from the same bounds hold at once. The alternative, the region and the
tolerance may therefore be chosen after looking at the results.
"""

from __future__ import annotations

import operator
from dataclasses import dataclass, field
from itertools import combinations
from typing import TYPE_CHECKING

import numpy as np

from .paired import PairedContrast, _ContrastMethod, paired_contrast
from .protocols import Direction
from .regions import WeightDomain, _EnumerationLimitError, _vertices

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from numpy.typing import ArrayLike, NDArray

    from .protocols import Observable, ResultsTable
    from .regions import PreferenceRegions

# Vertices of a region are exact to this error.
_SLACK = 1e-12


@dataclass(frozen=True, eq=False)
class ContrastBounds:
    """Bounds on the differences between all pairs of alternatives.

    Create them with :func:`contrast_bounds` or :meth:`from_intervals`.

    Attributes:
        n_alternatives: Number of alternatives.
        observables: Names of the objectives.
        confidence: Probability that all bounds hold at once.
        anytime: Whether the bounds hold at every number of replicates at once.
            Otherwise the number must have been fixed before the study.
        method: Method of :func:`contrast_bounds` or of the sampled intervals, or
            ``"intervals"``.
    """

    n_alternatives: int
    observables: tuple[str, ...]
    confidence: float
    anytime: bool
    method: str
    _intervals: NDArray[np.float64] | None = field(default=None, repr=False)
    _pairs: dict[tuple[int, int], PairedContrast] = field(
        default_factory=dict, repr=False
    )
    # Lower and upper bounds on first minus second, shape (2, N, N, K).
    _contrasts: NDArray[np.float64] | None = field(default=None, repr=False)

    @classmethod
    def from_intervals(
        cls,
        lower: ArrayLike,
        upper: ArrayLike,
        observables: Sequence[str],
        *,
        confidence: float,
        anytime: bool = False,
    ) -> ContrastBounds:
        """Use intervals for the mean score of each alternative.

        This needs no shared replicates, but is wider than bounds on paired
        differences. Known scores have equal lower and upper bounds.

        Args:
            lower: Lower bounds, one row per alternative and one column per objective.
            upper: Upper bounds of the same shape.
            observables: Names of the objectives.
            confidence: Probability that all intervals hold at once. Intervals that
                each hold at this level are not enough.
            anytime: Whether they hold at every number of replicates at once.

        Returns:
            Bounds on the differences.

        Raises:
            ValueError: If the shapes do not agree, a bound is missing, an interval
                contains no number, or ``confidence`` is not in ``(0, 1]``.
        """
        ends = np.stack([np.asarray(lower, float), np.asarray(upper, float)])
        names = tuple(observables)
        if ends.ndim != 3 or ends.shape[2] != len(names) or len(names) < 2:
            msg = "intervals must have shape (N, K) with K >= 2 observables"
            raise ValueError(msg)
        if len(set(names)) != len(names):
            msg = "observables must be different names"
            raise ValueError(msg)
        if (
            np.any(np.isnan(ends))
            or np.any(ends[0] > ends[1])
            or np.any(ends[0] == np.inf)
            or np.any(ends[1] == -np.inf)
        ):
            msg = "each interval must contain a number and have no missing bound"
            raise ValueError(msg)
        if not 0 < confidence <= 1:
            msg = "confidence must be in (0, 1]"
            raise ValueError(msg)
        return cls(ends.shape[1], names, confidence, anytime, "intervals", ends)

    def _per_objective(
        self, first: int, second: int, signs: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Bound the difference ``first - second`` in the loss of each objective.

        Returns:
            One upper bound for each objective.
        """
        if self._intervals is not None:
            low, high = self._intervals
            ends = np.stack([low[first] - high[second], high[first] - low[second]])
        elif self._contrasts is not None:
            ends = self._contrasts[:, first, second]
        else:
            pair = self._pairs[min(first, second), max(first, second)]
            ends = np.stack([pair.lower, pair.upper]) * (1 if first < second else -1)
        upper: NDArray[np.float64] = (ends * signs).max(axis=0)
        return upper

    def _over_region(
        self,
        first: int,
        second: int,
        signs: NDArray[np.float64],
        vertices: NDArray[np.float64],
    ) -> tuple[float, int]:
        """Bound the largest weighted difference in loss over a region.

        Returns:
            The bound, and the vertex of the region that attains it.
        """
        if self._intervals is None and self.method == "ellipsoid":
            pair = self._pairs[min(first, second), max(first, second)]
            direction = 1 if first < second else -1
            return pair._largest(vertices * signs * direction)  # ruff: ignore[private-member-access]
        upper = self._per_objective(first, second, signs)
        # An objective without weight may have an infinite bound.
        terms = np.where(vertices == 0, 0.0, vertices) * np.where(
            vertices == 0, 0.0, upper
        )
        values = terms.sum(axis=1)
        return float(values.max()), int(values.argmax())


def contrast_bounds(
    results: ResultsTable,
    observables: Sequence[str] | None = None,
    *,
    method: _ContrastMethod = "ellipsoid",
    bounds: Mapping[str, tuple[float, float]] | None = None,
    confidence: float = 0.95,
) -> ContrastBounds:
    """Bound the differences between all pairs of alternatives with shared replicates.

    The bounds hold at every number of replicates at once. The error is divided among
    the pairs, so that all of them hold together.

    Args:
        results: Per-replicate results; every row needs ``metadata["rep"]`` and
            ``metadata["design_point"]``, as written by ``run_grid``. Alternatives are
            in the order of ``design_point``.
        observables: Objectives to compare. Default: all.
        method: Method of :func:`~trade_study.paired_contrast`.
        bounds: Lowest and highest possible score of each objective, for
            ``"betting"`` and ``"stitched"`` only.
        confidence: Joint confidence of all pairs.

    Returns:
        Bounds for :func:`certify_choice` and :func:`certify_regions`.

    Raises:
        ValueError: If there are fewer than two alternatives or objectives, or the
            replicates of a pair cannot be compared.
    """
    names = tuple(results.observable_names if observables is None else observables)
    points = sorted({int(row["design_point"]) for row in results.metadata})
    if len(points) < 2 or len(names) < 2:
        msg = "contrast bounds need at least two alternatives and two observables"
        raise ValueError(msg)
    if not 0 < confidence < 1:
        msg = "confidence must be strictly between zero and one"
        raise ValueError(msg)
    pairs = list(combinations(range(len(points)), 2))
    each = 1.0 - (1.0 - confidence) / len(pairs)
    return ContrastBounds(
        n_alternatives=len(points),
        observables=names,
        confidence=confidence,
        anytime=True,
        method=method,
        _pairs={
            (i, j): paired_contrast(
                results,
                points[i],
                points[j],
                names,
                method=method,
                bounds=bounds,
                confidence=each,
            )
            for i, j in pairs
        },
    )


@dataclass(frozen=True, eq=False)
class DecisionCertificate:
    """Upper bound on the regret of one alternative over a region of weights.

    At the stated confidence, and for every weight in the region, the weighted loss of
    the alternative is at most ``regret`` above that of the best alternative.

    Attributes:
        alternative: Index of the alternative.
        epsilon: Tolerated regret, in weighted-loss units.
        regret: Certified upper bound on the regret. At least zero.
        certified: Whether the regret is at most ``epsilon``.
        contrasts: Upper bound on the weighted loss of the alternative minus that of
            each other alternative, at the worst weight. Zero for itself, and NaN for
            infeasible alternatives.
        limiting: The alternative with the largest of these bounds, or ``None`` if no
            other alternative is feasible.
        limiting_weight: The weight at which it is largest.
        unresolved: Alternatives with a bound above ``epsilon``, largest first. More
            replicates of these comparisons are needed for a certificate.
        dominates: Alternatives that are certified not to be better at any weight of
            the region.
        vertices: Vertices of the region, one row each.
        confidence: Probability that every certificate from the same bounds holds.
        anytime: Whether this also holds when the study is monitored and extended.
        method: Method of the bounds.
    """

    alternative: int
    epsilon: float
    regret: float
    certified: bool
    contrasts: NDArray[np.float64]
    limiting: int | None
    limiting_weight: NDArray[np.float64] | None
    unresolved: tuple[int, ...]
    dominates: NDArray[np.bool_]
    vertices: NDArray[np.float64]
    confidence: float
    anytime: bool
    method: str


@dataclass(frozen=True, eq=False)
class RegionCertificates:
    """Certificates for the cells of a preference partition.

    All of them hold at once.

    Attributes:
        cells: For each alternative, the certificate that it is within ``epsilon`` of
            the best on its own cell. ``None`` if its cell is empty.
        certified: Alternatives with a certified cell.
        near_optimal_set: Alternatives certified to be within ``epsilon`` of the best
            at some weight of the domain. An alternative that is not in this set may
            still be near-optimal.
        witnesses: A weight for each alternative of this set, NaN for the others.
        epsilon: Tolerated regret, in weighted-loss units.
    """

    cells: list[DecisionCertificate | None]
    certified: NDArray[np.bool_]
    near_optimal_set: NDArray[np.bool_]
    witnesses: NDArray[np.float64]
    epsilon: float


def certify_choice(
    bounds: ContrastBounds,
    observables: Sequence[Observable],
    alternative: int,
    *,
    domain: WeightDomain | None = None,
    epsilon: float = 0.0,
    feasible: ArrayLike | None = None,
) -> DecisionCertificate:
    """Bound the regret of an alternative for every weight in a domain.

    Args:
        bounds: Bounds on the differences between the alternatives.
        observables: Objectives with directions, in the order of the columns of
            ``domain``. ``Observable.weight`` is ignored.
        alternative: Index of the chosen alternative.
        domain: Region of the weights; all nonnegative weights with sum one by default.
        epsilon: Tolerated regret, in weighted-loss units.
        feasible: Optional boolean mask. The alternative is only compared with feasible
            ones. The mask must not depend on the results.

    Returns:
        The certificate. ``certified`` is false if the bounds do not support it.

    Raises:
        ValueError: If the objectives do not match, or the alternative, the domain or
            ``epsilon`` is invalid.

    Examples:
        >>> from trade_study import Direction, Observable
        >>> obs = [
        ...     Observable("cost", Direction.MINIMIZE),
        ...     Observable("delay", Direction.MINIMIZE),
        ... ]
        >>> scores = [[1.0, 3.0], [2.0, 2.5]]
        >>> known = ContrastBounds.from_intervals(
        ...     scores, scores, ["cost", "delay"], confidence=1.0
        ... )
        >>> certificate = certify_choice(known, obs, 0, epsilon=0.6)
        >>> certificate.regret, certificate.certified
        (0.5, True)
    """
    signs = _signs(bounds, observables)
    vertices = _domain_vertices(domain, len(signs))
    n = bounds.n_alternatives
    mask = _feasible_mask(feasible, n)
    index = operator.index(alternative)
    if not 0 <= index < n or not mask[index]:
        msg = f"alternative must be the index of a feasible one below {n}"
        raise ValueError(msg)
    _check_epsilon(epsilon)
    return _certificate(bounds, signs, index, vertices, epsilon, mask)


def certify_regions(
    bounds: ContrastBounds,
    observables: Sequence[Observable],
    regions: PreferenceRegions,
    *,
    epsilon: float | None = None,
) -> RegionCertificates:
    """Certify the alternative of each cell of a preference partition.

    The partition may come from the same results, for example from the mean scores.
    Alternatives that it excludes as infeasible are not compared. A Pareto-optimal
    alternative that no weighting selects has no cell, so nothing is certified about it
    unless it is near-optimal.

    Args:
        bounds: Bounds on the differences between the alternatives.
        observables: Objectives with directions, as for ``regions``.
        regions: Partition by :func:`~trade_study.preference_regions`, with the
            alternatives in the same order as in ``bounds``.
        epsilon: Tolerated regret. Default: ``regions.epsilon``.

    Returns:
        A certificate for each cell, and the alternatives that are certified to be
        near-optimal somewhere.

    Raises:
        ValueError: If the objectives or alternatives do not match, or ``epsilon`` is
            invalid.
    """
    signs = _signs(bounds, observables)
    if [o.name for o in observables] != regions.observable_names:
        msg = "regions must have the same observables in the same order"
        raise ValueError(msg)
    n = bounds.n_alternatives
    if len(regions.losses) != n:
        msg = f"regions have {len(regions.losses)} alternatives, and bounds have {n}"
        raise ValueError(msg)
    epsilon = regions.epsilon if epsilon is None else epsilon
    _check_epsilon(epsilon)
    return _certify_cells(
        bounds, signs, regions.cells, regions.domain, epsilon, regions.eligible
    )


def _certify_cells(
    bounds: ContrastBounds,
    signs: NDArray[np.float64],
    regions: Sequence[NDArray[np.float64]],
    domain: WeightDomain,
    epsilon: float,
    feasible: NDArray[np.bool_],
) -> RegionCertificates:
    """Certify each alternative on the cell with the given vertices.

    Returns:
        The certificates and the alternatives that are certified somewhere.
    """
    cells = [
        _certificate(bounds, signs, i, cell, epsilon, feasible) if len(cell) else None
        for i, cell in enumerate(regions)
    ]
    witnesses = np.full((len(cells), len(signs)), np.nan)
    for i in map(int, np.flatnonzero(feasible)):
        candidates = [
            _shared_weights(bounds, signs, i, domain, epsilon, feasible),
            regions[i],
        ]
        for region in candidates:
            if not len(region):
                continue
            centre = region.mean(axis=0)
            if _certificate(
                bounds, signs, i, centre[None], epsilon, feasible
            ).certified:
                witnesses[i] = centre
                break
    return RegionCertificates(
        cells=cells,
        certified=np.array([c is not None and c.certified for c in cells]),
        near_optimal_set=np.isfinite(witnesses[:, 0]),
        witnesses=witnesses,
        epsilon=epsilon,
    )


def certify_absolute_dominance(
    bounds: ContrastBounds,
    observables: Sequence[Observable],
    *,
    domain: WeightDomain | None = None,
    feasible: ArrayLike | None = None,
) -> NDArray[np.bool_]:
    """Find alternatives that are better than others even at different weights.

    Alternative ``i`` dominates ``j`` absolutely if its largest weighted loss in the
    domain is below the smallest of ``j``. This is stronger than ``dominates`` of a
    certificate, which compares both at the same weight.

    Args:
        bounds: Bounds from :meth:`ContrastBounds.from_intervals`, or from
            individual sampling with :func:`~trade_study.run_until_certified`.
        observables: Objectives with directions, in the order of the columns of
            ``domain``.
        domain: Region of the weights; all nonnegative weights with sum one by default.
        feasible: Optional boolean mask of the alternatives to compare. It must not
            depend on the results.

    Returns:
        Matrix whose entry ``[i, j]`` is true if this is certified. All entries hold
        together, at the confidence of ``bounds`` and for every choice of the domain.

    Raises:
        ValueError: If ``bounds`` holds only differences between alternatives, the
            objectives do not match, or the domain or mask is invalid.

    Examples:
        >>> from trade_study import Direction, Observable
        >>> obs = [
        ...     Observable("cost", Direction.MINIMIZE),
        ...     Observable("delay", Direction.MINIMIZE),
        ... ]
        >>> scores = [[1.0, 2.0], [3.0, 2.5], [1.5, 4.0]]
        >>> known = ContrastBounds.from_intervals(
        ...     scores, scores, ["cost", "delay"], confidence=1.0
        ... )
        >>> certify_absolute_dominance(known, obs).tolist()
        [[False, True, False], [False, False, False], [False, False, False]]
    """
    signs = _signs(bounds, observables)
    if bounds._intervals is None:  # ruff: ignore[private-member-access]
        msg = (
            "Absolute dominance compares alternatives at different weights, and bounds "
            "on their differences do not limit that. Use intervals for the mean of "
            "each alternative, as in ContrastBounds.from_intervals"
        )
        raise ValueError(msg)
    vertices = _domain_vertices(domain, len(signs))
    mask = _feasible_mask(feasible, bounds.n_alternatives)
    losses = bounds._intervals * signs  # ruff: ignore[private-member-access]
    used = vertices != 0

    def weighted(ends: NDArray[np.float64]) -> NDArray[np.float64]:
        # An objective without weight may have an infinite bound.
        terms = np.where(used, ends[:, None], 0.0) * np.where(used, vertices, 0.0)
        return np.asarray(terms.sum(axis=2))

    worst = weighted(losses.max(axis=0)).max(axis=1)
    best = weighted(losses.min(axis=0)).min(axis=1)
    sizes = np.where(np.isfinite(losses), np.abs(losses), 0.0).max(axis=(0, 2))
    slack = _SLACK * (sizes[:, None] + sizes[None])
    dominates: NDArray[np.bool_] = worst[:, None] + slack < best[None]
    return dominates & mask[:, None] & mask[None]


def _domain_vertices(domain: WeightDomain | None, k: int) -> NDArray[np.float64]:
    """Find the vertices of a domain, with exact zeros.

    Returns:
        One vertex in each row.

    Raises:
        ValueError: If the domain is empty or has other objectives.
    """
    domain = WeightDomain.simplex(k) if domain is None else domain
    if domain.matrix.shape[1] != k:
        msg = "Weight domain columns must match the observables"
        raise ValueError(msg)
    vertices = _vertices(
        np.vstack([-np.eye(k), domain.matrix]),
        np.concatenate([np.zeros(k), domain.rhs]),
    )
    if not len(vertices):
        msg = "Weight domain is empty"
        raise ValueError(msg)
    return np.where(np.abs(vertices) <= _SLACK, 0.0, vertices)


def _feasible_mask(feasible: ArrayLike | None, n: int) -> NDArray[np.bool_]:
    mask = np.ones(n, dtype=bool) if feasible is None else np.asarray(feasible)
    if mask.shape != (n,) or mask.dtype != bool:
        msg = "feasible must be a boolean array with one entry per alternative"
        raise ValueError(msg)
    return mask


def _check_epsilon(epsilon: float) -> None:
    if not (np.isfinite(epsilon) and epsilon >= 0):
        msg = "epsilon must be finite and nonnegative"
        raise ValueError(msg)


def _signs(
    bounds: ContrastBounds, observables: Sequence[Observable]
) -> NDArray[np.float64]:
    """Check the objectives, and find the sign of each in the loss.

    Returns:
        One for each minimized objective and minus one for each maximized objective.

    Raises:
        ValueError: If the objectives are not those of the bounds.
    """
    names = tuple(o.name for o in observables)
    if names != bounds.observables:
        msg = f"observables must be {bounds.observables} in this order, got {names}"
        raise ValueError(msg)
    return np.array([
        1.0 if o.direction == Direction.MINIMIZE else -1.0 for o in observables
    ])


def _certificate(
    bounds: ContrastBounds,
    signs: NDArray[np.float64],
    alternative: int,
    vertices: NDArray[np.float64],
    epsilon: float,
    feasible: NDArray[np.bool_],
) -> DecisionCertificate:
    """Bound the regret over the region with the given vertices.

    A bound on a weighted difference is a convex function of the weights, so it is
    largest at a vertex.

    Returns:
        The certificate.
    """
    # A weight of zero with a rounding error would otherwise meet an infinite bound.
    vertices = np.where(np.abs(vertices) <= _SLACK, 0.0, vertices)
    used = np.any(vertices != 0, axis=0)
    n = bounds.n_alternatives
    others = [int(j) for j in np.flatnonzero(feasible) if j != alternative]
    contrasts = np.full(n, np.nan)
    contrasts[alternative] = 0.0
    at = np.zeros(n, dtype=np.intp)
    slack = np.zeros(n)
    for j in others:
        contrasts[j], at[j] = bounds._over_region(alternative, j, signs, vertices)  # ruff: ignore[private-member-access]
        sizes = np.abs(bounds._per_objective(alternative, j, signs)[used])  # ruff: ignore[private-member-access]
        slack[j] = _SLACK * sizes[np.isfinite(sizes)].max(initial=0.0)
    limiting = max(others, key=lambda j: contrasts[j], default=None)
    unresolved = sorted(
        (j for j in others if not contrasts[j] <= epsilon + slack[j]),
        key=lambda j: -contrasts[j],
    )
    dominates = contrasts <= slack
    dominates[alternative] = False
    return DecisionCertificate(
        alternative=alternative,
        epsilon=epsilon,
        regret=0.0 if limiting is None else max(float(contrasts[limiting]), 0.0),
        certified=not unresolved,
        contrasts=contrasts,
        limiting=limiting,
        limiting_weight=None if limiting is None else vertices[at[limiting]],
        unresolved=tuple(unresolved),
        dominates=dominates,
        vertices=vertices,
        confidence=bounds.confidence,
        anytime=bounds.anytime,
        method=bounds.method,
    )


def _shared_weights(
    bounds: ContrastBounds,
    signs: NDArray[np.float64],
    alternative: int,
    domain: WeightDomain,
    epsilon: float,
    feasible: NDArray[np.bool_],
) -> NDArray[np.float64]:
    """Find the weights at which the bounds of all objectives certify an alternative.

    Returns:
        Vertices of the region of these weights. Empty if there are none, or if there
        are too many comparisons to find them.
    """
    k = len(signs)
    rows = np.zeros((0, k))
    others = [int(j) for j in np.flatnonzero(feasible) if j != alternative]
    if others:
        rows = np.array([
            bounds._per_objective(alternative, j, signs)  # ruff: ignore[private-member-access]
            for j in others
        ])
    if not np.all(np.isfinite(rows)):
        return np.zeros((0, k))
    rows = rows[np.any(rows > epsilon, axis=1)]
    try:
        return _vertices(
            np.vstack([-np.eye(k), domain.matrix, rows]),
            np.concatenate([np.zeros(k), domain.rhs, np.full(len(rows), epsilon)]),
        )
    except _EnumerationLimitError:
        return np.zeros((0, k))
