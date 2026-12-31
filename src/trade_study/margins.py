"""How close a weighted choice is to changing.

``decision_margins`` reports, for each weight vector, the chosen alternative,
the runner-up, the margin between them and the largest score error that cannot
change the choice. ``margin_profile`` reports how much of the preference space
lies within a given margin of a decision boundary.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .regions import (
    _ON_FACET,
    _affine_rank,
    _domain_weights,
    _exact_measure,
    _extent,
    _losses,
    _ordered,
    _sampler,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

    from numpy.typing import ArrayLike, NDArray

    from .protocols import Observable
    from .regions import PreferenceRegions, _WeightSampler


@dataclass(frozen=True)
class DecisionMargins:
    """Choice, runner-up and margin at each supplied weight vector.

    Margins and radii are in weighted-loss units for weights that sum to one,
    so thresholds are comparable between reports that use the same score units.

    Attributes:
        observable_names: Objective names in column order.
        weights: Weight vectors scaled to sum to one, shape ``(P, K)``.
        eligible: Feasible alternatives with finite scores, shape ``(N,)``.
        choice: Alternative with the smallest weighted loss, lowest index on
            ties; -1 when no alternative is eligible.
        runner_up: Best other eligible alternative, lowest index on ties; -1
            when there is none.
        margin: Weighted loss of the runner-up minus that of the choice; 0 for a
            tie, infinite for a single eligible alternative and NaN for none.
        radius: Stability radius ``margin / 2``. If every score changes by less
            than this amount, the choice does not change.
    """

    observable_names: list[str]
    weights: NDArray[np.float64]
    eligible: NDArray[np.bool_]
    choice: NDArray[np.int_]
    runner_up: NDArray[np.int_]
    margin: NDArray[np.float64]
    radius: NDArray[np.float64]


@dataclass(frozen=True)
class MarginProfile:
    """Distribution of decision margins under a preference law.

    Attributes:
        thresholds: Margins ``t`` at which the distribution is reported.
        probability: Preference probability of a margin of at most ``t``.
        standard_errors: Monte Carlo standard errors (zeros when exact).
        measure: Preference law: ``simplex``, ``sphere``, ``dirichlet`` or
            ``custom``.
        exact: Whether probabilities are exact rather than Monte Carlo.
        n_samples: Accepted Monte Carlo weights (0 when exact).
        tie_probability: Preference probability of a margin of exactly 0, which
            is positive only when duplicate alternatives are optimal.
        slope: Asymptotic diagnostic: the rate at which ``probability`` grows
            above ``tie_probability`` as ``t`` tends to 0. NaN for more than
            three objectives and for other laws. It includes ties on the
            boundary of the weight domain. Do not extrapolate it to margins that
            are large compared with the differences between alternatives.
    """

    thresholds: NDArray[np.float64]
    probability: NDArray[np.float64]
    standard_errors: NDArray[np.float64]
    measure: str
    exact: bool
    n_samples: int
    tie_probability: float
    slope: float


def _simplex_weights(weights: ArrayLike, k: int) -> NDArray[np.float64]:
    w = np.atleast_2d(np.asarray(weights, dtype=float))
    if w.ndim != 2 or w.shape[1] != k or not len(w):
        msg = "weights must have shape (K,) or (P, K) matching the observables"
        raise ValueError(msg)
    largest = w.max(axis=1, keepdims=True)
    if not np.all(np.isfinite(w)) or np.any(w < 0) or np.any(largest <= 0):
        msg = "Weights must be finite and nonnegative with a positive sum"
        raise ValueError(msg)
    # dividing by the largest first keeps the sum finite
    scaled = w / largest
    return np.asarray(scaled / scaled.sum(axis=1, keepdims=True), dtype=float)


def _best(losses: NDArray[np.float64], w: NDArray[np.float64]) -> NDArray[np.int_]:
    """Choose the row with the smallest weighted loss, lowest index on ties.

    Returns:
        One row index per weight vector.
    """
    choice = np.zeros(len(w), dtype=int)
    for j in range(1, len(losses)):
        better = np.einsum("ij,ij->i", w, losses[j] - losses[choice]) < 0
        choice[better] = j
    return choice


def _top_two(
    losses: NDArray[np.float64], w: NDArray[np.float64]
) -> tuple[NDArray[np.int_], NDArray[np.int_], NDArray[np.float64]]:
    """Best and second-best rows, comparing score differences before weighting.

    Returns:
        Choice, runner-up (-1 if none) and margin (infinite if none).
    """
    choice = _best(losses, w)
    runner_up = np.full(len(w), -1)
    margin = np.full(len(w), np.inf)
    for j in range(len(losses)):
        gap = np.einsum("ij,ij->i", w, losses[j] - losses[choice])
        closer = (gap < margin) & (choice != j)
        runner_up[closer] = j
        margin[closer] = gap[closer]
    # sequential roundoff can leave a gap just below zero at a tie
    return choice, runner_up, np.maximum(margin, 0.0)


def decision_margins(
    scores: ArrayLike,
    observables: list[Observable],
    weights: ArrayLike,
    *,
    feasible: ArrayLike | None = None,
) -> DecisionMargins:
    """Report the margin and stability radius of the choice at each weight.

    The weighted loss of an alternative is ``w @ loss`` with ``w`` scaled to sum
    to one; minimized objectives enter with a plus sign and maximized ones with
    a minus sign, as in :func:`preference_regions`.

    Args:
        scores: Per-alternative objective values, shape ``(N, K)``, in units
            the caller has made comparable. No normalization is applied.
        observables: Objectives with directions, one per column.
            ``Observable.weight`` is ignored.
        weights: Nonnegative weight vectors, shape ``(K,)`` or ``(P, K)``.
        feasible: Optional boolean mask. Infeasible or non-finite alternatives
            are never the choice or the runner-up.

    Returns:
        Choice, runner-up, margin and stability radius for every weight vector.

    Notes:
        Invalid shapes or weights raise ``ValueError``. Margins are accurate to
        roundoff in the score differences, so a tie between decimal scores can
        appear as a margin near ``1e-16`` rather than exactly 0.

        The radius bounds the error in every score at once (sup norm), after any
        rescaling the caller applied. An error of exactly the radius can create a
        tie, and therefore a different choice.

    Examples:
        >>> from trade_study import Direction, Observable
        >>> obs = [
        ...     Observable("a", Direction.MINIMIZE),
        ...     Observable("b", Direction.MINIMIZE),
        ... ]
        >>> report = decision_margins([[0.0, 1.0], [1.0, 0.0]], obs, [3, 1])
        >>> report.choice.tolist(), report.margin.tolist(), report.radius.tolist()
        ([0], [0.5], [0.25])
    """
    losses, eligible = _losses(scores, observables, feasible)
    w = _simplex_weights(weights, losses.shape[1])
    index = np.flatnonzero(eligible)
    if len(index):
        best, second, margin = _top_two(losses[index], w)
        choice = index[best]
        runner_up = np.where(second >= 0, index[second], -1)
    else:
        choice = np.full(len(w), -1)
        runner_up = choice.copy()
        margin = np.full(len(w), np.nan)
    return DecisionMargins(
        observable_names=[o.name for o in observables],
        weights=w,
        eligible=eligible,
        choice=choice,
        runner_up=runner_up,
        margin=margin,
        radius=margin / 2,
    )


def _clip(
    points: NDArray[np.float64], value: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Keep the part of a segment or ordered convex polygon where ``value >= 0``.

    ``value`` is linear on the cell and given at its vertices.

    Returns:
        Vertices of the remaining part; empty when nothing remains.
    """
    kept = []
    for here in range(len(points)):
        after = (here + 1) % len(points)
        if value[here] >= 0:
            kept.append(points[here])
        if (value[here] >= 0) != (value[after] >= 0):
            share = value[here] / (value[here] - value[after])
            kept.append(points[here] + share * (points[after] - points[here]))
    return np.array(kept).reshape(-1, points.shape[1])


def _full_cells(
    regions: PreferenceRegions,
) -> Iterator[tuple[int, NDArray[np.float64], NDArray[np.float64]]]:
    """List cells of positive measure whose winner is unique inside the cell.

    Yields:
        Alternative, ordered cell vertices, and the loss differences of every
        other eligible alternative.
    """
    k = regions.losses.shape[1]
    twinned = {i for group in regions.duplicates for i in group}
    for i, cell in enumerate(regions.cells):
        if i in twinned or _affine_rank(cell) < k - 1:
            continue
        others = regions.eligible.copy()
        others[i] = False
        points = cell[list(_extent(cell))] if k == 2 else _ordered(cell)
        yield i, points, regions.losses[others] - regions.losses[i]


def _clear_share(
    regions: PreferenceRegions, law: str, thresholds: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Exact probability of a margin above each threshold, for ``K <= 3``.

    An alternative wins by more than ``t`` on the part of its cell where every
    other loss exceeds its own by more than ``t``.

    Returns:
        One probability per threshold.
    """
    total = _exact_measure(regions.domain_vertices, law)
    share = np.zeros(len(thresholds))
    for i, cell, exact in _full_cells(regions):
        # the slack excludes a margin that equals t throughout the cell
        differences = exact - _roundoff(regions.losses[i], exact)
        lowest = (differences @ cell.T).min(axis=1, initial=np.inf)
        for row, t in enumerate(thresholds):
            points = cell
            for difference in differences[lowest < t]:
                points = _clip(points, points @ difference - t)
                if not len(points):
                    break
            if len(points):
                share[row] += _exact_measure(points, law) / total
    return share


def _roundoff(
    losses: NDArray[np.float64], differences: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Bound the roundoff in the loss differences of one comparison.

    Only the two alternatives compared matter, so an irrelevant alternative with
    very large scores does not blur the others.

    Returns:
        A few units in the last place per objective, to be weighted like the
        differences.
    """
    return 8 * float(np.finfo(float).eps) * (np.abs(losses) + np.abs(differences))


def _edge_density(
    start: NDArray[np.float64], end: NDArray[np.float64], law: str
) -> float:
    """Integrate the unnormalised law over a boundary, per unit of plane measure.

    Returns:
        Integral over the point (``K = 2``) or segment (``K = 3``).
    """
    k = len(start)
    length = 1.0 if k == 2 else float(np.linalg.norm(end - start))
    if law == "simplex":
        return length
    x, y = np.polynomial.legendre.leggauss(40)
    points = start + ((x + 1) / 2)[:, None] * (end - start)
    # solid angle per unit area of the plane sum(w) = 1 at distance |w|
    density = 1 / (math.sqrt(k) * np.linalg.norm(points, axis=1) ** k)
    return length * float(y @ density) / 2


def _small_margin_slope(regions: PreferenceRegions, law: str) -> float:
    """Rate at which the margin distribution leaves its value at zero.

    Along each edge of a cell, including edges on the domain boundary, the
    margin grows at the smallest rate among the alternatives tied there.

    Returns:
        Sum over cell edges of the density divided by that rate.
    """
    total = _exact_measure(regions.domain_vertices, law)
    slope = 0.0
    for _, cell, differences in _full_cells(regions):
        in_plane = differences - differences.mean(axis=1, keepdims=True)
        size = np.abs(differences).max(axis=1, initial=0.0)
        rate = np.linalg.norm(in_plane, axis=1)
        varies = rate > 1e-12 * size
        scaled = np.abs(differences[varies] @ cell.T) / rate[varies, None]
        tied = scaled <= _ON_FACET
        steps = range(len(cell))
        # each end of a segment is an edge; a polygon's edges join neighbours
        edges = (
            [(v, v) for v in steps]
            if cell.shape[1] == 2
            else [(v, (v + 1) % len(cell)) for v in steps]
        )
        for a, b in edges:
            along = tied[:, a] & tied[:, b]
            if np.any(along):
                slowest = float(rate[varies][along].min())
                slope += _edge_density(cell[a], cell[b], law) / (slowest * total)
    return slope


def _sampled_margins(
    regions: PreferenceRegions,
    sampler: _WeightSampler,
    n_samples: int,
    seed: int,
) -> Iterator[NDArray[np.float64]]:
    """Sample margins, less the roundoff of each choice and runner-up.

    Yields:
        One reduced margin per accepted weight, infinite without a runner-up.
    """
    losses = regions.losses[regions.eligible]
    for sample in _domain_weights(regions.domain, sampler, n_samples, seed):
        w = sample / sample.sum(axis=1, keepdims=True)
        choice, runner_up, margin = _top_two(losses, w)
        best = losses[choice]
        slack = _roundoff(best, losses[runner_up] - best)
        yield margin - np.einsum("ij,ij->i", w, slack)


def margin_profile(
    regions: PreferenceRegions,
    thresholds: ArrayLike,
    *,
    measure: str | ArrayLike | _WeightSampler = "simplex",
    n_samples: int = 200_000,
    seed: int = 0,
) -> MarginProfile:
    """Report how much of the preference space is close to a decision boundary.

    Args:
        regions: Result of :func:`preference_regions`, which fixes the scores,
            the eligible alternatives and the weight domain.
        thresholds: Nonnegative margins, in weighted-loss units.
        measure: Preference law on the domain, as in :func:`preference_regions`.
            Pass it again here: ``regions`` records only the name of its law.
        n_samples: Accepted Monte Carlo weights when probabilities are not
            exact.
        seed: Monte Carlo seed.

    Returns:
        Probability of a margin of at most each threshold, with the probability
        of an exact tie and an asymptotic small-margin slope.

    Raises:
        ValueError: If no alternative is eligible or an argument is invalid.

    Notes:
        A margin within roundoff of a threshold counts as reaching it. A large
        offset shared by all scores makes that roundoff larger; subtract it first.

    Examples:
        >>> from trade_study import Direction, Observable, preference_regions
        >>> obs = [
        ...     Observable("a", Direction.MINIMIZE),
        ...     Observable("b", Direction.MINIMIZE),
        ... ]
        >>> regions = preference_regions([[0.0, 1.0], [1.0, 0.0]], obs)
        >>> profile = margin_profile(regions, [0.0, 0.1, 1.0])
        >>> profile.probability.round(6).tolist(), round(profile.slope, 6)
        ([0.0, 0.1, 1.0], 1.0)
    """
    t = np.atleast_1d(np.asarray(thresholds, dtype=float))
    if t.ndim != 1 or not len(t) or not np.all(np.isfinite(t)) or np.any(t < 0):
        msg = "thresholds must be finite nonnegative margins"
        raise ValueError(msg)
    if n_samples < 1:
        msg = "n_samples must be positive"
        raise ValueError(msg)
    if not np.any(regions.eligible):
        msg = "A margin profile requires an eligible alternative"
        raise ValueError(msg)
    k = regions.losses.shape[1]
    law, sampler = _sampler(measure, k)
    exact = k <= 3 and law in {"simplex", "sphere"}
    at = np.concatenate([[0.0], t])
    if exact:
        share = np.clip(1.0 - _clear_share(regions, law, at), 0.0, 1.0)
        errors = np.zeros(len(t))
        accepted = 0
    else:
        counts = np.zeros(len(at))
        accepted = 0
        for margin in _sampled_margins(regions, sampler, n_samples, seed):
            accepted += len(margin)
            counts += (margin[:, None] <= at).sum(axis=0)
        share = counts / accepted
        errors = np.sqrt(share[1:] * (1 - share[1:]) / accepted)
    return MarginProfile(
        thresholds=t,
        probability=share[1:],
        standard_errors=errors,
        measure=law,
        exact=exact,
        n_samples=accepted,
        tie_probability=float(share[0]) if regions.duplicates else 0.0,
        slope=_small_margin_slope(regions, law) if exact else math.nan,
    )
