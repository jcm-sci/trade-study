"""Preference-region decomposition of a weight domain.

For a finite set of alternatives with scores on ``K`` objectives, every weight
vector ``w`` in the simplex (or a polytope inside it) selects the alternatives
with the smallest weighted loss ``w @ loss_i``. This module reports, for each
alternative, the set of weights where it is optimal (its cell), how much of the
weight domain that set covers, which cells share a boundary, which alternatives
are within a tolerance of the best, and dominance over the whole domain.

Geometry is exact for any ``K``: cells are polytopes whose vertices are found
by enumerating candidate vertices. Probabilities are exact for ``K <= 3`` under
the uniform simplex or uniform sphere law, and Monte Carlo estimates with
standard errors otherwise.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .protocols import Direction

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

    from numpy.typing import ArrayLike, NDArray

    from .protocols import Observable

    _WeightSampler = Callable[[np.random.Generator, int], NDArray[np.float64]]

# Tolerances act on unit-normalised constraint rows and on simplex
# coordinates (all in [0, 1]), so they are scale-free in the scores.
_FEASIBLE = 1e-12  # slack for a candidate vertex to satisfy a constraint
_RANK = 1e-12  # singular-value cutoff for the dimension of a vertex set
_ON_FACET = 1e-10  # distance from a vertex to a shared boundary hyperplane
_EPS = float(np.finfo(float).eps)
_MAX_SYSTEMS = 1_000_000
_CHUNK = 50_000


class _EnumerationLimitError(ValueError):
    """Too many candidate vertices."""


@dataclass(frozen=True)
class WeightDomain:
    """Polytope of admissible weights inside the probability simplex.

    The domain is ``{w : w >= 0, sum(w) = 1, matrix @ w <= rhs}``. With no rows
    it is the whole simplex. Columns follow the order of the observables.

    Attributes:
        matrix: Inequality coefficients, shape ``(m, K)``.
        rhs: Inequality bounds, shape ``(m,)``.
    """

    matrix: NDArray[np.float64]
    rhs: NDArray[np.float64]

    def __post_init__(self) -> None:
        """Coerce to float arrays and check shapes.

        Raises:
            ValueError: If shapes disagree or values are not finite.
        """
        matrix = np.atleast_2d(np.asarray(self.matrix, dtype=float))
        rhs = np.atleast_1d(np.asarray(self.rhs, dtype=float))
        if matrix.size == 0:
            matrix = matrix.reshape(0, matrix.shape[-1] if matrix.ndim == 2 else 0)
            rhs = rhs.reshape(0)
        if matrix.ndim != 2 or rhs.shape != (matrix.shape[0],):
            msg = "WeightDomain requires matrix (m, K) and rhs (m,)"
            raise ValueError(msg)
        if not (np.all(np.isfinite(matrix)) and np.all(np.isfinite(rhs))):
            msg = "WeightDomain coefficients must be finite"
            raise ValueError(msg)
        object.__setattr__(self, "matrix", matrix)
        object.__setattr__(self, "rhs", rhs)

    @classmethod
    def simplex(cls, n_objectives: int) -> WeightDomain:
        """Return the whole simplex for ``n_objectives`` objectives.

        Args:
            n_objectives: Number of objectives ``K``.

        Returns:
            Domain with no extra inequalities.
        """
        return cls(np.zeros((0, n_objectives)), np.zeros(0))

    @classmethod
    def ranked(cls, order: Sequence[int], n_objectives: int) -> WeightDomain:
        """Return the ordinal domain ``w[order[0]] >= w[order[1]] >= ...``.

        Args:
            order: Objective indices from most to least important. Objectives
                not listed are unrestricted.
            n_objectives: Number of objectives ``K``.

        Returns:
            Domain encoding the ordinal weight restrictions.

        Raises:
            ValueError: If ``order`` repeats or leaves the objective range.

        Examples:
            >>> domain = WeightDomain.ranked([0, 1, 2], 3)
            >>> domain.matrix.tolist()
            [[-1.0, 1.0, 0.0], [0.0, -1.0, 1.0]]
        """
        if len(set(order)) != len(order) or any(
            not 0 <= k < n_objectives for k in order
        ):
            msg = "order must list distinct objective indices"
            raise ValueError(msg)
        rows = np.zeros((max(len(order) - 1, 0), n_objectives))
        for row, (high, low) in enumerate(itertools.pairwise(order)):
            rows[row, high] = -1.0
            rows[row, low] = 1.0
        return cls(rows, np.zeros(len(rows)))


@dataclass(frozen=True)
class PreferenceFacet:
    """Boundary shared by two full-dimensional optimality cells.

    Attributes:
        first: Index of the first alternative.
        second: Index of the second alternative (``second > first``).
        vertices: Facet vertices in weight coordinates, shape ``(v, K)``.
        size: Facet measure: 1 for ``K = 2`` (a breakpoint), Euclidean length
            for ``K = 3`` and NaN for ``K > 3`` (not computed).
        gap: Norm of the loss difference projected onto the simplex plane;
            the weighted-loss gap grows at this rate per unit distance from
            the facet.
    """

    first: int
    second: int
    vertices: NDArray[np.float64]
    size: float
    gap: float


@dataclass(frozen=True)
class PreferenceRegions:
    """Optimality cells, their probabilities and dominance over a weight domain.

    Probabilities are under the recorded preference law restricted to the
    domain. ``probability`` breaks ties towards the lowest index and sums to
    one over eligible alternatives. ``probability_strict`` (unique optimum)
    and ``probability_weak`` (an optimum) bracket the probability under any
    tie-breaking rule; they differ only for exact duplicates.

    Attributes:
        observable_names: Objective names in column order.
        losses: Direction-oriented scores (smaller is better), NaN for
            excluded alternatives, shape ``(N, K)``.
        eligible: Feasible alternatives with finite scores.
        domain: Weight domain used.
        domain_vertices: Vertices of the domain, shape ``(V, K)``.
        measure: Preference law: ``simplex``, ``sphere``, ``dirichlet`` or
            ``custom``.
        exact: Whether probabilities are exact rather than Monte Carlo.
        n_samples: Accepted Monte Carlo weights (0 when exact).
        probability: Cell probability with lowest-index tie-breaking.
        probability_strict: Probability that the alternative is the unique
            optimum.
        probability_weak: Probability that the alternative is an optimum.
        epsilon: Tolerance for near-optimal regions, in weighted-loss units.
        near_optimal: Probability that the alternative is within ``epsilon``
            of the best. Regions overlap, so these do not sum to one.
        standard_errors: Monte Carlo standard errors keyed by ``probability``,
            ``strict``, ``weak`` and ``near_optimal`` (zeros when exact).
        cells: Vertices of each weak cell, shape ``(v, K)``; empty for
            alternatives never optimal and for excluded alternatives.
        potentially_optimal: Optimal for at least one weight in the domain.
        near_optimal_set: Within ``epsilon`` of the best for some weight.
        facets: Boundaries shared by full-dimensional cells.
        duplicates: Groups of eligible alternatives with identical losses.
        dominates: ``dominates[i, j]`` when ``i`` is at least as good as ``j``
            for every weight in the domain.
        absolute_dominates: ``absolute_dominates[i, j]`` when the worst
            weighted loss of ``i`` over the domain is below the best of ``j``.
        undominated: Eligible alternatives not dominated over the domain by
            another alternative that is strictly better somewhere in it.
    """

    observable_names: list[str]
    losses: NDArray[np.float64]
    eligible: NDArray[np.bool_]
    domain: WeightDomain
    domain_vertices: NDArray[np.float64]
    measure: str
    exact: bool
    n_samples: int
    probability: NDArray[np.float64]
    probability_strict: NDArray[np.float64]
    probability_weak: NDArray[np.float64]
    epsilon: float
    near_optimal: NDArray[np.float64]
    standard_errors: dict[str, NDArray[np.float64]]
    cells: list[NDArray[np.float64]]
    potentially_optimal: NDArray[np.bool_]
    near_optimal_set: NDArray[np.bool_]
    facets: list[PreferenceFacet]
    duplicates: list[tuple[int, ...]]
    dominates: NDArray[np.bool_]
    absolute_dominates: NDArray[np.bool_]
    undominated: NDArray[np.bool_]

    def cell_halfspaces(
        self, index: int, epsilon: float = 0.0
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return the cell of an alternative as inequalities ``A @ w <= b``.

        Together with ``sum(w) = 1`` the rows describe the weights where the
        alternative is within ``epsilon`` of the best: nonnegativity, the
        domain rows, then one row per other eligible alternative.

        Args:
            index: Alternative index.
            epsilon: Tolerance; 0 gives the weak optimality cell.

        Returns:
            Matrix ``(rows, K)`` and bounds ``(rows,)``.

        Raises:
            ValueError: If the alternative is excluded or ``epsilon < 0``.
        """
        if not self.eligible[index] or epsilon < 0:
            msg = "Halfspaces require an eligible alternative and epsilon >= 0"
            raise ValueError(msg)
        others = [int(j) for j in np.flatnonzero(self.eligible) if j != index]
        return _halfspaces(self.losses, self.domain, index, others, epsilon)


def _halfspaces(
    losses: NDArray[np.float64],
    domain: WeightDomain,
    index: int,
    others: Sequence[int],
    epsilon: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    k = losses.shape[1]
    rows = [-np.eye(k), domain.matrix]
    bounds = [np.zeros(k), domain.rhs]
    if len(others):
        rows.append(losses[index] - losses[list(others)])
        bounds.append(np.full(len(others), float(epsilon)))
    return np.vstack(rows), np.concatenate(bounds)


def _vertices(
    matrix: NDArray[np.float64], rhs: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Vertices of ``{w : matrix @ w <= rhs, sum(w) = 1}`` by enumeration.

    Returns:
        Distinct vertices, shape ``(v, K)``; empty when infeasible.

    Raises:
        _EnumerationLimitError: If enumeration exceeds the supported number of systems.
    """
    k = matrix.shape[1]
    a, b, consistent = _reduce(matrix, rhs)
    if not consistent:
        return np.zeros((0, k))
    if math.comb(len(a), k - 1) > _MAX_SYSTEMS:
        msg = (
            f"Vertex enumeration needs {math.comb(len(a), k - 1)} systems; reduce "
            f"the alternatives or objectives (limit {_MAX_SYSTEMS})."
        )
        raise _EnumerationLimitError(msg)
    combos = itertools.combinations(range(len(a)), k - 1)
    found = [np.zeros((0, k))]
    while chunk := list(itertools.islice(combos, _CHUNK)):
        found.append(_solve_chunk(a, b, np.array(chunk, dtype=np.intp)))
    points = np.vstack(found)
    if not len(points):
        return points
    _, first = np.unique(
        np.round(points / _FEASIBLE).astype(np.int64), axis=0, return_index=True
    )
    return points[np.sort(first)]


def _reduce(
    matrix: NDArray[np.float64], rhs: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64], bool]:
    """Reduce inequalities against ``sum(w) = 1``, then normalise them.

    On the simplex ``a @ w = (a - c 1) @ w + c`` with ``c = mean(a)``, so each
    row is replaced by its component in the simplex plane and its bound
    shifted by ``c``. Rows with no such component are constants, checked
    directly.

    Returns:
        Unit rows, matching bounds, and whether every constant row holds.
    """
    shift = matrix.mean(axis=1) if matrix.size else np.zeros(len(matrix))
    a = matrix - shift[:, None]
    b = rhs - shift
    size = np.abs(matrix).max(axis=1, initial=0.0)
    norms = np.linalg.norm(a, axis=1)
    flat = norms <= 16 * _EPS * matrix.shape[1] * size
    roundoff = 16 * _EPS * (np.abs(rhs) + size)
    consistent = bool(np.all(b[flat] >= -roundoff[flat]))
    keep = ~flat
    return a[keep] / norms[keep, None], b[keep] / norms[keep], consistent


def _solve_chunk(
    a: NDArray[np.float64], b: NDArray[np.float64], idx: NDArray[np.intp]
) -> NDArray[np.float64]:
    """Solve active-set systems and keep the feasible solutions.

    Returns:
        Feasible candidate vertices from this chunk of active sets.
    """
    k = a.shape[1]
    idx = idx.reshape(len(idx), k - 1)
    systems = np.concatenate([a[idx], np.ones((len(idx), 1, k))], axis=1)
    values = np.concatenate([b[idx], np.ones((len(idx), 1))], axis=1)
    det = np.abs(np.linalg.det(systems))
    regular = det > _RANK
    # several nearly parallel pairs make the determinant tiny although no
    # direction is lost, so judge those systems by their smallest singular value
    unclear = np.flatnonzero(~regular & (det > 0))
    if len(unclear):
        spread = np.linalg.svd(systems[unclear], compute_uv=False)[:, -1]
        regular[unclear] = spread > _RANK
    if not np.any(regular):
        return np.zeros((0, k))
    systems, values = systems[regular], values[regular][..., None]
    points = np.linalg.solve(systems, values)
    # one step of iterative refinement, then a fixed slack on unit rows:
    # solves too ill-conditioned to meet it are rejected, never admitted
    points += np.linalg.solve(systems, values - systems @ points)
    points = points[..., 0]
    inside = np.all(points @ a.T <= b + _FEASIBLE, axis=1)
    return np.asarray(points[inside], dtype=float)


def _affine_rank(points: NDArray[np.float64]) -> int:
    if len(points) < 2:
        return 0 if len(points) else -1
    return int(np.linalg.matrix_rank(points[1:] - points[0], tol=_RANK))


def _ordered(points: NDArray[np.float64]) -> NDArray[np.float64]:
    """Order coplanar points of a convex polygon in the ``K = 3`` simplex.

    Returns:
        The points in angular order around their centroid.
    """
    centred = points - points.mean(axis=0)
    e1 = np.array([1.0, -1.0, 0.0]) / math.sqrt(2)
    e2 = np.array([1.0, 1.0, -2.0]) / math.sqrt(6)
    order = np.argsort(np.arctan2(centred @ e2, centred @ e1))
    return np.asarray(points[order], dtype=float)


def _extent(points: NDArray[np.float64]) -> tuple[int, int]:
    gaps = np.linalg.norm(points[:, None] - points[None], axis=-1)
    i, j = np.unravel_index(int(np.argmax(gaps)), gaps.shape)
    return int(i), int(j)


def _exact_measure(points: NDArray[np.float64], law: str) -> float:
    """Unnormalised measure of a convex cell for ``K <= 3``.

    Returns:
        Length or area (``simplex``), or angle or solid angle (``sphere``).
    """
    k = points.shape[1] if points.ndim == 2 else 0
    if _affine_rank(points) < k - 1:
        return 0.0
    if k == 2:
        i, j = _extent(points)
        if law == "simplex":
            return float(np.linalg.norm(points[i] - points[j]))
        u, v = (points[[i, j]].T / np.linalg.norm(points[[i, j]], axis=1)).T
        return float(math.atan2(abs(u[0] * v[1] - u[1] * v[0]), float(u @ v)))
    poly = _ordered(points)
    if law == "simplex":
        return 0.5 * float(np.linalg.norm(np.cross(poly, np.roll(poly, -1, 0)).sum(0)))
    unit = poly / np.linalg.norm(poly, axis=1, keepdims=True)
    total = 0.0
    for t in range(1, len(unit) - 1):
        a, b, c = unit[0], unit[t], unit[t + 1]
        total += 2 * math.atan2(
            abs(float(a @ np.cross(b, c))), 1 + float(a @ b + b @ c + c @ a)
        )
    return total


def _sampler(
    measure: str | ArrayLike | _WeightSampler, k: int
) -> tuple[str, _WeightSampler]:
    if isinstance(measure, str):
        if measure == "simplex":
            return "simplex", lambda rng, n: rng.dirichlet(np.ones(k), size=n)
        if measure == "sphere":

            def sphere(rng: np.random.Generator, n: int) -> NDArray[np.float64]:
                z = np.abs(rng.standard_normal((n, k)))
                return np.asarray(z / z.sum(axis=1, keepdims=True), dtype=float)

            return "sphere", sphere
        msg = "measure must be 'simplex', 'sphere', a concentration or a sampler"
        raise ValueError(msg)
    if callable(measure):
        return "custom", measure
    alpha = np.asarray(measure, dtype=float)
    if alpha.shape != (k,) or not np.all(alpha > 0) or not np.all(np.isfinite(alpha)):
        msg = "Dirichlet concentration must be K positive finite values"
        raise ValueError(msg)
    return "dirichlet", lambda rng, n: rng.dirichlet(alpha, size=n)


def _losses(
    scores: ArrayLike,
    observables: list[Observable],
    feasible: ArrayLike | None,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    raw = np.asarray(scores, dtype=float)
    k = len(observables)
    if raw.ndim != 2 or raw.shape[1] != k or k < 2:
        msg = "scores must have shape (N, K) with K >= 2 matching the observables"
        raise ValueError(msg)
    if len({o.name for o in observables}) != k:
        msg = "Observable names must be distinct"
        raise ValueError(msg)
    signs = np.array([
        1.0 if o.direction == Direction.MINIMIZE else -1.0 for o in observables
    ])
    eligible = np.all(np.isfinite(raw), axis=1)
    if feasible is not None:
        mask = np.asarray(feasible)
        if mask.shape != (len(raw),) or mask.dtype != bool:
            msg = "feasible must be a boolean array with one entry per alternative"
            raise ValueError(msg)
        eligible &= mask
    losses = np.where(eligible[:, None], raw * signs, np.nan)
    return losses, eligible


def _duplicate_groups(
    losses: NDArray[np.float64], eligible: NDArray[np.bool_]
) -> list[tuple[int, ...]]:
    groups: dict[bytes, list[int]] = {}
    for i in np.flatnonzero(eligible):
        # adding 0.0 maps -0.0 to 0.0 so equal losses share a key
        groups.setdefault((losses[i] + 0.0).tobytes(), []).append(int(i))
    return [tuple(g) for g in groups.values() if len(g) > 1]


def _dominance(
    losses: NDArray[np.float64],
    eligible: NDArray[np.bool_],
    vertices: NDArray[np.float64],
) -> tuple[NDArray[np.bool_], NDArray[np.bool_], NDArray[np.bool_], NDArray[np.bool_]]:
    n, k = losses.shape
    safe = np.where(eligible[:, None], losses, 0.0)
    # differences first, so common offsets cancel before weighting
    diff = (safe[:, None, :] - safe[None, :, :]) @ vertices.T  # (N, N, V)
    size = np.abs(safe).max(axis=1)
    roundoff = 16 * _EPS * k * (size[:, None] + size[None, :])
    pair = eligible[:, None] & eligible[None, :] & ~np.eye(n, dtype=bool)
    below = np.any(diff < -roundoff[..., None], axis=2)
    dominates = pair & np.all(diff <= roundoff[..., None], axis=2)
    strictly = dominates & below
    # pruning drops a comparison, so require dominance without slack
    certified = pair & np.all(diff <= 0, axis=2) & below
    values = safe @ vertices.T
    absolute = pair & (
        values.max(axis=1)[:, None] < values.min(axis=1)[None, :] - roundoff
    )
    undominated = eligible & ~np.any(strictly, axis=0)
    return dominates, certified, absolute, undominated


def _keep_rows(
    eligible: NDArray[np.bool_],
    strictly: NDArray[np.bool_],
    duplicates: list[tuple[int, ...]],
) -> list[int]:
    """Alternatives whose comparison rows can bind; others are implied.

    Returns:
        Indices of undominated alternatives, one per duplicate group.
    """
    shadow = {i for group in duplicates for i in group[1:]}
    return [
        int(j)
        for j in np.flatnonzero(eligible)
        if not np.any(strictly[:, j]) and int(j) not in shadow
    ]


def _cell_vertices(
    losses: NDArray[np.float64],
    domain: WeightDomain,
    index: int,
    keep: Sequence[int],
    duplicates: list[tuple[int, ...]],
    epsilon: float,
) -> NDArray[np.float64]:
    twins = next((set(g) for g in duplicates if index in g), {index})
    others = [j for j in keep if j not in twins]
    return _vertices(*_halfspaces(losses, domain, index, others, epsilon))


def _facets(
    losses: NDArray[np.float64],
    cells: list[NDArray[np.float64]],
    full: NDArray[np.bool_],
    duplicates: list[tuple[int, ...]],
) -> list[PreferenceFacet]:
    k = losses.shape[1]
    centre = np.eye(k) - np.ones((k, k)) / k
    twin = {frozenset((a, b)) for g in duplicates for a in g for b in g}
    facets: list[PreferenceFacet] = []
    for i, j in itertools.combinations(np.flatnonzero(full), 2):
        if frozenset((int(i), int(j))) in twin:
            continue
        normal = losses[i] - losses[j]
        # distance within the simplex plane uses the in-plane normal
        in_plane = float(np.linalg.norm(normal - normal.mean()))
        if in_plane == 0:
            continue
        distance = np.abs(cells[i] @ normal) / in_plane
        on = cells[i][distance <= _ON_FACET]
        if _affine_rank(on) != k - 2:
            continue
        if k == 2:
            size = 1.0
        elif k == 3:
            a, b = _extent(on)
            size = float(np.linalg.norm(on[a] - on[b]))
        else:
            size = math.nan
        gap = float(np.linalg.norm(centre @ normal))
        facets.append(PreferenceFacet(int(i), int(j), on, size, gap))
    return facets


def _exact_probabilities(
    corners: NDArray[np.float64],
    cells: list[NDArray[np.float64]],
    near_cells: list[NDArray[np.float64]],
    duplicates: list[tuple[int, ...]],
    law: str,
) -> dict[str, NDArray[np.float64]]:
    """Exact cell probabilities for ``K <= 3``.

    Ties of positive measure occur only within duplicate groups, so the
    lowest index of a group receives the shared cell and no member is ever
    the unique optimum.

    Returns:
        Probabilities keyed like the Monte Carlo estimates.
    """
    total = _exact_measure(corners, law)
    weak = np.array([_exact_measure(c, law) / total if len(c) else 0.0 for c in cells])
    near = np.array([
        _exact_measure(c, law) / total if len(c) else 0.0 for c in near_cells
    ])
    shadow = np.zeros(len(cells), dtype=bool)
    twinned = np.zeros(len(cells), dtype=bool)
    for group in duplicates:
        shadow[list(group[1:])] = True
        twinned[list(group)] = True
    return {
        "probability": np.where(shadow, 0.0, weak),
        "strict": np.where(twinned, 0.0, weak),
        "weak": weak,
        "near_optimal": near,
    }


def _in_domain(w: NDArray[np.float64], domain: WeightDomain) -> NDArray[np.bool_]:
    """Domain membership with the slack applied to reduced, unit rows.

    Returns:
        Boolean mask over the rows of ``w``.
    """
    a, b, consistent = _reduce(domain.matrix, domain.rhs)
    if not consistent:
        return np.zeros(len(w), dtype=bool)
    # weights are renormalised to sum to one, as the reduction assumes
    scaled = w / w.sum(axis=1, keepdims=True)
    return np.asarray(np.all(scaled @ a.T - b <= _FEASIBLE, axis=1))


def _sample_comparisons(
    losses: NDArray[np.float64], w: NDArray[np.float64], epsilon: float
) -> tuple[NDArray[np.int_], NDArray[np.bool_], NDArray[np.bool_]]:
    """Compare sampled weighted losses using differences before weighting.

    Returns:
        Lowest-index winners, weak optima, and near-optimal alternatives.
    """
    winner = np.zeros(len(w), dtype=int)
    for j in range(1, len(losses)):
        diff = losses[j] - losses[winner]
        better = np.einsum("ij,ij->i", w, diff) < 0
        winner[better] = j
    weak = np.empty((len(w), len(losses)), dtype=bool)
    near = np.empty_like(weak)
    for j in range(len(losses)):
        diff = losses[j] - losses[winner]
        gap = np.einsum("ij,ij->i", w, diff)
        weak[:, j] = gap <= 0
        near[:, j] = gap <= epsilon
    return winner, weak, near


def _domain_weights(
    domain: WeightDomain, sampler: _WeightSampler, n_samples: int, seed: int
) -> Iterator[NDArray[np.float64]]:
    """Draw ``n_samples`` weights from a law conditioned on the domain.

    Yields:
        Nonempty batches of accepted weights.

    Raises:
        ValueError: If the sampler's shape is wrong or no weight is accepted.
    """
    rng = np.random.default_rng(seed)
    k = domain.matrix.shape[1]
    accepted = 0
    attempts = 0
    while accepted < n_samples and attempts < 1000:
        attempts += 1
        w = np.asarray(sampler(rng, min(n_samples, _CHUNK)), dtype=float)
        if w.ndim != 2 or w.shape[1] != k:
            msg = "Weight sampler must return an array of shape (n, K)"
            raise ValueError(msg)
        w = w[_in_domain(w, domain)]
        w = w[: n_samples - accepted]
        accepted += len(w)
        if len(w):
            yield w
    if accepted == 0:
        msg = "No sampled weights fell in the weight domain"
        raise ValueError(msg)


def _monte_carlo(
    losses: NDArray[np.float64],
    eligible: NDArray[np.bool_],
    domain: WeightDomain,
    sampler: _WeightSampler,
    epsilon: float,
    n_samples: int,
    seed: int,
) -> tuple[dict[str, NDArray[np.float64]], dict[str, NDArray[np.float64]], int]:
    n = len(losses)
    index = np.flatnonzero(eligible)
    counts = {
        key: np.zeros(n) for key in ("probability", "strict", "weak", "near_optimal")
    }
    accepted = 0
    for w in _domain_weights(domain, sampler, n_samples, seed):
        accepted += len(w)
        if not len(index):
            continue
        winner, weak, near = _sample_comparisons(losses[index], w, epsilon)
        counts["weak"][index] += weak.sum(axis=0)
        counts["strict"][index] += (weak & (weak.sum(axis=1, keepdims=True) == 1)).sum(
            axis=0
        )
        counts["probability"][index] += np.bincount(winner, minlength=len(index))
        counts["near_optimal"][index] += near.sum(axis=0)
    estimates = {key: value / accepted for key, value in counts.items()}
    errors = {key: np.sqrt(p * (1 - p) / accepted) for key, p in estimates.items()}
    return estimates, errors, accepted


@dataclass(frozen=True)
class _Geometry:
    """Law-independent geometry of the decomposition."""

    corners: NDArray[np.float64]
    cells: list[NDArray[np.float64]]
    near_cells: list[NDArray[np.float64]]
    facets: list[PreferenceFacet]
    duplicates: list[tuple[int, ...]]
    dominates: NDArray[np.bool_]
    absolute: NDArray[np.bool_]
    undominated: NDArray[np.bool_]

    @classmethod
    def build(
        cls,
        losses: NDArray[np.float64],
        eligible: NDArray[np.bool_],
        domain: WeightDomain,
        epsilon: float,
    ) -> _Geometry:
        """Compute domain vertices, cells, facets and dominance.

        Returns:
            Geometry shared by every preference law.

        Raises:
            ValueError: If the domain has no interior in the simplex.
        """
        k = losses.shape[1]
        corners = _vertices(
            np.vstack([-np.eye(k), domain.matrix]),
            np.concatenate([np.zeros(k), domain.rhs]),
        )
        if _affine_rank(corners) < k - 1:
            msg = "Weight domain must have an interior in the simplex"
            raise ValueError(msg)
        duplicates = _duplicate_groups(losses, eligible)
        dominates, certified, absolute, undominated = _dominance(
            losses, eligible, corners
        )
        keep = _keep_rows(eligible, certified, duplicates)
        cells = [
            _cell_vertices(losses, domain, i, keep, duplicates, 0.0)
            if eligible[i]
            else np.zeros((0, k))
            for i in range(len(losses))
        ]
        near_cells = [
            _cell_vertices(losses, domain, i, keep, duplicates, epsilon)
            if eligible[i] and epsilon > 0
            else cells[i]
            for i in range(len(losses))
        ]
        full = np.array([_affine_rank(c) == k - 1 for c in cells])
        facets = _facets(losses, cells, full, duplicates)
        return cls(
            corners,
            cells,
            near_cells,
            facets,
            duplicates,
            dominates,
            absolute,
            undominated,
        )


def preference_regions(  # ruff: ignore[too-many-arguments] -- keyword-only law and Monte Carlo controls
    scores: ArrayLike,
    observables: list[Observable],
    *,
    feasible: ArrayLike | None = None,
    domain: WeightDomain | None = None,
    measure: str | ArrayLike | _WeightSampler = "simplex",
    epsilon: float = 0.0,
    n_samples: int = 200_000,
    seed: int = 0,
) -> PreferenceRegions:
    """Decompose the weight domain into the regions where each alternative wins.

    Each weight ``w`` in the domain scores alternative ``i`` by the weighted
    loss ``w @ loss_i``, where minimised objectives enter with a plus sign and
    maximised objectives with a minus sign; the smallest loss wins.

    Args:
        scores: Per-alternative objective values, shape ``(N, K)``, in units
            the caller has made comparable. No normalisation is applied.
        observables: Objectives with directions, one per column.
            ``Observable.weight`` is ignored; weights range over the domain.
        feasible: Optional boolean mask. Infeasible or non-finite alternatives
            are excluded from every region and comparison, never penalised.
        domain: Weight polytope; the whole simplex by default.
        measure: Preference law on the domain: ``"simplex"`` (uniform on the
            simplex), ``"sphere"`` (uniform direction on the positive orthant
            of the unit sphere, then normalised to sum to one), a Dirichlet
            concentration vector, or a callable ``(rng, n) -> (n, K)``
            returning nonnegative weights that sum to one. Laws are restricted
            to the domain by conditioning.
        epsilon: Tolerance for near-optimal regions, in weighted-loss units.
        n_samples: Accepted Monte Carlo weights when probabilities are not
            exact.
        seed: Monte Carlo seed.

    Returns:
        Cells, probabilities, adjacency, near-optimal regions, duplicates and
        dominance over the domain.

    Raises:
        ValueError: If shapes, the domain, the law or ``epsilon`` are invalid,
            the domain has no interior, or vertex enumeration is too large.

    Notes:
        Cells, adjacency, potential optimality and dominance depend only on the
        domain, not on the preference law; probabilities depend on the law,
        which the result records. Weighted losses are not invariant to
        rescaling one objective: rescaling an objective by ``c`` changes the
        cells unless the domain is transformed accordingly. Exact ties of
        positive measure occur only for identical losses (``duplicates``).

    Examples:
        >>> from trade_study import Direction, Observable
        >>> obs = [
        ...     Observable("a", Direction.MINIMIZE),
        ...     Observable("b", Direction.MINIMIZE),
        ... ]
        >>> regions = preference_regions([[0.0, 1.0], [1.0, 0.0], [0.4, 0.4]], obs)
        >>> regions.probability.round(6).tolist()
        [0.4, 0.4, 0.2]
        >>> [
        ...     (f.first, f.second, f.vertices.round(6).tolist())
        ...     for f in regions.facets
        ... ]
        [(0, 2, [[0.6, 0.4]]), (1, 2, [[0.4, 0.6]])]
    """
    losses, eligible = _losses(scores, observables, feasible)
    k = losses.shape[1]
    domain = WeightDomain.simplex(k) if domain is None else domain
    if domain.matrix.shape[1] != k:
        msg = "Weight domain columns must match the observables"
        raise ValueError(msg)
    if not (math.isfinite(epsilon) and epsilon >= 0) or n_samples < 1:
        msg = "epsilon must be finite and nonnegative; n_samples positive"
        raise ValueError(msg)
    label, sampler = _sampler(measure, k)
    geometry = _Geometry.build(losses, eligible, domain, epsilon)
    exact = k <= 3 and label in {"simplex", "sphere"}
    if exact:
        estimates = _exact_probabilities(
            geometry.corners,
            geometry.cells,
            geometry.near_cells,
            geometry.duplicates,
            label,
        )
        errors = {key: np.zeros(len(losses)) for key in estimates}
        accepted = 0
    else:
        estimates, errors, accepted = _monte_carlo(
            losses, eligible, domain, sampler, epsilon, n_samples, seed
        )
    return PreferenceRegions(
        observable_names=[o.name for o in observables],
        losses=losses,
        eligible=eligible,
        domain=domain,
        domain_vertices=geometry.corners,
        measure=label,
        exact=exact,
        n_samples=accepted,
        probability=estimates["probability"],
        probability_strict=estimates["strict"],
        probability_weak=estimates["weak"],
        epsilon=float(epsilon),
        near_optimal=estimates["near_optimal"],
        standard_errors=errors,
        cells=geometry.cells,
        potentially_optimal=np.array([len(c) > 0 for c in geometry.cells]),
        near_optimal_set=np.array([len(c) > 0 for c in geometry.near_cells]),
        facets=geometry.facets,
        duplicates=geometry.duplicates,
        dominates=geometry.dominates,
        absolute_dominates=geometry.absolute,
        undominated=geometry.undominated,
    )
