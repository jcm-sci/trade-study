"""Seeded test problems with known answers for noisy multi-objective selection.

Each selection fixture carries the true means and noise covariance, draws
replicated scores as a :class:`~trade_study.ResultsTable`, and reports the true
Pareto set and preference regions. ``add_cheap_source`` adds a cheaper, biased
source of the same scores. ``paired_schedules`` instead simulates one set of
trajectories observed under several sampling schedules, where the truth is a
vector of trajectory features. The problems are synthetic; results on them do not
by themselves show how a method behaves on a real simulator.
"""

from __future__ import annotations

import operator
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .protocols import Direction, Observable, ResultsTable
from .regions import (
    _affine_rank,
    _domain_weights,
    _dominance,
    _duplicate_groups,
    _exact_measure,
    _halfspaces,
    _keep_rows,
    _sample_comparisons,
    _sampler,
    _vertices,
    preference_regions,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from numpy.typing import ArrayLike, NDArray

    from .regions import PreferenceRegions, WeightDomain

_FEATURE_NAMES = ("onset", "growth_rate", "peak_level")
# Separates sampling noise from the generator's draws. A spawn key is needed: NumPy
# zero-pads seed lists, so default_rng([1, 0]) equals default_rng(1).
_SAMPLING_STREAM = (1,)
_CHEAP_STREAM = (2,)
_EXTRA_STREAM = (3,)
_BIAS_STREAM = (4,)


@dataclass(frozen=True)
class SelectionTruth:
    """Ground truth of a selection fixture.

    Attributes:
        pareto: Alternatives not dominated in the true means. Every member of a
            group of duplicates is kept.
        regions: Preference regions of the true means over the weight domain:
            cells, strict and weak probabilities, near-optimal regions, dominance
            over the domain and duplicates. ``regions.potentially_optimal``
            marks the alternatives optimal for some weight (the supported set).
    """

    pareto: NDArray[np.bool_]
    regions: PreferenceRegions


@dataclass(frozen=True)
class SelectionFixture:
    """Gaussian selection problem with known means and covariance.

    Replicate ``r`` of alternative ``i`` is ``means[i]`` plus zero-mean Gaussian
    noise. The noise has covariance ``covariance`` across objectives. In paired
    sampling, noise in the same replicate has correlation
    ``alternative_correlation`` between any two alternatives for the same
    objective, as common random numbers would induce.

    Attributes:
        name: Identifier of the generator.
        observables: Objectives, all minimized.
        means: True means, shape ``(N, K)``; read-only.
        covariance: Noise covariance across objectives, shape ``(K, K)``;
            read-only.
        alternative_correlation: Correlation between alternatives in paired
            sampling, in ``[0, 1]``.
        specification: Generator arguments that reproduce the fixture.
    """

    name: str
    observables: tuple[Observable, ...]
    means: NDArray[np.float64]
    covariance: NDArray[np.float64]
    alternative_correlation: float
    specification: dict[str, object]

    def sample(self, n_reps: int, *, seed: int, paired: bool = True) -> ResultsTable:
        """Draw replicated scores.

        Args:
            n_reps: Replicates per alternative.
            seed: Seed of this draw. It uses a separate random stream, so the
                noise is independent of the true means even when the generator
                had the same seed.
            paired: Share random inputs across alternatives within a replicate.
                Otherwise all rows are independent.

        Returns:
            One row per alternative and replicate, with ``design_point`` and
            ``rep`` metadata. Paired rows share ``rep`` across alternatives.
            Independent rows have distinct ``rep`` values, so
            :func:`~trade_study.paired_difference` refuses to pair them.

        Raises:
            ValueError: If ``n_reps`` is not positive.
        """
        if n_reps < 1:
            msg = "n_reps must be positive"
            raise ValueError(msg)
        noise = _noise(self, n_reps, seed, _SAMPLING_STREAM, paired=paired)
        return _table(self, self.means + noise, paired=paired)

    def truth(
        self, *, domain: WeightDomain | None = None, epsilon: float = 0.0
    ) -> SelectionTruth:
        """Compute the true Pareto set and preference regions.

        Args:
            domain: Weight polytope; the whole simplex by default.
            epsilon: Tolerance for near-optimal regions, in score units.

        Returns:
            Ground truth from the true means. Region geometry is exact;
            probabilities are exact for two and three objectives and Monte Carlo
            with standard errors otherwise.
        """
        no_worse = np.all(self.means[:, None] <= self.means[None], axis=2)
        better = np.any(self.means[:, None] < self.means[None], axis=2)
        return SelectionTruth(
            pareto=~np.any(no_worse & better, axis=0),
            regions=preference_regions(
                self.means, list(self.observables), domain=domain, epsilon=epsilon
            ),
        )


@dataclass(frozen=True)
class TwoSourceTruth:
    """Ground truth about choices made from a cheap source.

    For each weight, the cheap choice is the alternative with the smallest weighted
    loss in the true means of the cheap source, with ties broken towards the lowest
    index. Its regret is its weighted loss in the reference means above the smallest
    one.

    Attributes:
        cheap: True Pareto set and regions of the cheap source.
        reference: True Pareto set and regions of the reference source.
        adequate_cells: For each alternative, the vertices of the weights at which it
            is the cheap choice with a regret of at most epsilon; empty if there are
            none except at boundaries.
        adequate_probability: Share of the weight domain where the cheap choice has a
            regret of at most epsilon, under the uniform law.
        standard_error: Monte Carlo standard error of ``adequate_probability`` for
            four and more objectives; 0 for two and three, where the share is exact.
        worst_regret: Supremum of the regret of the cheap choice over the domain.
            Boundaries between cells of the cheap source, where a tie-break could lead
            to a larger regret at single weights, do not count. Duplicates in the cheap
            source count with their lowest index.
    """

    cheap: SelectionTruth
    reference: SelectionTruth
    adequate_cells: list[NDArray[np.float64]]
    adequate_probability: float
    standard_error: float
    worst_regret: float


@dataclass(frozen=True)
class TwoSourceFixture:
    """A selection problem with a second, cheaper and biased source of scores.

    Attributes:
        reference: The problem to be decided.
        cheap: The same problem as the cheap source sees it.
        source_correlation: Correlation between the noise of both sources for the same
            alternative, objective and replicate.
        noise_ratio: Noise standard deviation of the cheap source divided by that of
            the reference.
        costs: Cost of one evaluation by source name, ``"cheap"`` and ``"reference"``.
        specification: Arguments of :func:`add_cheap_source` that reproduce the
            fixture from ``reference``.
    """

    reference: SelectionFixture
    cheap: SelectionFixture
    source_correlation: float
    noise_ratio: float
    costs: dict[str, float]
    specification: dict[str, object]

    @property
    def bias(self) -> NDArray[np.float64]:
        """True means of the cheap source minus those of the reference, ``(N, K)``."""
        return self.cheap.means - self.reference.means

    def sample(
        self, n_reps: int, *, seed: int, extra_cheap: int = 0, paired: bool = True
    ) -> dict[str, ResultsTable]:
        """Draw replicated scores from both sources.

        Args:
            n_reps: Replicates per alternative that both sources evaluate.
            seed: Seed of this draw.
            extra_cheap: Further replicates per alternative of the cheap source only,
                for example to estimate its mean for a control variate.
            paired: Share random inputs across alternatives within a replicate. Both
                sources share them for the same alternative and replicate in any case.

        Returns:
            Tables by source name. Rows with the same ``design_point`` and ``rep``
            belong together, and ``source`` is in the metadata of each row. The
            reference table has the scores of ``reference.sample`` with these
            arguments, and neither table changes these rows when ``extra_cheap``
            changes. The noise of extra rows is independent of all other rows. For
            separate runs of ``cheap.sample`` use another seed, because the same seed
            repeats the noise of the reference.

        Raises:
            ValueError: If ``n_reps`` is not positive or ``extra_cheap`` is negative.
        """
        if n_reps < 1 or extra_cheap < 0:
            msg = "n_reps must be positive and extra_cheap nonnegative"
            raise ValueError(msg)
        first, second = self.reference, self.cheap
        base = _noise(first, n_reps, seed, _SAMPLING_STREAM, paired=paired)
        own = _noise(second, n_reps, seed, _CHEAP_STREAM, paired=paired)
        rho = self.source_correlation
        noise = self.noise_ratio * rho * base + np.sqrt(1 - rho**2) * own
        if extra_cheap:
            extra = _noise(second, extra_cheap, seed, _EXTRA_STREAM, paired=paired)
            noise = np.concatenate([noise, extra])
        return {
            "cheap": _table(
                second,
                second.means + noise,
                paired=paired,
                extra=extra_cheap,
                labels={"source": "cheap"},
            ),
            "reference": _table(
                first, first.means + base, paired=paired, labels={"source": "reference"}
            ),
        }

    def truth(
        self, *, domain: WeightDomain | None = None, epsilon: float = 0.0
    ) -> TwoSourceTruth:
        """Compute for which weights the cheap source leads to a good choice.

        Args:
            domain: Weight polytope; the whole simplex by default.
            epsilon: Largest regret that is acceptable, in units of the reference
                scores. It also applies to the near-optimal regions of both sources.

        Returns:
            Ground truth from the true means of both sources.

        Notes:
            Very large problems are refused like those of ``preference_regions``, here
            according to the alternatives that are undominated in either source.
        """
        cheap = self.cheap.truth(domain=domain, epsilon=epsilon)
        reference = self.reference.truth(domain=domain, epsilon=epsilon)
        regions = cheap.regions
        adequate, worst = self._adequate_cells(regions, epsilon)
        if regions.exact:
            total = _exact_measure(regions.domain_vertices, "simplex")
            share = sum(_exact_measure(v, "simplex") for v in adequate) / total
            share, error = min(share, 1.0), 0.0
        else:
            share, error = self._sampled_adequacy(regions.domain, epsilon)
        return TwoSourceTruth(
            cheap=cheap,
            reference=reference,
            adequate_cells=adequate,
            adequate_probability=float(share),
            standard_error=float(error),
            worst_regret=worst,
        )

    def _adequate_cells(
        self, regions: PreferenceRegions, epsilon: float
    ) -> tuple[list[NDArray[np.float64]], float]:
        """Intersect each cell of the cheap source with a near-optimal region.

        Returns:
            Vertices by alternative, and the largest regret of all cheap choices.
        """
        means, seen = self.reference.means, self.cheap.means
        k = means.shape[1]
        rivals = [_rivals(source, regions.domain_vertices) for source in (means, seen)]
        later = {i for group in regions.duplicates for i in group[1:]}
        adequate, worst = [np.zeros((0, k))] * len(means), 0.0
        for i, cell in enumerate(regions.cells):
            # A cell without volume lies on the boundary of others.
            if i in later or _affine_rank(cell) < k - 1:
                continue
            # The regret is convex in the weights, so a vertex attains the maximum.
            worst = max(worst, float(np.max((means[i] - means) @ cell.T)))
            near, best = ([j for j in group if j != i] for group in rivals)
            a, b = _halfspaces(seen, regions.domain, i, best, 0.0)
            vertices = _vertices(
                np.vstack([a, means[i] - means[near]]),
                np.concatenate([b, np.full(len(near), float(epsilon))]),
            )
            if _affine_rank(vertices) == k - 1:
                adequate[i] = vertices
        return adequate, worst

    def _sampled_adequacy(
        self, domain: WeightDomain, epsilon: float
    ) -> tuple[float, float]:
        """Estimate the adequate share for more than three objectives.

        Returns:
            Share and its standard error.
        """
        _, sampler = _sampler("simplex", self.reference.means.shape[1])
        good = total = 0
        for w in _domain_weights(domain, sampler, 200_000, 0):
            choice, _, _ = _sample_comparisons(self.cheap.means, w, 0.0)
            _, _, near = _sample_comparisons(self.reference.means, w, epsilon)
            good += int(near[np.arange(len(w)), choice].sum())
            total += len(w)
        share = good / total
        return share, float(np.sqrt(share * (1 - share) / total))


@dataclass(frozen=True)
class ScheduleFixture:
    """The same simulated trajectories observed under several schedules.

    Arrays are read-only. Passing ``schedules``, ``n_trajectories`` (the length
    of ``features``) and the recorded settings to :func:`paired_schedules`
    rebuilds the fixture.

    Attributes:
        feature_names: Names of the true features, in column order.
        features: True features, shape ``(n_trajectories, 3)``.
        schedules: Sampling times by schedule name.
        observations: Noisy levels by schedule name, shape
            ``(n_trajectories, n_times)``. Row ``i`` is the same trajectory in
            every schedule, and a time that two schedules share has the same
            observed value in both.
        costs: Number of samples per trajectory by schedule name.
        decay_rate: Rate of decline after the peak.
        noise_sd: Standard deviation of the observation noise.
        medians: Medians of onset, growth rate and peak level.
        log_sds: Standard deviations of their logarithms.
        seed: Seed of the features and noise.
    """

    feature_names: tuple[str, ...]
    features: NDArray[np.float64]
    schedules: dict[str, NDArray[np.float64]]
    observations: dict[str, NDArray[np.float64]]
    costs: dict[str, int]
    decay_rate: float
    noise_sd: float
    medians: tuple[float, ...]
    log_sds: tuple[float, ...]
    seed: int


def _read_only(values: NDArray[np.float64]) -> NDArray[np.float64]:
    """Copy an array and lock it, so a record cannot drift from its settings.

    Returns:
        Read-only copy.
    """
    copy = np.array(values, dtype=np.float64)
    copy.setflags(write=False)
    return copy


def _root(covariance: NDArray[np.float64]) -> NDArray[np.float64]:
    """Symmetric square root, which also exists for singular covariances.

    Returns:
        Matrix whose square is the covariance.
    """
    values, vectors = np.linalg.eigh(covariance)
    root = (vectors * np.sqrt(np.clip(values, 0.0, None))) @ vectors.T
    return np.asarray(root, dtype=np.float64)


def _rivals(means: NDArray[np.float64], corners: NDArray[np.float64]) -> list[int]:
    """Find the alternatives that suffice to tell whether another is the best.

    Returns:
        Indices of alternatives that none dominates, one for each group of duplicates.
    """
    everything = np.ones(len(means), dtype=bool)
    groups = _duplicate_groups(means, everything)
    return _keep_rows(everything, _dominance(means, everything, corners)[1], groups)


def _noise(
    fixture: SelectionFixture,
    n_reps: int,
    seed: int,
    stream: tuple[int, ...],
    *,
    paired: bool,
) -> NDArray[np.float64]:
    """Draw noise from one random stream.

    Returns:
        Noise, shape ``(n_reps, N, K)``.
    """
    n, k = fixture.means.shape
    rng = np.random.default_rng(
        np.random.SeedSequence(operator.index(seed), spawn_key=stream)
    )
    shared = rng.standard_normal((n_reps, 1, k))
    own = rng.standard_normal((n_reps, n, k))
    rho = fixture.alternative_correlation if paired else 0.0
    mixed = np.sqrt(rho) * shared + np.sqrt(1 - rho) * own
    return np.asarray(mixed @ _root(fixture.covariance), dtype=np.float64)


def _table(
    fixture: SelectionFixture,
    scores: NDArray[np.float64],
    *,
    paired: bool,
    extra: int = 0,
    labels: dict[str, object] | None = None,
) -> ResultsTable:
    """Arrange scores by alternative; the last ``extra`` replicates are extra.

    Returns:
        One row per alternative and replicate.
    """
    n_reps, n, k = (int(size) for size in scores.shape)
    main = n_reps - extra

    def label(i: int, r: int) -> int:
        if paired:
            return r
        # Extra replicates follow all others, so those keep their labels.
        return i * main + r if r < main else n * main + i * extra + r - main

    return ResultsTable(
        configs=[{"alternative": i} for i in range(n) for _ in range(n_reps)],
        scores=scores.transpose(1, 0, 2).reshape(n * n_reps, k),
        observable_names=[o.name for o in fixture.observables],
        metadata=[
            {"design_point": i, "rep": label(i, r), **(labels or {})}
            for i in range(n)
            for r in range(n_reps)
        ],
    )


def _fixture(
    name: str,
    means: NDArray[np.float64],
    *,
    noise_sd: float,
    objective_correlation: float,
    alternative_correlation: float,
    specification: dict[str, object],
) -> SelectionFixture:
    k = means.shape[1]
    if not (np.isfinite(noise_sd) and noise_sd >= 0):
        msg = "noise_sd must be finite and nonnegative"
        raise ValueError(msg)
    if not -1 / (k - 1) <= objective_correlation <= 1:
        msg = f"objective_correlation must lie in [{-1 / (k - 1):.3g}, 1]"
        raise ValueError(msg)
    if not 0 <= alternative_correlation <= 1:
        msg = "alternative_correlation must lie in [0, 1]"
        raise ValueError(msg)
    correlation = np.full((k, k), float(objective_correlation))
    np.fill_diagonal(correlation, 1.0)
    return SelectionFixture(
        name=name,
        observables=tuple(
            Observable(f"objective_{j}", Direction.MINIMIZE) for j in range(k)
        ),
        means=_read_only(means),
        covariance=_read_only(noise_sd**2 * correlation),
        alternative_correlation=float(alternative_correlation),
        specification={
            **specification,
            "noise_sd": noise_sd,
            "objective_correlation": objective_correlation,
            "alternative_correlation": alternative_correlation,
        },
    )


def gaussian_selection(
    n_alternatives: int,
    n_objectives: int,
    *,
    seed: int,
    noise_sd: float = 1.0,
    objective_correlation: float = 0.0,
    alternative_correlation: float = 0.5,
) -> SelectionFixture:
    """Generate a random Gaussian selection problem.

    Args:
        n_alternatives: Number of alternatives ``N``.
        n_objectives: Number of objectives ``K``, at least two.
        seed: Seed for the true means, which are independent standard normal.
        noise_sd: Noise standard deviation of every objective.
        objective_correlation: Noise correlation between any two objectives, in
            ``[-1 / (K - 1), 1]``.
        alternative_correlation: Noise correlation between alternatives in
            paired sampling, in ``[0, 1]``.

    Returns:
        Fixture with the true means and covariance.

    Raises:
        ValueError: If a size, noise level or correlation is invalid.

    Examples:
        >>> fixture = gaussian_selection(6, 2, seed=0)
        >>> fixture.sample(4, seed=1).scores.shape
        (24, 2)
        >>> bool(fixture.truth().regions.probability.sum().round(9) == 1)
        True
    """
    if n_alternatives < 1 or n_objectives < 2:
        msg = "Selection needs at least one alternative and two objectives"
        raise ValueError(msg)
    seed = operator.index(seed)
    means = np.random.default_rng(seed).standard_normal((n_alternatives, n_objectives))
    return _fixture(
        "gaussian_selection",
        means,
        noise_sd=noise_sd,
        objective_correlation=objective_correlation,
        alternative_correlation=alternative_correlation,
        specification={
            "n_alternatives": n_alternatives,
            "n_objectives": n_objectives,
            "seed": seed,
        },
    )


def tied_selection(
    n_objectives: int,
    *,
    noise_sd: float = 1.0,
    objective_correlation: float = 0.0,
    alternative_correlation: float = 0.5,
) -> SelectionFixture:
    """Build a problem with exact ties, where interval methods can fail.

    There are ``K + 3`` alternatives. Alternative ``j < K`` is best on every
    objective except ``j``, where it is worst, so its cell is the set of weights
    where ``w[j]`` is smallest. All ``K`` cells have probability ``1 / K`` under
    the uniform simplex law and meet at equal weights. Alternative ``K`` is
    optimal only at that point, ``K + 1`` duplicates alternative 0, and ``K + 2``
    is dominated by every other alternative.

    Args:
        n_objectives: Number of objectives ``K``, at least two.
        noise_sd: Noise standard deviation of every objective.
        objective_correlation: Noise correlation between any two objectives, in
            ``[-1 / (K - 1), 1]``.
        alternative_correlation: Noise correlation between alternatives in
            paired sampling, in ``[0, 1]``.

    Returns:
        Fixture whose ground truth contains the ties described above.

    Raises:
        ValueError: If a size, noise level or correlation is invalid.

    Examples:
        >>> truth = tied_selection(2).truth()
        >>> truth.regions.duplicates, truth.pareto.tolist()
        ([(0, 3)], [True, True, True, True, False])
        >>> truth.regions.probability_weak.round(6).tolist()
        [0.5, 0.5, 0.0, 0.5, 0.0]
    """
    k = n_objectives
    if k < 2:
        msg = "Selection needs at least two objectives"
        raise ValueError(msg)
    # integer losses keep the ties exact in floating point
    corners = float(k) * np.eye(k)
    means = np.vstack([corners, np.ones(k), corners[0], np.full(k, k + 1.0)])
    return _fixture(
        "tied_selection",
        means,
        noise_sd=noise_sd,
        objective_correlation=objective_correlation,
        alternative_correlation=alternative_correlation,
        specification={"n_objectives": k},
    )


def add_cheap_source(
    reference: SelectionFixture,
    *,
    bias: float | ArrayLike,
    seed: int = 0,
    source_correlation: float = 0.8,
    noise_ratio: float = 1.0,
    costs: tuple[float, float] = (1.0, 10.0),
) -> TwoSourceFixture:
    """Add a cheaper, biased source of scores to a selection problem.

    Only bias that differs between alternatives can change a decision. A number for
    ``bias`` therefore sets its largest difference between two alternatives on any
    objective, so a method that takes a bound on this difference has an exact one.

    Args:
        reference: The problem to be decided.
        bias: Largest difference in bias between alternatives, or the bias of each
            alternative and objective, shape ``(N, K)``. A number has no effect on a
            single alternative. For exact ties in the cheap source, use values whose
            sums with the reference means are not rounded, such as integers.
        seed: Seed of the random bias; unused if ``bias`` is an array.
        source_correlation: Noise correlation between both sources for the same
            alternative, objective and replicate, in ``[-1, 1]``.
        noise_ratio: Noise standard deviation of the cheap source divided by that of
            the reference.
        costs: Cost of one evaluation of the cheap and of the reference source.

    Returns:
        Fixture with the true means of both sources.

    Raises:
        ValueError: If the bias, correlation, noise ratio or a cost is invalid.

    Examples:
        >>> problem = gaussian_selection(6, 2, seed=0)
        >>> fixture = add_cheap_source(problem, bias=0.5)
        >>> float(np.ptp(fixture.bias, axis=0).max().round(12))
        0.5
        >>> truth = fixture.truth(epsilon=0.5)
        >>> round(truth.adequate_probability, 9), truth.worst_regret <= 0.5
        (1.0, True)
    """
    shape = reference.means.shape
    values = np.asarray(bias, dtype=float)
    seed = operator.index(seed)
    recorded: object = values.tolist()
    if values.ndim == 0:
        if not (np.isfinite(values) and values >= 0):
            msg = "A single bias must be finite and nonnegative"
            raise ValueError(msg)
        rng = np.random.default_rng(
            np.random.SeedSequence(seed, spawn_key=_BIAS_STREAM)
        )
        raw = rng.standard_normal(shape)
        width = float(np.ptp(raw, axis=0).max())
        values = raw * (float(values) / width) if width > 0 else np.zeros(shape)
    if values.shape != shape or not np.all(np.isfinite(values)):
        msg = f"bias must be a number or a finite array of shape {shape}"
        raise ValueError(msg)
    if not -1 <= source_correlation <= 1:
        msg = "source_correlation must lie in [-1, 1]"
        raise ValueError(msg)
    if not (np.isfinite(noise_ratio) and noise_ratio >= 0):
        msg = "noise_ratio must be finite and nonnegative"
        raise ValueError(msg)
    if len(costs) != 2 or not all(np.isfinite(c) and c > 0 for c in costs):
        msg = "costs must be two finite positive numbers"
        raise ValueError(msg)
    specification: dict[str, object] = {
        "bias": recorded,
        "seed": seed,
        "source_correlation": float(source_correlation),
        "noise_ratio": float(noise_ratio),
        "costs": (float(costs[0]), float(costs[1])),
    }
    return TwoSourceFixture(
        reference=reference,
        cheap=SelectionFixture(
            name=f"{reference.name}_cheap",
            observables=reference.observables,
            means=_read_only(reference.means + values),
            covariance=_read_only(noise_ratio**2 * reference.covariance),
            alternative_correlation=reference.alternative_correlation,
            specification={"reference": reference.specification, **specification},
        ),
        source_correlation=float(source_correlation),
        noise_ratio=float(noise_ratio),
        costs={"cheap": float(costs[0]), "reference": float(costs[1])},
        specification=specification,
    )


def trajectory_level(
    times: ArrayLike, features: ArrayLike, *, decay_rate: float
) -> NDArray[np.float64]:
    """Evaluate the noise-free trajectory used by :func:`paired_schedules`.

    The level is 0 until onset, rises linearly at the growth rate to the peak
    level, then declines linearly at the decay rate until it returns to 0.

    Args:
        times: Evaluation times, shape ``(T,)``.
        features: Onset, growth rate and peak level, shape ``(3,)`` or ``(R, 3)``.
            The growth rate must be positive and the peak level nonnegative.
        decay_rate: Positive rate of decline after the peak.

    Returns:
        Levels, shape ``(T,)`` or ``(R, T)``.

    Raises:
        ValueError: If a rate is not positive or a peak level is negative.

    Examples:
        >>> trajectory_level([0, 2, 4, 6, 9], [1, 2, 6], decay_rate=1.5).tolist()
        [0.0, 2.0, 6.0, 3.0, 0.0]
    """
    t = np.asarray(times, dtype=float)
    onset, growth, peak = np.moveaxis(np.asarray(features, dtype=float), -1, 0)[
        ..., None
    ]
    if not (decay_rate > 0 and np.all(growth > 0) and np.all(peak >= 0)):
        msg = "Growth and decay rates must be positive and peak levels nonnegative"
        raise ValueError(msg)
    rise = growth * (t - onset)
    fall = peak - decay_rate * (t - onset - peak / growth)
    return np.asarray(np.maximum(np.minimum(rise, fall), 0.0), dtype=np.float64)


def paired_schedules(
    schedules: Mapping[str, ArrayLike],
    *,
    n_trajectories: int,
    seed: int,
    noise_sd: float = 0.5,
    decay_rate: float = 0.7,
    medians: tuple[float, float, float] = (5.0, 1.5, 6.0),
    log_sds: tuple[float, float, float] = (0.2, 0.15, 0.1),
) -> ScheduleFixture:
    """Simulate trajectories once and observe them under every schedule.

    Use it to compare sampling schedules, or estimators of trajectory features,
    against known truth with common random numbers. Onset, growth rate and peak
    level are independent and lognormal. Each trajectory has one noise value per
    distinct sampling time, so schedules that share a time share the observation.

    Args:
        schedules: Sampling times by schedule name; finite and strictly
            increasing.
        n_trajectories: Number of simulated trajectories.
        seed: Seed for features and noise. Features do not depend on the
            schedules.
        noise_sd: Standard deviation of the additive Gaussian noise.
        decay_rate: Positive rate of decline after the peak.
        medians: Medians of onset, growth rate and peak level.
        log_sds: Standard deviations of their logarithms.

    Returns:
        True features and the observations and sample counts of each schedule.

    Raises:
        ValueError: If a schedule, size, scale or rate is invalid.

    Notes:
        Observations are not censored at 0, so noise can make them negative.
        Adding or removing a schedule changes the noise, because it changes the
        set of distinct times.

    Examples:
        >>> fixture = paired_schedules(
        ...     {"sparse": [2, 6, 10], "dense": [2, 4, 6, 8, 10]},
        ...     n_trajectories=3,
        ...     seed=0,
        ... )
        >>> fixture.costs
        {'sparse': 3, 'dense': 5}
        >>> sparse, dense = (
        ...     fixture.observations["sparse"],
        ...     fixture.observations["dense"],
        ... )
        >>> bool((sparse == dense[:, [0, 2, 4]]).all())
        True
    """
    times = {name: _read_only(np.asarray(t, float)) for name, t in schedules.items()}
    if not times or any(
        t.ndim != 1
        or not len(t)
        or not np.all(np.isfinite(t))
        or np.any(np.diff(t) <= 0)
        for t in times.values()
    ):
        msg = "Each schedule needs finite, strictly increasing sampling times"
        raise ValueError(msg)
    centre, spread = np.asarray(medians, float), np.asarray(log_sds, float)
    size = len(_FEATURE_NAMES)
    scales = np.array([noise_sd, *spread.ravel()])
    rates = np.array([decay_rate, *centre.ravel()])
    if (
        n_trajectories < 1
        or not centre.shape == spread.shape == (size,)
        or not np.all(np.isfinite(scales) & (scales >= 0))
        or not np.all(np.isfinite(rates) & (rates > 0))
    ):
        msg = "Trajectory counts, medians, spreads, noise or decay rate are invalid"
        raise ValueError(msg)
    seed = operator.index(seed)
    rng = np.random.default_rng(seed)
    features = centre * np.exp(spread * rng.standard_normal((n_trajectories, size)))
    union = np.unique(np.concatenate(list(times.values())))
    observed = trajectory_level(union, features, decay_rate=decay_rate)
    observed += noise_sd * rng.standard_normal(observed.shape)
    return ScheduleFixture(
        feature_names=_FEATURE_NAMES,
        features=_read_only(features),
        schedules=times,
        observations={
            name: _read_only(observed[:, np.searchsorted(union, t)])
            for name, t in times.items()
        },
        costs={name: len(t) for name, t in times.items()},
        decay_rate=float(decay_rate),
        noise_sd=float(noise_sd),
        medians=tuple(centre.tolist()),
        log_sds=tuple(spread.tolist()),
        seed=seed,
    )
