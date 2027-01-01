"""Paired comparisons between designs under common random numbers.

When a simulator derives each dataset from the replicate index alone, every
design sees the same datasets, so differences between designs are best
estimated replicate by replicate. These helpers match rows of a
``ResultsTable`` by ``metadata["rep"]`` (as written by ``run_grid`` with
``n_reps > 1``) and summarize the per-replicate differences.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, cast, get_args

import numpy as np

from .sequences import (
    SequenceMethod,
    _first_informative,
    _largest_weighted,
    _varied,
    _weighted_interval,
    confidence_sequence,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import ArrayLike, NDArray

    from .protocols import ResultsTable

Design = Mapping[str, Any] | int
METHODS = ("bootstrap", "t", *get_args(SequenceMethod))
_ContrastMethod = Literal["ellipsoid", "betting", "stitched", "gaussian"]


@dataclass(frozen=True)
class PairedDifference:
    """Mean per-replicate difference ``a - b`` with a confidence interval.

    Attributes:
        design_a: Config of the first design.
        design_b: Config of the second design.
        observable: Observable compared.
        mean: Mean of the per-replicate differences.
        lower: Lower confidence bound.
        upper: Upper confidence bound.
        n_pairs: Replicates with a finite value for both designs.
        confidence: Confidence level of the interval.
        method: ``"bootstrap"`` (percentile), ``"t"`` (paired t), or a method of
            :func:`~trade_study.confidence_sequence`.
    """

    design_a: dict[str, Any]
    design_b: dict[str, Any]
    observable: str
    mean: float
    lower: float
    upper: float
    n_pairs: int
    confidence: float
    method: str


def paired_difference(  # ruff: ignore[too-many-arguments]
    results: ResultsTable,
    design_a: Design,
    design_b: Design,
    observable: str,
    *,
    method: str = "bootstrap",
    bounds: ArrayLike | None = None,
    confidence: float = 0.95,
    n_boot: int = 2000,
    seed: int = 0,
) -> PairedDifference:
    """Estimate the mean difference ``a - b`` over shared replicates.

    Args:
        results: Per-replicate results; every row needs ``metadata["rep"]``.
        design_a: First design, as a config subset that identifies one design
            point or as its ``metadata["design_point"]`` index.
        design_b: Second design, specified the same way.
        observable: Name of the observable to compare.
        method: ``"bootstrap"`` for a percentile bootstrap over replicates,
            or ``"t"`` for a paired t interval (requires scipy). Both hold for a
            number of replicates that was fixed before the study. ``"betting"``,
            ``"stitched"`` and ``"gaussian"`` hold at every number of replicates at
            once, so the study may be monitored and extended. See
            :func:`~trade_study.confidence_sequence`. Replicates are used in the
            order of ``rep``, so new ones need higher numbers.
        bounds: Lowest and highest possible score of a design, for ``"betting"`` and
            ``"stitched"`` only.
        confidence: Two-sided confidence level.
        n_boot: Bootstrap resamples.
        seed: Bootstrap seed.

    Returns:
        The paired difference and its interval. Replicates where either
        design's value is non-finite are dropped and not counted in
        ``n_pairs``.

    Raises:
        ValueError: If the designs' replicate sets differ, a design repeats a
            replicate, fewer than two finite pairs remain, ``method`` is
            unknown, or ``bounds`` do not fit to the method or the scores.
    """
    if method not in METHODS:
        msg = f"method must be one of {METHODS}, got {method!r}"
        raise ValueError(msg)
    config_a, config_b, scores_a, scores_b = _pairs(
        results, design_a, design_b, [observable]
    )
    diff = (scores_a - scores_b)[:, 0]
    if method in get_args(SequenceMethod):
        lower, upper = _sequence_intervals(
            scores_a, scores_b, cast("SequenceMethod", method), bounds, confidence
        )[0]
    elif bounds is not None:
        msg = f"the {method} method has no bounds"
        raise ValueError(msg)
    elif method == "bootstrap":
        lower, upper = _bootstrap_interval(diff, confidence, n_boot, seed)
    else:
        lower, upper = _t_interval(diff, confidence)
    return PairedDifference(
        design_a=config_a,
        design_b=config_b,
        observable=observable,
        mean=float(diff.mean()),
        lower=lower,
        upper=upper,
        n_pairs=len(diff),
        confidence=confidence,
        method=method,
    )


@dataclass(frozen=True, eq=False)
class PairedContrast:
    """Mean differences ``a - b`` of several observables with a joint region.

    The region holds at every number of replicates at once.

    Attributes:
        design_a: Config of the first design.
        design_b: Config of the second design.
        observables: Observables compared.
        mean: Mean difference of each observable.
        lower: Lower bound for each observable.
        upper: Upper bound for each observable.
        n_pairs: Replicates with finite values of all observables for both designs.
        confidence: Joint confidence of all bounds, including those of ``weighted``.
        method: Method of the region.
    """

    design_a: dict[str, Any]
    design_b: dict[str, Any]
    observables: tuple[str, ...]
    mean: NDArray[np.float64]
    lower: NDArray[np.float64]
    upper: NDArray[np.float64]
    n_pairs: int
    confidence: float
    method: _ContrastMethod
    _differences: NDArray[np.float64] = field(repr=False)
    _first: int = field(repr=False)

    def weighted(
        self, weights: Mapping[str, float] | Sequence[float] | NDArray[np.float64]
    ) -> tuple[float, float]:
        """Bound the weighted sum of the mean differences.

        The bounds of all weightings hold at once, so the weights may be chosen after
        looking at the results.

        Args:
            weights: One weight for each observable, by name or in order. Weights may
                be negative, for example for an observable to be maximized.

        Returns:
            Lower and upper bound.

        Raises:
            ValueError: If a weight is missing, unknown or not finite.
        """
        if isinstance(weights, Mapping):
            if weights.keys() != set(self.observables):
                msg = f"weights must have the keys {self.observables}"
                raise ValueError(msg)
            weights = [weights[name] for name in self.observables]
        vector = np.asarray(weights, dtype=float)
        if vector.shape != (len(self.observables),) or not np.all(np.isfinite(vector)):
            msg = f"weights must be {len(self.observables)} finite numbers"
            raise ValueError(msg)
        used = vector != 0
        if not used.any():
            return 0.0, 0.0
        if self.method == "ellipsoid":
            # Nothing is known about an observable that has not varied yet.
            if not np.all(_varied(self._differences)[used]):
                return -np.inf, np.inf
            return _weighted_interval(
                self._differences, vector, 1.0 - self.confidence, first=self._first
            )
        # An unused observable may have infinite bounds.
        ends = np.stack([self.lower, self.upper])[:, used] * vector[used]
        return float(ends.min(axis=0).sum()), float(ends.max(axis=0).sum())

    def _largest(self, vertices: NDArray[np.float64]) -> tuple[float, int]:
        """Bound the weighted sum over a polytope of weights with the ellipsoid.

        Returns:
            The upper bound, and the vertex that attains it.
        """
        return _largest_weighted(
            self._differences, vertices, 1.0 - self.confidence, first=self._first
        )


def paired_contrast(
    results: ResultsTable,
    design_a: Design,
    design_b: Design,
    observables: Sequence[str] | None = None,
    *,
    method: _ContrastMethod = "ellipsoid",
    bounds: Mapping[str, tuple[float, float]] | None = None,
    confidence: float = 0.95,
) -> PairedContrast:
    """Compare two designs on several observables at once, at any time.

    The result bounds the mean difference ``a - b`` of every observable and of every
    weighted sum of them, at every number of replicates at once. A study may therefore
    be monitored and extended, and the weights may depend on the results. Replicates are
    used in the order of ``rep``, so new ones need higher numbers.

    Args:
        results: Per-replicate results; every row needs ``metadata["rep"]``.
        design_a: First design, as a config subset or design-point index.
        design_b: Second design, specified the same way.
        observables: Observables to compare. Default: all.
        method: ``"ellipsoid"`` for normal differences with an unknown covariance, or
            one interval for each observable with the error divided among them:
            ``"betting"`` or ``"stitched"`` for bounded scores, ``"gaussian"`` for
            normal differences.
        bounds: Lowest and highest possible score of each observable, for
            ``"betting"`` and ``"stitched"`` only.
        confidence: Joint confidence.

    Returns:
        The mean differences and their region. Replicates with a non-finite value are
        dropped for all observables. An observable with a constant difference has
        infinite bounds, because normal values are never constant.

    Raises:
        ValueError: If an argument is invalid, the designs' replicate sets differ, or
            fewer than two finite pairs remain.

    Notes:
        ``"ellipsoid"`` inverts a Bayes factor for the mean of multivariate normal
        values with a normal prior that has the covariance of the values. This
        factor does not depend on the covariance, and is the mixture t-test of
        ``"gaussian"`` for one observable.
    """
    names = tuple(results.observable_names if observables is None else observables)
    if isinstance(observables, str) or not names or len(set(names)) != len(names):
        msg = "observables must be a list of different names"
        raise ValueError(msg)
    if method not in get_args(_ContrastMethod):
        msg = f"method must be one of {get_args(_ContrastMethod)}, got {method!r}"
        raise ValueError(msg)
    if not 0 < confidence < 1:
        msg = "confidence must be strictly between zero and one"
        raise ValueError(msg)
    if bounds is not None and not (
        isinstance(bounds, Mapping) and bounds.keys() == set(names)
    ):
        msg = f"bounds must be a mapping with the keys {names}"
        raise ValueError(msg)
    config_a, config_b, scores_a, scores_b = _pairs(results, design_a, design_b, names)
    differences = scores_a - scores_b
    first = _first_informative(differences) if method == "ellipsoid" else 1
    if method == "ellipsoid":
        if bounds is not None:
            msg = "the ellipsoid method has no bounds"
            raise ValueError(msg)
        intervals = [
            _weighted_interval(differences, unit, 1.0 - confidence, first=first)
            for unit in np.eye(len(names))
        ]
    else:
        limits = None if bounds is None else [bounds[name] for name in names]
        intervals = _sequence_intervals(scores_a, scores_b, method, limits, confidence)
    lower, upper = np.array(intervals).T
    return PairedContrast(
        design_a=config_a,
        design_b=config_b,
        observables=names,
        mean=differences.mean(axis=0),
        lower=lower,
        upper=upper,
        n_pairs=len(differences),
        confidence=confidence,
        method=method,
        _differences=differences,
        _first=first,
    )


def paired_rank(  # ruff: ignore[too-many-arguments]
    results: ResultsTable,
    observable: str,
    reference: Design,
    *,
    maximize: bool = False,
    adjust: str | None = "bonferroni",
    method: str = "bootstrap",
    bounds: ArrayLike | None = None,
    confidence: float = 0.95,
    n_boot: int = 2000,
    seed: int = 0,
) -> list[PairedDifference]:
    """Compare every design with a reference design, best first.

    Each entry is the paired difference ``design - reference``. With
    ``adjust="bonferroni"`` each interval uses confidence
    ``1 - (1 - confidence) / m`` for ``m`` comparisons, so all intervals hold
    jointly at ``confidence``; with ``adjust=None`` they hold one at a time.

    Args:
        results: Per-replicate results; every row needs ``metadata["rep"]``.
        observable: Name of the observable to compare.
        reference: Reference design (config subset or design-point index).
        maximize: Whether larger values are better (sets the ordering).
        adjust: ``"bonferroni"`` or ``None``.
        method: Interval method, as in :func:`paired_difference`.
        bounds: Lowest and highest possible score, as in :func:`paired_difference`.
        confidence: Joint (adjusted) or per-comparison confidence level.
        n_boot: Bootstrap resamples.
        seed: Bootstrap seed.

    Returns:
        One paired difference per non-reference design, ordered from the
        most improved on the reference to the least.

    Raises:
        ValueError: If ``adjust`` is unknown.
    """
    if adjust not in {"bonferroni", None}:
        msg = f"adjust must be 'bonferroni' or None, got {adjust!r}"
        raise ValueError(msg)
    _rows, reference_config = _select(results, reference)
    others = [
        config
        for config in _design_configs(results)
        if _key(config) != _key(reference_config)
    ]
    level = confidence
    if adjust == "bonferroni" and others:
        level = 1 - (1 - confidence) / len(others)
    ranked = [
        paired_difference(
            results,
            config,
            reference_config,
            observable,
            method=method,
            bounds=bounds,
            confidence=level,
            n_boot=n_boot,
            seed=seed,
        )
        for config in others
    ]
    return sorted(ranked, key=lambda d: -d.mean if maximize else d.mean)


def _column(results: ResultsTable, observable: str) -> NDArray[np.floating[Any]]:
    if observable not in results.observable_names:
        msg = f"unknown observable {observable!r}"
        raise KeyError(msg)
    column: NDArray[np.floating[Any]] = results.scores[
        :, results.observable_names.index(observable)
    ]
    return column


def _key(config: Mapping[str, Any]) -> str:
    return json.dumps(dict(config), sort_keys=True, default=repr)


def _design_configs(results: ResultsTable) -> list[dict[str, Any]]:
    """Return each distinct design's config, in first-seen order.

    Returns:
        Distinct configs.
    """
    seen: dict[str, dict[str, Any]] = {}
    for config in results.configs:
        seen.setdefault(_key(config), dict(config))
    return list(seen.values())


def _select(results: ResultsTable, design: Design) -> tuple[list[int], dict[str, Any]]:
    """Return the rows of one design and its full config.

    Returns:
        Row indices and the design's config.

    Raises:
        ValueError: If the design matches no rows or more than one design.
    """
    if isinstance(design, int):
        rows = [
            i
            for i, meta in enumerate(results.metadata)
            if meta.get("design_point") == design
        ]
    else:
        rows = [
            i
            for i, config in enumerate(results.configs)
            if all(k in config and config[k] == v for k, v in design.items())
        ]
    if not rows:
        msg = f"no rows match design {design!r}"
        raise ValueError(msg)
    configs = {_key(results.configs[i]) for i in rows}
    if len(configs) > 1:
        msg = f"design {design!r} matches {len(configs)} distinct configs"
        raise ValueError(msg)
    return rows, dict(results.configs[rows[0]])


def _by_rep(
    results: ResultsTable, rows: list[int], config: dict[str, Any]
) -> dict[Any, int]:
    """Map each replicate index to its row.

    Returns:
        Replicate index to row index.

    Raises:
        ValueError: If a row lacks ``rep`` metadata or a replicate repeats.
    """
    by_rep: dict[Any, int] = {}
    for row in rows:
        meta = results.metadata[row] if results.metadata else {}
        if "rep" not in meta:
            msg = "every row needs metadata['rep'] to pair replicates"
            raise ValueError(msg)
        if meta["rep"] in by_rep:
            msg = f"design {config!r} repeats replicate {meta['rep']!r}"
            raise ValueError(msg)
        by_rep[meta["rep"]] = row
    return by_rep


def _pairs(
    results: ResultsTable, design_a: Design, design_b: Design, names: Sequence[str]
) -> tuple[dict[str, Any], dict[str, Any], NDArray[np.float64], NDArray[np.float64]]:
    """Match the scores of two designs by replicate.

    Returns:
        Both configs, and the scores of both designs with one row per replicate and
        one column per observable. Replicates with a non-finite score are left out.

    Raises:
        ValueError: If the replicate sets differ or fewer than two finite
            pairs remain.
    """
    rows_a, config_a = _select(results, design_a)
    rows_b, config_b = _select(results, design_b)
    columns = np.column_stack([_column(results, name) for name in names])
    by_rep_a = _by_rep(results, rows_a, config_a)
    by_rep_b = _by_rep(results, rows_b, config_b)
    if by_rep_a.keys() != by_rep_b.keys():
        only_a = sorted(by_rep_a.keys() - by_rep_b.keys())
        only_b = sorted(by_rep_b.keys() - by_rep_a.keys())
        msg = (
            f"designs have different replicates: only in a {only_a}, only in b {only_b}"
        )
        raise ValueError(msg)
    reps = sorted(by_rep_a)
    a = np.array([columns[by_rep_a[r]] for r in reps], dtype=float)
    b = np.array([columns[by_rep_b[r]] for r in reps], dtype=float)
    finite = np.all(np.isfinite(a) & np.isfinite(b), axis=1)
    if finite.sum() < 2:
        msg = f"need at least two finite replicate pairs, got {finite.sum()}"
        raise ValueError(msg)
    return config_a, config_b, a[finite], b[finite]


def _sequence_intervals(
    scores_a: NDArray[np.float64],
    scores_b: NDArray[np.float64],
    method: SequenceMethod,
    bounds: ArrayLike | None,
    confidence: float,
) -> list[tuple[float, float]]:
    """Return the last interval of each column of a confidence sequence.

    Raises:
        ValueError: If the bounds are invalid, or a score is outside them.
    """
    limits = None
    if bounds is not None:
        if method == "gaussian":
            msg = "the gaussian method has no bounds"
            raise ValueError(msg)
        pairs = np.asarray(bounds, dtype=float)
        if (
            pairs.shape not in {(2,), (scores_a.shape[1], 2)}
            or not np.all(np.isfinite(pairs))
            or np.any(pairs[..., 0] > pairs[..., 1])
        ):
            msg = "bounds must be finite pairs (lowest, highest)"
            raise ValueError(msg)
        low, high = pairs.T
        scores = np.stack([scores_a, scores_b])
        if np.any(scores < low) or np.any(scores > high):
            msg = "scores must be within the bounds"
            raise ValueError(msg)
        limits = np.stack([low - high, high - low], axis=-1)
    sequence = confidence_sequence(
        scores_a - scores_b, method=method, bounds=limits, confidence=confidence
    )
    return list(
        zip(sequence.lower[-1].tolist(), sequence.upper[-1].tolist(), strict=True)
    )


def _bootstrap_interval(
    diff: NDArray[np.floating[Any]], confidence: float, n_boot: int, seed: int
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[draws].mean(axis=1)
    tail = (1 - confidence) / 2
    lower, upper = np.quantile(means, [tail, 1 - tail])
    return float(lower), float(upper)


def _t_interval(
    diff: NDArray[np.floating[Any]], confidence: float
) -> tuple[float, float]:
    try:
        from scipy import stats  # type: ignore[import-untyped]
    except ImportError as exc:
        msg = "method='t' requires scipy; install trade-study[design]"
        raise ImportError(msg) from exc
    n = len(diff)
    half = float(stats.t.ppf(0.5 + confidence / 2, n - 1)) * diff.std(ddof=1)
    half /= np.sqrt(n)
    mean = float(diff.mean())
    return mean - half, mean + half
