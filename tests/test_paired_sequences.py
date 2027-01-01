"""Tests for paired comparisons that may be monitored (#276)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from trade_study import confidence_sequence, paired_contrast, paired_difference
from trade_study.paired import paired_rank
from trade_study.protocols import ResultsTable
from trade_study.sequences import _weighted_interval  # ruff: ignore[import-private-name]

NAMES = ("loss", "cost", "time")


def _table(*designs: np.ndarray) -> ResultsTable:
    """Make a table from one array of scores (replicates by observables) per design.

    Returns:
        Per-replicate results.
    """
    reps = range(len(designs[0]))
    return ResultsTable(
        configs=[{"design": point} for point in range(len(designs)) for _ in reps],
        scores=np.vstack(designs),
        observable_names=list(NAMES[: designs[0].shape[1]]),
        metadata=[
            {"rep": rep, "design_point": point}
            for point in range(len(designs))
            for rep in reps
        ],
    )


def _normal(seed: int, n: int = 40, k: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Draw correlated scores of two designs with shared noise.

    Returns:
        Scores of both designs.
    """
    rng = np.random.default_rng(seed)
    shared = rng.normal(size=(n, 1)) + 0.5 * rng.normal(size=(n, k))
    return shared + rng.normal(size=(n, k)), shared + 0.3


@pytest.mark.parametrize("method", ["betting", "stitched", "gaussian"])
def test_difference_uses_the_sequence_of_differences(method: str) -> None:
    """The range of a difference is twice the range of the scores."""
    rng = np.random.default_rng(4)
    a, b = rng.random((2, 60, 1))
    options: dict[str, Any] = {} if method == "gaussian" else {"bounds": (0, 1)}
    result = paired_difference(_table(a, b), 0, 1, "loss", method=method, **options)
    expected = confidence_sequence(
        (a - b)[:, 0],
        method=method,  # type: ignore[arg-type]
        **({"bounds": (-1, 1)} if options else {}),
    )
    assert (result.lower, result.upper) == (expected.lower[-1], expected.upper[-1])
    assert result.method == method
    ranked = paired_rank(_table(a, b), "loss", 1, method=method, **options)
    assert ranked == [result]


def _in_ellipsoid(values: np.ndarray, mean: np.ndarray, error: float) -> bool:
    """Compute the Bayes factor of the multivariate test from determinants.

    Returns:
        Whether ``mean`` is not excluded.
    """
    shifted = values - mean
    n, k = shifted.shape
    row = np.eye(n) + np.ones((n, n))
    log_factor = 0.5 * n * (
        np.linalg.slogdet(shifted.T @ shifted)[1]
        - np.linalg.slogdet(shifted.T @ np.linalg.inv(row) @ shifted)[1]
    ) - 0.5 * k * np.log(n + 1)
    return bool(log_factor < np.log(1 / error))


@pytest.mark.parametrize("n", [6, 40])
def test_ellipsoid_agrees_with_its_definition(n: int) -> None:
    """A mean is excluded by some weighting if its Bayes factor was large."""
    a, b = _normal(1, n)
    result = paired_contrast(_table(a, b), 0, 1, confidence=0.9)
    differences = a - b
    rng = np.random.default_rng(2)
    directions = rng.normal(size=(4000, 3))
    bounds = np.array([result.weighted(w) for w in directions[:300]])
    for _ in range(40):
        mean = differences.mean(axis=0) + rng.normal(size=3) * 1.5 / np.sqrt(n)
        inside = all(
            _in_ellipsoid(differences[:count], mean, 0.1) for count in range(5, n + 1)
        )
        projected = directions[:300] @ mean
        if inside:
            assert np.all((bounds[:, 0] <= projected) & (projected <= bounds[:, 1]))
    # The last ellipsoid alone is exact: its best direction touches the mean.
    scatter = np.cov(differences.T) * (n - 1)
    far = differences.mean(axis=0) + np.array([3.0, -2.0, 4.0])
    assert not _in_ellipsoid(differences, far, 0.1)
    best = np.linalg.solve(scatter, far - differences.mean(axis=0))
    lower, upper = result.weighted(best)
    assert not lower <= best @ far <= upper


def test_ellipsoid_for_one_observable_is_the_gaussian_method() -> None:
    """Both are the mixture t-test."""
    a, b = _normal(3, k=1)
    table = _table(a, b)
    ellipsoid = paired_contrast(table, 0, 1)
    gaussian = paired_contrast(table, 0, 1, method="gaussian")
    np.testing.assert_allclose(ellipsoid.lower, gaussian.lower)
    np.testing.assert_allclose(ellipsoid.upper, gaussian.upper)


@pytest.mark.parametrize("paired", [True, False])
@pytest.mark.parametrize("method", ["ellipsoid", "gaussian", "betting"])
def test_error_over_all_weightings_and_looks(method: Any, *, paired: bool) -> None:
    """The last bounds are the intersection over all looks, so they show every miss."""
    rng = np.random.default_rng(5)
    weightings = np.vstack([np.eye(2), rng.dirichlet([1, 1], size=3), [1, -1]])
    runs, misses = 150, 0
    bounds = {"loss": (0, 1), "cost": (0, 1)} if method == "betting" else None
    for _ in range(runs):
        noise = rng.random((3, 50, 2)) if bounds else rng.normal(size=(3, 50, 2))
        b = (noise[0] + noise[2]) / 2
        a = (noise[1] + (noise[2] if paired else noise[2][::-1])) / 2
        contrast = paired_contrast(
            _table(a, b), 0, 1, method=method, bounds=bounds, confidence=0.7
        )
        intervals = np.array([contrast.weighted(weights) for weights in weightings])
        misses += bool(np.any((intervals[:, 0] > 0) | (intervals[:, 1] < 0)))
    # Two standard errors above the nominal error.
    assert misses / runs <= 0.3 + 2 * np.sqrt(0.21 / runs)


def test_rarely_changing_observable_gives_no_false_certainty() -> None:
    """Weightings close to a constant one had a very narrow interval for ever."""
    loss = np.random.default_rng(0).normal(size=60)
    cost = np.concatenate([np.zeros(20), np.tile([1.0, 0.0, 0.0, 0.0], 10)])
    a = np.column_stack([loss, cost])
    contrast = paired_contrast(_table(a, np.zeros_like(a)), 0, 1)
    exact, near = contrast.weighted([0, 1]), contrast.weighted([0.001, 1])
    np.testing.assert_allclose(near, exact, atol=0.01)
    start = paired_contrast(_table(a[:20], np.zeros((20, 2))), 0, 1)
    assert start.weighted([0, 1]) == (-np.inf, np.inf)
    assert start.weighted([0.001, 1]) == (-np.inf, np.inf)
    assert np.all(np.isfinite(start.weighted([1, 0])))


def test_constant_difference_with_rounding() -> None:
    """Rounding is not a variance, and both normal methods agree on it."""
    b = np.random.default_rng(1).random((40, 1))
    table = _table(b + 0.1, b)
    single = paired_difference(table, 0, 1, "loss", method="gaussian")
    joint = paired_contrast(table, 0, 1)
    assert (single.lower, single.upper) == (-np.inf, np.inf)
    assert joint.weighted([1]) == (-np.inf, np.inf)


@pytest.mark.parametrize("scale", [1e-170, 1e170])
def test_scale_of_the_weights(scale: float) -> None:
    """Very small and very large weights do not overflow."""
    contrast = paired_contrast(_table(*_normal(13)), 0, 1)
    scaled = np.array(contrast.weighted([scale, scale, 0])) / scale
    np.testing.assert_allclose(scaled, contrast.weighted([1, 1, 0]))


def test_many_observables() -> None:
    """The limit of the Bayes factor is a large power."""
    a = np.random.default_rng(2).normal(size=(400, 120))
    interval = _weighted_interval(a, np.eye(120)[0], 0.05, first=1)
    assert interval[0] < 0 < interval[1]


def test_weights_by_name_or_order() -> None:
    """A box adds the end of each interval that the sign of its weight selects."""
    result = paired_contrast(_table(*_normal(6)), 0, 1, method="gaussian")
    lower, upper = result.weighted({"time": -2.0, "loss": 1.0, "cost": 0.0})
    assert lower == pytest.approx(result.lower[0] - 2 * result.upper[2])
    assert upper == pytest.approx(result.upper[0] - 2 * result.lower[2])
    assert result.weighted([1, 0, -2]) == (lower, upper)
    assert result.weighted([0, 0, 0]) == (0.0, 0.0)
    for name, bound in zip(NAMES, result.lower, strict=True):
        unit = {other: float(other == name) for other in NAMES}
        assert result.weighted(unit)[0] == bound


def test_ellipsoid_is_narrow_for_sums_and_wide_for_single_observables() -> None:
    """The choice of the method depends on the question."""
    rng = np.random.default_rng(7)
    table = _table(rng.normal(size=(200, 3)), np.zeros((200, 3)))
    box = paired_contrast(table, 0, 1, method="gaussian")
    ellipsoid = paired_contrast(table, 0, 1)
    assert np.all(ellipsoid.upper - ellipsoid.lower > box.upper - box.lower)
    assert np.ptp(ellipsoid.weighted([1, 1, 1])) < np.ptp(box.weighted([1, 1, 1]))


def test_dependent_observables_do_not_give_false_certainty() -> None:
    """Rounding of equal sums is not a small variance."""
    rng = np.random.default_rng(8)
    first = rng.normal(size=(30, 1)) * 0.1
    a = np.hstack([first, 3 * first])
    result = paired_contrast(_table(a, np.zeros((30, 2))), 0, 1)
    assert result.weighted([3, -1]) == (-np.inf, np.inf)
    assert np.all(np.isfinite([result.lower, result.upper]))


def test_missing_values_are_dropped_for_all_observables() -> None:
    """Every observable then uses the same replicates."""
    a, b = _normal(9)
    a[3, 1] = np.nan
    result = paired_contrast(_table(a, b), 0, 1)
    assert result.n_pairs == 39
    kept = np.arange(40) != 3
    other = paired_contrast(_table(a[kept], b[kept]), 0, 1)
    np.testing.assert_array_equal(result.lower, other.lower)
    chosen = paired_contrast(_table(a, b), 0, 1, ["time", "loss"])
    assert (chosen.n_pairs, chosen.observables) == (40, ("time", "loss"))


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"method": "t"}, "method must be one of"),
        ({"bounds": {"loss": (0, 1)}}, "bounds must be a mapping"),
        ({"bounds": (0, 1)}, "bounds must be a mapping"),
        (
            {"method": "betting", "bounds": {"loss": (1, 0), "cost": (0, 1)}},
            "bounds must be finite pairs",
        ),
        ({"observables": "loss"}, "list of different names"),
        ({"bounds": {"loss": (-9, 9), "cost": (-9, 9)}}, "has no bounds"),
        ({"method": "betting"}, "needs finite bounds"),
        (
            {"method": "betting", "bounds": {"loss": (0, 1), "cost": (0, 1)}},
            "scores must be within the bounds",
        ),
        ({"observables": ["loss", "loss"]}, "different names"),
        ({"observables": []}, "different names"),
        ({"confidence": 1.0}, "confidence must be"),
    ],
)
def test_invalid_contrasts(options: dict[str, Any], message: str) -> None:
    """Arguments that do not fit together are refused."""
    table = _table(*_normal(10, k=2))
    with pytest.raises(ValueError, match=message):
        paired_contrast(table, 0, 1, **options)


@pytest.mark.parametrize(
    "weights", [{"loss": 1.0}, [1.0], [np.nan, 1.0], {"loss": 1.0, "other": 1.0}]
)
def test_invalid_weights(weights: Any) -> None:
    """A weight for each observable is needed."""
    result = paired_contrast(_table(*_normal(11, k=2)), 0, 1)
    with pytest.raises(ValueError, match="weights must"):
        result.weighted(weights)


def test_methods_for_a_fixed_number_of_replicates_have_no_bounds() -> None:
    """Bounds would be ignored."""
    table = _table(*_normal(12, k=1))
    with pytest.raises(ValueError, match="bootstrap method has no bounds"):
        paired_difference(table, 0, 1, "loss", bounds=(0, 1))


@pytest.mark.parametrize(
    ("method", "bounds", "message"),
    [
        ("betting", (1, 0), "finite pairs"),
        ("betting", 3, "finite pairs"),
        ("gaussian", (0, 1), "gaussian method has no bounds"),
    ],
)
def test_invalid_bounds_of_a_difference(method: str, bounds: Any, message: str) -> None:
    """The message names the problem of the bounds."""
    table = _table(*_normal(14, k=1))
    with pytest.raises(ValueError, match=message):
        paired_difference(table, 0, 1, "loss", method=method, bounds=bounds)
