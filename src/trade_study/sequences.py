"""Confidence sequences: intervals that hold at every sample size at once.

A fixed-sample interval is wrong too often if a study looks at it after every
replicate and stops when it likes the result. The intervals here may be looked at
after every replicate, with any stopping rule, and the study may be extended.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol, get_args

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray

__all__ = ["ConfidenceSequence", "confidence_sequence"]

SequenceMethod = Literal["betting", "stitched", "gaussian"]
_GRID = np.linspace(0.0, 1.0, 1001)
# Largest share of the capital that one bet can lose.
_MAX_LOSS = 0.5
# Relative differences below this can come from rounding.
_ROUNDING = 1e-12


@dataclass(frozen=True)
class ConfidenceSequence:
    """Intervals for one or more means after each replicate.

    Attributes:
        lower: Lower bounds, one row per replicate, with the shape of the values.
        upper: Upper bounds, with the same shape.
        confidence: Joint coverage over all rows and columns.
        method: Method of the bounds.
    """

    lower: NDArray[np.float64]
    upper: NDArray[np.float64]
    confidence: float
    method: SequenceMethod


def confidence_sequence(
    values: ArrayLike,
    *,
    method: SequenceMethod,
    bounds: ArrayLike | None = None,
    confidence: float = 0.95,
) -> ConfidenceSequence:
    """Compute intervals for a mean that hold at every sample size at once.

    Args:
        values: Independent replicates in the order in which they were made, with
            shape ``(n,)``, or ``(n, k)`` for ``k`` quantities. The mean must be the
            same in every replicate. The ``k`` quantities may depend on each other.
        method: ``"betting"`` (narrowest in most cases) or ``"stitched"`` for values
            with known bounds, or ``"gaussian"`` for normal values with an unknown
            variance and no bounds.
        bounds: Lowest and highest possible value, known before the data. One pair,
            or one pair for each column. Not for ``"gaussian"``.
        confidence: Probability that all intervals hold, over all sample sizes and
            columns. Each of ``k`` columns gets the error ``(1 - confidence) / k``.

    Returns:
        Bounds after each replicate. They never get wider, because each row is the
        intersection with the rows before it.

    Raises:
        ValueError: If a value is not finite or outside ``bounds``, or an argument is
            missing or invalid.

    Notes:
        ``"betting"`` is the hedged capital process of Waudby-Smith and Ramdas (2024,
        doi:10.1093/jrsssb/qkad009). It adapts to the variance. ``"stitched"`` is the
        boundary ``1.7 sqrt((log log(2n) + 0.72 log(10.4 / error)) / n)`` of Howard et
        al. (2021, doi:10.1214/20-AOS1991) for values with half the range as the
        sub-Gaussian scale. It uses only the range. ``"gaussian"`` inverts the
        mixture t-test with a standard normal prior on the effect size (Wang and
        Ramdas, 2025, doi:10.1080/07474946.2024.2428245). It has no bound for the
        first few replicates, and is not valid for values that are far from normal.
        It has no bound while all values are equal, so that the first few rounded
        values do not fix it.

    Examples:
        >>> import numpy as np
        >>> values = np.random.default_rng(0).beta(2, 6, size=200)
        >>> sequence = confidence_sequence(values, method="betting", bounds=(0, 1))
        >>> bool(sequence.lower[-1] < 0.25 < sequence.upper[-1])
        True
    """
    data = np.asarray(values, dtype=float)
    if data.ndim not in {1, 2} or not data.size:
        msg = "values must have the shape (n,) or (n, k) and not be empty"
        raise ValueError(msg)
    if not np.all(np.isfinite(data)):
        msg = "values must be finite"
        raise ValueError(msg)
    if not 0 < confidence < 1:
        msg = "confidence must be strictly between zero and one"
        raise ValueError(msg)
    table = data.reshape(len(data), -1)
    limits = _limits(table, method, bounds)
    error = (1.0 - confidence) / table.shape[1]
    intervals = np.empty((*table.shape, 2))
    for column in range(table.shape[1]):
        stream = _interval_stream(method, limits[column], error)
        for row, value in enumerate(table[:, column]):
            intervals[row, column] = stream.add(float(value))
    return ConfidenceSequence(
        intervals[:, :, 0].reshape(data.shape),
        intervals[:, :, 1].reshape(data.shape),
        confidence,
        method,
    )


def _limits(
    table: NDArray[np.float64], method: str, bounds: ArrayLike | None
) -> NDArray[np.float64]:
    """Return the bounds of each column.

    Raises:
        ValueError: If the method is unknown, or the bounds do not fit to it or to
            the values.
    """
    columns = table.shape[1]
    if method == "gaussian":
        if bounds is not None:
            msg = "the gaussian method has no bounds"
            raise ValueError(msg)
        return np.tile([-np.inf, np.inf], (columns, 1))
    if method not in get_args(SequenceMethod):
        msg = f"method must be one of {get_args(SequenceMethod)}, got {method!r}"
        raise ValueError(msg)
    limits = np.asarray(bounds if bounds is not None else np.nan, dtype=float)
    if limits.shape not in {(2,), (columns, 2)} or not np.all(np.isfinite(limits)):
        msg = f"the {method} method needs finite bounds (lowest, highest)"
        raise ValueError(msg)
    limits = np.broadcast_to(limits, (columns, 2))
    if np.any(limits[:, 0] > limits[:, 1]):
        msg = "the lowest possible value is above the highest"
        raise ValueError(msg)
    with np.errstate(over="ignore"):
        if not np.all(np.isfinite(limits[:, 1] - limits[:, 0])):
            msg = "the range between the bounds is too large"
            raise ValueError(msg)
    if np.any(table < limits[:, 0]) or np.any(table > limits[:, 1]):
        msg = "values must be within the bounds"
        raise ValueError(msg)
    return limits


class _IntervalStream(Protocol):
    """Interval for one mean that is updated with each replicate."""

    def add(self, value: float) -> tuple[float, float]:
        """Take one more replicate and return the interval."""
        ...


def _interval_stream(
    method: SequenceMethod, bounds: ArrayLike, error: float
) -> _IntervalStream:
    """Start the interval for one mean before its first replicate.

    Returns:
        An object that takes one value at a time.
    """
    if method == "gaussian":
        return _Gaussian(error)
    lowest, highest = (float(limit) for limit in np.asarray(bounds, dtype=float))
    kind = _Betting if method == "betting" else _Stitched
    return _Scaled(kind(error), lowest, highest)


class _Nested:
    """Keep the intersection of the intervals so far."""

    def __init__(self, lower: float, upper: float) -> None:
        self._interval = (lower, upper)

    def _narrow(self, lower: float, upper: float) -> tuple[float, float]:
        lower = max(lower, self._interval[0])
        upper = min(upper, self._interval[1])
        # An empty intersection shows that an earlier interval missed the mean, which
        # the error allows. There is no better interval than the last one.
        if lower <= upper:
            self._interval = (lower, upper)
        return self._interval


class _Scaled:
    """Apply a method for values from zero to one to other bounds."""

    def __init__(self, unit: _IntervalStream, lowest: float, highest: float) -> None:
        self._unit, self._lowest, self._highest = unit, lowest, highest

    def add(self, value: float) -> tuple[float, float]:
        lowest, highest = self._lowest, self._highest
        width = highest - lowest
        if not width:
            return lowest, lowest
        lower, upper = self._unit.add(min(max((value - lowest) / width, 0.0), 1.0))
        # A mean can be exactly at a bound, so rounding must not exclude it.
        return (
            max(lowest + lower * width, lowest) if lower > 0 else lowest,
            min(lowest + upper * width, highest) if upper < 1 else highest,
        )


class _Stitched(_Nested):
    def __init__(self, error: float) -> None:
        super().__init__(0.0, 1.0)
        self._level = 0.72 * np.log(10.4 / error)
        self._count, self._sum = 0, 0.0

    def add(self, value: float) -> tuple[float, float]:
        self._count += 1
        self._sum += value
        n = self._count
        # The factor one half is the sub-Gaussian scale of values from zero to one.
        iterated = np.log(np.log(2.0 * n))
        radius = 0.5 * 1.7 * np.sqrt((iterated + self._level) / n)
        mean = self._sum / n
        return self._narrow(float(mean - radius), float(mean + radius))


class _Betting(_Nested):
    """Capital of bets against each possible mean on a grid.

    A bet that the mean is above ``m`` has a capital that does not grow on average if
    the mean is ``m``, so it rarely exceeds ``2 / error``. It falls with ``m``. All
    means below the largest grid point with a large capital are therefore excluded, and
    the grid makes an interval only wider.
    """

    def __init__(self, error: float) -> None:
        super().__init__(0.0, 1.0)
        self._threshold = np.log(2.0 / error)
        self._above = np.zeros_like(_GRID)
        self._below = np.zeros_like(_GRID)
        self._count, self._sum, self._squares = 0, 0.0, 0.0
        with np.errstate(divide="ignore"):
            self._cap_above = _MAX_LOSS / _GRID
            self._cap_below = _MAX_LOSS / (1.0 - _GRID)

    def add(self, value: float) -> tuple[float, float]:
        # The bet must not depend on the value that it is about.
        n = self._count + 1
        variance = (0.25 + self._squares) / n
        bet = np.sqrt(2.0 * self._threshold / (variance * n * np.log1p(n)))
        gain = value - _GRID
        self._above += np.log1p(np.minimum(bet, self._cap_above) * gain)
        self._below += np.log1p(-np.minimum(bet, self._cap_below) * gain)
        self._count = n
        self._sum += value
        self._squares += (value - (0.5 + self._sum) / (n + 1)) ** 2
        excluded = np.flatnonzero(self._above >= self._threshold)
        lower = float(_GRID[excluded[-1]]) if len(excluded) else 0.0
        excluded = np.flatnonzero(self._below >= self._threshold)
        upper = float(_GRID[excluded[0]]) if len(excluded) else 1.0
        return self._narrow(lower, upper)


def _gaussian_limit(n: int, dimension: int, error: float) -> float:
    """Find the largest ``u`` in :class:`_Gaussian` with a factor below ``1/error``.

    Returns:
        The limit, infinite if the sample size is too small for any.
    """
    growth = np.log(n + 1)
    log_limit = (dimension * growth - 2.0 * np.log(error)) / n
    if log_limit >= growth:
        return np.inf
    limit = np.exp(log_limit)
    return float((limit - 1.0) / (1.0 - limit / (n + 1)))


class _Gaussian(_Nested):
    """Mixture t-test, or one projection of the mixture Hotelling test.

    The multivariate test has a normal prior on the mean with the covariance of the
    data. Its Bayes factor is ``(n+1)^(-k/2) ((1+u)/(1+u/(n+1)))^(n/2)`` for ``k``
    quantities, where ``u`` is ``n`` times the squared distance of the mean in units of
    the scatter matrix. The means with a small factor are an ellipsoid. Its projection
    on any weighting of the quantities needs only the weighted values and ``k``.
    """

    def __init__(self, error: float, *, dimension: int = 1, first: int = 1) -> None:
        super().__init__(-np.inf, np.inf)
        self._error, self._dimension, self._first = error, dimension, first
        self._count, self._mean, self._squares, self._size = 0, 0.0, 0.0, 0.0

    def add(self, value: float, size: float = 0.0) -> tuple[float, float]:
        """Take one more value, which may be a sum of terms of the given size.

        Returns:
            The interval.
        """
        self._count += 1
        n = self._count
        step = value - self._mean
        self._mean += step / n
        self._squares += step * (value - self._mean)
        self._size = max(self._size, size, abs(value))
        # Equal values, such as rounded ones, say nothing about the variance.
        if n < self._first or np.sqrt(self._squares) <= _ROUNDING * self._size:
            return self._interval
        u = _gaussian_limit(n, self._dimension, self._error)
        if not np.isfinite(u):
            return self._interval
        radius = np.sqrt(u * self._squares / n)
        return self._narrow(float(self._mean - radius), float(self._mean + radius))


def _varied(values: NDArray[np.float64]) -> NDArray[np.bool_]:
    """Find the columns whose values differ by more than rounding.

    Returns:
        One flag for each column.
    """
    deviations = np.abs(values - values[0]).max(axis=0)
    varied: NDArray[np.bool_] = deviations > _ROUNDING * np.abs(values).max(axis=0)
    return varied


def _first_informative(values: NDArray[np.float64]) -> int:
    """Find the first row at which no more weightings of the columns are constant.

    Before it, a weighting is constant that varies later. Weightings close to it would
    have very narrow intervals, although nothing is known about them.

    Returns:
        The number of rows at which the rank of the centered values is the final one.
    """
    scaled = (values - values[0])[:, _varied(values)]
    scaled /= np.abs(scaled).max(axis=0)

    def rank(rows: int) -> int:
        part = scaled[:rows] - scaled[:rows].mean(axis=0)
        singular = np.linalg.svd(part, compute_uv=False)
        return int(np.sum(singular > 1e-9 * singular.max(initial=0.0)))

    low, high = 1, len(values)
    final = rank(high)
    while low < high:
        middle = (low + high) // 2
        if rank(middle) < final:
            low = middle + 1
        else:
            high = middle
    return high


def _weighted_interval(
    values: NDArray[np.float64],
    weights: NDArray[np.float64],
    error: float,
    *,
    first: int,
) -> tuple[float, float]:
    """Project the ellipsoid for the means of normal columns on one weighting.

    The bounds hold for all weightings and sample sizes at once. Rows before ``first``
    give no bound of their own, which cannot add an error.

    Returns:
        Bounds of the weighted sum of the means after the last row.
    """
    scale = float(np.abs(weights).max())
    unit = weights / scale
    stream = _Gaussian(error, dimension=values.shape[1], first=first)
    lower, upper = -np.inf, np.inf
    sizes = np.abs(values) @ np.abs(unit)
    for value, size in zip(values @ unit, sizes, strict=True):
        lower, upper = stream.add(float(value), float(size))
    return lower * scale, upper * scale


def _largest_weighted(
    values: NDArray[np.float64],
    vertices: NDArray[np.float64],
    error: float,
    *,
    first: int,
) -> tuple[float, int]:
    """Bound the weighted sum of the means for all weightings in a polytope.

    At each sample size the bound of the ellipsoid is convex in the weights, so it is
    largest at a vertex. The smallest of these maxima holds for the whole polytope.
    The intersection of the intervals over the sample sizes is not convex, and its
    values at the vertices would not be enough.

    Returns:
        The bound, and the vertex that attains it.
    """
    n, dimension = values.shape
    used = np.any(vertices != 0, axis=0)
    if not np.all(_varied(values)[used]):
        return np.inf, 0
    sums = values @ vertices.T
    rounding = _ROUNDING * np.maximum.accumulate(np.abs(values) @ np.abs(vertices.T))
    shifted = sums - sums[0]
    counts = np.arange(1, n + 1)[:, None]
    means = np.cumsum(shifted, axis=0) / counts
    squares = np.maximum(np.cumsum(shifted**2, axis=0) - counts * means**2, 0.0)
    limits = np.array([
        _gaussian_limit(count, dimension, error) if count >= first else np.inf
        for count in range(1, n + 1)
    ])[:, None]
    known = np.isfinite(limits) & (np.sqrt(squares) > rounding)
    radii = np.sqrt(np.where(known, limits, 0.0) * squares / counts)
    upper = np.where(known, sums[0] + means + radii, np.inf)
    row = int(upper.max(axis=1).argmin())
    return float(upper[row].max()), int(upper[row].argmax())
