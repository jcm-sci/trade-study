"""Planning calculations for rare events: rates, positives and precision.

Rare outcomes are estimated from few events, so precision depends on the
number of events or positives observed rather than on the number of people
enrolled or tested. These helpers plan follow-up and testing effort for
Poisson rates over person-time and binomial proportions with a small
probability.

All functions require SciPy (the ``stats`` extra).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Integral, Real
from statistics import NormalDist
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from types import ModuleType

    from numpy.typing import NDArray

_METHODS = ("wilson", "clopper-pearson")
_MAX_TRIALS = 2**53


def _scipy_special() -> ModuleType:
    try:
        from scipy import special  # type: ignore[import-untyped]
    except ImportError as error:  # pragma: no cover - exercised without SciPy
        msg = "Rare-event planning requires trade-study[stats] (SciPy)"
        raise ImportError(msg) from error
    module: ModuleType = special
    return module


def _scipy_stats() -> ModuleType:
    try:
        from scipy import stats
    except ImportError as error:  # pragma: no cover - exercised without SciPy
        msg = "Rare-event planning requires trade-study[stats] (SciPy)"
        raise ImportError(msg) from error
    module: ModuleType = stats
    return module


def _level(confidence: float) -> float:
    if (
        isinstance(confidence, bool)
        or not isinstance(confidence, Real)
        or not math.isfinite(confidence)
        or not 0 < confidence < 1
    ):
        msg = "confidence must be finite and lie in (0, 1)"
        raise ValueError(msg)
    return (1.0 - float(confidence)) / 2.0


def _probability(value: float, name: str, *, open_upper: bool = False) -> float:
    upper_ok = value < 1 if open_upper else value <= 1
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(value)
        or not (value > 0 and upper_ok)
    ):
        bound = "(0, 1)" if open_upper else "(0, 1]"
        msg = f"{name} must lie in {bound}"
        raise ValueError(msg)
    return float(value)


def _count(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        msg = f"{name} must be a non-negative integer"
        raise ValueError(msg)
    return int(value)


@dataclass(frozen=True)
class RateInterval:
    """Exact two-sided interval for a Poisson rate per unit of person-time.

    Attributes:
        events: Observed events.
        person_time: Total person-time at risk.
        estimate: ``events / person_time``.
        low: Lower bound (0 when no events were observed).
        high: Upper bound.
        confidence: Nominal two-sided level.
    """

    events: int
    person_time: float
    estimate: float
    low: float
    high: float
    confidence: float


def rate_interval(
    events: int, person_time: float, *, confidence: float = 0.95
) -> RateInterval:
    """Estimate an event rate with the exact Garwood interval.

    The bounds are chi-square quantiles: ``chi2(a/2, 2k) / 2T`` and
    ``chi2(1 - a/2, 2k + 2) / 2T``, computed through the inverse regularized
    incomplete gamma function. Events must follow a Poisson process with a
    common rate over the person-time; clustering or heterogeneity between
    participants widens the true uncertainty beyond this interval.

    Args:
        events: Observed event count.
        person_time: Positive total person-time.
        confidence: Two-sided level in (0, 1).

    Returns:
        Estimate and exact bounds.

    Raises:
        ValueError: If the count, person-time or level is invalid.

    Examples:
        >>> interval = rate_interval(0, 1000.0)
        >>> interval.low, round(interval.high * 1000, 3)
        (0.0, 3.689)
    """
    k = _count(events, "events")
    if (
        isinstance(person_time, bool)
        or not isinstance(person_time, Real)
        or not math.isfinite(person_time)
        or person_time <= 0
    ):
        msg = "person_time must be positive and finite"
        raise ValueError(msg)
    tail = _level(confidence)
    special = _scipy_special()
    time = float(person_time)
    low = 0.0 if k == 0 else float(special.gammaincinv(k, tail)) / time
    high = float(special.gammainccinv(k + 1, tail)) / time
    return RateInterval(k, time, k / time, low, high, float(confidence))


def trials_for_positives(
    probability: float, positives: int, *, assurance: float = 0.9
) -> int:
    """Smallest number tested with at least ``positives`` positives at ``assurance``.

    The chance ``P(Binomial(n, p) >= k)`` rises with ``n``, so the boundary
    is found by doubling and bisection. Use this to plan surveillance that
    must observe enough positives to describe them (for example to sequence
    or to estimate a positivity), not to guarantee interval precision.

    Args:
        probability: Probability that one tested person is positive, in (0, 1].
        positives: Required number of positives (0 needs no testing).
        assurance: Required probability in (0, 1).

    Returns:
        Number of people to test.

    Raises:
        ValueError: If an argument is invalid or more than 2**53 are needed.

    Examples:
        >>> trials_for_positives(0.5, 1, assurance=0.75)
        2
    """
    p = _probability(probability, "probability")
    k = _count(positives, "positives")
    target = _probability(assurance, "assurance", open_upper=True)
    if k == 0:
        return 0
    binom = _scipy_stats().binom

    def enough(n: int) -> bool:
        return bool(binom.sf(k - 1, n, p) >= target)

    hi = max(k, math.ceil(k / p))
    while not enough(hi):
        hi *= 2
        if hi > _MAX_TRIALS:
            msg = "More than 2**53 trials would be needed"
            raise ValueError(msg)
    lo = k - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if enough(mid):
            hi = mid
        else:
            lo = mid
    return hi


def person_time_for_positives(
    rate: float, positives: int, *, assurance: float = 0.9
) -> float:
    """Person-time with at least ``positives`` Poisson events at ``assurance``.

    ``P(Poisson(rate * T) >= k)`` equals the regularized lower incomplete
    gamma function ``P(k, rate * T)``, so the person-time is exact:
    ``T = gammaincinv(k, assurance) / rate``.

    Args:
        rate: Positive event rate per unit of person-time.
        positives: Required number of events.
        assurance: Required probability in (0, 1).

    Returns:
        Person-time (0 when no events are required).

    Raises:
        ValueError: If an argument is invalid.

    Examples:
        >>> round(person_time_for_positives(0.01, 1, assurance=0.95), 1)
        299.6
    """
    if (
        isinstance(rate, bool)
        or not isinstance(rate, Real)
        or not math.isfinite(rate)
        or rate <= 0
    ):
        msg = "rate must be positive and finite"
        raise ValueError(msg)
    k = _count(positives, "positives")
    target = _probability(assurance, "assurance", open_upper=True)
    if k == 0:
        return 0.0
    return float(_scipy_special().gammaincinv(k, target)) / float(rate)


def _half_widths(
    successes: NDArray[np.int64], n: int, tail: float, method: str
) -> NDArray[np.float64]:
    k = successes.astype(float)
    if method == "clopper-pearson":
        special = _scipy_special()
        safe_low = np.where(k > 0, k, 1.0)
        low = np.where(k > 0, special.betaincinv(safe_low, n - k + 1, tail), 0.0)
        safe_high = np.where(k < n, n - k, 1.0)
        high = np.where(k < n, special.betainccinv(k + 1, safe_high, tail), 1.0)
    else:
        z = -NormalDist().inv_cdf(tail)
        estimate = k / n
        correction = z * z / n
        center = (estimate + correction / 2) / (1 + correction)
        radius = (
            z
            * np.sqrt((estimate * (1 - estimate) + correction / 4) / n)
            / (1 + correction)
        )
        low = np.where(k > 0, np.maximum(0.0, center - radius), 0.0)
        high = np.where(k < n, np.minimum(1.0, center + radius), 1.0)
    return np.asarray((high - low) / 2.0, dtype=float)


def expected_relative_half_width(
    n: int,
    probability: float,
    *,
    method: str = "clopper-pearson",
    confidence: float = 0.95,
) -> float:
    """Expected interval half-width relative to the true probability at ``n``.

    The half-width ``(high - low) / 2`` is averaged over the binomial
    distribution of the number of positives, including outcomes with none,
    rather than evaluated at the expected count. Outcomes outside the central
    ``1 - 1e-12`` binomial mass are omitted and the remaining weights
    renormalized.

    Args:
        n: Planned number tested (positive).
        probability: True probability in (0, 1).
        method: ``"clopper-pearson"`` (SciPy) or ``"wilson"``.
        confidence: Two-sided level in (0, 1).

    Returns:
        Expected half-width divided by ``probability``.

    Raises:
        ValueError: If an argument is invalid.

    Examples:
        >>> wide = expected_relative_half_width(1000, 0.01)
        >>> narrow = expected_relative_half_width(10000, 0.01)
        >>> narrow < wide
        True
    """
    trials = _count(n, "n")
    if not 0 < trials <= _MAX_TRIALS:
        msg = "n must be a positive integer at most 2**53"
        raise ValueError(msg)
    p = _probability(probability, "probability", open_upper=True)
    if method not in _METHODS:
        msg = f"method must be one of {_METHODS}"
        raise ValueError(msg)
    tail = _level(confidence)
    binom = _scipy_stats().binom
    lo = int(binom.ppf(0.5e-12, trials, p))
    hi = int(binom.isf(0.5e-12, trials, p))
    support = np.arange(max(0, lo - 1), min(trials, hi + 1) + 1, dtype=np.int64)
    weights = binom.pmf(support, trials, p)
    widths = _half_widths(support, trials, tail, method)
    return float(np.dot(weights, widths) / weights.sum() / p)


def trials_for_relative_precision(
    probability: float,
    relative_half_width: float,
    *,
    method: str = "clopper-pearson",
    confidence: float = 0.95,
) -> int:
    """Number tested whose expected relative half-width meets a target.

    The expectation of :func:`expected_relative_half_width` falls with ``n``
    almost monotonically; the boundary is found by doubling and bisection,
    and the returned ``n`` satisfies the target. Because the expectation is
    not exactly monotone, an adjacent smaller ``n`` can also satisfy it.

    Args:
        probability: True probability in (0, 1).
        relative_half_width: Target half-width divided by the probability.
        method: ``"clopper-pearson"`` (SciPy) or ``"wilson"``.
        confidence: Two-sided level in (0, 1).

    Returns:
        Planned number tested.

    Raises:
        ValueError: If an argument is invalid or more than 2**53 are needed.

    Examples:
        >>> n = trials_for_relative_precision(0.01, 0.5)
        >>> expected_relative_half_width(n, 0.01) <= 0.5
        True
    """
    p = _probability(probability, "probability", open_upper=True)
    if (
        isinstance(relative_half_width, bool)
        or not isinstance(relative_half_width, Real)
        or not math.isfinite(relative_half_width)
        or relative_half_width <= 0
    ):
        msg = "relative_half_width must be positive and finite"
        raise ValueError(msg)

    def meets(n: int) -> bool:
        width = expected_relative_half_width(n, p, method=method, confidence=confidence)
        return width <= relative_half_width

    hi = 1
    while not meets(hi):
        hi *= 2
        if hi > _MAX_TRIALS:
            msg = "More than 2**53 trials would be needed"
            raise ValueError(msg)
    lo = hi // 2
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if meets(mid):
            hi = mid
        else:
            lo = mid
    return hi
