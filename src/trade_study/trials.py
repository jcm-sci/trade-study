"""Exact design calculations for event-driven two-arm comparative trials.

Treatment and control events are independent Poisson processes with rate
ratio ``1 - efficacy``. Given ``D`` total events and a treatment-to-control
person-time ratio ``rho``, treatment-arm events are ``Binomial(D, theta)``
with ``theta = rho (1 - E) / (rho (1 - E) + 1)``. Conditioning on ``D``
removes the unknown baseline rate, so inference and power are exact
binomial calculations.

Assumptions callers establish: proportional rates over follow-up, a known
person-time ratio, and independent events across participants. Clustered,
misclassified or time-varying settings need simulation, for example with
:func:`~trade_study.run_grid` and :func:`~trade_study.power_curve`.

All functions require SciPy (the ``stats`` extra).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cache
from itertools import pairwise
from typing import TYPE_CHECKING, Literal

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import ModuleType

    from numpy.typing import NDArray

_SPENDING = ("obf", "pocock")


def _scipy_stats() -> ModuleType:
    try:
        from scipy import stats  # type: ignore[import-untyped]
    except ImportError as error:
        msg = "trade_study.trials requires trade-study[stats] (SciPy >=1.11)"
        raise ImportError(msg) from error
    module: ModuleType = stats
    return module


def efficacy_share(efficacy: float, rho: float = 1.0) -> float:
    """Expected treatment-arm share of events.

    Args:
        efficacy: ``1 - rate ratio``, at most 1.
        rho: Treatment-to-control person-time ratio (positive).

    Returns:
        ``theta = rho (1 - E) / (rho (1 - E) + 1)``.

    Examples:
        >>> efficacy_share(0.0)
        0.5
    """
    ratio = rho * (1.0 - efficacy)
    return ratio / (ratio + 1.0)


def efficacy_from_share(theta: float, rho: float = 1.0) -> float:
    """Invert :func:`efficacy_share`.

    Args:
        theta: Treatment-arm share of events in [0, 1).
        rho: Treatment-to-control person-time ratio.

    Returns:
        The implied efficacy.

    Examples:
        >>> round(efficacy_from_share(efficacy_share(0.7, 2.0), 2.0), 12)
        0.7
    """
    return 1.0 - theta / (rho * (1.0 - theta))


@dataclass(frozen=True)
class EfficacyInterval:
    """Exact conditional efficacy estimate and two-sided interval.

    Attributes:
        treatment_events: Events in the treatment arm.
        total_events: Events in both arms.
        estimate: Conditional maximum-likelihood efficacy (``nan`` without
            events; ``-inf`` when every event is in the treatment arm).
        lower: Lower bound (``-inf`` when undefined).
        upper: Upper bound.
        margin: Success requires ``lower > margin``.
        confidence: Two-sided confidence level.
        success: Whether ``lower > margin``.
    """

    treatment_events: int
    total_events: int
    estimate: float
    lower: float
    upper: float
    margin: float
    confidence: float
    success: bool


def efficacy_interval(
    treatment_events: int,
    total_events: int,
    *,
    rho: float = 1.0,
    margin: float = 0.0,
    confidence: float = 0.95,
) -> EfficacyInterval:
    """Estimate efficacy with a Clopper-Pearson interval on the event share.

    Args:
        treatment_events: Events in the treatment arm.
        total_events: Events in both arms.
        rho: Treatment-to-control person-time ratio.
        margin: Null efficacy margin for the success criterion.
        confidence: Two-sided confidence level in (0, 1).

    Returns:
        Estimate, exact bounds and success indicator.

    Raises:
        ValueError: If counts or levels are invalid.

    Examples:
        >>> result = efficacy_interval(5, 40, margin=0.3)
        >>> round(result.estimate, 3), result.success
        (0.857, True)
    """
    if not 0 <= treatment_events <= total_events:
        msg = "Require 0 <= treatment_events <= total_events"
        raise ValueError(msg)
    if not 0 < confidence < 1 or rho <= 0:
        msg = "confidence must lie in (0, 1) and rho must be positive"
        raise ValueError(msg)
    k, n = treatment_events, total_events
    if n == 0:
        return EfficacyInterval(
            0, 0, math.nan, -math.inf, 1.0, margin, confidence, success=False
        )
    beta = _scipy_stats().beta
    tail = (1.0 - confidence) / 2
    theta_hi = 1.0 if k == n else float(beta.ppf(1 - tail, k + 1, n - k))
    theta_lo = 0.0 if k == 0 else float(beta.ppf(tail, k, n - k + 1))
    lower = -math.inf if theta_hi >= 1.0 else efficacy_from_share(theta_hi, rho)
    estimate = -math.inf if k == n else efficacy_from_share(k / n, rho)
    return EfficacyInterval(
        k,
        n,
        estimate,
        lower,
        efficacy_from_share(theta_lo, rho),
        margin,
        confidence,
        success=lower > margin,
    )


@cache
def _critical(total: int, rho: float, margin: float, confidence: float) -> int:
    """Largest treatment-arm count that succeeds, or -1.

    Success is monotone (the lower bound falls as the treatment count rises),
    so bisection finds the boundary.

    Returns:
        Critical count.
    """

    def succeeds(k: int) -> bool:
        return efficacy_interval(
            k, total, rho=rho, margin=margin, confidence=confidence
        ).success

    if not succeeds(0):
        return -1
    lo, hi = 0, total
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if succeeds(mid):
            lo = mid
        else:
            hi = mid - 1
    return lo


def critical_count(
    total_events: int,
    *,
    rho: float = 1.0,
    margin: float = 0.0,
    confidence: float = 0.95,
) -> int:
    """Largest treatment-arm event count at which the success rule holds.

    The rule is the exact conditional-binomial efficacy interval of
    `efficacy_interval`: success means the lower bound exceeds ``margin``.
    Success is monotone in the count (the lower bound falls as the treatment
    count rises), so the boundary is a single integer.

    Args:
        total_events: Total events ``D``.
        rho: Treatment-to-control person-time ratio.
        margin: Null efficacy margin.
        confidence: Two-sided confidence level.

    Returns:
        The largest count ``k`` in ``0..D`` that succeeds, or ``-1`` if none does.

    Raises:
        ValueError: If ``total_events`` is not a nonnegative integer or an
            argument is invalid for `efficacy_interval`.

    Examples:
        >>> critical_count(78, margin=0.3)
        23
        >>> critical_count(2, margin=0.3)
        -1
    """
    if isinstance(total_events, bool) or not isinstance(total_events, int | np.integer):
        msg = "total_events must be a nonnegative integer"
        raise ValueError(msg)  # ruff: ignore[type-check-without-type-error] - value contract
    if total_events < 0:
        msg = "total_events must be a nonnegative integer"
        raise ValueError(msg)
    # Validates rho, margin and confidence through the interval itself.
    efficacy_interval(
        0, int(total_events), rho=rho, margin=margin, confidence=confidence
    )
    return _critical(int(total_events), rho, margin, confidence)


def conditional_power(
    total_events: int,
    efficacy: float,
    *,
    rho: float = 1.0,
    margin: float = 0.0,
    confidence: float = 0.95,
) -> float:
    """Exact power of the fixed-sample success rule given ``D`` events.

    Args:
        total_events: Total events ``D``.
        efficacy: True efficacy.
        rho: Treatment-to-control person-time ratio.
        margin: Null efficacy margin.
        confidence: Two-sided confidence level.

    Returns:
        Probability that the lower bound exceeds ``margin``.

    Examples:
        >>> conditional_power(78, 0.7, margin=0.3) >= 0.9
        True
    """
    critical = _critical(total_events, rho, margin, confidence)
    if critical < 0:
        return 0.0
    theta = efficacy_share(efficacy, rho)
    return float(_scipy_stats().binom.cdf(critical, total_events, theta))


def events_required(
    efficacy: float,
    *,
    power: float = 0.9,
    rho: float = 1.0,
    margin: float = 0.0,
    confidence: float = 0.95,
    max_events: int = 2000,
) -> int:
    """Smallest event target whose exact power, and every larger one, meets ``power``.

    Exact power is saw-toothed in ``D``; requiring every larger target up to
    ``max_events`` to qualify avoids selecting an isolated peak.

    Args:
        efficacy: Assumed true efficacy.
        power: Target power in [0, 1].
        rho: Treatment-to-control person-time ratio.
        margin: Null efficacy margin.
        confidence: Two-sided confidence level.
        max_events: Search limit.

    Returns:
        The event target.

    Raises:
        ValueError: If no target up to ``max_events`` qualifies.

    Examples:
        >>> events_required(0.7, margin=0.3)
        78
    """
    powers = np.array([
        conditional_power(d, efficacy, rho=rho, margin=margin, confidence=confidence)
        for d in range(max_events + 1)
    ])
    failing = np.flatnonzero(powers < power)
    if failing.size == 0:
        return 0
    if failing[-1] == max_events:
        msg = f"No event target up to {max_events} reaches power {power}"
        raise ValueError(msg)
    return int(failing[-1] + 1)


def unconditional_power(
    expected_control_events: float,
    efficacy: float,
    *,
    rho: float = 1.0,
    margin: float = 0.0,
    confidence: float = 0.95,
) -> float:
    """Power of a fixed-duration trial with a Poisson event total.

    The total is ``Poisson(mu_c (1 + rho (1 - E)))`` and the analysis
    conditions on its realized value.

    Args:
        expected_control_events: Expected control-arm events.
        efficacy: True efficacy.
        rho: Treatment-to-control person-time ratio.
        margin: Null efficacy margin.
        confidence: Two-sided confidence level.

    Returns:
        Probability of meeting the success criterion.

    Examples:
        >>> unconditional_power(0.0, 0.7)
        0.0
    """
    mean_total = expected_control_events * (1.0 + rho * (1.0 - efficacy))
    if mean_total <= 0:
        return 0.0
    poisson = _scipy_stats().poisson
    totals = np.arange(int(poisson.ppf(1 - 1e-10, mean_total)) + 2)
    weights = poisson.pmf(totals, mean_total)
    conditional = [
        conditional_power(
            int(d), efficacy, rho=rho, margin=margin, confidence=confidence
        )
        for d in totals
    ]
    return float(np.dot(weights, conditional))


def alpha_spending(
    fraction: float, alpha: float, kind: Literal["obf", "pocock"] = "obf"
) -> float:
    """Lan-DeMets cumulative one-sided alpha spent by an information fraction.

    ``"obf"``: ``2 (1 - Phi(z_{1 - alpha/2} / sqrt(t)))``.
    ``"pocock"``: ``alpha log(1 + (e - 1) t)``.

    Args:
        fraction: Information fraction in (0, 1].
        alpha: Total one-sided alpha.
        kind: Spending-function family.

    Returns:
        Cumulative alpha spent.

    Raises:
        ValueError: If ``kind`` or ``fraction`` is invalid.

    Examples:
        >>> round(alpha_spending(1.0, 0.025), 6)
        0.025
        >>> alpha_spending(0.5, 0.025) < alpha_spending(0.5, 0.025, "pocock")
        True
    """
    if kind not in _SPENDING:
        msg = f"kind must be one of {_SPENDING}"
        raise ValueError(msg)
    if not 0 < fraction <= 1:
        msg = "fraction must lie in (0, 1]"
        raise ValueError(msg)
    if kind == "pocock":
        return alpha * math.log(1 + (math.e - 1) * fraction)
    norm = _scipy_stats().norm
    z = norm.ppf(1 - alpha / 2)
    return float(2 * (1 - norm.cdf(z / math.sqrt(fraction))))


@dataclass(frozen=True)
class GroupSequentialDesign:
    """Exact efficacy boundaries for an event-driven trial.

    Attributes:
        looks: Cumulative event totals at each analysis.
        critical: Largest cumulative treatment-arm count that stops for
            efficacy at each look (``-1`` when none can).
        alpha_spent: Cumulative one-sided alpha actually spent at each look.
        margin: Null efficacy margin.
        alpha: Nominal total one-sided alpha.
        rho: Treatment-to-control person-time ratio.
        spending: Spending-function family.
    """

    looks: tuple[int, ...]
    critical: tuple[int, ...]
    alpha_spent: tuple[float, ...]
    margin: float
    alpha: float
    rho: float
    spending: str


def _convolve(
    dist: NDArray[np.float64], new_events: int, theta: float
) -> NDArray[np.float64]:
    increment = _scipy_stats().binom.pmf(np.arange(new_events + 1), new_events, theta)
    return np.convolve(dist, increment)


def design_group_sequential(
    looks: list[int],
    *,
    margin: float = 0.0,
    alpha: float = 0.025,
    rho: float = 1.0,
    spending: Literal["obf", "pocock"] = "obf",
) -> GroupSequentialDesign:
    """Compute exact efficacy boundaries under Lan-DeMets alpha spending.

    At each look the critical count is the largest whose exact null
    probability of first crossing does not exceed the alpha newly available.
    Discreteness means the alpha actually spent can be below the nominal
    amount; each look's budget is the spending function minus the alpha
    actually spent so far, so unspent alpha carries forward to later looks.

    Args:
        looks: Strictly increasing positive cumulative event totals; the last
            is the final analysis.
        margin: Null efficacy margin (``H0: E <= margin``).
        alpha: One-sided type I error.
        rho: Treatment-to-control person-time ratio.
        spending: ``"obf"`` or ``"pocock"``.

    Returns:
        The design.

    Raises:
        ValueError: If ``looks`` is invalid.

    Examples:
        >>> design = design_group_sequential([40, 80], margin=0.3)
        >>> design.alpha_spent[-1] <= 0.025
        True
    """
    if not looks or looks[0] <= 0 or any(b <= a for a, b in pairwise(looks)):
        msg = "looks must be positive and strictly increasing"
        raise ValueError(msg)
    theta0 = efficacy_share(margin, rho)
    dist = np.array([1.0])
    previous, spent = 0, 0.0
    critical: list[int] = []
    spent_by_look: list[float] = []
    for look in looks:
        dist = _convolve(dist, look - previous, theta0)
        budget = alpha_spending(look / looks[-1], alpha, spending) - spent
        cumulative = np.cumsum(dist)
        allowed = np.flatnonzero(cumulative <= budget * (1 + 1e-12))
        c = int(allowed[-1]) if allowed.size else -1
        if c >= 0:
            spent += float(cumulative[c])
            dist[: c + 1] = 0.0
        critical.append(c)
        spent_by_look.append(spent)
        previous = look
    return GroupSequentialDesign(
        tuple(looks),
        tuple(critical),
        tuple(spent_by_look),
        margin,
        alpha,
        rho,
        spending,
    )


@dataclass(frozen=True)
class OperatingCharacteristics:
    """Exact stopping behaviour of a group-sequential design.

    Attributes:
        efficacy: Assumed true efficacy.
        efficacy_stop: Probability of stopping for efficacy at each look.
        futility_stop: Probability of stopping for futility at each look
            (always zero at the final look).
        power: Total probability of an efficacy conclusion.
        expected_events: Expected event total at stopping.
        futility_threshold: Interim futility rule (stop when the efficacy
            point estimate is at most this), or ``None``.
    """

    efficacy: float
    efficacy_stop: tuple[float, ...]
    futility_stop: tuple[float, ...]
    power: float
    expected_events: float
    futility_threshold: float | None


def operating_characteristics(
    design: GroupSequentialDesign,
    efficacy: float,
    *,
    futility_threshold: float | None = 0.0,
) -> OperatingCharacteristics:
    """Exact stopping probabilities, power and expected events.

    The futility rule is non-binding: boundaries ignore it, so type I error
    is controlled whether or not it is followed, and applying it here only
    lowers power.

    Args:
        design: Efficacy boundaries.
        efficacy: Assumed true efficacy.
        futility_threshold: Stop at an interim look when the point estimate
            is at most this; ``None`` disables futility stopping.

    Returns:
        Operating characteristics.

    Examples:
        >>> design = design_group_sequential([80], margin=0.3)
        >>> oc = operating_characteristics(design, 0.3, futility_threshold=None)
        >>> oc.power <= 0.025
        True
    """
    theta = efficacy_share(efficacy, design.rho)
    dist = np.array([1.0])
    previous = 0
    efficacy_stop: list[float] = []
    futility_stop: list[float] = []
    expected = 0.0
    final = len(design.looks) - 1
    for j, (look, c) in enumerate(zip(design.looks, design.critical, strict=True)):
        dist = _convolve(dist, look - previous, theta)
        stop = float(dist[: c + 1].sum()) if c >= 0 else 0.0
        if c >= 0:
            dist[: c + 1] = 0.0
        futile = 0.0
        if futility_threshold is not None and j < final:
            share = efficacy_share(futility_threshold, design.rho)
            # Estimate <= threshold  <=>  k / look >= share.
            first = math.ceil(share * look - 1e-12)
            futile = float(dist[first:].sum())
            dist[first:] = 0.0
        efficacy_stop.append(stop)
        futility_stop.append(futile)
        expected += look * (stop + futile)
        previous = look
    expected += design.looks[-1] * float(dist.sum())
    return OperatingCharacteristics(
        efficacy,
        tuple(efficacy_stop),
        tuple(futility_stop),
        float(sum(efficacy_stop)),
        expected,
        futility_threshold,
    )


def max_events_for_power(  # ruff: ignore[too-many-arguments]
    fractions: list[float],
    efficacy: float,
    *,
    power: float = 0.9,
    margin: float = 0.0,
    alpha: float = 0.025,
    rho: float = 1.0,
    spending: Literal["obf", "pocock"] = "obf",
    futility_threshold: float | None = 0.0,
    max_events: int = 2000,
) -> GroupSequentialDesign:
    """Smallest maximum event total whose group-sequential power meets ``power``.

    Looks are at ``round(fraction * total)``; the scan starts at the fixed
    design's event requirement minus 20%. Like fixed designs, discrete power
    can be non-monotone in the total, so the returned design is the first
    qualifying one.

    Args:
        fractions: Information fractions of each look, ending at 1.
        efficacy: Assumed true efficacy.
        power: Target power.
        margin: Null efficacy margin.
        alpha: One-sided type I error.
        rho: Treatment-to-control person-time ratio.
        spending: ``"obf"`` or ``"pocock"``.
        futility_threshold: Interim futility rule used for planning power.
        max_events: Search limit.

    Returns:
        The first qualifying design.

    Raises:
        ValueError: If no design up to ``max_events`` qualifies.

    Examples:
        >>> design = max_events_for_power([0.5, 1.0], 0.7, margin=0.3)
        >>> design.looks[-1] >= events_required(0.7, margin=0.3) - 10
        True
    """
    try:
        fixed = events_required(
            efficacy,
            power=power,
            rho=rho,
            margin=margin,
            confidence=1 - 2 * alpha,
            max_events=max_events,
        )
    except ValueError:
        fixed = 2
    for total in range(max(2, int(0.8 * fixed)), max_events + 1):
        looks = sorted({max(1, round(f * total)) for f in fractions})
        design = design_group_sequential(
            looks, margin=margin, alpha=alpha, rho=rho, spending=spending
        )
        oc = operating_characteristics(
            design, efficacy, futility_threshold=futility_threshold
        )
        if oc.power >= power:
            return design
    msg = f"No maximum event total up to {max_events} reaches power {power}"
    raise ValueError(msg)


@dataclass(frozen=True)
class AccrualPlan:
    """Enrolment, dropout and seasonality assumptions in calendar time.

    Attributes:
        enrolled: Total participants (both arms, 1:1).
        ramp_periods: Periods to complete uniform enrolment (0 = all at start).
        dropout_per_period: Loss-to-follow-up hazard per period.
        seasonal_amplitude: Relative amplitude of a cosine seasonal hazard,
            in [0, 1).
        peak_period: Period of peak hazard.
        season_length: Periods per seasonal cycle.
    """

    enrolled: int
    ramp_periods: float = 0.0
    dropout_per_period: float = 0.0
    seasonal_amplitude: float = 0.0
    peak_period: float = 0.0
    season_length: float = 12.0


def expected_events_by_period(
    plan: AccrualPlan,
    *,
    control_rate: float,
    efficacy: float,
    periods: int,
    substeps: int = 8,
) -> NDArray[np.float64]:
    """Expected cumulative events (both arms) at the end of each period.

    Args:
        plan: Enrolment and seasonality assumptions.
        control_rate: Control-arm event rate per participant per period.
        efficacy: True efficacy.
        periods: Horizon.
        substeps: Midpoint-rule substeps per period.

    Returns:
        Cumulative expected events at periods ``1..periods``.

    Examples:
        >>> plan = AccrualPlan(enrolled=1000)
        >>> events = expected_events_by_period(
        ...     plan, control_rate=0.01, efficacy=0.0, periods=2
        ... )
        >>> [round(float(x), 6) for x in events]
        [10.0, 20.0]
    """
    dt = 1.0 / substeps
    time = (np.arange(periods * substeps) + 0.5) * dt
    if plan.ramp_periods > 0:
        enrolled = plan.enrolled * np.clip(time / plan.ramp_periods, 0.0, 1.0)
    else:
        enrolled = np.full_like(time, float(plan.enrolled))
    survival = math.exp(-plan.dropout_per_period * dt)
    at_risk = np.empty_like(time)
    current, previous = 0.0, 0.0
    half = math.sqrt(survival)
    for i, n in enumerate(enrolled):
        current += n - previous
        previous = float(n)
        at_risk[i] = current * half
        current *= survival
    season = 1.0 + plan.seasonal_amplitude * np.cos(
        2 * math.pi * (time - plan.peak_period) / plan.season_length
    )
    arm_mean = 0.5 * (2.0 - efficacy)
    per_step = at_risk * control_rate * season * arm_mean * dt
    return np.asarray(np.cumsum(per_step)[substeps - 1 :: substeps], dtype=float)


def periods_to_events(cumulative: NDArray[np.float64], target: float) -> float:
    """First period at whose end expected cumulative events reach ``target``.

    Args:
        cumulative: Output of :func:`expected_events_by_period`.
        target: Event target.

    Returns:
        Period index (1-based), or ``inf`` if never reached.

    Examples:
        >>> periods_to_events(np.array([1.0, 2.0, 3.0]), 2.5)
        3.0
    """
    reached = np.flatnonzero(cumulative >= target)
    return float(reached[0] + 1) if reached.size else math.inf


def person_time_for_events(
    target: float,
    control_rate: float,
    *,
    efficacy: float = 0.0,
    rho: float = 1.0,
    ascertainment: float = 1.0,
) -> float:
    """Total person-time whose expected ascertained events equal ``target``.

    Person-time is split ``rho : 1`` between treatment and control, so the
    expected number of ascertained events in total person-time ``T`` is
    ``control_rate * ascertainment * T * (1 + rho (1 - E)) / (1 + rho)``.
    The result is an expectation under constant rates; realized events are
    Poisson, and :func:`unconditional_power` or simulation accounts for that.

    Args:
        target: Expected event count to reach, for example from
            :func:`events_required`.
        control_rate: Control-arm event rate per unit of person-time.
        efficacy: True efficacy, at most 1.
        rho: Treatment-to-control person-time ratio.
        ascertainment: Probability that an event is detected and confirmed,
            in (0, 1].

    Returns:
        Total person-time over both arms.

    Raises:
        ValueError: If an argument is invalid.

    Examples:
        >>> round(person_time_for_events(78, 0.01, efficacy=0.7), 6)
        12000.0
    """
    values = (target, control_rate, efficacy, rho, ascertainment)
    if not all(math.isfinite(float(v)) for v in values):
        msg = "Arguments must be finite"
        raise ValueError(msg)
    if target < 0 or control_rate <= 0 or rho <= 0 or efficacy > 1:
        msg = "Require target >= 0, control_rate > 0, rho > 0 and efficacy <= 1"
        raise ValueError(msg)
    if not 0 < ascertainment <= 1:
        msg = "ascertainment must lie in (0, 1]"
        raise ValueError(msg)
    per_time = control_rate * ascertainment * (1.0 + rho * (1.0 - efficacy))
    return float(target) * (1.0 + rho) / per_time


@dataclass(frozen=True)
class TNDInterval:
    """Exact conditional efficacy estimate from a test-negative design.

    Efficacy is ``1 - OR``, where ``OR`` is the odds ratio of vaccination
    among test-positive cases relative to test-negative controls.

    Attributes:
        vaccinated_cases: Vaccinated test-positive cases.
        cases: Test-positive cases.
        vaccinated_controls: Vaccinated test-negative controls.
        controls: Test-negative controls.
        odds_ratio: Conditional maximum-likelihood odds ratio (``nan`` when
            the vaccination margin is degenerate).
        estimate: ``1 - odds_ratio``.
        lower: Lower efficacy bound (``-inf`` when the upper odds-ratio bound
            is infinite).
        upper: Upper efficacy bound.
        margin: Success requires ``lower > margin``.
        confidence: Two-sided confidence level.
        success: Whether ``lower > margin``.
    """

    vaccinated_cases: int
    cases: int
    vaccinated_controls: int
    controls: int
    odds_ratio: float
    estimate: float
    lower: float
    upper: float
    margin: float
    confidence: float
    success: bool


def _tnd_counts(
    vaccinated_cases: int, cases: int, vaccinated_controls: int, controls: int
) -> tuple[int, int, int, int]:
    counts = (vaccinated_cases, cases, vaccinated_controls, controls)
    if any(
        isinstance(v, bool) or not isinstance(v, int | np.integer) or v < 0
        for v in counts
    ):
        msg = "TND counts must be non-negative integers"
        raise ValueError(msg)
    if vaccinated_cases > cases or vaccinated_controls > controls:
        msg = "Vaccinated counts cannot exceed the case or control totals"
        raise ValueError(msg)
    return int(vaccinated_cases), int(cases), int(vaccinated_controls), int(controls)


def _tnd_levels(margin: float, confidence: float) -> float:
    if not math.isfinite(margin) or margin >= 1:
        msg = "margin must be finite and below 1"
        raise ValueError(msg)
    if not 0 < confidence < 1:
        msg = "confidence must lie in (0, 1)"
        raise ValueError(msg)
    return (1.0 - confidence) / 2.0


def tnd_efficacy_interval(
    vaccinated_cases: int,
    cases: int,
    vaccinated_controls: int,
    controls: int,
    *,
    margin: float = 0.0,
    confidence: float = 0.95,
) -> TNDInterval:
    """Estimate efficacy from a test-negative design with an exact interval.

    The odds ratio is the conditional maximum-likelihood estimate and its
    interval is the exact conditional (noncentral hypergeometric) interval
    of :func:`scipy.stats.contingency.odds_ratio`. Efficacy bounds are
    ``1 - OR`` bounds.

    Assumptions the caller establishes: cases and controls meet the same
    syndrome definition and receive the same test; vaccination does not
    change the risk of the test-negative illnesses or care-seeking for them;
    observations are independent. Controls estimate vaccination coverage
    among people who seek care, which can differ from population coverage.
    Test misclassification biases the estimate toward zero (see
    :func:`~trade_study.tnd_observed_efficacy`).

    Args:
        vaccinated_cases: Vaccinated test-positive cases.
        cases: Test-positive cases.
        vaccinated_controls: Vaccinated test-negative controls.
        controls: Test-negative controls.
        margin: Null efficacy margin, below 1.
        confidence: Two-sided confidence level in (0, 1).

    Returns:
        Estimate, exact bounds and success indicator.

    Raises:
        ValueError: If counts or levels are invalid.

    Examples:
        >>> result = tnd_efficacy_interval(10, 60, 120, 240)
        >>> round(result.estimate, 2), result.success
        (0.8, True)
    """
    a, n1, b, n0 = _tnd_counts(vaccinated_cases, cases, vaccinated_controls, controls)
    if not math.isfinite(margin) or margin >= 1 or not 0 < confidence < 1:
        msg = "margin must be finite and below 1, and confidence must lie in (0, 1)"
        raise ValueError(msg)
    from scipy.stats.contingency import odds_ratio  # type: ignore[import-untyped]

    if n1 == 0 or n0 == 0 or a + b in {0, n1 + n0}:
        return TNDInterval(
            a,
            n1,
            b,
            n0,
            math.nan,
            math.nan,
            -math.inf,
            1.0,
            margin,
            confidence,
            success=False,
        )
    table = np.array([[a, n1 - a], [b, n0 - b]])
    result = odds_ratio(table, kind="conditional")
    interval = result.confidence_interval(confidence_level=confidence)
    ratio = float(result.statistic)
    lower = 1.0 - float(interval.high)
    return TNDInterval(
        a,
        n1,
        b,
        n0,
        ratio,
        1.0 - ratio,
        lower,
        1.0 - float(interval.low),
        margin,
        confidence,
        success=lower > margin,
    )


def _tnd_case_share(efficacy: float, coverage: float) -> float:
    ratio = 1.0 - efficacy
    return coverage * ratio / (1.0 - coverage + coverage * ratio)


def _tnd_critical(b: int, n1: int, n0: int, psi0: float, tail: float) -> int:
    """Largest vaccinated-case count that succeeds given ``b`` vaccinated controls.

    Success holds when the conditional noncentral hypergeometric probability
    at ``OR = psi0`` of at most ``a`` vaccinated cases is below ``tail``. It
    is monotone in ``a``, so bisection finds the boundary.

    Returns:
        The critical count, or ``-1`` if no count succeeds.
    """
    noncentral = _scipy_stats().nchypergeom_fisher
    total = n1 + n0

    def succeeds(a: int) -> bool:
        return bool(noncentral.cdf(a, total, n1, a + b, psi0) < tail)

    if not succeeds(0):
        return -1
    lo, hi = 0, n1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if succeeds(mid):
            lo = mid
        else:
            hi = mid - 1
    return lo


def tnd_power(
    cases: int,
    controls: int,
    *,
    control_coverage: float,
    efficacy: float,
    margin: float = 0.0,
    confidence: float = 0.95,
) -> float:
    """Exact power of the test-negative success rule for fixed case and control counts.

    Vaccinated controls are ``Binomial(controls, c)`` and vaccinated cases
    ``Binomial(cases, p1)`` with ``p1 = c OR / (1 - c + c OR)``. Success,
    ``lower > margin``, holds exactly when the conditional noncentral
    hypergeometric distribution at ``OR = 1 - margin`` puts less than
    ``(1 - confidence) / 2`` probability at or below the observed vaccinated
    cases, which is the duality behind the exact interval. For each number
    of vaccinated controls the largest succeeding number of vaccinated cases
    is found by bisection. Control outcomes outside the central ``1 - 1e-12``
    binomial mass are omitted.

    Args:
        cases: Test-positive cases.
        controls: Test-negative controls.
        control_coverage: Probability that a control is vaccinated, in (0, 1).
        efficacy: True efficacy, at most 1.
        margin: Null efficacy margin, below 1.
        confidence: Two-sided confidence level.

    Returns:
        Probability that the exact lower bound exceeds ``margin``.

    Raises:
        ValueError: If an argument is invalid.

    Examples:
        >>> tnd_power(40, 160, control_coverage=0.5, efficacy=0.8) > 0.9
        True
    """
    _, n1, _, n0 = _tnd_counts(0, cases, 0, controls)
    tail = _tnd_levels(margin, confidence)
    if not 0 < control_coverage < 1 or not math.isfinite(efficacy) or efficacy > 1:
        msg = "control_coverage must lie in (0, 1) and efficacy must be at most 1"
        raise ValueError(msg)
    if n1 == 0 or n0 == 0:
        return 0.0
    binom = _scipy_stats().binom
    p1 = _tnd_case_share(efficacy, control_coverage)
    lo_b = int(binom.ppf(0.5e-12, n0, control_coverage))
    hi_b = int(binom.isf(0.5e-12, n0, control_coverage))
    power = 0.0
    for b in range(max(0, lo_b - 1), min(n0, hi_b + 1) + 1):
        critical = _tnd_critical(b, n1, n0, 1.0 - margin, tail)
        if critical >= 0:
            power += float(binom.pmf(b, n0, control_coverage)) * float(
                binom.cdf(critical, n1, p1)
            )
    return min(1.0, power)


def tnd_cases_required(  # ruff: ignore[too-many-arguments]
    efficacy: float,
    *,
    control_coverage: float,
    controls_per_case: float = 1.0,
    power: float = 0.9,
    margin: float = 0.0,
    confidence: float = 0.95,
    stability: int = 10,
    max_cases: int = 5000,
) -> int:
    """Test-positive cases needed for a test-negative design to reach ``power``.

    Controls are ``ceil(controls_per_case * cases)``. Exact power is
    saw-toothed in the case count, so the search doubles and bisects to a
    case count that reaches ``power``, then requires the next ``stability``
    counts to reach it as well, moving forward past any count that does not.
    A smaller isolated count can also reach ``power``.

    As controls per case grow, the control vaccination odds become known and
    the design approaches the case-split analysis of :func:`events_required`
    with ``rho = c / (1 - c)``. In a test-negative design nested in a 1:1
    randomized trial, ``c`` is near 0.5 when vaccination does not change the
    risk of the test-negative illnesses.

    Args:
        efficacy: Assumed true efficacy.
        control_coverage: Probability that a control is vaccinated, in (0, 1).
        controls_per_case: Controls per case, at least 0.1.
        power: Target power in (0, 1).
        margin: Null efficacy margin.
        confidence: Two-sided confidence level.
        stability: Following case counts that must also reach ``power``.
        max_cases: Search limit.

    Returns:
        Planned number of test-positive cases.

    Raises:
        ValueError: If an argument is invalid or no count up to ``max_cases``
            qualifies.

    Examples:
        >>> tnd_cases_required(0.9, control_coverage=0.5, controls_per_case=2)
        21
    """
    if controls_per_case < 0.1 or not 0 < power < 1 or stability < 0:
        msg = "Require controls_per_case >= 0.1, power in (0, 1) and stability >= 0"
        raise ValueError(msg)

    def reaches(cases: int) -> bool:
        controls = math.ceil(controls_per_case * cases)
        value = tnd_power(
            cases,
            controls,
            control_coverage=control_coverage,
            efficacy=efficacy,
            margin=margin,
            confidence=confidence,
        )
        return value >= power

    return _stable_threshold(reaches, stability=stability, limit=max_cases)


def _stable_threshold(
    reaches: Callable[[int], bool], *, stability: int, limit: int
) -> int:
    """Bisected count reaching a target and keeping it for ``stability`` steps.

    Returns:
        The threshold count.

    Raises:
        ValueError: If no count up to ``limit`` qualifies.
    """
    msg = f"No case count up to {limit} reaches the target power"
    lo, hi = 0, min(2, limit)
    while not reaches(hi):
        if hi >= limit:
            raise ValueError(msg)
        lo, hi = hi, min(2 * hi, limit)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if reaches(mid):
            hi = mid
        else:
            lo = mid
    candidate = hi
    while True:
        window = range(candidate + 1, candidate + stability + 1)
        failing = next((m for m in window if not reaches(m)), None)
        if failing is None:
            return candidate
        candidate = failing + 1
        while candidate <= limit and not reaches(candidate):
            candidate += 1
        if candidate > limit:
            raise ValueError(msg)
