"""Confidence sequences hold at every sample size at once."""

from __future__ import annotations

from dataclasses import replace
from itertools import product
from math import log, sqrt
from typing import Any, cast

import numpy as np
import pytest

from trade_study import (
    Constraint,
    Direction,
    Observable,
    ReplicationPolicy,
    confidence_sequence,
    run_sequential,
)

UNIT = (0.0, 1.0)


def _reference_betting(values: list[float], error: float) -> tuple[float, float]:
    """Hedged capital of Waudby-Smith and Ramdas, written for one mean at a time.

    Returns:
        Smallest and largest mean on a grid that no sample size excludes.
    """
    kept = []
    for mean in np.linspace(0, 1, 201):
        above = below = 1.0
        squares, total, inside = 0.25, 0.5, True
        for t, value in enumerate(values, start=1):
            bet = sqrt(2 * log(2 / error) / (squares / t * t * log(1 + t)))
            above *= 1 + min(bet, 0.5 / mean if mean else np.inf) * (value - mean)
            below *= 1 - min(bet, 0.5 / (1 - mean) if mean < 1 else np.inf) * (
                value - mean
            )
            inside = bool(inside and max(above, below) < 2 / error)
            total += value
            squares += (value - total / (t + 1)) ** 2
        if inside:
            kept.append(mean)
    return float(min(kept)), float(max(kept))


def test_betting_agrees_with_its_definition() -> None:
    """The grid makes the interval wider by at most one step on each side."""
    values = np.random.default_rng(3).beta(2, 6, size=120)
    sequence = confidence_sequence(values, method="betting", bounds=UNIT)
    lower, upper = _reference_betting(values.tolist(), 0.05)
    assert lower - 0.006 <= sequence.lower[-1] <= lower
    assert upper <= sequence.upper[-1] <= upper + 0.006


def test_stitched_agrees_with_its_formula() -> None:
    """The bounds are those of the widest data, cut at the limits."""
    values = np.tile([0.0, 1.0], 200)
    sequence = confidence_sequence(values, method="stitched", bounds=UNIT)
    n = len(values)
    radius = 0.85 * sqrt((log(log(2 * n)) + 0.72 * log(10.4 / 0.05)) / n)
    # After an odd number of values, the mean is below one half by 1 / (2 n).
    assert sequence.upper[-1] == pytest.approx(0.5 + radius, abs=1 / n)
    assert sequence.lower[-1] == pytest.approx(0.5 - radius, abs=1 / n)


def test_gaussian_bound_is_where_the_bayes_factor_is_large() -> None:
    """The mixture t-test rejects a mean at the bound with exactly the error."""
    values = np.random.default_rng(5).normal(3, 2, size=30)
    sequence = confidence_sequence(values, method="gaussian")
    n = len(values)
    row = int(np.flatnonzero(sequence.upper == sequence.upper[-1])[0])
    part = values[: row + 1]
    n = len(part)
    ratio = n * (part.mean() - sequence.upper[-1]) ** 2 / part.var() / n
    factor = sqrt(1 / (n + 1)) * ((1 + ratio) / (1 + ratio / (n + 1))) ** (n / 2)
    assert factor == pytest.approx(1 / 0.05)
    assert np.isinf(sequence.upper[0])


@pytest.mark.parametrize(
    ("method", "kind"),
    [
        ("betting", "coin"),
        ("betting", "rare"),
        ("betting", "beta"),
        ("stitched", "coin"),
        ("gaussian", "normal"),
    ],
)
def test_error_under_continuous_monitoring(method: Any, kind: str) -> None:
    """The share of runs that miss the mean at any sample size is below 10%."""
    cases: dict[str, tuple[Any, float]] = {
        "coin": (lambda g: g.integers(0, 2, 200).astype(float), 0.5),
        "rare": (lambda g: (g.random(200) < 0.05).astype(float), 0.05),
        "beta": (lambda g: g.beta(2, 18, 200), 0.1),
        "normal": (lambda g: g.normal(0.0, 3.0, 200), 0.0),
    }
    draw, mean = cases[kind]
    bounds = None if method == "gaussian" else UNIT
    missed = 0
    for seed in range(150):
        sequence = confidence_sequence(
            draw(np.random.default_rng(seed)),
            method=method,
            bounds=bounds,
            confidence=0.9,
        )
        missed += bool(np.any((sequence.lower > mean) | (sequence.upper < mean)))
    assert missed <= 15


def test_interval_for_one_look_fails_under_continuous_monitoring() -> None:
    """This is the error that the sequences avoid."""
    tosses = np.random.default_rng(0).integers(0, 2, (2000, 2000))
    count = np.arange(1, 2001)
    gap = np.abs(np.cumsum(tosses, axis=1) / count - 0.5)
    radius = np.sqrt(log(2 / 0.05) / (2 * count))
    assert np.mean(gap[:, -1] > radius[-1]) < 0.05
    assert np.mean(np.any(gap > radius, axis=1)) > 0.08


@pytest.mark.parametrize("share", [0.1, 0.5])
@pytest.mark.parametrize("method", ["betting", "stitched"])
def test_exact_error_for_coin_tosses(method: Any, share: float) -> None:
    """All sequences of eleven tosses together, weighted by their probability."""
    missed = 0.0
    for path in product([0.0, 1.0], repeat=11):
        sequence = confidence_sequence(path, method=method, bounds=UNIT, confidence=0.7)
        if np.any((sequence.lower > share) | (sequence.upper < share)):
            heads = sum(path)
            missed += share**heads * (1 - share) ** (11 - heads)
    assert missed <= 0.3


def test_columns_scale_and_nesting() -> None:
    """Columns share the error, and other bounds only change the units."""
    values = np.random.default_rng(1).random((60, 2))
    both = confidence_sequence(values, method="betting", bounds=UNIT)
    one = confidence_sequence(
        values[:, 1], method="betting", bounds=UNIT, confidence=0.975
    )
    np.testing.assert_allclose(both.lower[:, 1], one.lower)
    assert np.all(np.diff(both.lower, axis=0) >= 0)
    assert np.all(np.diff(both.upper, axis=0) <= 0)
    scaled = confidence_sequence(
        values * [10, 1] - [5, 0], method="betting", bounds=[(-5, 5), (0, 1)]
    )
    np.testing.assert_allclose(scaled.upper[:, 0], both.upper[:, 0] * 10 - 5)


def test_constant_values_and_equal_bounds() -> None:
    """Values at a bound keep the bound in the interval."""
    zeros = confidence_sequence(np.zeros(100), method="betting", bounds=UNIT)
    assert zeros.lower[-1] == 0 < zeros.upper[-1] < 0.1
    fixed = confidence_sequence([2.0, 2.0], method="stitched", bounds=(2, 2))
    assert fixed.lower.tolist() == fixed.upper.tolist() == [2.0, 2.0]


@pytest.mark.parametrize("method", ["betting", "stitched"])
@pytest.mark.parametrize("bounds", [(-1.0, -0.3), (-1.0, 0.2), (-0.9, 1.0), (0.1, 0.7)])
def test_rounding_keeps_the_bounds(method: Any, bounds: tuple[float, float]) -> None:
    """``-1.0 + (-0.3 - -1.0)`` is below -0.3, which excluded a mean of -0.3."""
    for side in (0, 1):
        values = [bounds[side]] * 50
        sequence = confidence_sequence(values, method=method, bounds=bounds)
        assert np.all(sequence.lower <= bounds[side])
        assert np.all(sequence.upper >= bounds[side])


def test_equal_first_values_do_not_fix_the_gaussian_interval() -> None:
    """Five equal values gave a single point for all later sample sizes."""
    later = np.random.default_rng(2).normal(5, 1, 100)
    sequence = confidence_sequence([5.0] * 5 + later.tolist(), method="gaussian")
    assert np.all(np.isinf(sequence.upper[:5]))
    assert 4 < sequence.lower[-1] < 5 < sequence.upper[-1] < 6


@pytest.mark.parametrize(
    ("values", "options", "message"),
    [
        ([], {"method": "betting", "bounds": UNIT}, "not be empty"),
        ([np.nan], {"method": "betting", "bounds": UNIT}, "finite"),
        ([2.0], {"method": "betting", "bounds": UNIT}, "within the bounds"),
        ([0.5], {"method": "stitched"}, "needs finite bounds"),
        ([0.5], {"method": "betting", "bounds": (1, 0)}, "above the highest"),
        ([0.5], {"method": "betting", "bounds": (-1e308, 1e308)}, "too large"),
        ([0.5], {"method": "gaussian", "bounds": UNIT}, "no bounds"),
        ([0.5], {"method": "other", "bounds": UNIT}, "method must be"),
        ([0.5], {"method": "gaussian", "confidence": 1.0}, "strictly between"),
    ],
)
def test_invalid_arguments(values: Any, options: Any, message: str) -> None:
    """Wrong input is an error and not a wrong interval."""
    with pytest.raises(ValueError, match=message):
        confidence_sequence(values, **options)


class _World:
    @staticmethod
    def generate(config: dict[str, Any], *, rep: int = 0) -> tuple[float, float]:
        noise = np.random.default_rng(rep).uniform(-0.1, 0.1)
        return config["x"], config["x"] + float(noise)


class _Scorer:
    @staticmethod
    def score(
        truth: float, observations: float, config: dict[str, Any]
    ) -> dict[str, float]:
        del truth, config
        return {"loss": observations, "gain": 1 - observations}


GRID = [{"x": 0.3}, {"x": 0.45}, {"x": 0.7}]
LOSS = [Observable("loss", Direction.MINIMIZE)]


@pytest.mark.parametrize("interval", ["betting", "stitched"])
def test_policy_uses_the_sequence(interval: Any) -> None:
    """The run reports the sequence of each design, with a shared error."""
    policy = ReplicationPolicy(
        {"loss": UNIT}, max_reps=900, max_evaluations=2700, interval=interval
    )
    result = run_sequential(_World(), _Scorer(), GRID, LOSS, policy=policy)
    assert result.stopping_reasons[0] == "selected"
    for design in range(3):
        scores = [
            row[0]
            for row, meta in zip(
                result.results.scores, result.results.metadata, strict=True
            )
            if meta["design_point"] == design
        ]
        sequence = confidence_sequence(
            scores, method=interval, bounds=UNIT, confidence=1 - 0.05 / 3
        )
        np.testing.assert_allclose(
            result.intervals["loss"][design], [sequence.lower[-1], sequence.upper[-1]]
        )
    contract = result.summary.metadata[0]["replication_contract"]
    assert contract["interval_method"] == f"time_uniform_{interval}"
    assert contract["max_looks_per_stream"] is None
    assert contract["confidence_scope"] == "joint_design_observable_all_sample_sizes"
    assert contract["per_look_error"] == pytest.approx(0.05 / 3)


def test_default_policy_is_unchanged_and_needs_more_replicates() -> None:
    """Hoeffding bounds over the planned looks stay the default."""
    policy = ReplicationPolicy({"loss": UNIT}, max_reps=400, max_evaluations=1200)
    default = run_sequential(_World(), _Scorer(), GRID, LOSS, policy=policy)
    count = default.allocations[2]
    radius = sqrt(log(2 * 3 * 400 / 0.05) / (2 * count))
    mean = default.summary.scores[2, 0]
    np.testing.assert_allclose(
        default.intervals["loss"][2],
        [max(mean - radius, 0), min(mean + radius, 1)],
    )
    contract = default.summary.metadata[0]["replication_contract"]
    assert contract["max_looks_per_stream"] == 400
    assert contract["confidence_scope"] == "joint_design_observable_look_family"
    betting = run_sequential(
        _World(), _Scorer(), GRID, LOSS, policy=replace(policy, interval="betting")
    )
    assert sum(betting.allocations) < sum(default.allocations)


@pytest.mark.parametrize("interval", ["hoeffding", "betting", "stitched"])
def test_constraint_at_the_highest_score(interval: Any) -> None:
    """A design whose scores are all at the limit is never infeasible."""

    class Constant:
        """Every score is the highest possible one."""

        @staticmethod
        def score(*_args: object) -> dict[str, float]:
            return {"gain": -0.3}

    policy = ReplicationPolicy(
        {"gain": (-1.0, -0.3)}, max_reps=20, max_evaluations=20, interval=interval
    )
    result = run_sequential(
        _World(),
        cast("Any", Constant()),
        GRID[:1],
        [Observable("gain", Direction.MAXIMIZE)],
        policy=policy,
        constraints=[Constraint("gain", "gain", ">=", -0.3)],
    )
    assert result.feasibility == ["unknown"]


def test_several_scores_with_a_constraint_and_tolerance() -> None:
    """Intervals of both scores hold the true means, and the worst design stops."""
    policy = ReplicationPolicy(
        {"loss": UNIT, "gain": UNIT},
        max_reps=300,
        max_evaluations=900,
        interval="betting",
        equivalence={"loss": 0.01, "gain": 0.01},
    )
    result = run_sequential(
        _World(),
        _Scorer(),
        GRID,
        [*LOSS, Observable("gain", Direction.MAXIMIZE)],
        policy=policy,
        constraints=[Constraint("loss", "loss", "<=", 0.6)],
    )
    # The last design is worse in both scores, and may stop before it is infeasible.
    assert result.feasibility[0] == "feasible"
    assert result.feasibility[2] != "feasible"
    assert result.allocations[2] < result.allocations[0] <= 300
    for design, config in enumerate(GRID):
        lower, upper = result.intervals["loss"][design]
        assert lower < config["x"] < upper
        lower, upper = result.intervals["gain"][design]
        assert lower < 1 - config["x"] < upper


def test_fixed_plan_and_unknown_interval() -> None:
    """A fixed plan can be looked at before it is complete."""
    policy = ReplicationPolicy(
        {"loss": UNIT, "gain": UNIT},
        max_reps=20,
        max_evaluations=60,
        allocation="fixed",
        interval="betting",
    )
    names = [*LOSS, Observable("gain", Direction.MAXIMIZE)]
    result = run_sequential(_World(), _Scorer(), GRID, names, policy=policy)
    assert result.allocations == [20, 20, 20]
    contract = result.summary.metadata[0]["replication_contract"]
    assert contract["interval_method"] == "time_uniform_betting"
    with pytest.raises(ValueError, match="interval must be"):
        run_sequential(
            _World(),
            _Scorer(),
            GRID,
            names,
            policy=replace(policy, interval="wilson"),  # type: ignore[arg-type]
        )
