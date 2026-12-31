"""Benchmark fixtures with known ground truth (issue #280)."""

from __future__ import annotations

import itertools
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from trade_study import (
    WeightDomain,
    gaussian_selection,
    paired_difference,
    paired_schedules,
    tied_selection,
    trajectory_level,
)


@pytest.mark.parametrize("k", [2, 3, 5])
def test_truth_matches_brute_force(k: int) -> None:
    """Pareto and supported sets agree with direct enumeration."""
    fixture = gaussian_selection(9, k, seed=k)
    truth = fixture.truth(epsilon=0.1)
    y = fixture.means
    pareto = [
        not any(np.all(y[j] <= y[i]) and np.any(y[j] < y[i]) for j in range(len(y)))
        for i in range(len(y))
    ]
    assert truth.pareto.tolist() == pareto
    w = np.random.default_rng(0).dirichlet(np.ones(k), size=100_000)
    losses = w @ y.T
    share = np.bincount(losses.argmin(axis=1), minlength=len(y)) / len(w)
    near = np.mean(losses <= losses.min(axis=1, keepdims=True) + 0.1, axis=0)
    regions = truth.regions
    assert np.all(np.abs(regions.probability - share) < 0.01)
    assert np.all(np.abs(regions.near_optimal - near) < 0.01)
    assert np.all(regions.potentially_optimal[share > 0])
    assert np.all(truth.pareto[share > 0])


def test_truth_respects_the_weight_domain() -> None:
    """Restricting weights can only shrink the potentially optimal set."""
    fixture = gaussian_selection(30, 3, seed=1)
    whole = fixture.truth().regions
    ranked = fixture.truth(domain=WeightDomain.ranked([2, 0, 1], 3)).regions
    assert np.all(whole.potentially_optimal | ~ranked.potentially_optimal)
    assert ranked.potentially_optimal.sum() < whole.potentially_optimal.sum()


@pytest.mark.parametrize("k", [2, 3])
def test_manufactured_ties_have_the_documented_truth(k: int) -> None:
    """Cells, junction, duplicate and dominated alternatives are exact."""
    truth = tied_selection(k).truth()
    regions = truth.regions
    weak = [1 / k] * k + [0.0, 1 / k, 0.0]
    strict = [0.0] + [1 / k] * (k - 1) + [0.0, 0.0, 0.0]
    np.testing.assert_allclose(regions.probability_weak, weak, atol=1e-12)
    np.testing.assert_allclose(regions.probability_strict, strict, atol=1e-12)
    assert regions.duplicates == [(0, k + 1)]
    assert truth.pareto.tolist() == [True] * (k + 2) + [False]
    assert regions.potentially_optimal.tolist() == [True] * (k + 2) + [False]
    np.testing.assert_allclose(regions.cells[k], np.full((1, k), 1 / k), atol=1e-12)


def _centred(fixture: Any, *, paired: bool, n_reps: int = 40_000) -> np.ndarray:
    table = fixture.sample(n_reps, seed=5, paired=paired)
    n, k = fixture.means.shape
    noise = table.scores.reshape(n, n_reps, k) - fixture.means[:, None]
    return noise.transpose(1, 0, 2).reshape(n_reps, n * k)


@pytest.mark.parametrize("paired", [True, False])
def test_sampled_covariance_matches_the_specification(*, paired: bool) -> None:
    """Joint covariance is the alternative correlation times the objective one."""
    fixture = gaussian_selection(
        3,
        2,
        seed=0,
        noise_sd=2.0,
        objective_correlation=-0.6,
        alternative_correlation=0.7,
    )
    across = np.full((3, 3), 0.7 if paired else 0.0)
    np.fill_diagonal(across, 1.0)
    expected = np.kron(across, 4.0 * np.array([[1.0, -0.6], [-0.6, 1.0]]))
    np.testing.assert_allclose(
        fixture.covariance, 4.0 * np.array([[1.0, -0.6], [-0.6, 1.0]])
    )
    noise = _centred(fixture, paired=paired)
    # each covariance entry has standard error at most 4 sqrt(2 / n)
    assert np.all(
        np.abs(np.cov(noise.T) - expected) < 4.5 * 4 * np.sqrt(2 / len(noise))
    )
    assert np.all(np.abs(noise.mean(axis=0)) < 4.5 * 2 / np.sqrt(len(noise)))


def test_extreme_correlations_are_supported() -> None:
    """Perfect correlations give singular but valid sampling."""
    fixture = gaussian_selection(
        4, 3, seed=0, objective_correlation=1.0, alternative_correlation=1.0
    )
    noise = _centred(fixture, paired=True, n_reps=5)
    np.testing.assert_allclose(noise, noise[:, :1] * np.ones(12), atol=1e-7)
    zero_sum = gaussian_selection(2, 3, seed=0, objective_correlation=-0.5)
    noise = _centred(zero_sum, paired=False, n_reps=50).reshape(50, 2, 3)
    np.testing.assert_allclose(noise.sum(axis=2), 0.0, atol=1e-6)


def test_fixtures_and_samples_are_reproducible() -> None:
    """The specification and seeds determine every value."""
    first = gaussian_selection(5, 3, seed=3, noise_sd=0.5)
    again = gaussian_selection(**first.specification)
    np.testing.assert_array_equal(first.means, again.means)
    np.testing.assert_array_equal(
        first.sample(4, seed=8).scores, again.sample(4, seed=8).scores
    )
    assert np.any(first.sample(4, seed=8).scores != first.sample(4, seed=9).scores)


@pytest.mark.parametrize("paired", [True, False])
def test_equal_seeds_do_not_tie_the_noise_to_the_means(*, paired: bool) -> None:
    """Reusing the generator's seed leaves noise and true means uncorrelated."""
    means, noise = [], []
    for seed in range(3000):
        fixture = gaussian_selection(2, 2, seed=seed)
        means.append(fixture.means.ravel())
        noise.append(fixture.sample(1, seed=seed, paired=paired).scores.ravel())
    noise_only = np.array(noise) - np.array(means)
    cross = np.corrcoef(np.array(means).T, noise_only.T)[:4, 4:]
    assert np.all(np.abs(cross) < 4.5 / np.sqrt(3000))


def test_no_seed_pair_replays_the_means_as_noise() -> None:
    """The first noise draws never repeat the draws behind the means."""
    fixtures = [
        gaussian_selection(4, 2, seed=s, alternative_correlation=1.0) for s in range(40)
    ]
    means = np.array([f.means[0] for f in fixtures])
    # full alternative correlation leaves only the shared draw
    noise = np.array([
        fixtures[0].sample(1, seed=s).scores[0, 0] - fixtures[0].means[0]
        for s in range(40)
    ])
    assert np.abs(means[:, None] - noise[None]).max(axis=-1).min() > 1e-6


def test_schedule_noise_does_not_replay_the_features() -> None:
    """With as many times as features, noise and features stay uncorrelated."""
    fixture = paired_schedules({"a": [6, 8, 10]}, n_trajectories=5000, seed=3)
    noise = fixture.observations["a"] - trajectory_level(
        fixture.schedules["a"], fixture.features, decay_rate=fixture.decay_rate
    )
    cross = np.corrcoef(np.log(fixture.features).T, noise.T)[:3, 3:]
    assert np.all(np.abs(cross) < 4.5 / np.sqrt(5000))


def test_records_are_read_only_and_seeds_are_integers() -> None:
    """A fixture cannot drift from the settings that describe it."""
    fixture = gaussian_selection(3, 2, seed=0)
    schedule = paired_schedules({"a": [1, 2]}, n_trajectories=2, seed=0)
    for array in (
        fixture.means,
        fixture.covariance,
        schedule.features,
        schedule.schedules["a"],
        schedule.observations["a"],
    ):
        with pytest.raises(ValueError, match="read-only"):
            array[0] = 9.0
    unseeded: Any = None
    with pytest.raises(TypeError):
        gaussian_selection(3, 2, seed=unseeded)
    with pytest.raises(TypeError):
        fixture.sample(2, seed=unseeded)
    with pytest.raises(TypeError):
        paired_schedules({"a": [1]}, n_trajectories=2, seed=unseeded)


def test_only_paired_samples_can_be_paired() -> None:
    """Shared random inputs shrink contrasts; independent rows are refused."""
    fixture = gaussian_selection(2, 2, seed=0, alternative_correlation=0.95)
    paired = fixture.sample(400, seed=1)
    contrast = paired_difference(paired, 0, 1, "objective_0", method="bootstrap")
    truth = fixture.means[0, 0] - fixture.means[1, 0]
    assert contrast.n_pairs == 400
    # standard error sqrt(2 (1 - 0.95) / 400)
    assert abs(contrast.mean - truth) < 4.5 * np.sqrt(0.1 / 400)
    with pytest.raises(ValueError, match="different replicates"):
        paired_difference(
            fixture.sample(400, seed=1, paired=False), 0, 1, "objective_0"
        )


@pytest.mark.parametrize(
    "arguments",
    [
        {"noise_sd": -1.0},
        {"noise_sd": np.nan},
        {"objective_correlation": -0.51},
        {"objective_correlation": 1.01},
        {"alternative_correlation": -0.1},
        {"alternative_correlation": 1.1},
    ],
)
def test_invalid_noise_is_refused(arguments: dict[str, float]) -> None:
    """Noise levels and correlations must define a covariance."""
    for build in (
        lambda **a: gaussian_selection(3, 3, seed=0, **a),
        lambda **a: tied_selection(3, **a),
    ):
        with pytest.raises(ValueError, match=next(iter(arguments))):
            build(**arguments)


def test_invalid_sizes_are_refused() -> None:
    """Empty problems and single objectives are not selection problems."""
    for n, k in ((0, 2), (3, 1)):
        with pytest.raises(ValueError, match="needs at least"):
            gaussian_selection(n, k, seed=0)
    with pytest.raises(ValueError, match="needs at least"):
        tied_selection(1)
    with pytest.raises(ValueError, match="n_reps"):
        tied_selection(2).sample(0, seed=0)


def test_trajectory_reaches_each_true_feature() -> None:
    """Onset, growth rate, peak and decline are where the features say."""
    onset, growth, peak, decay = 3.0, 1.25, 5.0, 0.5
    top = onset + peak / growth
    times = np.array([0, onset, onset + 1, top, top + 2, top + peak / decay, 40.0])
    level = trajectory_level(times, [onset, growth, peak], decay_rate=decay)
    np.testing.assert_allclose(level, [0, 0, 1.25, 5, 4, 0, 0], atol=1e-12)
    grid = np.linspace(0, 40, 4001)
    assert trajectory_level(grid, [onset, growth, peak], decay_rate=decay).max() <= peak


def test_schedules_share_trajectories_and_observations() -> None:
    """Common times agree; noise and features follow their laws."""
    fixture = paired_schedules(
        {"late": [6, 8, 10, 12], "early": [0, 6, 7, 8]}, n_trajectories=20_000, seed=2
    )
    late, early = fixture.observations["late"], fixture.observations["early"]
    np.testing.assert_array_equal(late[:, :2], early[:, [1, 3]])
    assert fixture.costs == {"late": 4, "early": 4}
    logs = np.log(fixture.features)
    error = 4.5 / np.sqrt(20_000)
    np.testing.assert_array_less(
        np.abs(logs.mean(axis=0) - np.log([5.0, 1.5, 6.0])),
        error * np.array([0.2, 0.15, 0.1]),
    )
    np.testing.assert_allclose(logs.std(axis=0), [0.2, 0.15, 0.1], rtol=0.03)
    noise = late - trajectory_level(
        fixture.schedules["late"], fixture.features, decay_rate=fixture.decay_rate
    )
    np.testing.assert_allclose(np.cov(noise.T), 0.25 * np.eye(4), atol=0.015)
    cross = np.corrcoef(logs.T, noise.T)[:3, 3:]
    assert np.all(np.abs(cross) < error)


def test_schedule_fixture_rebuilds_from_its_record() -> None:
    """Every setting is recorded, and the caller's times are copied."""
    times = np.array([0.0, 4.0, 9.0])
    first = paired_schedules(
        {"a": times, "b": [4, 5]},
        n_trajectories=6,
        seed=11,
        noise_sd=0.3,
        decay_rate=1.1,
        medians=(4.0, 2.0, 5.0),
        log_sds=(0.1, 0.0, 0.3),
    )
    times[0] = 99.0
    again = paired_schedules(
        first.schedules,
        n_trajectories=len(first.features),
        seed=first.seed,
        noise_sd=first.noise_sd,
        decay_rate=first.decay_rate,
        medians=first.medians,
        log_sds=first.log_sds,
    )
    np.testing.assert_array_equal(first.features, again.features)
    for name in ("a", "b"):
        np.testing.assert_array_equal(
            first.observations[name], again.observations[name]
        )
    assert first.schedules["a"][0] == 0


def test_noise_free_observations_equal_the_trajectory() -> None:
    """Zero noise is allowed and gives the exact levels."""
    fixture = paired_schedules({"a": [2, 6, 9]}, n_trajectories=4, seed=0, noise_sd=0)
    np.testing.assert_array_equal(
        fixture.observations["a"],
        trajectory_level([2, 6, 9], fixture.features, decay_rate=fixture.decay_rate),
    )


@pytest.mark.parametrize(
    ("features", "decay_rate"), [([1, 0, 2], 1), ([1, 1, -2], 1), ([1, 1, 2], 0)]
)
def test_invalid_trajectories_are_refused(
    features: list[float], decay_rate: float
) -> None:
    """Rates and levels outside the model are not evaluated."""
    with pytest.raises(ValueError, match="must be positive"):
        trajectory_level([0, 1], features, decay_rate=decay_rate)


def test_features_do_not_depend_on_the_schedules() -> None:
    """The same seed gives the same truth for any schedule."""
    first = paired_schedules({"a": [1, 2]}, n_trajectories=5, seed=4)
    second = paired_schedules({"b": [3, 5, 9]}, n_trajectories=5, seed=4)
    np.testing.assert_array_equal(first.features, second.features)


@pytest.mark.parametrize(
    "schedules", [{}, {"a": []}, {"a": [2, 1]}, {"a": [1, 1]}, {"a": [0, np.nan]}]
)
def test_invalid_schedules_are_refused(schedules: Any) -> None:
    """Times must be present, finite and increasing."""
    with pytest.raises(ValueError, match="strictly increasing"):
        paired_schedules(schedules, n_trajectories=2, seed=0)


@pytest.mark.parametrize(
    "arguments",
    [
        {"n_trajectories": 0},
        {"noise_sd": -0.1},
        {"decay_rate": 0.0},
        {"medians": (0.0, 1.0, 1.0)},
        {"log_sds": (0.1, 0.1)},
    ],
)
def test_invalid_trajectory_settings_are_refused(arguments: dict[str, Any]) -> None:
    """Counts, scales and rates are checked."""
    with pytest.raises(ValueError, match="invalid"):
        paired_schedules({"a": [1]}, **{"n_trajectories": 2, "seed": 0, **arguments})


def test_documented_workflow() -> None:
    """The benchmark page runs in order and supports its statements."""
    page = Path(__file__).resolve().parents[1] / "docs/api/benchmarks.md"
    names: dict[str, Any] = {}
    for block in re.findall(r"```python\n(.*?)\n```", page.read_text(), re.DOTALL):
        exec(block, names)  # ruff: ignore[exec-builtin] -- trusted repository page
    assert 0 <= names["missed"] <= names["truth"].pareto.sum()
    errors = names["peak_error"]
    assert errors["around_peak"] < errors["weekly"]
    assert len(set(names["fixture"].costs.values())) == 1
    assert all(
        np.shares_memory(a, b) is False
        for a, b in itertools.combinations(names["fixture"].observations.values(), 2)
    )
