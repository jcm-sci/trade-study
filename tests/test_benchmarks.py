"""Benchmark fixtures with known ground truth (issue #280)."""

from __future__ import annotations

import dataclasses
import itertools
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from trade_study import (
    WeightDomain,
    add_cheap_source,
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
        fixtures[0].sample(1, seed=s).scores[0] - fixtures[0].means[0]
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


@pytest.mark.parametrize("k", [2, 3, 4])
@pytest.mark.parametrize("ranked", [False, True])
def test_two_source_truth_matches_brute_force(k: int, *, ranked: bool) -> None:
    """Adequate weights and the largest regret agree with sampled weights."""
    problem = gaussian_selection(8, k, seed=k)
    # These seeds give sources that are adequate for a part of both domains.
    fixture = add_cheap_source(problem, bias=2.5, seed={2: 1, 3: 6, 4: 6}[k])
    domain = WeightDomain.ranked(list(range(k)), k) if ranked else None
    truth = fixture.truth(domain=domain, epsilon=0.1)
    w = np.random.default_rng(0).dirichlet(np.ones(k), size=200_000)
    if ranked:
        w = w[np.all(np.diff(w, axis=1) <= 0, axis=1)]
    choice = (w @ fixture.cheap.means.T).argmin(axis=1)
    losses = w @ fixture.reference.means.T
    regret = losses[np.arange(len(w)), choice] - losses.min(axis=1)
    share = np.mean(regret <= 0.1)
    assert 0.05 < share < 0.95
    error = 4 * np.hypot(np.sqrt(share * (1 - share) / len(w)), truth.standard_error)
    assert abs(truth.adequate_probability - share) < error
    assert (truth.standard_error == 0) is (k < 4)
    if k == 4:
        p = truth.adequate_probability
        assert truth.standard_error == pytest.approx(np.sqrt(p * (1 - p) / 200_000))
    assert regret.max() <= truth.worst_regret + 1e-12
    assert regret.max() > 0.85 * truth.worst_regret
    for i, vertices in enumerate(truth.adequate_cells):
        assert (len(vertices) > 0) or np.mean((choice == i) & (regret <= 0.1)) < 1e-3
        if len(vertices):
            inside = vertices.mean(axis=0)
            assert (fixture.cheap.means @ inside).argmin() == i
            loss = fixture.reference.means @ inside
            assert loss[i] - loss.min() <= 0.1 + 1e-12


@pytest.mark.parametrize("k", [2, 3, 4])
def test_cheap_source_without_differential_bias_is_always_adequate(k: int) -> None:
    """A bias that all alternatives share changes no decision, also with ties."""
    for problem in (gaussian_selection(7, k, seed=1), tied_selection(k)):
        for bias in (0.0, np.full(problem.means.shape, 4.0)):
            truth = add_cheap_source(problem, bias=bias).truth()
            assert truth.adequate_probability == pytest.approx(1.0, abs=1e-12)
            assert truth.worst_regret == pytest.approx(0.0, abs=1e-12)


def test_duplicates_in_the_cheap_source_count_once_with_the_lowest_index() -> None:
    """Their order matters, because they differ in the reference."""
    reference = np.array([[0.0, 2.0], [2.0, 0.0], [3.0, 3.0]])
    cheap = np.array([[1.0, 1.0], [1.0, 1.0], [5.0, 5.0]])
    for order, chosen in (([0, 1, 2], [0.0, 2.0]), ([1, 0, 2], [2.0, 0.0])):
        means = reference[order]
        problem = dataclasses.replace(gaussian_selection(3, 2, seed=0), means=means)
        fixture = add_cheap_source(problem, bias=cheap - means)
        np.testing.assert_array_equal(fixture.bias, cheap - means)
        truth = fixture.truth(epsilon=0.5)
        assert truth.cheap.regions.duplicates == [(0, 1)]
        assert truth.reference.regions.duplicates == []
        # The first one is the best for half of the weights, with a margin of 0.5.
        assert truth.adequate_probability == pytest.approx(0.625)
        assert truth.worst_regret == pytest.approx(2.0)
        assert [len(v) for v in truth.adequate_cells] == [2, 0, 0]
        np.testing.assert_array_equal(means[0], chosen)
        np.testing.assert_array_equal(truth.reference.pareto, [True, True, False])
        for source in (truth.cheap, truth.reference):
            assert source.regions.epsilon == pytest.approx(0.5)


def test_dominated_alternatives_do_not_limit_the_size() -> None:
    """Their comparisons are implied, so the truth stays within reach."""
    problem = gaussian_selection(720, 3, seed=0)
    truth = add_cheap_source(problem, bias=0.5).truth(epsilon=0.1)
    assert 0.5 < truth.adequate_probability < 1


@pytest.mark.parametrize("seed", range(8))
def test_bias_bounds_the_regret(seed: int) -> None:
    """The bias is the largest contrast, which no regret can exceed."""
    fixture = add_cheap_source(gaussian_selection(9, 3, seed=seed), bias=0.7, seed=seed)
    assert np.ptp(fixture.bias, axis=0).max() == pytest.approx(0.7, abs=1e-12)
    truth = fixture.truth(epsilon=0.7)
    assert truth.worst_regret <= 0.7 + 1e-12
    assert truth.adequate_probability == pytest.approx(1.0, abs=1e-12)


def test_misleading_source_is_never_adequate() -> None:
    """A source that reverses the order leads to the worst alternative."""
    means = np.array([[0.0, 0.0], [1.0, 2.0]])
    problem = dataclasses.replace(gaussian_selection(2, 2, seed=0), means=means)
    fixture = add_cheap_source(problem, bias=means[::-1] - means)
    for epsilon, share in ((0.5, 0.0), (1.25, 0.25), (2.0, 1.0)):
        truth = fixture.truth(epsilon=epsilon)
        assert truth.adequate_probability == pytest.approx(share)
        assert truth.worst_regret == pytest.approx(2.0)
        assert [len(v) for v in truth.adequate_cells] == [0, 2 if share else 0]


@pytest.mark.parametrize("paired", [True, False])
def test_two_source_noise_has_the_stated_correlations(*, paired: bool) -> None:
    """Sources share noise for the same alternative and replicate."""
    problem = gaussian_selection(
        2,
        2,
        seed=0,
        noise_sd=2.0,
        objective_correlation=0.3,
        alternative_correlation=0.6,
    )
    fixture = add_cheap_source(
        problem, bias=1.0, source_correlation=-0.7, noise_ratio=1.5
    )
    n = 40_000
    tables = fixture.sample(n, seed=3, paired=paired)
    noise = [
        (tables[name].scores.reshape(2, n, 2) - source.means[:, None])
        .transpose(1, 0, 2)
        .reshape(n, 4)
        for name, source in (("reference", problem), ("cheap", fixture.cheap))
    ]
    across = np.array([[1.0, 0.6], [0.6, 1.0]]) if paired else np.eye(2)
    block = np.kron(across, [[1.0, 0.3], [0.3, 1.0]])
    expected = np.kron([[4.0, -0.7 * 6.0], [-0.7 * 6.0, 9.0]], block)
    actual = np.cov(np.hstack(noise), rowvar=False)
    np.testing.assert_allclose(actual, expected, atol=0.25)


def test_extra_cheap_rows_are_independent_of_paired_rows() -> None:
    """A mean estimated from them has no error in common with the paired rows."""
    problem = gaussian_selection(2, 2, seed=0, alternative_correlation=0.0)
    fixture = add_cheap_source(problem, bias=1.0, source_correlation=0.9)
    n = 20_000
    tables = fixture.sample(n, seed=3, extra_cheap=n)
    cheap = tables["cheap"].scores.reshape(2, 2 * n, 2)
    reference = tables["reference"].scores.reshape(2, n, 2)
    for i in range(2):
        for j in range(2):
            extra = cheap[i, n:, j]
            assert abs(np.corrcoef(extra, cheap[i, :n, j])[0, 1]) < 0.03
            assert abs(np.corrcoef(extra, reference[i, :, j])[0, 1]) < 0.03


@pytest.mark.parametrize("paired", [True, False])
def test_extra_cheap_rows_change_nothing_else(*, paired: bool) -> None:
    """Rows are matched by alternative and replicate, and extra rows have no match."""
    problem = gaussian_selection(3, 2, seed=0)
    fixture = add_cheap_source(problem, bias=1.0)
    plain = fixture.sample(4, seed=9, paired=paired)
    more = fixture.sample(4, seed=9, extra_cheap=5, paired=paired)
    alone = problem.sample(4, seed=9, paired=paired)
    np.testing.assert_array_equal(more["reference"].scores, alone.scores)
    np.testing.assert_array_equal(plain["reference"].scores, alone.scores)

    def rows(table: Any) -> dict[tuple[int, int], list[float]]:
        keys = [(m["design_point"], m["rep"]) for m in table.metadata]
        assert len(set(keys)) == len(keys)
        return dict(zip(keys, table.scores.tolist(), strict=True))

    assert rows(plain["cheap"]).keys() == rows(plain["reference"]).keys()
    assert rows(plain["cheap"]).items() <= rows(more["cheap"]).items()
    extra = rows(more["cheap"]).keys() - rows(more["reference"]).keys()
    assert len(extra) == 15
    replicates = [r for _, r in rows(more["cheap"])]
    assert len(set(replicates)) == (9 if paired else 27)
    assert {m["source"] for m in more["cheap"].metadata} == {"cheap"}


def test_two_source_fixture_rebuilds_from_its_record() -> None:
    """The specification holds all arguments."""
    problem = gaussian_selection(4, 3, seed=1)
    for bias in (0.4, np.arange(12.0).reshape(4, 3)):
        fixture = add_cheap_source(
            problem, bias=bias, seed=6, noise_ratio=0.5, costs=(2.0, 7.0)
        )
        again = add_cheap_source(problem, **fixture.specification)  # type: ignore[arg-type]
        np.testing.assert_array_equal(again.cheap.means, fixture.cheap.means)
        assert again.costs == fixture.costs == {"cheap": 2.0, "reference": 7.0}
        a, b = (f.sample(3, seed=0)["cheap"].scores for f in (fixture, again))
        np.testing.assert_array_equal(a, b)
    assert not np.array_equal(
        add_cheap_source(problem, bias=1.0, seed=0).bias,
        add_cheap_source(problem, bias=1.0, seed=1).bias,
    )
    single = add_cheap_source(gaussian_selection(1, 2, seed=0), bias=1.0)
    np.testing.assert_array_equal(single.bias, 0.0)


@pytest.mark.parametrize(
    "arguments",
    [
        {"bias": -1.0},
        {"bias": np.inf},
        {"bias": np.zeros(3)},
        {"bias": np.full((3, 2), np.nan)},
        {"source_correlation": 1.1},
        {"source_correlation": np.nan},
        {"noise_ratio": -0.1},
        {"costs": (0.0, 1.0)},
        {"costs": (1.0, np.inf)},
        {"costs": (1.0, 2.0, 3.0)},
    ],
)
def test_invalid_cheap_sources_are_refused(arguments: dict[str, Any]) -> None:
    """Each setting is checked."""
    problem = gaussian_selection(3, 2, seed=0)
    with pytest.raises(ValueError, match=r"bias|correlation|ratio|costs"):
        add_cheap_source(problem, **{"bias": 1.0, **arguments})
    fixture = add_cheap_source(problem, bias=1.0)
    for sizes in ({"n_reps": 0}, {"n_reps": 1, "extra_cheap": -1}):
        with pytest.raises(ValueError, match="n_reps"):
            fixture.sample(seed=0, **sizes)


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
    answer = names["answer"]
    assert 0 < answer.adequate_probability <= 1
    assert answer.worst_regret <= 0.6
    assert names["spent"] == pytest.approx(8 * (220 * 1.0 + 20 * 10.0))
    assert names["optimal"] == [8, 18]
    errors = names["peak_error"]
    assert errors["around_peak"] < errors["weekly"]
    assert len(set(names["fixture"].costs.values())) == 1
    assert all(
        np.shares_memory(a, b) is False
        for a, b in itertools.combinations(names["fixture"].observations.values(), 2)
    )
