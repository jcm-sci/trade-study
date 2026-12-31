"""Choose a sampling schedule from posterior snapshots, and test the choice.

Synthetic trajectories rise and fall with an unknown onset, growth rate and peak
level. Each schedule observes the same trajectories at different times. For every
trajectory and schedule this example

1. fits the three features by importance sampling from their prior,
2. writes the weighted posterior as an op_infer snapshot,
3. reads it back, checks its provenance and scores it against the known features,
4. compares the schedules, and asks how often another set of trajectories would
   have led to a different choice.

It needs op_infer with its ``arviz`` extra and uses only NumPy on the CPU.
"""

from __future__ import annotations

import argparse
import json
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from op_infer.adapters.arviz import write_netcdf
from op_infer.posterior import (
    ArtifactReference,
    BackendVersion,
    Coordinate,
    LikelihoodTargetReference,
    Posterior,
    Provenance,
    Qualification,
    SampledVariable,
)

from trade_study import (
    Direction,
    Observable,
    __version__,
    decision_margins,
    decision_stability,
    load_posterior_draws,
    paired_schedules,
    preference_regions,
    publish_result_bundle,
    replicate_stability,
    run_grid,
    trajectory_level,
)

if TYPE_CHECKING:
    from trade_study.benchmarks import ScheduleFixture

SCHEDULES = {
    "early": [1, 2, 3, 4, 5, 6],
    "spread": [2, 4, 6, 8, 10, 12],
    "sparse": [4, 6, 9],
}
FEATURES = ("onset", "growth_rate", "peak_level")
# Scores are divided by the values that count as equally bad, so that weights
# compare like with like: a 0.5 time-unit onset error, a 0.5 level error, 6 samples.
OBSERVABLES = [
    Observable("onset_crps", Direction.MINIMIZE),
    Observable("peak_crps", Direction.MINIMIZE),
    Observable("samples", Direction.MINIMIZE),
]
SCALES = np.array([0.5, 0.5, 6.0])


def reference(content: object, kind: str) -> ArtifactReference:
    """Identify a declaration by its canonical JSON.

    Returns:
        Content reference.
    """
    payload = json.dumps(content, sort_keys=True).encode()
    return ArtifactReference.from_bytes(payload, kind=kind)


def expected_provenance(
    fixture: ScheduleFixture, schedule: str, rep: int, n_draws: int
) -> Provenance:
    """Declare what a snapshot must be, without reading it.

    Returns:
        Provenance of one trajectory's posterior under one schedule.
    """
    prior = {"medians": fixture.medians, "log_sds": fixture.log_sds}
    data = {
        "times": fixture.schedules[schedule].tolist(),
        # the values themselves, because a seed does not identify them alone
        "levels": fixture.observations[schedule][rep].tolist(),
    }
    model = {"decay_rate": fixture.decay_rate, "noise_sd": fixture.noise_sd}
    target = reference({"prior": prior, "data": data, "model": model}, "target-v1")
    source = ArtifactReference.from_bytes(Path(__file__).read_bytes(), kind="source")
    return Provenance(
        schema_version=1,
        prior=reference(prior, "lognormal-prior-v1"),
        design=reference(data, "schedule-data-v1"),
        simulator=reference(model, "piecewise-trajectory-v1"),
        target=LikelihoodTargetReference(
            kind="analytic",
            intended=target,
            evaluated=target,
            qualification=Qualification(
                status="unqualified",
                scope=target,
                reason="Synthetic demonstration",
                evidence=(),
            ),
        ),
        numerical=None,
        estimator_stage="importance_sampling",
        estimator_settings=reference(
            {"n_draws": n_draws, "seed": [fixture.seed, rep, 1]}, "prior-proposal-v1"
        ),
        backend_versions=tuple(
            BackendVersion(name=name, version=number)
            for name, number in (
                ("numpy", version("numpy")),
                ("op_infer", version("op_infer")),
                ("trade_study", __version__),
            )
        ),
        commit=source,
    )


class ScheduleWorld:
    """Fit one trajectory under one schedule and write the posterior."""

    def __init__(self, fixture: ScheduleFixture, folder: Path, n_draws: int) -> None:
        """Keep the shared trajectories and where snapshots go."""
        self.fixture = fixture
        self.folder = folder
        self.n_draws = n_draws

    def generate(
        self, config: dict[str, Any], *, rep: int = 0
    ) -> tuple[np.ndarray, tuple[Path, Provenance]]:
        """Write a weighted posterior snapshot.

        Returns:
            True features, and the snapshot path with its expected provenance.
        """
        fixture, name = self.fixture, config["schedule"]
        # the same prior draws serve every schedule, which pairs their errors
        rng = np.random.default_rng([fixture.seed, rep, 1])
        draws = np.array(fixture.medians) * np.exp(
            np.array(fixture.log_sds) * rng.standard_normal((self.n_draws, 3))
        )
        levels = trajectory_level(
            fixture.schedules[name], draws, decay_rate=fixture.decay_rate
        )
        misfit = (fixture.observations[name][rep] - levels) / fixture.noise_sd
        provenance = expected_provenance(fixture, name, rep, self.n_draws)
        posterior = Posterior(
            draws=tuple(
                SampledVariable(feature, draws[None, :, column].copy())
                for column, feature in enumerate(FEATURES)
            ),
            coordinates=(
                Coordinate(name="chain", labels=(0,)),
                Coordinate(name="draw", labels=tuple(range(self.n_draws))),
            ),
            provenance=provenance,
            # proposing from the prior leaves the likelihood as the weight
            sample_stats=(
                SampledVariable("log_weight", -0.5 * (misfit**2).sum(axis=1)[None]),
            ),
        )
        path = self.folder / f"{name}-{rep}.nc"
        write_netcdf(posterior, path)
        return fixture.features[rep], (path, provenance)


class SnapshotScorer:
    """Score snapshots for recovery and coverage, and keep their identities.

    The records live in this object, so run the grid in one process. With
    ``n_jobs > 1`` the workers' records would be lost.
    """

    def __init__(self, fixture: ScheduleFixture) -> None:
        """Start without records."""
        self.fixture = fixture
        self.records: list[dict[str, Any]] = []
        self.checks: list[dict[str, float]] = []

    def score(
        self,
        truth: np.ndarray,
        observations: tuple[Path, Provenance],
        config: dict[str, Any],
    ) -> dict[str, float]:
        """Read one snapshot and score it against the known features.

        Returns:
            Recovery of two features and the number of samples taken.
        """
        path, expected = observations
        posterior = load_posterior_draws(path, expected=expected)
        self.records.append({"file": path.name, **posterior.provenance})
        known = dict(zip(FEATURES, truth, strict=True))
        self.checks.append({
            "effective_sample_size": posterior.effective_sample_size,
            **{
                f"{name}_covered": posterior.score("coverage", name, value, level=0.8)
                for name, value in known.items()
            },
        })
        return {
            "onset_crps": posterior.score("crps", "onset", known["onset"]),
            "peak_crps": posterior.score("crps", "peak_level", known["peak_level"]),
            "samples": float(self.fixture.costs[config["schedule"]]),
        }


def main(folder: Path, n_trajectories: int = 40, n_draws: int = 8000) -> dict[str, Any]:
    """Run the comparison and publish its result bundle.

    Returns:
        Summary that is also printed as JSON.
    """
    snapshots = folder / "snapshots"
    snapshots.mkdir(parents=True)
    fixture = paired_schedules(
        SCHEDULES, n_trajectories=n_trajectories, seed=2027, noise_sd=0.8
    )
    scorer = SnapshotScorer(fixture)
    results = run_grid(
        ScheduleWorld(fixture, snapshots, n_draws),
        scorer,
        [{"schedule": name} for name in SCHEDULES],
        OBSERVABLES,
        n_reps=n_trajectories,
    )
    publish_result_bundle(
        results,
        folder / "results",
        observables=OBSERVABLES,
        provenance={"posteriors": scorer.records, "score_scales": SCALES.tolist()},
    )

    names = list(SCHEDULES)
    results.scores /= SCALES
    means = results.aggregate_replicates().scores
    regions = preference_regions(means, OBSERVABLES)
    equal = decision_margins(means, OBSERVABLES, [1, 1, 1])
    single = replicate_stability(means, results, OBSERVABLES)
    resampled = replicate_stability(means, results, OBSERVABLES, n_boot=200)
    # what would be recommended if sampling were free?
    free = means.copy()
    free[:, 2] = 0
    unpriced = decision_stability(means, free, OBSERVABLES)
    covered = {
        name: float(np.mean([check[f"{name}_covered"] for check in scorer.checks]))
        for name in FEATURES
    }
    summary = {
        "scaled_scores": {
            name: row.round(3).tolist() for name, row in zip(names, means, strict=True)
        },
        "share_of_preferences": dict(
            zip(names, regions.probability.round(3).tolist(), strict=True)
        ),
        "choice_at_equal_weights": names[int(equal.choice[0])],
        "margin_at_equal_weights": round(float(equal.margin[0]), 4),
        "changed_choice": {
            "one_trajectory": round(single.estimates["change_probability"], 3),
            f"mean_of_{n_trajectories}": round(
                resampled.estimates["change_probability"], 3
            ),
            "ignoring_sample_cost": round(unpriced.change_probability, 3),
        },
        "mean_regret": {
            "one_trajectory": round(single.estimates["feasible_mean_regret"], 4),
            f"mean_of_{n_trajectories}": round(
                resampled.estimates["feasible_mean_regret"], 4
            ),
            "ignoring_sample_cost": round(unpriced.mean_regret, 4),
        },
        "coverage_of_80_percent_intervals": {
            name: round(value, 3) for name, value in covered.items()
        },
        "smallest_effective_sample_size": round(
            min(c["effective_sample_size"] for c in scorer.checks), 1
        ),
    }
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="new output folder")
    main(parser.parse_args().folder)
