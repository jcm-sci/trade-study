"""A non-ODE fidelity campaign using the existing grid runner and cache.

This tiny sample-mean illustration measures execution cost, not selection error
rates or a budget-matched allocation benchmark. No new scheduler is involved.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from trade_study import Direction, Observable, run_grid
from trade_study.fidelity import (
    FidelityAttempt,
    FidelityContext,
    FidelityCost,
    FidelityPromotion,
    FidelityTask,
    fidelity_budget,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray


class _ManufacturedError(RuntimeError):
    """A deliberate callback refusal used only in the adverse teaching panel."""


class _Mean:
    def generate(
        self, config: dict[str, Any], *, rep: int = 0
    ) -> tuple[float, NDArray[np.float64]]:
        if config.get("deliberate_failure"):
            msg = "Deliberate manufactured callback failure"
            raise _ManufacturedError(msg)
        rng = np.random.default_rng(
            np.random.SeedSequence([2026, config["stream"], rep])
        )
        return 0.0, rng.normal(size=config["samples"])


class _Error:
    def score(
        self, truth: float, observed: NDArray[np.float64], config: dict[str, Any]
    ) -> dict[str, float]:
        return {"error": float((observed.mean() + config["offset"] - truth) ** 2)}


def _write(path: Path, value: object) -> str:
    payload = (
        json.dumps(value, sort_keys=True, allow_nan=False, indent=2) + "\n"
    ).encode()
    with path.open("xb") as stream:
        stream.write(payload)
    return "sha256:" + sha256(payload).hexdigest()


def _phase(
    directory: Path, tasks: tuple[FidelityTask, ...], grid: list[dict[str, Any]]
) -> tuple[list[FidelityAttempt], FidelityCost, NDArray[np.float64]]:
    started = time.perf_counter()
    directory.mkdir()
    # Existing cache and checkpoint mechanisms retain their native identities.
    results = run_grid(
        _Mean(),
        _Error(),
        grid,
        [Observable("error", Direction.MINIMIZE)],
        n_reps=3,
        cache=tasks[0].cache(directory / "cache.sqlite"),
        checkpoint_path=directory / "checkpoint.sqlite",
        checkpoint_key=tasks[0].execution_revision,
    )
    reference = _write(
        directory / "results.json",
        {
            "scores": results.scores.tolist(),
            "configs": results.configs,
            "metadata": results.metadata,
        },
    )
    attempts = []
    by_address = {(t.configuration, t.replicate_id): t for t in tasks}
    for metadata in results.metadata:
        config_id = str(grid[int(metadata["design_point"])]["configuration"])
        task = by_address[config_id, int(metadata["rep"])]
        attempts.append(
            FidelityAttempt(
                task.task_id,
                task.requested_fidelity,
                "success",
                float(metadata["wall_seconds"]),
                reference,
            )
        )
    elapsed = time.perf_counter() - started
    attempt_cost = sum(a.wall_seconds or 0.0 for a in attempts)
    overhead = FidelityCost(
        tasks[0].phase + "-overhead",
        tasks[0].phase,
        max(0.0, elapsed - attempt_cost),
        reference,
    )
    return attempts, overhead, np.asarray(results.scores[:, 0], dtype=np.float64)


_PLANNED_COST_IDS = (
    "preparation",
    "screen-overhead",
    "final-overhead",
    "selection-and-campaign-overhead",
)


def _prepare(
    directory: Path, started: float
) -> tuple[
    tuple[FidelityTask, ...],
    list[dict[str, Any]],
    FidelityCost,
]:
    source = "sha256:" + sha256(Path(__file__).read_bytes()).hexdigest()
    context = FidelityContext(
        source,
        "iid-normal-0-1-v1",
        source,
        "normal sample-v1",
        "squared-error-of-mean-v1",
        "three-independent-replicates-v1",
        "n64-v1",
    )
    configurations = [
        {"configuration": "unbiased", "offset": 0.0},
        {"configuration": "shifted", "offset": 0.25},
    ]
    development = tuple(
        FidelityTask(
            context,
            f"screen-{c['configuration']}-{rep}",
            str(c["configuration"]),
            "screen",
            None,
            "n4-v1",
            "development",
            rep,
            "screening",
        )
        for c in configurations
        for rep in range(3)
    )
    _write(directory / "planned-development.json", [asdict(t) for t in development])
    _write(directory / "planned-costs.json", _PLANNED_COST_IDS)
    return (
        development,
        configurations,
        FidelityCost(
            "preparation",
            "preparation",
            time.perf_counter() - started,
            source,
        ),
    )


def _validate_selected(
    directory: Path,
    development: tuple[FidelityTask, ...],
    configurations: list[dict[str, Any]],
    scores: NDArray[np.float64],
) -> tuple[tuple[FidelityTask, ...], list[FidelityAttempt], FidelityCost]:
    # Rule fixed in source before evaluation: lowest mean error; first wins ties.
    winner = int(np.argmin(scores.reshape(len(configurations), 3).mean(axis=1)))
    selected = str(configurations[winner]["configuration"])
    final = tuple(
        FidelityTask(
            development[0].context,
            f"final-{selected}-{rep}",
            selected,
            "final",
            f"screen-{selected}-{rep}",
            "n64-v1",
            "independent-final",
            rep,
            "validation",
        )
        for rep in range(3)
    )
    plan = FidelityPromotion(
        development,
        (selected,),
        "lowest-mean-error; first-config-ties-v1",
        "independent-final",
        final,
    )
    frozen_path = directory / "promotion.json"
    plan.freeze(frozen_path)
    plan.validate_final(final, frozen_path)
    _write(directory / "planned-final.json", [asdict(t) for t in final])
    attempts, overhead, _ = _phase(
        directory / "final",
        final,
        [{**configurations[winner], "samples": 64, "stream": 2}],
    )
    return final, attempts, overhead


def _finish(
    directory: Path,
    started: float,
    tasks: tuple[FidelityTask, ...],
    attempts: list[FidelityAttempt],
    charged: tuple[FidelityCost, ...],
) -> dict[str, object]:
    charged_seconds = sum(a.wall_seconds or 0.0 for a in attempts)
    charged_seconds += sum(c.wall_seconds or 0.0 for c in charged)
    costs = (
        *charged,
        FidelityCost(
            "selection-and-campaign-overhead",
            "campaign",
            max(0.0, time.perf_counter() - started - charged_seconds),
            tasks[0].context.model_revision,
        ),
    )
    report = fidelity_budget(tasks, attempts, costs, planned_cost_ids=_PLANNED_COST_IDS)
    _write(directory / "attempts.json", [asdict(a) for a in attempts])
    _write(directory / "costs.json", [asdict(c) for c in costs])
    _write(directory / "budget.json", asdict(report))
    return asdict(report)


def _adverse_controls(directory: Path, context: FidelityContext) -> None:
    """Keep failure, unknown-cost and fallback records in a separate panel.

    Raises:
        RuntimeError: The manufactured accounting contract changes.
    """
    directory.mkdir()
    tasks, attempts = [], []
    for index, name in enumerate(("failed", "unknown-cost", "fallback")):
        task = FidelityTask(
            context,
            name,
            name,
            "adverse-control",
            None,
            "n64-v1",
            "adverse-control",
            index,
            "validation",
        )
        tasks.append(task)
        configuration = {
            "samples": 4 if name == "fallback" else 64,
            "stream": 3,
            "deliberate_failure": name == "failed",
        }
        started = time.perf_counter()
        try:
            truth, observed = _Mean().generate(configuration, rep=index)
            raw = {"truth": truth, "observed": observed.tolist()}
            status = "success"
        except _ManufacturedError as error:
            raw = {"failure": str(error)}
            status = "failed"
        elapsed = time.perf_counter() - started
        reference = _write(
            directory / f"{name}.json", {"configuration": configuration, **raw}
        )
        attempts.append(
            FidelityAttempt(
                task.task_id,
                "n4-v1" if name == "fallback" else "n64-v1",
                status,
                None if name == "unknown-cost" else elapsed,
                reference,
            )
        )
    report = fidelity_budget(tasks, attempts, planned_cost_ids=())
    # These are designed adverse facts, not accepted target-fidelity results.
    if (
        report.planned,
        report.failed,
        report.unknown_costs,
        report.non_target_validation,
    ) != (3, 1, 1, 1) or report.complete_budget:
        msg = "Adverse control accounting changed"
        raise RuntimeError(msg)
    _write(directory / "tasks.json", [asdict(task) for task in tasks])
    _write(directory / "attempts.json", [asdict(attempt) for attempt in attempts])
    _write(directory / "budget.json", asdict(report))


def run_example(directory: Path) -> dict[str, object]:
    """Select on development data and freeze before independent target evaluation.

    Returns:
        Planned denominators and measured costs through final execution, excluding
        interpreter/import startup and the three final reporting-file writes.
    """
    started = time.perf_counter()
    directory.mkdir(parents=True, exist_ok=False)
    development, configurations, preparation = _prepare(directory, started)
    attempts, overhead, scores = _phase(
        directory / "screen",
        development,
        [{**c, "samples": 4, "stream": 1} for c in configurations],
    )
    final, final_attempts, final_overhead = _validate_selected(
        directory, development, configurations, scores
    )
    report = _finish(
        directory,
        started,
        (*development, *final),
        [*attempts, *final_attempts],
        (preparation, overhead, final_overhead),
    )
    _adverse_controls(directory / "adverse-controls", development[0].context)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(run_example(parser.parse_args().directory))
