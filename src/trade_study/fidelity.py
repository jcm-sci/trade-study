"""Bounded declared fidelity, promotion and budget records; no scheduler.

References and stream namespaces are caller declarations, not authentication of
scientific equivalence or random independence. Existing runners own execution.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from hashlib import sha256
from math import isfinite
from numbers import Real
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from .cache import EvaluationCache

if TYPE_CHECKING:
    from collections.abc import Sequence


def _label(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _seconds(value: object) -> bool:
    return value is None or (
        not isinstance(value, bool)
        and isinstance(value, Real)
        and isfinite(value)
        and float(value) >= 0
    )


def _json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


@dataclass(frozen=True)
class FidelityContext:
    """Behavior and scientific meaning shared by declared fidelity stages.

    Use exact retained source/data/score references. ``model_revision`` must cover
    every implementation and behavior input; requested fidelity separately names
    the numerical settings. Equal declarations do not prove equivalent models.
    """

    model_revision: str
    data_revision: str
    score_revision: str
    observation_definition: str
    objective_definition: str
    replication_policy: str
    target_fidelity: str

    def __post_init__(self) -> None:
        """Require nonempty, explicit context references.

        Raises:
            ValueError: A reference is absent.
        """
        if not all(_label(value) for value in asdict(self).values()):
            msg = "Fidelity context references must be nonempty strings"
            raise ValueError(msg)

    @property
    def revision(self) -> str:
        """Canonical cache/checkpoint revision including all declared context."""
        return "sha256:" + sha256(_json(asdict(self)).encode()).hexdigest()


@dataclass(frozen=True)
class FidelityTask:
    """One planned runner evaluation, including its replication and parent identity.

    ``configuration`` identifies retained configuration bytes; it is not a
    replacement for the actual config passed to the existing runner. Streams name
    random experiments and must be implemented by the caller's simulator.
    """

    context: FidelityContext
    task_id: str
    configuration: str
    phase: str
    parent_task: str | None
    requested_fidelity: str
    stream_namespace: str
    replicate_id: int
    role: Literal["screening", "tuning", "validation"]

    def __post_init__(self) -> None:
        """Validate identities without running a simulator.

        Raises:
            ValueError: A task identity, role or replicate address is invalid.
        """
        labels = (
            self.task_id,
            self.configuration,
            self.phase,
            self.requested_fidelity,
            self.stream_namespace,
        )
        if (
            not isinstance(self.context, FidelityContext)
            or not all(map(_label, labels))
            or (self.parent_task is not None and not _label(self.parent_task))
        ):
            msg = "Invalid fidelity task identity, role or replicate"
            raise ValueError(msg)
        if (
            type(self.replicate_id) is not int
            or self.replicate_id < 0
            or self.role not in {"screening", "tuning", "validation"}
        ):
            msg = "Invalid fidelity task role or replicate"
            raise ValueError(msg)

    @property
    def identity(self) -> str:
        """Stable task identity for existing task/dependency and artifact records."""
        return "sha256:" + sha256(_json(asdict(self)).encode()).hexdigest()

    @property
    def evaluation_address(self) -> tuple[str, str, str, str, int]:
        """Actual declared evaluation address, independent of task labels/parents."""
        return (
            self.context.revision,
            self.configuration,
            self.requested_fidelity,
            self.stream_namespace,
            self.replicate_id,
        )

    @property
    def execution_revision(self) -> str:
        """Checkpoint revision for one context/fidelity/random-stream stage.

        Existing runners additionally bind actual configurations and replicates.
        """
        payload = (
            self.context.revision,
            self.requested_fidelity,
            self.stream_namespace,
        )
        return "sha256:" + sha256(_json(payload).encode()).hexdigest()

    def cache(self, path: str | Path) -> EvaluationCache:
        """Bind the existing cache to behavior, requested fidelity and randomness.

        The runner still keys actual configurations and replicate numbers. Actual
        fidelity is a result property: never treat a fallback result as target
        validation merely because its requested-fidelity cache key matches.

        Returns:
            Existing EvaluationCache with an explicit fidelity context.
        """
        return EvaluationCache(
            path,
            revision=self.execution_revision,
            replicate_namespace=self.stream_namespace,
            fidelity=self.requested_fidelity,
        )


@dataclass(frozen=True)
class FidelityAttempt:
    """One outcome, including failed/timeout cost and the raw result reference.

    Unknown cost is ``None`` and prevents a complete-budget claim. Cost includes
    this attempt's compilation, execution and fitting as applicable; do not count
    a shared setup charge here if it also has a separate ``FidelityCost`` row.
    """

    task_id: str
    actual_fidelity: str
    status: Literal["success", "failed", "timeout"]
    wall_seconds: float | None
    artifact_reference: str

    def __post_init__(self) -> None:
        """Refuse invalid records while allowing explicitly unknown costs.

        Raises:
            ValueError: Status, cost or identities are invalid.
        """
        if (
            not all(
                map(
                    _label,
                    (self.task_id, self.actual_fidelity, self.artifact_reference),
                )
            )
            or self.status not in {"success", "failed", "timeout"}
            or not _seconds(self.wall_seconds)
        ):
            msg = "Invalid fidelity attempt status, identity or cost"
            raise ValueError(msg)


@dataclass(frozen=True)
class FidelityCost:
    """One separately charged setup/training/calibration cost, paid exactly once.

    Failed or timed-out preparation must also receive a row. Its raw reference
    explains its outcome. Unknown cost prevents a complete-budget claim.
    """

    cost_id: str
    phase: str
    wall_seconds: float | None
    artifact_reference: str

    def __post_init__(self) -> None:
        """Validate a separate cost row.

        Raises:
            ValueError: Identities or cost are invalid.
        """
        if not all(
            map(_label, (self.cost_id, self.phase, self.artifact_reference))
        ) or not _seconds(self.wall_seconds):
            msg = "Invalid separate fidelity cost"
            raise ValueError(msg)


@dataclass(frozen=True)
class FidelityPromotion:
    """A frozen declared selection rule and final-validation boundary.

    Freeze this record before invoking final callbacks. The retained criterion
    and selected configuration references describe the caller's decision; this
    record does not select designs or certify uncertainty-driven stopping.
    """

    development: tuple[FidelityTask, ...]
    selected_configurations: tuple[str, ...]
    criterion_reference: str
    final_stream_namespace: str
    validation: tuple[FidelityTask, ...]

    def __post_init__(self) -> None:
        """Detach tasks/configurations and require a new final random experiment.

        Raises:
            ValueError: Development/selection identities or independence are invalid.
            TypeError: Selected configurations are a bare string instead of a sequence.
        """
        if isinstance(self.selected_configurations, (str, bytes)):
            msg = "Invalid promotion selection sequence"
            raise TypeError(msg)
        tasks, configurations = (
            tuple(self.development),
            tuple(self.selected_configurations),
        )
        object.__setattr__(self, "development", tasks)
        object.__setattr__(self, "selected_configurations", configurations)
        if (
            not tasks
            or any(not isinstance(task, FidelityTask) for task in tasks)
            or any(task.role == "validation" for task in tasks)
        ):
            msg = "Invalid promotion development task registry"
            raise ValueError(msg)
        if (
            isinstance(self.selected_configurations, (str, bytes))
            or not configurations
            or not all(map(_label, configurations))
            or len(set(configurations)) != len(configurations)
            or not set(configurations) <= {task.configuration for task in tasks}
        ):
            msg = "Invalid promotion selection"
            raise ValueError(msg)
        if (
            not _label(self.criterion_reference)
            or not _label(self.final_stream_namespace)
            or self.final_stream_namespace in {task.stream_namespace for task in tasks}
        ):
            msg = "Invalid promotion criterion or reused validation stream"
            raise ValueError(msg)
        final = tuple(self.validation)
        object.__setattr__(self, "validation", final)
        _validate_task_registry((*tasks, *final))
        _validate_final_boundary(
            tasks, final, configurations, self.final_stream_namespace
        )
        require_compatible_fidelity((*tasks, *final))

    def freeze(self, path: str | Path) -> str:
        """Persist the plan exclusively before final callbacks; never overwrite it.

        Returns:
            Hash of the frozen primitive JSON bytes.

        The filesystem raises FileExistsError if an earlier plan occupies the path.
        """
        payload = (_json(asdict(self)) + "\n").encode()
        with Path(path).open("xb") as stream:
            stream.write(payload)
        return "sha256:" + sha256(payload).hexdigest()

    def validate_final(
        self, tasks: Sequence[FidelityTask], frozen_path: str | Path
    ) -> None:
        """Refuse incompatible/unselected/non-target final tasks before execution.

        This checks declarations and frozen bytes, not that a simulator truly
        implements its named stream or that no external data inspection occurred.

        Raises:
            ValueError: Frozen plan, task meanings or final boundaries differ.
        """
        if Path(frozen_path).read_bytes() != (_json(asdict(self)) + "\n").encode():
            msg = "Frozen fidelity promotion differs from the supplied plan"
            raise ValueError(msg)
        if {t.task_id: t for t in tasks} != {
            t.task_id: t for t in self.validation
        } or len(tasks) != len(self.validation):
            msg = "Final tasks differ from the frozen complete validation plan"
            raise ValueError(msg)


def _validate_task_registry(tasks: Sequence[FidelityTask]) -> None:
    """Refuse renamed duplicate evaluations and broken/cyclic parent records.

    Raises:
        ValueError: A task identity/address or parent lineage is invalid.
    """
    registry = {task.task_id: task for task in tasks}
    if len(registry) != len(tasks) or len({t.evaluation_address for t in tasks}) != len(
        tasks
    ):
        msg = "Duplicate fidelity task identity or evaluation address"
        raise ValueError(msg)
    checked: set[str] = set()
    for task in tasks:
        path: set[str] = set()
        current: str | None = task.task_id
        while current is not None and current not in checked:
            if current not in registry or current in path:
                msg = "Missing or cyclic fidelity parent task"
                raise ValueError(msg)
            path.add(current)
            current = registry[current].parent_task
        checked.update(path)


def _validate_final_boundary(
    development: Sequence[FidelityTask],
    final: Sequence[FidelityTask],
    selected: tuple[str, ...],
    stream: str,
) -> None:
    """Check target requests, independent namespaces and selected-config lineage.

    Raises:
        ValueError: Final tasks violate the declared selection boundary.
    """
    parents = {task.task_id: task for task in development}
    if (
        not final
        or {task.configuration for task in final} != set(selected)
        or any(
            task.role != "validation"
            or task.stream_namespace != stream
            or task.requested_fidelity != task.context.target_fidelity
            or task.parent_task not in parents
            or parents[task.parent_task].configuration != task.configuration
            for task in final
        )
    ):
        msg = (
            "Final tasks require selected configuration parents "
            "and independent target fidelity"
        )
        raise ValueError(msg)


def require_compatible_fidelity(tasks: Sequence[FidelityTask]) -> None:
    """Refuse silently different scientific meanings across a proposed comparison.

    Model revisions may change between numerical implementations, but objective,
    observation, data, scoring, replication and intended target must agree.

    Raises:
        ValueError: A comparison combines incompatible declared meanings.
    """
    meanings = {
        (
            t.context.data_revision,
            t.context.score_revision,
            t.context.observation_definition,
            t.context.objective_definition,
            t.context.replication_policy,
            t.context.target_fidelity,
        )
        for t in tasks
    }
    if len(meanings) > 1:
        msg = "Incompatible fidelity objective, observation or target context"
        raise ValueError(msg)


@dataclass(frozen=True)
class FidelityBudget:
    """Complete planned denominators and observed cost, with explicit incompleteness.

    ``observed_seconds`` is only a lower bound if costs/attempts are missing.
    Success counts do not certify numerical accuracy or scientific adequacy.
    """

    planned: int
    success: int
    failed: int
    timeout: int
    missing: int
    unknown_costs: int
    planned_costs: int
    missing_costs: int
    non_target_validation: int
    observed_seconds: float
    complete_budget: bool


def fidelity_budget(
    tasks: Sequence[FidelityTask],
    attempts: Sequence[FidelityAttempt],
    costs: Sequence[FidelityCost] = (),
    *,
    planned_cost_ids: Sequence[str],
) -> FidelityBudget:
    """Account once for every planned task and all separately charged preparation.

    Returns:
        Planned counts and lower-bound observed cost; no success-only denominator.

    Raises:
        ValueError: Task/attempt/cost identities are duplicate or unplanned.
    """
    _validate_task_registry(tasks)
    expected_costs = tuple(planned_cost_ids)
    if (
        isinstance(planned_cost_ids, (str, bytes))
        or not all(map(_label, expected_costs))
        or len(set(expected_costs)) != len(expected_costs)
    ):
        msg = "Planned fidelity cost identities must be unique nonempty strings"
        raise ValueError(msg)
    planned = {task.task_id: task for task in tasks}
    actual = {attempt.task_id: attempt for attempt in attempts}
    if (
        len(planned) != len(tasks)
        or len(actual) != len(attempts)
        or set(actual) - set(planned)
        or len({cost.cost_id for cost in costs}) != len(costs)
        or {cost.cost_id for cost in costs} - set(expected_costs)
    ):
        msg = "Duplicate or unplanned fidelity task, attempt or separate cost"
        raise ValueError(msg)
    missing = len(planned.keys() - actual.keys())
    missing_costs = len(set(expected_costs) - {cost.cost_id for cost in costs})
    recorded_costs = [row.wall_seconds for row in attempts] + [
        row.wall_seconds for row in costs
    ]
    unknown = sum(value is None for value in recorded_costs)
    observed = sum(value for value in recorded_costs if value is not None)
    if not isfinite(observed):
        msg = "Aggregate fidelity cost is nonfinite"
        raise ValueError(msg)
    non_target = sum(
        attempt.status == "success"
        and planned[attempt.task_id].role == "validation"
        and attempt.actual_fidelity != planned[attempt.task_id].context.target_fidelity
        for attempt in attempts
    )
    return FidelityBudget(
        len(tasks),
        sum(a.status == "success" for a in attempts),
        sum(a.status == "failed" for a in attempts),
        sum(a.status == "timeout" for a in attempts),
        missing,
        unknown,
        len(expected_costs),
        missing_costs,
        non_target,
        observed,
        missing == 0 and unknown == 0 and missing_costs == 0,
    )
