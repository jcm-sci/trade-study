"""Declared fidelity semantics, independent final boundaries and full budgets."""

from __future__ import annotations

import json
import runpy
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from trade_study.fidelity import (
    FidelityAttempt,
    FidelityContext,
    FidelityCost,
    FidelityPromotion,
    FidelityTask,
    fidelity_budget,
    require_compatible_fidelity,
)


def _context() -> FidelityContext:
    return FidelityContext(
        "model-v1",
        "data-v1",
        "score-v1",
        "observations-v1",
        "squared-error-minimize-v1",
        "independent-replicates-v1",
        "fine-v1",
    )


def _task() -> FidelityTask:
    return FidelityTask(
        _context(),
        "screen-a-0",
        "configuration-a",
        "screening",
        None,
        "coarse-v1",
        "development-v1",
        0,
        "screening",
    )


def _final() -> FidelityTask:
    return replace(
        _task(),
        task_id="final-a-0",
        phase="final",
        parent_task="screen-a-0",
        requested_fidelity="fine-v1",
        stream_namespace="final-v1",
        role="validation",
    )


def _promotion() -> FidelityPromotion:
    return FidelityPromotion(
        (_task(),),
        ("configuration-a",),
        "keep-lowest-error-rule-v1",
        "final-v1",
        (_final(),),
    )


def test_cache_and_task_identities_bind_behavior_and_replication(
    tmp_path: Path,
) -> None:
    """All context and requested-fidelity changes invalidate cache declarations."""
    original = _task()
    for field in asdict(original.context):
        changed_context = replace(original.context, **{field: "changed"})
        changed = replace(original, context=changed_context)
        assert changed.identity != original.identity
        assert (
            changed.cache(tmp_path / "cache.sqlite").revision
            != original.cache(tmp_path / "cache.sqlite").revision
        )
    assert (
        replace(original, requested_fidelity="other")
        .cache(tmp_path / "cache.sqlite")
        .fidelity
        != original.cache(tmp_path / "cache.sqlite").fidelity
    )
    assert (
        replace(original, stream_namespace="other")
        .cache(tmp_path / "cache.sqlite")
        .replicate_namespace
        != original.cache(tmp_path / "cache.sqlite").replicate_namespace
    )
    assert replace(original, replicate_id=1).identity != original.identity


@pytest.mark.parametrize(
    "field",
    [
        "data_revision",
        "score_revision",
        "observation_definition",
        "objective_definition",
        "replication_policy",
        "target_fidelity",
    ],
)
def test_incompatible_comparison_is_refused(field: str) -> None:
    """A fidelity label cannot conceal a changed measurement or objective."""
    other = replace(_task(), context=replace(_context(), **{field: "different"}))
    with pytest.raises(ValueError, match="Incompatible"):
        require_compatible_fidelity((_task(), other))
    require_compatible_fidelity((
        _task(),
        replace(_task(), context=replace(_context(), model_revision="another-backend")),
    ))


def test_frozen_plan_precedes_final_and_cannot_be_overwritten(tmp_path: Path) -> None:
    """The pre-execution check reads exact frozen bytes and verifies final scope."""
    plan = _promotion()
    path = tmp_path / "promotion.json"
    with pytest.raises(FileNotFoundError):
        plan.validate_final((_final(),), path)
    reference = plan.freeze(path)
    assert reference.startswith("sha256:")
    assert (
        json.loads(path.read_text())["criterion_reference"] == plan.criterion_reference
    )
    plan.validate_final((_final(),), path)
    with pytest.raises(FileExistsError):
        plan.freeze(path)
    before = path.read_bytes()
    with pytest.raises(ValueError, match="differs"):
        replace(plan, criterion_reference="changed-after-selection").validate_final(
            (_final(),), path
        )
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    "change",
    [
        {"requested_fidelity": "coarse-v1"},
        {"role": "tuning"},
        {"stream_namespace": "development-v1"},
        {"configuration": "unselected"},
        {"task_id": "screen-a-0"},
    ],
)
def test_invalid_final_boundaries_are_refused(
    tmp_path: Path, change: dict[str, str]
) -> None:
    """Only selected, independently addressed target tasks enter final validation."""
    plan = _promotion()
    path = tmp_path / "promotion.json"
    plan.freeze(path)
    with pytest.raises(ValueError, match="Final tasks"):
        plan.validate_final((replace(_final(), **change),), path)  # type: ignore[arg-type]


def test_budget_keeps_screening_tuning_failures_timeouts_missing_and_setup() -> None:
    """Known costs sum once; missing/unknown attempts prevent complete-budget claims."""
    tasks = (
        _task(),
        replace(_task(), task_id="tune", role="tuning", stream_namespace="tuning-v1"),
        _final(),
        replace(_final(), task_id="missing", replicate_id=1),
    )
    attempts = (
        FidelityAttempt("screen-a-0", "coarse-v1", "success", 1.0, "screen-raw"),
        FidelityAttempt("tune", "coarse-v1", "timeout", 2.0, "timeout-raw"),
        FidelityAttempt("final-a-0", "fine-v1", "failed", None, "failed-raw"),
    )
    budget = fidelity_budget(
        tasks,
        attempts,
        (FidelityCost("fit-once", "preparation", 3.0, "fit-raw"),),
        planned_cost_ids=("fit-once",),
    )
    assert (
        budget.planned,
        budget.success,
        budget.failed,
        budget.timeout,
        budget.missing,
    ) == (4, 1, 1, 1, 1)
    assert budget.observed_seconds == pytest.approx(6.0)
    assert budget.unknown_costs == 1
    assert budget.complete_budget is False
    recovered_cost = (
        *attempts[:2],
        replace(attempts[2], wall_seconds=4.0),
        FidelityAttempt("missing", "fine-v1", "success", 5.0, "final-raw"),
    )
    complete = fidelity_budget(
        tasks,
        recovered_cost,
        (FidelityCost("fit-once", "preparation", 3.0, "fit-raw"),),
        planned_cost_ids=("fit-once",),
    )
    assert complete.complete_budget
    assert complete.observed_seconds == pytest.approx(15.0)


def test_successful_fallback_cannot_count_as_target_validation() -> None:
    """A complete cost record is distinct from intended-fidelity validation."""
    result = fidelity_budget(
        (replace(_final(), parent_task=None),),
        (FidelityAttempt("final-a-0", "coarse-v1", "success", 1.0, "fallback"),),
        planned_cost_ids=(),
    )
    assert result.complete_budget
    assert result.non_target_validation == 1


def test_duplicate_unplanned_and_nonfinite_records_are_refused() -> None:
    """Denominators and costs cannot silently collapse or become nonfinite."""
    attempt = FidelityAttempt("screen-a-0", "coarse-v1", "success", 1.0, "raw")
    for tasks, attempts in (
        ((_task(), _task()), (attempt,)),
        ((_task(),), (attempt, attempt)),
        ((), (attempt,)),
    ):
        with pytest.raises(ValueError, match=r"Duplicate|unplanned"):
            fidelity_budget(tasks, attempts, planned_cost_ids=())
    cost = FidelityCost("setup", "preparation", 1.0, "raw")
    with pytest.raises(ValueError, match=r"Duplicate|unplanned"):
        fidelity_budget(
            (_task(),), (attempt,), (cost, cost), planned_cost_ids=("setup",)
        )
    for value in (float("nan"), float("inf"), -1.0, True):
        with pytest.raises(ValueError, match="cost"):
            replace(attempt, wall_seconds=value)
    with pytest.raises(ValueError, match="stream"):
        replace(_promotion(), final_stream_namespace="development-v1")


def test_renamed_duplicates_and_invalid_parent_graphs_are_refused() -> None:
    """Task labels cannot turn a repeated draw into a new evaluation."""
    duplicate = replace(_task(), task_id="renamed")
    with pytest.raises(ValueError, match="evaluation address"):
        fidelity_budget((_task(), duplicate), (), planned_cost_ids=())
    with pytest.raises(ValueError, match="evaluation address"):
        replace(
            _promotion(), validation=(_final(), replace(_final(), task_id="renamed"))
        )
    for parent in ("missing", "final-a-0"):
        with pytest.raises(ValueError, match="parent"):
            replace(_promotion(), validation=(replace(_final(), parent_task=parent),))
    unrelated = replace(_task(), task_id="other-parent", configuration="other")
    with pytest.raises(ValueError, match="configuration parents"):
        replace(
            _promotion(),
            development=(_task(), unrelated),
            validation=(replace(_final(), parent_task="other-parent"),),
        )
    first = replace(_task(), parent_task="child")
    child = replace(_task(), task_id="child", replicate_id=1, parent_task=first.task_id)
    with pytest.raises(ValueError, match="cyclic"):
        fidelity_budget((first, child), (), planned_cost_ids=())


def test_frozen_validation_denominator_and_planned_costs(tmp_path: Path) -> None:
    """Neither removing final replicates nor omitting a setup charge is complete."""
    plan = replace(
        _promotion(),
        validation=(_final(), replace(_final(), task_id="final-1", replicate_id=1)),
    )
    path = tmp_path / "promotion.json"
    plan.freeze(path)
    with pytest.raises(ValueError, match="complete validation plan"):
        plan.validate_final((_final(),), path)
    attempt = FidelityAttempt("screen-a-0", "coarse-v1", "success", 1.0, "raw")
    report = fidelity_budget((_task(),), (attempt,), planned_cost_ids=("setup",))
    assert report.missing_costs == report.planned_costs == 1
    assert not report.complete_budget
    for ids in (("same", "same"), ("",)):
        with pytest.raises(ValueError, match="cost identities"):
            fidelity_budget((), (), planned_cost_ids=ids)
    with pytest.raises(ValueError, match="nonfinite"):
        fidelity_budget(
            (_task(),),
            (replace(attempt, wall_seconds=1e308),),
            (FidelityCost("setup", "setup", 1e308, "raw"),),
            planned_cost_ids=("setup",),
        )


def test_actual_grid_cache_and_checkpoint_example(tmp_path: Path) -> None:
    """The native runners execute the frozen nine-task plan with separate streams."""
    namespace = runpy.run_path(
        str(Path(__file__).parents[1] / "examples/fidelity_records.py")
    )
    report = namespace["run_example"](tmp_path / "campaign")
    assert report["planned"] == report["success"] == 9
    assert report["planned_costs"] == 4
    assert report["missing_costs"] == report["non_target_validation"] == 0
    assert report["complete_budget"] is True
    plan = json.loads((tmp_path / "campaign/promotion.json").read_text())
    assert len(plan["validation"]) == 3
    assert {t["stream_namespace"] for t in plan["validation"]} == {"independent-final"}
    assert (tmp_path / "campaign/screen/checkpoint.sqlite").exists()
    assert (tmp_path / "campaign/final/cache.sqlite").exists()
    before = (tmp_path / "campaign/promotion.json").read_bytes()
    with pytest.raises(FileExistsError):
        namespace["run_example"](tmp_path / "campaign")
    assert (tmp_path / "campaign/promotion.json").read_bytes() == before
