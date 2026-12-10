"""Native optional proposal producers and complete failure/cost accounting."""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest

if TYPE_CHECKING:
    from types import ModuleType

ROOT = Path(__file__).parents[1]


@pytest.fixture
def producer(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Require the actual optional producer.

    Returns:
        Imported native producer; core-only jobs may skip this file.
    """
    pytest.importorskip("op_infer.proposal_geometry")
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    return importlib.import_module("proposal_policy")


def test_budget_refuses_before_excess_work(producer: ModuleType) -> None:
    """A refusal retains the requested charge without pretending it ran."""
    budget = producer.Budget(target_cap=3)
    budget.charge("target", 3)
    with pytest.raises(FloatingPointError, match="resource cap"):
        budget.charge("target", 1)
    assert budget.target == 3
    assert budget.refused_charges[0]["requested"] == 1


def test_target_derivatives_match_independent_differences(producer: ModuleType) -> None:
    """Native local searches receive independently checked target geometry."""
    for x in (-3.0, -0.5, 1.0, 3.0):
        h = 1e-4
        value, gradient, hessian = producer.geometry(np.array([x]))
        plus = producer.geometry(np.array([x + h]))[0]
        minus = producer.geometry(np.array([x - h]))[0]
        np.testing.assert_allclose(gradient[0], (plus - minus) / (2 * h), atol=2e-7)
        np.testing.assert_allclose(
            hessian[0, 0], (plus - 2 * value + minus) / h**2, atol=2e-6
        )


def test_native_construction_refusal_has_no_fallback(
    producer: ModuleType, tmp_path: Path
) -> None:
    """Failed multistart work retains all starts and blocks every final bank."""
    world = producer.PolicyWorld(tmp_path)
    _, row = world.generate({"policy": "refusal_control"}, rep=0)
    assert row["status"] == "construction_refused"
    assert row["estimates"] == [None] * 4
    assert row["banks"] == ["blocked_by_construction"] * 4
    assert row["resources"]["target"] == 1
    assert row["total_seconds"] >= row["construction_seconds"] >= 0
    records = json.loads(
        (tmp_path / "refusal_control-0/construction/attempts.json").read_text(
            encoding="utf-8"
        )
    )
    assert len(records) == 3
    assert all(row["local"]["status"] == "failed" for row in records)


def test_programming_fault_preserves_active_and_planned_banks(
    producer: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A programming fault propagates with partial cost and complete plans."""

    def fault(*_args: object, **_kwargs: object) -> None:
        msg = "manufactured policy evaluation fault"
        raise RuntimeError(msg)

    monkeypatch.setattr(producer, "evaluate_importance_nodes", fault)
    world = producer.PolicyWorld(tmp_path)
    with pytest.raises(RuntimeError, match="policy evaluation fault"):
        world.generate({"policy": "fixed"}, rep=0)
    rows = json.loads((tmp_path / "attempts.json").read_text(encoding="utf-8"))
    assert rows[0]["status"] == "fault"
    assert rows[0]["banks"] == ["fault", "planned", "planned", "planned"]
    assert rows[0]["total_seconds"] >= 0
    assert all(row["status"] == "planned" for row in rows[1:])


def test_exhausted_construction_budget_blocks_all_final_banks(
    producer: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A retained component cannot authorize zero-length final banks."""
    world = producer.PolicyWorld(tmp_path)
    original = world.construct

    def consume(*args: object, **kwargs: object) -> object:
        mixture = original(*args, **kwargs)
        budget = args[-1]
        budget.charge("target", budget.target_cap)
        return mixture

    monkeypatch.setattr(world, "construct", consume)
    _, row = world.generate({"policy": "fixed"}, rep=0)
    assert row["status"] == "budget_refused"
    assert row["banks"] == ["blocked_by_budget"] * 4
    assert row["estimates"] == [None] * 4
    assert row["resources"]["target"] == row["resources"]["target_cap"]
