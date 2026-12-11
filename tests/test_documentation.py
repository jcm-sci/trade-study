"""Run the actual README quickstart and compare its standalone workflow."""

from __future__ import annotations

import re
import runpy
import sys
from dataclasses import fields
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from trade_study import fidelity

ROOT = Path(__file__).resolve().parents[1]


def test_complete_fisher_guide_preserves_analytic_designs_and_denominators():
    """The published screen uses a known Hessian and keeps unavailable tasks."""
    blocks = re.findall(
        r"```python\n(.*?)\n```", (ROOT / "docs/guide/fisher.md").read_text(), re.DOTALL
    )
    namespace: dict[str, Any] = {}
    for block in blocks:
        exec(block, namespace)  # ruff: ignore[exec-builtin] -- repository guide
    np.testing.assert_array_equal(namespace["table"].scores, [[2.0], [8.0]])
    assert namespace["counts"]["planned"] == 5
    assert (
        sum(namespace["counts"][key] for key in ("failed", "unreadable", "missing"))
        == 3
    )


def test_readme_and_standalone_replicates_agree():
    """Both published entry points preserve pairing and the analytic cost."""
    blocks = re.findall(
        r"```python\n(.*?)\n```", (ROOT / "README.md").read_text(), re.DOTALL
    )
    namespace: dict[str, Any] = {}
    exec(blocks[0], namespace)  # ruff: ignore[exec-builtin] -- trusted code from the repository README
    results = namespace["results"]
    assert results.scores.shape == (128, 2)
    np.testing.assert_array_equal(namespace["means"].scores[:, 1], [8.0, 32.0])
    assert namespace["contrast"].n_pairs == 64
    assert namespace["contrast"].mean < 0.0
    assert sorted(namespace["front"].tolist()) == [0, 1]
    example = runpy.run_path(str(ROOT / "examples/replicated_study.py"))
    np.testing.assert_array_equal(example["run_example"]().scores, results.scores)


def test_bayesian_example_scores_joint_members_in_the_right_order():
    """A two-point, three-variable ensemble has analytic energy score 0.5."""
    example = runpy.run_path(str(ROOT / "examples/bayesian_study.py"))
    observations = {
        "pred_mean": np.array([1.0, 0.0, 0.0]),
        "pred_samples": np.array([[0.0, 2.0], [0.0, 0.0], [0.0, 0.0]]),
    }
    result = example["BayesianRegressionScorer"]().score(np.zeros(3), observations, {})
    # E||X-y|| = 1; E||X-X'|| = 1, hence ES = 1 - 1/2.
    assert np.isclose(result["energy"], 0.5)
    assert np.isclose(result["crps"], 1.0 / 6.0)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX frozen task worker")
def test_frozen_normal_example_runs_actual_grid_ledgers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    """The complete documented launch example executes its analytic paired bank."""
    example = runpy.run_path(str(ROOT / "examples/frozen_slurm.py"))
    output = tmp_path / "frozen-example"
    monkeypatch.setattr(sys, "argv", ["frozen_slurm.py", str(output)])
    example["main"]()
    table = capsys.readouterr().out
    assert "| 8 | 16 | 0.11837 | 0.12500 |" in table
    assert "| 32 | 16 | 0.04261 | 0.03125 |" in table
    # The same complete example can reuse its guarded receipts.
    example["main"]()
    assert capsys.readouterr().out == table


def test_rare_event_planning_guide_runs_and_matches_its_text():
    """The guide's quoted event targets, case counts and dilution hold."""
    blocks = re.findall(
        r"```python\n(.*?)\n```",
        (ROOT / "docs/guide/rare-event-planning.md").read_text(),
        re.DOTALL,
    )
    namespace: dict[str, Any] = {}
    for block in blocks:
        exec(block, namespace)  # ruff: ignore[exec-builtin] -- repository guide
    assert (namespace["disease_events"], namespace["infection_events"]) == (78, 99)
    assert namespace["infection_time"] < namespace["disease_time"] / 5
    assert (namespace["cases_half"], namespace["cases_fifth"]) == (29, 65)
    assert namespace["single"].observed == pytest.approx(0.32, abs=0.005)
    assert abs(namespace["confirmed"].observed - 0.5) < 0.01
    assert namespace["baseline"].estimate == pytest.approx(0.0167, abs=5e-5)


@pytest.mark.parametrize(
    "record_name",
    [
        "FidelityContext",
        "FidelityTask",
        "FidelityAttempt",
        "FidelityCost",
        "FidelityPromotion",
        "FidelityBudget",
    ],
)
def test_fidelity_reference_covers_retained_record_fields(record_name: str) -> None:
    """A new retained field needs an entry in the public reference table."""
    reference = (ROOT / "docs/api/fidelity.md").read_text()
    section = reference.split(f"### {record_name}\n", 1)[1].split("\n### ", 1)[0]
    documented = re.findall(r"^\| `([^`]+)` \|", section, re.MULTILINE)
    assert documented == [item.name for item in fields(getattr(fidelity, record_name))]
