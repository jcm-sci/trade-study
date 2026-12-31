"""Real op_infer snapshots, and the documented schedule study (issue #284)."""

from __future__ import annotations

import hashlib
import importlib
import re
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from trade_study import load_posterior_draws, load_result_bundle, paired_schedules

if TYPE_CHECKING:
    from types import ModuleType

ROOT = Path(__file__).parents[1]


@pytest.fixture
def example(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Require the actual optional packages.

    Returns:
        Imported example; core-only jobs skip this file.
    """
    for name in ("op_infer.adapters.arviz", "arviz_base", "netCDF4"):
        pytest.importorskip(name)
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    return importlib.import_module("schedule_posteriors")


@pytest.fixture
def snapshot(example: ModuleType, tmp_path: Path) -> tuple[Path, Any, np.ndarray]:
    """Write one real weighted snapshot.

    Returns:
        Path, expected provenance and true features.
    """
    fixture = paired_schedules(example.SCHEDULES, n_trajectories=2, seed=1)
    world = example.ScheduleWorld(fixture, tmp_path, 500)
    truth, (path, expected) = world.generate({"schedule": "sparse"}, rep=1)
    return path, expected, truth


def test_snapshot_weights_and_checksum(snapshot: tuple[Path, Any, np.ndarray]) -> None:
    """Loaded draws carry the recorded weights and the file's own checksum."""
    from op_infer.adapters.arviz import load_netcdf

    path, expected, truth = snapshot
    loaded = load_posterior_draws(path, expected=expected)
    native = load_netcdf(path, expected=expected)
    assert loaded.snapshot_sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    assert loaded.identity == expected.identity
    assert loaded.weight_source == "recorded"
    np.testing.assert_array_equal(
        loaded.log_weights, native.sample_stats[0].values.ravel()
    )
    weights = np.exp(loaded.log_weights - loaded.log_weights.max())
    onset = native.draws[0].values.ravel()
    mean = weights @ onset / weights.sum()
    assert loaded.score("mae", "onset", truth[0]) == pytest.approx(abs(mean - truth[0]))


def test_partial_and_mismatched_snapshots(
    snapshot: tuple[Path, Any, np.ndarray],
) -> None:
    """Partial scope is recorded; unread weights or other provenance are refused."""
    path, expected, _ = snapshot
    partial = load_posterior_draws(path, expected=expected, variables=("onset",))
    assert partial.weight_source == "recorded"
    assert partial.provenance["partial"] is True
    assert partial.provenance["unread"] == {"posterior": ["growth_rate", "peak_level"]}
    with pytest.raises(ValueError, match="load the 'sample_stats' group"):
        load_posterior_draws(path, expected=expected, groups=("posterior",))
    other = expected.model_copy(update={"estimator_stage": "another"})
    with pytest.raises(ValueError, match="Provenance mismatch"):
        load_posterior_draws(path, expected=other)


def test_expected_provenance_identifies_the_data(
    example: ModuleType, tmp_path: Path
) -> None:
    """The same seed with other trajectories or schedules is another data set."""
    base = paired_schedules(example.SCHEDULES, n_trajectories=4, seed=1)
    more = paired_schedules(example.SCHEDULES, n_trajectories=5, seed=1)
    wider = paired_schedules(
        {**example.SCHEDULES, "late": [13, 14]}, n_trajectories=4, seed=1
    )
    expected = example.expected_provenance(base, "sparse", 1, 50)
    for other in (more, wider):
        world = example.ScheduleWorld(other, tmp_path, 50)
        _, (path, actual) = world.generate({"schedule": "sparse"}, rep=1)
        assert actual != expected
        with pytest.raises(ValueError, match="Provenance mismatch"):
            load_posterior_draws(path, expected=expected)
        path.unlink()


def test_a_file_changed_while_reading_is_refused(
    snapshot: tuple[Path, Any, np.ndarray], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The checksum always describes the bytes that were scored."""
    from op_infer.adapters import arviz

    path, expected, _ = snapshot
    original = arviz.load_netcdf

    def load_then_change(*args: Any, **options: Any) -> Any:
        loaded = original(*args, **options)
        path.write_bytes(path.read_bytes() + b"x")
        return loaded

    monkeypatch.setattr(arviz, "load_netcdf", load_then_change)
    with pytest.raises(ValueError, match="changed while"):
        load_posterior_draws(path, expected=expected)


def test_seed_members_keep_their_meaning(
    snapshot: tuple[Path, Any, np.ndarray], tmp_path: Path
) -> None:
    """Training seeds are not relabeled as chains."""
    from op_infer.adapters.arviz import load_netcdf, write_netcdf
    from op_infer.posterior import Coordinate

    path, expected, _ = snapshot
    chain = load_netcdf(path, expected=expected)
    seeds = replace(
        chain,
        sample_axis="seed",
        coordinates=(Coordinate(name="seed", labels=(7,)), chain.coordinates[1]),
    )
    write_netcdf(seeds, tmp_path / "seeds.nc")
    loaded = load_posterior_draws(tmp_path / "seeds.nc", expected=expected)
    assert loaded.provenance["sample_axis"] == "seed"
    assert loaded.coordinates["seed"] == (7,)


def test_documented_schedule_study(example: ModuleType, tmp_path: Path) -> None:
    """The guide reports what the example computes, and the bundle identifies it."""
    folder = tmp_path / "study"
    summary = example.main(folder)
    guide = (ROOT / "docs/guide/schedule-posteriors.md").read_text()
    for name, row in summary["scaled_scores"].items():
        cells = re.search(rf"\| `{name}` \| ([0-9.]+) \| ([0-9.]+) \| ([0-9.]+)", guide)
        assert cells is not None
        np.testing.assert_allclose([float(c) for c in cells.groups()], row, atol=2e-3)
    share = summary["share_of_preferences"]
    changed = summary["changed_choice"]
    assert share["early"] == 0
    assert summary["choice_at_equal_weights"] == "sparse"
    for value, stated in (
        (share["sparse"], 0.69),
        (share["spread"], 0.31),
        (changed["one_trajectory"], 0.31),
        (changed["mean_of_40"], 0.10),
        (changed["ignoring_sample_cost"], 0.69),
        (min(summary["coverage_of_80_percent_intervals"].values()), 0.73),
        (max(summary["coverage_of_80_percent_intervals"].values()), 0.83),
    ):
        assert f"{stated:.0%}" in guide
        assert value == pytest.approx(stated, abs=0.011)
    assert summary["mean_regret"]["mean_of_40"] == pytest.approx(0.003, abs=6e-4)
    assert summary["smallest_effective_sample_size"] == pytest.approx(26, abs=1)
    records = load_result_bundle(folder / "results").provenance["caller"]["posteriors"]
    assert len(records) == 120
    for record in records[::40]:
        file = folder / "snapshots" / record["file"]
        digest = hashlib.sha256(file.read_bytes()).hexdigest()
        assert record["snapshot_sha256"] == digest
        assert record["weights"] == "recorded"
