"""Shards of a grid and the merge of their checkpoints."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
from contextlib import closing
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from trade_study import (
    Annotation,
    Direction,
    Observable,
    ResultsTable,
    merge_grid_checkpoints,
    run_grid,
)

if TYPE_CHECKING:
    from pathlib import Path

GRID = [{"x": 1.0}, {"x": 2.0}, {"x": 2.0}]
OBSERVABLES = [
    Observable("error", Direction.MINIMIZE),
    Observable("absent", Direction.MINIMIZE),
]
ANNOTATIONS = [Annotation("cost", {1.0: 3.0, 2.0: 4.0}, key="x")]
KEY = "fixture-v1"


class World:
    """Record calls and fail on request; scores depend on ``salt``."""

    def __init__(self, *, fail: int | None = None, salt: int = 0) -> None:
        """Set the replicate that fails and the stream of random numbers."""
        self.calls: list[tuple[float, int]] = []
        self.fail = fail
        self.salt = salt

    def generate(self, config: dict[str, Any], *, rep: int = 0) -> tuple[float, float]:
        """Return a draw that depends on the replicate.

        Raises:
            RuntimeError: At the requested replicate.
        """
        self.calls.append((config["x"], rep))
        if rep == self.fail:
            msg = "requested"
            raise RuntimeError(msg)
        rng = np.random.default_rng([self.salt, rep])
        return 0.0, config["x"] + rng.normal()


class Scorer:
    """One finite score and one NaN."""

    def score(
        self, truth: float, observations: float, config: dict[str, Any]
    ) -> dict[str, float]:
        """Return the error."""
        del config
        return {"error": observations - truth, "absent": float("nan")}


def _run(world: World | None = None, **options: Any) -> ResultsTable:
    options = {"n_reps": 4, "checkpoint_key": KEY, **options}
    return run_grid(
        world or World(),
        Scorer(),
        GRID,
        OBSERVABLES,
        annotations=ANNOTATIONS,
        **options,
    )


def _rows(table: ResultsTable) -> list[tuple[int, int]]:
    return [(m["design_point"], m["rep"]) for m in table.metadata]


def _same(first: ResultsTable, second: ResultsTable) -> None:
    assert first.configs == second.configs
    assert _rows(first) == _rows(second)
    np.testing.assert_array_equal(first.scores, second.scores)
    assert first.annotations is not None
    assert second.annotations is not None
    np.testing.assert_array_equal(first.annotations, second.annotations)


def _shards(folder: Path, count: int) -> list[Path]:
    paths = [folder / f"shard-{i}.sqlite" for i in range(count)]
    for i, path in enumerate(paths):
        _run(checkpoint_path=path, shard=(i, count))
    return paths


@pytest.mark.parametrize("count", [1, 2, 5, 12, 15])
def test_merged_shards_equal_the_complete_grid(tmp_path: Path, count: int) -> None:
    """Also with more shards than evaluations, in any order of the shards."""
    paths = _shards(tmp_path, count)
    before = [path.read_bytes() for path in paths]
    merged = merge_grid_checkpoints(paths[::-1], tmp_path / "new" / "grid.sqlite")
    assert [path.read_bytes() for path in paths] == before
    assert list(merged.parent.iterdir()) == [merged]
    world = World()
    _same(_run(world, checkpoint_path=merged), _run())
    assert world.calls == []


def test_shards_are_disjoint_complete_and_keep_their_identities() -> None:
    """The documented rule assigns evaluation ``i`` to part ``i % count``."""
    complete = _run()
    for count in (2, 5):
        for part in range(count):
            seen: list[tuple[int, int]] = []
            table = _run(
                shard=(part, count),
                callback=lambda i, total, _, seen=seen: seen.append((i, total)),
            )
            assert _rows(table) == _rows(complete)[part::count]
            np.testing.assert_array_equal(table.scores, complete.scores[part::count])
            size = len(table.configs)
            assert seen == [(i, size) for i in range(size)]
    empty = _run(shard=(14, 15))
    assert empty.scores.shape == (0, 2)
    assert empty.configs == []


@pytest.mark.parametrize("shard", [(2, 2), (-1, 2), (0, 0), (0, -1)])
def test_invalid_shards_are_refused(shard: tuple[int, int]) -> None:
    """Before any evaluation."""
    world = World()
    with pytest.raises(ValueError, match="shard must be"):
        _run(world, shard=shard)
    assert world.calls == []


def test_an_incomplete_shard_is_reported_and_can_be_resumed(tmp_path: Path) -> None:
    """A failed evaluation counts as missing; attempts add up."""
    paths = _shards(tmp_path, 2)
    paths[1].unlink()
    with pytest.raises(RuntimeError, match="requested"):
        _run(World(fail=3), checkpoint_path=paths[1], shard=(1, 2))
    destination = tmp_path / "grid.sqlite"
    with pytest.raises(ValueError, match=r"5 evaluations are missing.*\(0, 3\)"):
        merge_grid_checkpoints(paths, destination)
    assert not destination.exists()
    world = World()
    _run(world, checkpoint_path=paths[1], shard=(1, 2))
    assert len(world.calls) == 5
    table = _run(checkpoint_path=merge_grid_checkpoints(paths, destination))
    _same(table, _run())
    assert [m["attempts"] for m in table.metadata] == [1, 1, 1, 2] + [1] * 8


def test_a_completed_evaluation_has_no_error(tmp_path: Path) -> None:
    """Also if another checkpoint recorded a failure of it."""
    failed, whole = tmp_path / "failed.sqlite", tmp_path / "whole.sqlite"
    with pytest.raises(RuntimeError, match="requested"):
        _run(World(fail=0), checkpoint_path=failed)
    _run(checkpoint_path=whole)
    for i, paths in enumerate(([failed, whole], [whole, failed])):
        merged = merge_grid_checkpoints(paths, tmp_path / f"{i}.sqlite")
        with closing(sqlite3.connect(merged)) as connection:
            rows = connection.execute(
                "SELECT attempts, last_error FROM trials"
            ).fetchall()
        assert rows == [(2, None)] + [(1, None)] * 11


_CRASH = """
import os, sqlite3, sys
connection = sqlite3.connect(sys.argv[1], isolation_level=None)
connection.execute("PRAGMA cache_size = 1")
connection.execute("BEGIN")
connection.execute("UPDATE trials SET payload = NULL, last_error = hex(zeroblob(9999))")
os._exit(0)
"""


def test_an_interrupted_write_is_rolled_back(tmp_path: Path) -> None:
    """A job can be killed in the middle of a write."""
    paths = _shards(tmp_path, 2)
    command = [sys.executable, "-c", _CRASH, str(paths[0])]
    subprocess.run(command, check=True)
    journal = tmp_path / "shard-0.sqlite-journal"
    assert journal.stat().st_size > 0
    merged = merge_grid_checkpoints(paths, tmp_path / "grid.sqlite")
    _same(_run(checkpoint_path=merged), _run())
    remains = tmp_path / "second.sqlite-journal"
    remains.touch()
    with pytest.raises(FileExistsError, match="remains of an interrupted"):
        merge_grid_checkpoints(paths, tmp_path / "second.sqlite")


def test_repeated_evaluations_must_agree(tmp_path: Path) -> None:
    """Equal scores are joined, NaN included; different scores are refused."""
    paths = _shards(tmp_path, 2)
    whole = tmp_path / "whole.sqlite"
    _run(checkpoint_path=whole)
    merged = merge_grid_checkpoints([*paths, whole], tmp_path / "grid.sqlite")
    with closing(sqlite3.connect(merged)) as connection:
        rows = connection.execute("SELECT attempts, last_error FROM trials").fetchall()
    assert rows == [(2, None)] * 12
    other = tmp_path / "other.sqlite"
    _run(World(salt=1), checkpoint_path=other)
    with pytest.raises(ValueError, match="Different scores for design point 0, rep"):
        merge_grid_checkpoints([*paths, other], tmp_path / "second.sqlite")


def test_checkpoints_of_other_definitions_are_refused(tmp_path: Path) -> None:
    """A different revision or replicate count is another study."""
    paths = _shards(tmp_path, 2)
    for name, options in (
        ("key", {"checkpoint_key": "fixture-v2"}),
        ("reps", {"n_reps": 2}),
    ):
        other = tmp_path / f"{name}.sqlite"
        _run(checkpoint_path=other, **options)
        with pytest.raises(ValueError, match="different definition"):
            merge_grid_checkpoints([*paths, other], tmp_path / "grid.sqlite")


def test_unusable_files_are_refused(tmp_path: Path) -> None:
    """Nothing is created or replaced."""
    paths = _shards(tmp_path, 2)
    destination = tmp_path / "grid.sqlite"
    with pytest.raises(ValueError, match="at least one"):
        merge_grid_checkpoints([], destination)
    with pytest.raises(ValueError, match="each only once"):
        merge_grid_checkpoints([*paths, paths[0]], destination)
    with pytest.raises(FileNotFoundError, match="No grid checkpoint"):
        merge_grid_checkpoints([*paths, tmp_path / "absent.sqlite"], destination)
    text = tmp_path / "text.sqlite"
    text.write_text("not a database" * 100)
    empty = tmp_path / "empty.sqlite"
    empty.touch()
    for path in (text, empty):
        with pytest.raises(ValueError, match="Not a readable grid checkpoint"):
            merge_grid_checkpoints([*paths, path], destination)
    assert not destination.exists()
    assert not (tmp_path / "absent.sqlite").exists()
    destination.write_text("kept")
    with pytest.raises(FileExistsError, match="already exists"):
        merge_grid_checkpoints(paths, destination)
    assert destination.read_text() == "kept"


_STUDY = """
import json, sys
import numpy as np
from trade_study import Direction, Observable, merge_grid_checkpoints, run_grid

class World:
    def generate(self, config, *, rep=0):
        return 0.0, config["x"] + np.random.default_rng(rep).normal()

class Scorer:
    def score(self, truth, observations, config):
        return {"error": observations - truth}

def study(**options):
    return run_grid(World(), Scorer(), [{"x": 1.0}, {"x": 2.0}],
        [Observable("error", Direction.MINIMIZE)], n_reps=3, checkpoint_key="v1",
        **options)

paths = ["0.sqlite", "1.sqlite"]
if sys.argv[1] == "merge":
    merged = merge_grid_checkpoints(paths, "grid.sqlite")
    table = study(checkpoint_path=merged)
    assert all(m["recovered"] for m in table.metadata)
    print(json.dumps([table.scores.tolist(), study().scores.tolist()]))
else:
    part = int(sys.argv[1])
    study(checkpoint_path=paths[part], shard=(part, 2))
"""


def test_shards_of_separate_processes(tmp_path: Path) -> None:
    """As on a cluster, where every shard is a job of the same script."""
    (tmp_path / "study.py").write_text(_STUDY)
    command = [sys.executable, "study.py"]
    jobs = [subprocess.Popen([*command, str(part)], cwd=tmp_path) for part in range(2)]
    assert [job.wait(timeout=120) for job in jobs] == [0, 0]
    output = subprocess.run(
        [*command, "merge"], cwd=tmp_path, check=True, capture_output=True, text=True
    ).stdout
    merged, complete = json.loads(output)
    assert merged == complete
