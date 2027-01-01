"""Transactional, per-evaluation grid recovery storage."""

from __future__ import annotations

import json
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ._checkpoint import _type_identity, _value
from .protocols import TrialResult

if TYPE_CHECKING:
    from .protocols import Annotation, Observable, Scorer, Simulator


def _grid_identity(
    world: Simulator,
    scorer: Scorer,
    grid: list[dict[str, Any]],
    observables: list[Observable],
    annotations: list[Annotation] | None,
    n_reps: int,
    key: str | None,
) -> str:
    """Identify evaluation behavior and ordered task identities.

    Returns:
        Canonical JSON identifying this grid run.

    Raises:
        ValueError: If the revision is empty or definitions are unverifiable.
    """
    if key is not None and not key.strip():
        msg = "checkpoint_key must be a nonempty revision string"
        raise ValueError(msg)
    return json.dumps(
        {
            "version": 1,
            "world": _type_identity(world),
            "scorer": _type_identity(scorer),
            "grid": _value(grid, key),
            "observables": _value(observables, key),
            "annotations": _value(annotations, key),
            "n_reps": n_reps,
            "checkpoint_key": key,
        },
        sort_keys=True,
        allow_nan=False,
    )


class _GridLedger:
    """Keep completed evaluations even when their containing phase fails."""

    def __init__(self, path: str | Path, identity: str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=30)) as connection, connection:
            connection.execute("CREATE TABLE IF NOT EXISTS identity (value TEXT)")
            stored = connection.execute("SELECT value FROM identity").fetchone()
            if stored is None:
                connection.execute("INSERT INTO identity VALUES (?)", (identity,))
            elif stored[0] != identity:
                msg = "Incompatible grid checkpoint; use a new checkpoint path"
                raise ValueError(msg)
            connection.execute(
                "CREATE TABLE IF NOT EXISTS trials ("
                "design_point INTEGER, rep INTEGER, attempts INTEGER NOT NULL, "
                "payload TEXT, last_error TEXT, PRIMARY KEY (design_point, rep))"
            )

    def load(
        self, design_point: int, rep: int, config: dict[str, Any]
    ) -> TrialResult | None:
        with closing(sqlite3.connect(self.path, timeout=30)) as connection:
            row = connection.execute(
                "SELECT payload FROM trials WHERE design_point = ? AND rep = ?",
                (design_point, rep),
            ).fetchone()
        if row is None or row[0] is None:
            return None
        payload = json.loads(row[0])
        return TrialResult(
            config=config,
            scores=payload["scores"],
            wall_seconds=payload["wall_seconds"],
            metadata={**payload["metadata"], "recovered": True},
        )

    def record(
        self, design_point: int, rep: int, result: TrialResult | None, error: str | None
    ) -> int:
        with closing(sqlite3.connect(self.path, timeout=30)) as connection, connection:
            connection.execute(
                "INSERT INTO trials VALUES (?, ?, 1, NULL, ?) "
                "ON CONFLICT (design_point, rep) DO UPDATE SET "
                "attempts = attempts + 1, last_error = excluded.last_error",
                (design_point, rep, error),
            )
            row = connection.execute(
                "SELECT attempts FROM trials WHERE design_point = ? AND rep = ?",
                (design_point, rep),
            ).fetchone()
            attempts = int(row[0])
            if result is not None:
                result.metadata["attempts"] = attempts
                payload = json.dumps({
                    "scores": result.scores,
                    "wall_seconds": result.wall_seconds,
                    "metadata": result.metadata,
                })
                connection.execute(
                    "UPDATE trials SET payload = ? WHERE design_point = ? AND rep = ?",
                    (payload, design_point, rep),
                )
            return attempts


def _read_ledger(path: Path) -> tuple[str, list[tuple[Any, ...]]]:
    """Read a ledger without creating it.

    Returns:
        Identity and rows of the ledger.

    Raises:
        FileNotFoundError: If there is no file.
        ValueError: If the file is not a grid checkpoint.
    """
    if not path.is_file():
        msg = f"No grid checkpoint at {path}"
        raise FileNotFoundError(msg)
    # Not read-only: SQLite must be able to roll back an interrupted write.
    uri = f"{path.absolute().as_uri()}?mode=rw"
    try:
        with closing(sqlite3.connect(uri, uri=True, timeout=30)) as connection:
            (identity,) = connection.execute("SELECT value FROM identity").fetchone()
            rows = connection.execute(
                "SELECT design_point, rep, attempts, payload, last_error FROM trials"
            ).fetchall()
    except (sqlite3.DatabaseError, TypeError) as error:
        msg = f"Not a readable grid checkpoint: {path}"
        raise ValueError(msg) from error
    return identity, rows


def _merge_ledgers(paths: list[Path], destination: Path) -> Path:
    """Join ledgers of one definition, requiring every evaluation.

    Returns:
        The destination.

    Raises:
        FileExistsError: If the destination or its journal exists.
        ValueError: If ledgers are absent, repeated, different or incomplete.
    """
    if destination.exists():
        msg = f"Merged checkpoint already exists: {destination}"
        raise FileExistsError(msg)
    for suffix in ("-journal", "-wal"):
        # SQLite would apply these remains of another file to the new one.
        if destination.with_name(destination.name + suffix).exists():
            msg = f"Delete the remains of an interrupted merge: {destination}{suffix}"
            raise FileExistsError(msg)
    if not paths or len({path.resolve() for path in paths}) != len(paths):
        msg = "Merging requires at least one grid checkpoint, and each only once"
        raise ValueError(msg)
    identity = None
    merged: dict[tuple[int, int], tuple[int, str | None, str | None]] = {}
    for path in paths:
        found, rows = _read_ledger(path)
        if identity not in {None, found}:
            msg = f"Grid checkpoint has a different definition: {path}"
            raise ValueError(msg)
        identity = found
        for design_point, rep, attempts, payload, error in rows:
            task = design_point, rep
            before, kept, last_error = merged.get(task, (0, None, None))
            # Compared as text, so that NaN equals NaN.
            if (
                kept is not None
                and payload is not None
                and json.dumps(json.loads(kept)["scores"], sort_keys=True)
                != json.dumps(json.loads(payload)["scores"], sort_keys=True)
            ):
                msg = (
                    f"Different scores for design point {design_point}, "
                    f"replicate {rep}: {path}"
                )
                raise ValueError(msg)
            kept = payload if kept is None else kept
            # As in one ledger, a completed evaluation has no error.
            latest = None if kept is not None else error or last_error
            merged[task] = before + attempts, kept, latest
    definition = json.loads(str(identity))
    missing = [
        (design_point, rep)
        for design_point in range(len(definition["grid"]))
        for rep in range(definition["n_reps"])
        if merged.get((design_point, rep), (0, None))[1] is None
    ]
    if missing:
        msg = (
            f"{len(missing)} evaluations are missing; the first is "
            f"(design_point, rep) = {missing[0]}"
        )
        raise ValueError(msg)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as folder:
        scratch = Path(folder) / destination.name
        _GridLedger(scratch, str(identity))
        with closing(sqlite3.connect(scratch)) as connection, connection:
            connection.executemany(
                "INSERT INTO trials VALUES (?, ?, ?, ?, ?)",
                [(*task, *merged[task]) for task in sorted(merged)],
            )
        scratch.replace(destination)
    return destination
