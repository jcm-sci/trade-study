"""Independent controls for complete on-site proposal-policy results."""

from __future__ import annotations

import importlib
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parents[1]


@pytest.mark.parametrize("damage", ["outer", "gate", "cost", "law", "weight"])
def test_incomplete_or_changed_policy_control_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str
) -> None:
    """Neither an unchanged table nor a finite subset can certify the raw bank."""
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    module = importlib.import_module("illustrate_proposal_policy")
    assets = tmp_path / "assets"
    shutil.copytree(ROOT / "docs/assets/proposal-policy", assets)
    if damage in {"outer", "cost"}:
        path = assets / "native-attempts.json"
        rows = json.loads(path.read_text(encoding="utf-8"))
        if damage == "outer":
            rows.pop()
        else:
            rows[0]["resources"]["component"] = 0
        path.write_text(json.dumps(rows), encoding="utf-8")
    elif damage == "gate":
        path = assets / "native-result.json"
        result = json.loads(path.read_text(encoding="utf-8"))
        result["software_control_gate"] = "failed"
        path.write_text(json.dumps(result), encoding="utf-8")
    elif damage == "law":
        path = assets / "laws.json"
        laws = json.loads(path.read_text(encoding="utf-8"))
        laws["0"]["means"][0] += 0.1
        path.write_text(json.dumps(laws), encoding="utf-8")
    else:
        path = assets / "banks.npz"
        with np.load(path) as raw:
            values = {name: raw[name] for name in raw.files}
        values["0-0-log-weights"][0] += 0.1
        np.savez_compressed(path, **values)
    with pytest.raises((ValueError, AssertionError)):
        module.read_control(assets)
