"""Verify actual public layouts and execute complete documented workflows."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from scripts.check_api_reference import check_surface

ROOT = Path(__file__).resolve().parents[1]


def test_public_surface_matches_reviewed_contracts():
    """An added export, method, field or missing consumer needs audit review."""
    assert check_surface(ROOT) == []


def test_missing_consumer_is_rejected(tmp_path: Path):
    """A valid public layout cannot hide a missing workflow mapping."""
    from scripts.api_surface import source_root

    (tmp_path / "scripts").mkdir()
    manifest = json.loads((ROOT / "scripts/api_inventory.json").read_text())
    manifest["entries"][0]["executed_by"] = ["missing-test.py"]
    (tmp_path / "scripts/api_inventory.json").write_text(json.dumps(manifest))
    (tmp_path / "src").symlink_to(source_root(ROOT), target_is_directory=True)
    assert any("Missing public example" in error for error in check_surface(tmp_path))


@pytest.mark.parametrize(
    "page",
    [
        "docs/guide/proportion-intervals.md",
        "docs/guide/stacking.md",
        "docs/guide/result-bundles.md",
        "docs/api/trials.md",
        "docs/api/constants.md",
    ],
)
def test_complete_documented_workflow(
    page: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Execute literal complete blocks in page order with isolated file outputs."""
    if page.endswith(("proportion-intervals.md", "trials.md")):
        pytest.importorskip("scipy")
    monkeypatch.chdir(tmp_path)
    namespace: dict[str, Any] = {}
    blocks = re.findall(r"```python\n(.*?)\n```", (ROOT / page).read_text(), re.DOTALL)
    assert blocks
    for block in blocks:
        exec(block, namespace)  # ruff: ignore[exec-builtin] -- trusted repository guide
    if page.endswith("proportion-intervals.md"):
        assert namespace["n"] == 381
        assert namespace["exact"].low < 0.8 < namespace["exact"].high
        assert namespace["stored"]["n"] == 30
    elif page.endswith("result-bundles.md"):
        np.testing.assert_array_equal(namespace["previous"].results.scores, [[0.25]])
        np.testing.assert_array_equal(namespace["current"].results.scores, [[0.125]])
        assert namespace["first_directory"] != namespace["second_directory"]
    elif page.endswith("trials.md"):
        assert namespace["events_required"](0.7, margin=0.3) == 78
        power = namespace["operating_characteristics"](namespace["design"], 0.7).power
        assert np.isfinite(power)
        assert 0 <= power <= 1


def test_tutorial_sources_and_classifications_are_current():
    """Changed snippets require an explicit execution or contextual review."""
    import hashlib

    manifest = json.loads((ROOT / "scripts/tutorial_inventory.json").read_text())
    actual = {}
    for directory in ("docs/api", "docs/guide"):
        for page in (ROOT / directory).glob("*.md"):
            blocks = re.findall(r"```python\n(.*?)\n```", page.read_text(), re.DOTALL)
            for index, block in enumerate(blocks):
                actual[str(page.relative_to(ROOT)), index] = block
    page = ROOT / "README.md"
    for index, block in enumerate(
        re.findall(r"```python\n(.*?)\n```", page.read_text(), re.DOTALL)
    ):
        actual["README.md", index] = block
    assert set(actual) == {(row["path"], row["block"]) for row in manifest["blocks"]}
    for row in manifest["blocks"]:
        block = actual[row["path"], row["block"]]
        assert hashlib.sha256(block.encode()).hexdigest() == row["sha256"]
        assert row["consumers"]
        assert all((ROOT / path).is_file() for path in row["consumers"])
        if row["classification"] == "actual_source_include":
            for source in row["sources"]:
                path, *marker = source.split(":")
                text = (ROOT / path).read_text()
                if marker:
                    assert f"[start:{marker[0]}]" in text
                    assert f"[end:{marker[0]}]" in text
        elif row["classification"] == "contextual_fragment":
            assert row["scope"]
        else:
            assert row["classification"] == "complete_sequential_workflow"


def test_new_public_export_is_rejected(tmp_path: Path):
    """The inventory checks changed source rather than only manifest syntax."""
    import shutil

    from scripts.api_surface import source_root

    shutil.copytree(ROOT / "scripts", tmp_path / "scripts")
    shutil.copytree(source_root(ROOT) / "trade_study", tmp_path / "src/trade_study")
    source = tmp_path / "src/trade_study/__init__.py"
    source.write_text(
        source.read_text()
        + '\n__all__ += ["audit_added_export"]\n\ndef audit_added_export():\n    pass\n'
    )
    assert "Public API inventory differs" in check_surface(tmp_path)


def test_rendered_reference_refuses_missing_and_private_contracts(tmp_path: Path):
    """Actual built pages reject deleted anchors, field prose and private names."""
    import shutil

    from scripts.check_api_reference import check_render

    if not (ROOT / "site/api").exists():
        pytest.skip("Rendered-page controls run after the strict documentation build")
    shutil.copytree(ROOT / "site/api", tmp_path / "api")
    assert check_render(ROOT, tmp_path) == []
    manifest = json.loads((ROOT / "scripts/api_inventory.json").read_text())
    row = manifest["entries"][0]
    page, anchor = row["reference"].split("#")
    path = tmp_path / page
    original = path.read_text()
    path.write_text(original.replace(f'id="{anchor}"', 'id="removed-anchor"', 1))
    assert any("Missing reference" in error for error in check_render(ROOT, tmp_path))
    path.write_text(original + '<div id="trade_study._private_lifecycle"></div>')
    assert any("Private reference" in error for error in check_render(ROOT, tmp_path))
    path.write_text(original)
    method_row = next(item for item in manifest["entries"] if item["owned_methods"])
    method_page, object_anchor = method_row["reference"].split("#")
    method_path = tmp_path / method_page
    method_original = method_path.read_text()
    method_anchor = object_anchor + "." + method_row["owned_methods"][0]
    method_path.write_text(
        method_original.replace(f'id="{method_anchor}"', 'id="removed-method"', 1)
    )
    assert any("Missing reference" in error for error in check_render(ROOT, tmp_path))
    method_path.write_text(method_original)
    contract = next(
        iter(
            json.loads((ROOT / "scripts/api_record_contracts.json").read_text())[
                "records"
            ].values()
        )
    )
    page, _ = contract["reference"].split("#")
    path = tmp_path / page
    path.write_text(
        re.sub(r"<tr\b[^>]*>.*?</tr>", "", path.read_text(), flags=re.DOTALL)
    )
    assert any(
        "Stale field contract" in error for error in check_render(ROOT, tmp_path)
    )


def test_actual_readme_export_continuation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """The actual quickstart exports and rereads all raw replicate rows."""
    pytest.importorskip("pandas")
    monkeypatch.chdir(tmp_path)
    blocks = re.findall(
        r"```python\n(.*?)\n```", (ROOT / "README.md").read_text(), re.DOTALL
    )
    namespace: dict[str, Any] = {}
    for index in (0, 6):
        exec(blocks[index], namespace)  # ruff: ignore[exec-builtin] -- trusted repository README
    assert namespace["results"].scores.shape == (128, 2)
    assert len(namespace["frame"]) == 128
    assert (tmp_path / "study_results.csv").is_file()
