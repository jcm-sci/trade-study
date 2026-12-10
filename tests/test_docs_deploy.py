"""Documentation versions are immutable and old page URLs retain a destination."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from scripts.docs_deploy import deployment_command, legacy_redirects

if TYPE_CHECKING:
    from pathlib import Path


def test_development_never_promotes_latest() -> None:
    assert deployment_command("dev", "", ["0.9.0"]) == [
        "mike",
        "deploy",
        "--push",
        "dev",
    ]


@pytest.mark.parametrize(
    "version", ["", "dev", "latest", "../0.9.0", "0.9.0", "1..0", "01.0.0"]
)
def test_release_refuses_invalid_or_existing_version(version: str) -> None:
    with pytest.raises(ValueError, match="new numeric exact version"):
        deployment_command("release", version, ["0.9.0"])


def test_new_release_promotes_alias_without_replacing_version() -> None:
    assert deployment_command("release", "0.10.0", ["0.9.0"]) == [
        "mike",
        "deploy",
        "--push",
        "--update-aliases",
        "0.10.0",
        "latest",
    ]


def test_legacy_page_redirect_preserves_project_and_page_paths(tmp_path: Path) -> None:
    original = tmp_path / "dev/guide/fidelity/index.html"
    original.parent.mkdir(parents=True)
    original.write_text("source page")
    (tmp_path / "dev/index.html").write_text("home")
    released = tmp_path / "latest/guide/fidelity/index.html"
    released.parent.mkdir(parents=True)
    released.write_text("release page")
    legacy_redirects(tmp_path, "latest", "https://example.org/trade-study/")
    result = (tmp_path / "guide/fidelity/index.html").read_text()
    assert "/trade-study/latest/guide/fidelity/index.html" in result
    assert original.read_text() == "source page"
    assert not (tmp_path / "index.html").exists()


def test_new_page_falls_back_to_development(tmp_path: Path) -> None:
    source = tmp_path / "dev/guide/new/index.html"
    source.parent.mkdir(parents=True)
    source.write_text("new interface")
    legacy_redirects(tmp_path, "latest", "https://example.org/trade-study/")
    assert (
        "/trade-study/dev/guide/new/index.html"
        in (tmp_path / "guide/new/index.html").read_text()
    )


def test_older_backfill_preserves_newer_latest() -> None:
    assert deployment_command(
        "release", "0.8.0", ["0.9.0"], latest_version="0.9.0"
    ) == ["mike", "deploy", "--push", "0.8.0"]
