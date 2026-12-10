"""Deploy development or published-tag documentation without replacing versions.

Run from the source checkout being documented, using its own docs environment.
The workflow supplies this orchestration script from its reviewed default branch.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess  # ruff: ignore[suspicious-subprocess-import] -- deployment invokes resolved tools without a shell
from pathlib import Path
from shutil import which
from typing import TYPE_CHECKING
from urllib.parse import urlparse

import yaml

if TYPE_CHECKING:
    from collections.abc import Sequence


def _run(
    command: list[str], *, capture: bool = False
) -> subprocess.CompletedProcess[bytes]:
    executable = which(command[0])
    if executable is None:
        msg = f"Required documentation tool is missing: {command[0]}"
        raise RuntimeError(msg)
    # Executables are resolved explicitly; callers construct argv without a shell.
    return subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
        [executable, *command[1:]], check=True, capture_output=capture
    )


def deployment_command(
    mode: str,
    version: str,
    existing: Sequence[str],
    *,
    latest_version: str | None = None,
) -> list[str]:
    """Return one Mike command, refusing replacement of an exact release.

    Raises:
        ValueError: The mode/version is invalid or the release already exists.
    """
    if mode == "dev":
        return ["mike", "deploy", "--push", "dev"]
    if (
        mode != "release"
        or not version
        or version in {"dev", "latest"}
        or version in existing
        or re.fullmatch(
            r"(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)", version
        )
        is None
    ):
        msg = "Release requires a new numeric exact version"
        raise ValueError(msg)
    command = ["mike", "deploy", "--push"]
    if latest_version is None or tuple(map(int, version.split("."))) >= tuple(
        map(int, latest_version.split("."))
    ):
        return [*command, "--update-aliases", version, "latest"]
    return [*command, version]


def legacy_redirects(site: Path, alias: str, site_url: str) -> None:
    """Preserve unversioned HTML page URLs using the selected release alias."""
    prefix = urlparse(site_url).path.rstrip("/")
    for source in (site / "dev").rglob("*.html"):
        relative = source.relative_to(site / "dev")
        if relative == Path("index.html"):
            continue
        target = site / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        destination = alias if (site / alias / relative).is_file() else "dev"
        url = f"{prefix}/{destination}/{relative.as_posix()}"
        target.write_text(
            '<!doctype html><meta charset="utf-8">'
            f'<meta http-equiv="refresh" content="0; url={url}">'
            f'<link rel="canonical" href="{url}">'
            f'<a href="{url}">Open versioned documentation</a>\n'
        )


def _historical_errata(version: str) -> str:
    if version not in {"0.8.0", "0.9.0"}:
        return "none"
    # Documentation errata only; API modules and examples stay at their tags.
    index = Path("docs/index.md")
    text = index.read_text(encoding="utf-8")
    start = text.index('!!! warning "Development documentation"')
    end = text.index("`trade-study` runs", start)
    text = (
        text[:start]
        + (
            '!!! note "Release documentation erratum"\n\n'
            f"    This is the published {version} source.\n"
            "    A documentation-only build\n"
            "    correction replaces its stale development banner. API code and\n"
            "    examples remain at the original tag; the tag was not changed.\n\n"
        )
        + text[end:]
    )
    index.write_text(text, encoding="utf-8")
    overlay = f"{version}-stale-development-banner-v1"
    if version == "0.9.0":
        citation = Path("docs/citation.md")
        text = citation.read_text(encoding="utf-8").replace(
            "doi = {10.5281/zenodo.19599838}",
            "doi = {10.5281/zenodo.25059701}",
        )
        text = text.replace(
            "The citation uses the [concept DOI](https://doi.org/10.5281/zenodo.19599838)\n"
            "until Zenodo assigns the 0.9.0 archive its version DOI.",
            "The version DOI was minted after the source tag. This documentation\n"
            "erratum cites that archive; the original tagged CFF retains its\n"
            "historical concept DOI metadata.",
        )
        citation.write_text(text, encoding="utf-8")
        overlay += "+minted-version-citation-v1"
    return overlay


def main() -> None:
    """Deploy the checked source and export the complete versioned Pages tree."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("dev", "release"), required=True)
    parser.add_argument("--version", default="")
    parser.add_argument("--tooling-commit", required=True)
    args = parser.parse_args()
    config = yaml.safe_load(Path("mkdocs.yml").read_text(encoding="utf-8"))
    config["strict"] = True
    config.setdefault("extra", {})["version"] = {"provider": "mike"}
    Path("mkdocs-versioned.yml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )
    source = _run(["git", "rev-parse", "HEAD"], capture=True).stdout.decode().strip()
    overlay = _historical_errata(args.version) if args.mode == "release" else "none"
    manifest = {
        "source_commit": source,
        "tooling_commit": args.tooling_commit,
        "mode": args.mode,
        "version": args.version if args.mode == "release" else "dev",
        "documentation_overlay": overlay,
    }
    Path("docs/documentation-build.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    existing = json.loads(_run(["mike", "list", "--json"], capture=True).stdout)
    command = deployment_command(
        args.mode,
        args.version,
        [v["version"] for v in existing],
        latest_version=next(
            (v["version"] for v in existing if "latest" in v.get("aliases", [])), None
        ),
    )
    _run([*command, "--config-file", "mkdocs-versioned.yml"])
    versions = json.loads(_run(["mike", "list", "--json"], capture=True).stdout)
    alias = (
        "latest" if any("latest" in v.get("aliases", []) for v in versions) else "dev"
    )
    _run(["mike", "set-default", "--push", alias])
    output = Path("versioned-site")
    output.mkdir(exist_ok=False)
    _run(["git", "archive", "--output=versioned-site.tar", "gh-pages"])
    _run(["tar", "-xf", "versioned-site.tar", "-C", str(output)])
    legacy_redirects(output, alias, config["site_url"])


if __name__ == "__main__":
    main()
