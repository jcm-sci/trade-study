"""Check public source layouts, executable mappings and actual rendered contracts."""

from __future__ import annotations

import html
import json
import re
from pathlib import Path

import griffe
from markdown import markdown

from scripts.api_surface import discover, source_root


def check_surface(root: Path) -> list[str]:
    """Reject an export, field or owned method absent from the reviewed inventory.

    Returns:
        Source-layout and missing-workflow findings.
    """
    rows = json.loads((root / "scripts/api_inventory.json").read_text())["entries"]
    keys = ("import", "definition", "fields", "owned_methods")
    errors = (
        []
        if discover(root) == [{key: row[key] for key in keys} for row in rows]
        else ["Public API inventory differs"]
    )
    errors.extend(
        f"Missing public example: {row['import']} ({kind})"
        for row in rows
        for kind in ("workflows", "executed_by")
        if not row.get(kind) or not all((root / path).is_file() for path in row[kind])
    )
    return errors


def _plain(source: str) -> str:
    """Normalize inline markup while preserving table-cell word boundaries.

    Returns:
        Plain text with normalized whitespace.
    """
    separated = re.sub(r"</t[dh]>", " ", source)
    return " ".join(
        html.unescape(re.sub(r"<[^>]+>", "", separated)).replace("`", "").split()
    )


def _section(rendered: str, anchor: str) -> str:
    marker = f'id="{anchor}"'
    if marker not in rendered:
        return ""
    return re.split(r"<h[23]\b", rendered.split(marker, 1)[1], maxsplit=1)[0]


def check_render(root: Path, site: Path) -> list[str]:
    """Check anchors, owned methods, field descriptions and private-member refusal.

    Returns:
        Missing, stale or private rendered-reference findings.
    """
    rows = json.loads((root / "scripts/api_inventory.json").read_text())["entries"]
    contracts = json.loads((root / "scripts/api_record_contracts.json").read_text())[
        "records"
    ]
    pages = {
        str(path.relative_to(site)): path.read_text()
        for path in (site / "api").rglob("*.html")
    }
    errors: list[str] = []
    for row in rows:
        page, anchor = row["reference"].split("#")
        rendered = pages.get(page, "")
        errors.extend(
            f"Missing reference: {name}"
            for name in [anchor]
            + [anchor + "." + method for method in row["owned_methods"]]
            if f'id="{name}"' not in rendered
        )
    for rendered in pages.values():
        errors.extend(
            f"Private reference: {anchor}"
            for anchor in re.findall(r'id="([^"]+)"', rendered)
            if anchor.startswith("trade_study.")
            and any(
                part.startswith("_") and part not in {"__call__", "__version__"}
                for part in anchor.split(".")
            )
        )
    layouts = {row["definition"]: row["fields"] for row in rows}
    for definition, contract in contracts.items():
        if sorted(contract["fields"]) != layouts.get(definition):
            errors.append(f"Field contract layout differs: {definition}")
        page, anchor = contract["reference"].split("#")
        section = _section(pages.get(page, ""), anchor)
        cells = [
            _plain(row)
            for row in re.findall(r"<tr\b[^>]*>(.*?)</tr>", section, re.DOTALL)
        ]
        errors.extend(
            f"Stale field contract: {definition}.{name}"
            for name, description in contract["fields"].items()
            if name + " " + description not in cells
        )
    return errors + _source_field_errors(root, rows, contracts, pages)


def _source_field_errors(
    root: Path,
    rows: list[dict[str, object]],
    contracts: dict[str, object],
    pages: dict[str, str],
) -> list[str]:
    """Require every other record field to retain rendered source Attributes/Args.

    Returns:
        Missing or stale source-field description findings.
    """
    model = griffe.load("trade_study", search_paths=[str(source_root(root))])
    errors: list[str] = []
    seen: set[str] = set()
    for row in rows:
        definition = str(row["definition"])
        if (
            not row["fields"]
            or definition in seen
            or definition in contracts
            or row["kind"].startswith("enumeration")
        ):
            continue
        seen.add(definition)
        obj = model.get_member(definition.removeprefix("trade_study."))
        descriptions = {}
        for candidate in (obj, obj.members.get("__init__")):
            if candidate is not None and candidate.docstring is not None:
                for group in candidate.docstring.parse("google"):
                    if group.kind.value in {"attributes", "parameters"}:
                        descriptions.update({
                            field.name: field.description for field in group.value
                        })
        page, anchor = str(row["reference"]).split("#")
        rendered = _plain(_section(pages.get(page, ""), anchor))
        for name in row["fields"]:
            if not descriptions.get(name):
                errors.append(f"Missing source field contract: {definition}.{name}")
            elif _plain(markdown(descriptions[name])) not in rendered:
                errors.append(f"Stale source field contract: {definition}.{name}")
    return errors


def main() -> None:
    """Fail documentation validation on a missing or stale public contract.

    Raises:
        SystemExit: A reviewed source or rendered contract differs.
    """
    root = Path(__file__).resolve().parents[1]
    errors = check_surface(root) + check_render(root, root / "site")
    if errors:
        raise SystemExit("\n".join(errors))
    print("Public source, example and rendered field contracts verified")


if __name__ == "__main__":
    main()
