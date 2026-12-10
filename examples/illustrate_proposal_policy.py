"""Check every frozen policy bank and illustrate conditional/outer variation."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
from illustration_artifacts import IllustrationData, build_artifacts

ROOT = Path(__file__).parents[1]
ASSETS = ROOT / "docs/assets/proposal-policy"
POLICIES = ("fixed", "multistart", "fitted", "refusal_control")


def _require(condition: bool) -> None:  # ruff: ignore[boolean-type-hint-positional-argument] -- fixture assertion predicate
    if not condition:
        msg = "Incomplete or inconsistent proposal-policy control"
        raise ValueError(msg)


def _normal(x: np.ndarray, mean: float, scale: float) -> np.ndarray:
    return -0.5 * ((x - mean) / scale) ** 2 - np.log(scale) - 0.5 * np.log(2 * np.pi)


def freeze(native: Path) -> None:
    """Retain compact complete raw banks and normalized component parameters."""
    ASSETS.mkdir(parents=True, exist_ok=True)
    for name in ("plan", "attempts", "result"):
        shutil.copyfile(native / f"{name}.json", ASSETS / f"native-{name}.json")
    ledger = json.loads((native / "attempts.json").read_text(encoding="utf-8"))
    laws = {}
    arrays = {}
    for index, row in enumerate(ledger):
        root = native / f"{row['policy']}-{row['outer']}"
        if row["status"] != "estimated":
            continue
        law = json.loads((root / "component-laws.json").read_text(encoding="utf-8"))
        plan = json.loads((root / "evaluation-plan.json").read_text(encoding="utf-8"))
        laws[str(index)] = {**law, "mixture": plan["frozen_mixture"]}
        for inner in range(4):
            bank = root / f"evaluation-{inner}"
            for name in ("nodes", "target", "mixture", "log-weights"):
                arrays[f"{index}-{inner}-{name}"] = np.load(bank / f"{name}.npy")
            for component in range(len(law["means"])):
                arrays[f"{index}-{inner}-component-{component}"] = np.load(
                    bank / f"component-{component}.npy"
                )
    (ASSETS / "laws.json").write_text(json.dumps(laws, indent=2), encoding="utf-8")
    np.savez_compressed(ASSETS / "banks.npz", **arrays)


def read_control(directory: Path) -> IllustrationData:  # ruff: ignore[too-many-locals, too-many-statements] -- complete raw control verification
    """Verify all counts, normalized densities and raw integral estimates.

    Returns:
        A conditional/outer variance table and frozen plot inputs.

    Incomplete fixtures and failed registered controls are refused.
    """
    plan = json.loads((directory / "native-plan.json").read_text(encoding="utf-8"))
    producer = ROOT / "examples/proposal_policy.py"
    _require(hashlib.sha256(producer.read_bytes()).hexdigest() == plan["source_sha256"])
    _require(plan["policies"] == list(POLICIES))
    _require(plan["outer_constructions_each"] == 8 and plan["inner_banks_each"] == 4)
    ledger = json.loads(
        (directory / "native-attempts.json").read_text(encoding="utf-8")
    )
    result = json.loads((directory / "native-result.json").read_text(encoding="utf-8"))
    _require(result["software_control_gate"] == "passed")
    _require(
        [(r["policy"], r["outer"]) for r in ledger]
        == [(p, i) for p in POLICIES for i in range(8)]
    )
    laws = json.loads((directory / "laws.json").read_text(encoding="utf-8"))
    expected_keys = set()
    with np.load(directory / "banks.npz") as raw:
        for index, row in enumerate(ledger):
            budget = row["resources"]
            _require(
                budget["component"]
                == budget["component_observed_callbacks"]
                + budget["component_reserved_upper_bound"]
            )
            _require(0 <= budget["target"] <= budget["target_cap"])
            _require(0 <= budget["component"] <= budget["component_cap"])
            _require(
                np.isfinite(row["total_seconds"])
                and row["total_seconds"] >= row["construction_seconds"] >= 0
            )
            if row["policy"] == "refusal_control":
                _require(row["status"] == "construction_refused")
                _require(row["banks"] == ["blocked_by_construction"] * 4)
                _require(row["estimates"] == [None] * 4)
                _require(bool(budget["refused_charges"]))
                continue
            _require(row["status"] == "estimated" and row["banks"] == ["estimated"] * 4)
            law = laws[str(index)]
            weights = np.asarray(law["mixture"]["weights"])
            _require(bool(np.all(weights > 0)) and weights[-1] >= 0.0625)
            np.testing.assert_allclose(weights.sum(), 1.0, rtol=0, atol=1e-12)
            n = row["final_draws_per_bank"]
            _require(n == (4096 - row["construction_target_units"]) // 4)
            _require(budget["target"] == row["construction_target_units"] + 4 * n)
            for inner in range(4):
                prefix = f"{index}-{inner}-"
                x = raw[prefix + "nodes"][:, 0]
                _require(len(x) == n)
                target = np.logaddexp(
                    np.log(0.3) + _normal(x, -2.0, 0.5),
                    np.log(0.7) + _normal(x, 2.0, 0.9),
                )
                component_values = np.stack([
                    _normal(x, mean, scale)
                    for mean, scale in zip(law["means"], law["scales"], strict=True)
                ])
                q = np.logaddexp.reduce(
                    np.log(weights)[:, None] + component_values, axis=0
                )
                for name, expected in (
                    ("target", target),
                    ("mixture", q),
                    ("log-weights", target - q),
                ):
                    np.testing.assert_allclose(
                        raw[prefix + name], expected, rtol=0, atol=2e-11
                    )
                for component in range(len(weights)):
                    name = prefix + f"component-{component}"
                    expected_keys.add(name)
                    np.testing.assert_allclose(
                        raw[name], component_values[component], rtol=0, atol=2e-11
                    )
                estimate = float(np.mean(np.exp(target - q)))
                np.testing.assert_allclose(
                    row["estimates"][inner], estimate, rtol=1e-12
                )
                expected_keys.update(
                    prefix + name
                    for name in ("nodes", "target", "mixture", "log-weights")
                )
        _require(set(raw.files) == expected_keys)
    rows = [
        (
            "| Policy | Outer usable/planned | Inner usable/planned | "
            "Mean within-fit variance / 4 | Variance of outer means | "
            "Raw residual | Mean total cost (s) |"
        ),
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    panels: dict[str, Any] = {}
    for policy in POLICIES:
        selected = [row for row in ledger if row["policy"] == policy]
        costs = [row["total_seconds"] for row in selected]
        if policy == "refusal_control":
            rows.append(
                "| Refusal control | 0/8 | 0/32 (blocked) | — | — | — | "
                f"{np.mean(costs):.4f} |"
            )
            continue
        estimates = np.asarray([row["estimates"] for row in selected])
        within = float(np.mean(np.var(estimates, axis=1, ddof=1)) / 4)
        means = np.mean(estimates, axis=1)
        outer = float(np.var(means, ddof=1))
        rows.append(
            f"| {policy} | 8/8 | 32/32 | {within:.5g} | {outer:.5g} | "
            f"{outer - within:.5g} | {np.mean(costs):.4f} |"
        )
        panels[policy] = {"outer_means": np.round(means, 12).tolist(), "costs": costs}
    return IllustrationData("\n".join(rows) + "\n", panels)


def _render(directory: Path, panels: dict[str, Any]) -> None:
    mpl = importlib.import_module("matplotlib")
    mpl.use("Agg")
    plt = importlib.import_module("matplotlib.pyplot")
    plt.rcParams.update({"svg.hashsalt": "trade-proposal-policy", "font.size": 10})
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.7), layout="constrained")
    for index, (policy, color, marker) in enumerate(
        zip(
            POLICIES[:3],
            ("#24678e", "#b96f14", "#258879"),
            ("o", "s", "^"),
            strict=True,
        )
    ):
        panel = panels[policy]
        axes[0].plot(
            np.arange(8), panel["outer_means"], marker, color=color, label=policy
        )
        axes[1].plot(
            np.full(8, index) + np.linspace(-0.12, 0.12, 8),
            panel["costs"],
            marker,
            color=color,
        )
    axes[0].axhline(1.0, linestyle=":", color="#536774", label="Known integral")
    axes[0].set(
        xlabel="Independent outer construction index",
        ylabel="Mean of four fresh IS banks",
        title="Frozen fits, independent evaluation",
    )
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].set(
        xticks=np.arange(3),
        xticklabels=POLICIES[:3],
        ylabel="Complete policy cost (s)",
        title="Construction + four final banks",
    )
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
    fig.savefig(directory / "figure.svg", metadata={"Date": None})
    fig.savefig(
        directory / "figure.pdf", metadata={"CreationDate": None, "ModDate": None}
    )
    plt.close(fig)


def main() -> None:
    """Freeze or verify the complete native campaign and source-bound exports."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-directory", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.native_directory is not None:
        freeze(args.native_directory)
    content = read_control(ASSETS)
    sources = [
        Path(__file__),
        ROOT / "examples/proposal_policy.py",
        *sorted(
            path
            for path in ASSETS.iterdir()
            if path.suffix in {".json", ".npz"}
            and path.name not in {"data.json", "manifest.json"}
        ),
    ]
    build_artifacts(
        ASSETS,
        content,
        sources,
        lambda output: _render(output, dict(content.values)),
        check=args.check,
    )


if __name__ == "__main__":
    main()
