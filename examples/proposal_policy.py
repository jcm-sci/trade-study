"""Compare complete construction/evaluation policies under declared resource caps.

Optional example: install reviewed op_infer[study] source before running. The
core trade-study dependency remains NumPy only. Fixed planned banks are never
stopped by empirical MCSE, ESS or a tail diagnostic.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from dataclasses import asdict, dataclass, field, replace
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import op_infer
from op_infer.integration import ImportanceProposal, evaluate_importance_nodes
from op_infer.laplace import fit_laplace_multistart
from op_infer.mixtures import ConstructionRecord, FrozenImportanceMixture
from op_infer.proposal_geometry import fit_mixture_geometry
from scipy.special import logsumexp
from scipy.stats import norm

from trade_study import Direction, Observable, run_grid

POLICIES = ("fixed", "multistart", "fitted", "refusal_control")
OUTER = 8
INNER = 4


class _BudgetError(FloatingPointError):
    """A declared resource limit refuses further model/proposal work."""


@dataclass
class Budget:
    """Explicit resource counters and a cooperative elapsed-time cap."""

    target_cap: int = 4096
    component_cap: int = 1_000_000
    seconds_cap: float = 60.0
    target: int = 0
    component: int = 0
    component_observed_callbacks: int = 0
    component_reserved_upper_bound: int = 0
    started: float = field(default_factory=perf_counter)
    refused_charges: list[dict[str, object]] = field(default_factory=list)

    def charge(self, kind: str, count: int) -> None:
        """Refuse work before a declared model/component budget is exceeded.

        Raises:
            _BudgetError: Model/component work or elapsed-time cap is exhausted.
        """
        if (
            getattr(self, kind) + count > getattr(self, kind + "_cap")
            or perf_counter() - self.started > self.seconds_cap
        ):
            self.refused_charges.append({
                "kind": kind,
                "requested": count,
                "elapsed_seconds": perf_counter() - self.started,
            })
            msg = f"Declared {kind}/elapsed resource cap reached"
            raise _BudgetError(msg)
        setattr(self, kind, getattr(self, kind) + count)
        if kind == "component":
            self.component_observed_callbacks += count

    def final_draws(self, inner: int) -> int:
        """Freeze positive equal bank sizes from the remaining model budget.

        Returns:
            The complete planned draw count per final bank.

        Raises:
            _BudgetError: No positive bank size fits the remaining budget.
        """
        count = (self.target_cap - self.target) // inner
        if count < 1:
            msg = "Remaining budget cannot support all four planned banks"
            raise _BudgetError(msg)
        return count

    def reserve_component(self, count: int) -> None:
        """Charge an unreclaimed upper bound separately from observed callbacks."""
        self.charge("component", count)
        self.component_observed_callbacks -= count
        self.component_reserved_upper_bound += count


def geometry(x: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Evaluate exact mixture value/score/Hessian in one model callback.

    Returns:
        Negative log density, gradient and Hessian at a single coordinate.
    """
    means, scales = np.array([-2.0, 2.0]), np.array([0.5, 0.9])
    terms = np.log([0.3, 0.7]) + norm.logpdf(x[0], means, scales)
    value = float(logsumexp(terms))
    responsibility = np.exp(terms - value)
    scores = -(x[0] - means) / scales**2
    score = float(responsibility @ scores)
    curvature = float(responsibility @ (1 / scales**2 - scores**2) + score**2)
    return -value, np.array([-score]), np.array([[curvature]])


def _target(points: np.ndarray, budget: Budget) -> np.ndarray:
    budget.charge("target", len(points))
    return np.asarray(
        logsumexp(
            np.log([0.3, 0.7])[:, None]
            + norm.logpdf(
                points[:, 0][None, :],
                np.array([-2.0, 2.0])[:, None],
                np.array([0.5, 0.9])[:, None],
            ),
            axis=0,
        )
    )


def _meter(proposal: ImportanceProposal, budget: Budget) -> ImportanceProposal:
    def sample(rng: np.random.Generator, n: int) -> np.ndarray:
        budget.charge("component", n)
        return proposal.sample(rng, n)

    def logpdf(x: np.ndarray) -> np.ndarray:
        budget.charge("component", len(x))
        return proposal.logpdf(x)

    return ImportanceProposal(proposal.identity, sample, logpdf)


def _normal(
    mean: float, scale: float, identity: str, budget: Budget
) -> ImportanceProposal:
    return _meter(
        ImportanceProposal(
            identity,
            lambda rng, n: np.asarray(
                norm.rvs(mean, scale, size=(n, 1), random_state=rng)
            ),
            lambda x: np.asarray(norm.logpdf(x[:, 0], mean, scale)),
        ),
        budget,
    )


def _freeze(
    components: tuple[ImportanceProposal, ...],
    defense: ImportanceProposal,
    history: tuple[ConstructionRecord, ...] = (),
) -> FrozenImportanceMixture:
    count = len(components)
    if not history:
        history = tuple(
            ConstructionRecord(
                f"fixed-{i}",
                p.identity,
                "retained",
                normalization="native normalized Normal",
                support="R",
            )
            for i, p in enumerate(components)
        )
    return FrozenImportanceMixture(
        (*components, defense),
        (*(0.75 / count for _ in components), 0.25),
        (*(0.0009765625 for _ in components), 0.0625),
        defense.identity,
        1,
        "Lebesgue-dx",
        (
            *history,
            ConstructionRecord(
                "defense",
                defense.identity,
                "retained",
                normalization="native Normal(0,4)",
                support="R",
            ),
        ),
    )


def _draw(
    mixture: FrozenImportanceMixture, rng: np.random.Generator, n: int
) -> np.ndarray:
    component = rng.choice(len(mixture.components), size=n, p=mixture.weights)
    points = np.empty((n, 1))
    for i, proposal in enumerate(mixture.components):
        selected = np.flatnonzero(component == i)
        points[selected] = proposal.sample(rng, len(selected))
    return points


def _write(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


class PolicyWorld:
    """Construct independently per outer replicate, then evaluate frozen banks."""

    def __init__(self, directory: Path) -> None:
        """Persist the complete original policy/outer/inner registry."""
        self.directory = directory
        self.ledger = [
            {
                "policy": policy,
                "outer": outer,
                "status": "planned",
                "banks": ["planned"] * INNER,
                "estimates": [None] * INNER,
            }
            for policy in POLICIES
            for outer in range(OUTER)
        ]
        self.save()

    def save(self) -> None:
        """Persist every planned, completed and blocked construction/bank."""
        _write(self.directory / "attempts.json", self.ledger)

    def generate(self, config: dict[str, Any], *, rep: int = 0) -> tuple[float, dict]:
        """Execute one complete capped policy; unexpected faults propagate.

        Returns:
            Known integral one and the complete policy outcome/cost receipt.
        """
        policy_started = perf_counter()
        policy = config["policy"]
        policy_id = POLICIES.index(policy)
        row = self.ledger[policy_id * OUTER + rep]
        root = self.directory / f"{policy}-{rep}"
        root.mkdir()
        budget = Budget(
            target_cap=1 if policy == "refusal_control" else 4096,
            started=policy_started,
        )
        row["status"] = "constructing"
        self.save()
        try:  # ruff: ignore[too-many-statements-in-try-clause] -- retain one complete policy lifecycle
            mixture = self.construct(policy, policy_id, rep, root, budget)
            budget.charge("target", 0)
            row["construction_seconds"] = perf_counter() - budget.started
            row["construction_target_units"] = budget.target
            row["construction_component_units"] = budget.component
            if mixture is None:
                row["status"] = "construction_refused"
                row["banks"] = ["blocked_by_construction"] * INNER
            else:
                # Allocate remaining target units once, BEFORE final evaluation.
                n = budget.final_draws(INNER)
                row["final_draws_per_bank"] = n
                _write(
                    root / "evaluation-plan.json",
                    {
                        "draws_per_bank": n,
                        "banks": INNER,
                        "frozen_mixture": mixture.metadata(),
                        "remaining_target_units": budget.target_cap - budget.target,
                        "stopping": "fixed planned counts; no empirical MCSE rule",
                    },
                )
                for inner in range(INNER):
                    row["banks"][inner] = "running"
                    self.save()
                    rng = np.random.default_rng(
                        np.random.SeedSequence([20261210, 17, policy_id, rep, inner])
                    )
                    evaluated = evaluate_importance_nodes(
                        lambda x: _target(x, budget),
                        mixture.components,
                        mixture.weights,
                        _draw(mixture, rng, n),
                        defensive_component=mixture.defensive_component,
                        unit_id="known-mixture",
                        parameter_id="fixed",
                        attempt_id=f"{policy}-{rep}-{inner}",
                        draw_identity=f"final-{policy}-{rep}-{inner}",
                        target_identity="normal-mixture-.3-.7",
                        proposal_identity=mixture.identity,
                        sampling_scheme="iid",
                        replicate_identity=f"outer-{rep}:inner-{inner}",
                        directory=root / f"evaluation-{inner}",
                    )
                    budget.charge("target", 0)
                    row["banks"][inner] = evaluated.summary.status
                    row["estimates"][inner] = (
                        float(np.exp(evaluated.summary.log_estimate))
                        if evaluated.summary.log_estimate is not None
                        else None
                    )
                    self.save()
                row["status"] = (
                    "estimated"
                    if all(v is not None for v in row["estimates"])
                    else "evaluation_refused"
                )
        except _BudgetError as error:
            row["status"] = "budget_refused"
            row["reason"] = str(error)
            row["banks"] = [
                "budget_refused"
                if v == "running"
                else "blocked_by_budget"
                if v == "planned"
                else v
                for v in row["banks"]
            ]
        except Exception as error:
            row["status"] = "fault"
            row["banks"] = [
                "fault" if value == "running" else value for value in row["banks"]
            ]
            _write(
                root / "fault.json",
                {"type": type(error).__name__, "reason": str(error)},
            )
            raise
        finally:
            self.finish(row, budget, root)
        return 1.0, row

    def finish(self, row: dict, budget: Budget, root: Path) -> None:
        """Retain measured partial/completed costs before final receipt writes."""
        if "construction_seconds" not in row:
            row["construction_seconds"] = perf_counter() - budget.started
            row["construction_cost_scope"] = "partial through refusal/fault"
            row["construction_target_units"] = budget.target
            row["construction_component_units"] = budget.component
        row["total_seconds"] = perf_counter() - budget.started
        row["cost_scope"] = (
            "policy setup through work/history persistence; "
            "final ledger/receipt writes and imports excluded"
        )
        row["resources"] = {**asdict(budget), "started": "monotonic process clock"}
        self.save()
        _write(root / "receipt.json", row)

    def construct(
        self, policy: str, policy_id: int, rep: int, root: Path, budget: Budget
    ) -> FrozenImportanceMixture | None:
        """Retain native construction without a substitute after failure.

        Returns:
            Frozen normalized mixture, or None after native construction refusal.
        """
        rng = np.random.default_rng(
            np.random.SeedSequence([20261210, 3, policy_id, rep])
        )
        defense = _normal(0.0, 4.0, "normal-defense", budget)
        means = np.array([-1.0, 1.0])
        if policy != "fixed":
            means += rng.normal(0.0, 0.3, 2)
        initial = _freeze(
            tuple(
                _normal(float(mean), 1.4, f"initial-{i}", budget)
                for i, mean in enumerate(means)
            ),
            defense,
        )
        if policy == "fixed":
            _write(
                root / "component-laws.json",
                {"means": [*means.tolist(), 0.0], "scales": [1.4, 1.4, 4.0]},
            )
            return initial
        if policy in {"multistart", "refusal_control"}:

            def callback(x: np.ndarray, item: int) -> Any:
                budget.charge("target", 1)
                return geometry(x)[item]

            starts = tuple(
                (float(x),)
                for x in np.array([-2.0, 0.0, 2.0]) + rng.normal(0.0, 0.3, 3)
            )
            fitted = fit_laplace_multistart(
                lambda x: callback(x, 0),
                lambda x: callback(x, 1),
                lambda x: callback(x, 2),
                starts=starts,
                bounds=((-6.0, 6.0),),
                separation=0.1,
                target_identity="normal-mixture-.3-.7",
                coordinate_identity="Lebesgue-dx",
                derivative_identity="analytic-mixture",
                attempt_id=f"{policy}-{rep}",
                directory=root / "construction",
                max_iterations=50,
            )
            if not fitted.components:
                return None
            native = json.loads(
                (root / "construction/attempts.json").read_text(encoding="utf-8")
            )
            local_means, local_scales = [], []
            for record in native:
                if record["status"] == "retained":
                    local = root / "construction" / str(record["index"])
                    with np.load(local / "geometry.npz") as raw:
                        local_means.append(float(raw["mode"][0]))
                    local_scales.append(
                        float(1 / np.sqrt(np.load(local / "precision.npy")[0, 0]))
                    )
            _write(
                root / "component-laws.json",
                {"means": [*local_means, 0.0], "scales": [*local_scales, 4.0]},
            )
            return _freeze(
                tuple(_meter(p, budget) for p in fitted.components),
                defense,
                fitted.constructions,
            )
        development = evaluate_importance_nodes(
            lambda x: _target(x, budget),
            initial.components,
            initial.weights,
            _draw(initial, rng, 256),
            defensive_component=defense.identity,
            unit_id="known-mixture",
            parameter_id="fixed",
            attempt_id="development",
            draw_identity=f"development-{rep}",
            target_identity="normal-mixture-.3-.7",
            proposal_identity=initial.identity,
            sampling_scheme="iid",
            replicate_identity=f"development-{rep}",
            directory=root / "development",
        )
        # Reserve a conservative bound for all internally scored Gaussian nodes.
        # Validation scores 2*256; at most512 objectives score 2*256 each.
        budget.reserve_component(2 * 256 * (512 + 1))
        fitted = fit_mixture_geometry(
            initial,
            development,
            locations=means[:, None],
            scales=np.full((2, 1), 1.4),
            location_bounds=np.tile([[[-5.0, 5.0]]], (2, 1, 1)),
            scale_bounds=np.tile([[[0.15, 4.0]]], (2, 1, 1)),
            objective="cross_entropy",
            development_identity=f"development-{rep}",
            fitting_identity=f"geometry-{rep}",
            receipt_identity=f"receipt-{rep}",
            directory=root / "construction",
            maxiter=100,
            max_evaluations=512,
        )
        if fitted.mixture is None:
            return None
        mixture = fitted.mixture
        native = np.load(root / "construction/native-parameters.npy")
        _write(
            root / "component-laws.json",
            {
                "means": [*native[3:5].tolist(), 0.0],
                "scales": [*np.exp(native[5:]).tolist(), 4.0],
            },
        )
        # Returned local Gaussian callbacks are native; meter their final use.
        return replace(
            mixture,
            components=tuple(
                _meter(p, budget) if i < 2 else p
                for i, p in enumerate(mixture.components)
            ),
        )


class PolicyScore:
    """Expose a usable outer score only after all planned inner banks succeed."""

    def score(
        self, truth: float, observed: dict, config: dict[str, Any]
    ) -> dict[str, float]:
        """Return full cost and squared error, retaining absent scores as NaN."""
        del config
        estimates = observed["estimates"]
        error = (
            float((np.mean(estimates) - truth) ** 2)
            if observed["status"] == "estimated"
            else float("nan")
        )
        return {"squared_error": error, "seconds": observed["total_seconds"]}


def run(directory: Path) -> None:
    """Execute the frozen complete outer/inner registry using the grid runner.

    Raises:
        RuntimeError: Complete execution fails the predeclared software controls.
    """
    campaign_started = perf_counter()
    directory.mkdir(parents=True, exist_ok=False)
    source = Path(__file__).read_bytes()
    (directory / "source.py").write_bytes(source)
    _write(
        directory / "plan.json",
        {
            "source_sha256": hashlib.sha256(source).hexdigest(),
            "python": platform.python_version(),
            "versions": {
                name: version(name)
                for name in ("trade-study", "op-infer", "numpy", "scipy")
            },
            "infer_sources": {
                str(path.relative_to(Path(op_infer.__file__).parent)): hashlib.sha256(
                    path.read_bytes()
                ).hexdigest()
                for path in sorted(Path(op_infer.__file__).parent.rglob("*.py"))
            },
            "geometry_max_evaluations": 512,
            "geometry_maxiter": 100,
            "multistart_max_iterations": 50,
            "development_nodes": 256,
            "component_reservation": 2 * 256 * (512 + 1),
            "cap_scope": (
                "matched declared resource caps; not equal realized work or wall time"
            ),
            "elapsed_scope": "cooperative checks; no hard preemption; imports excluded",
            "policies": POLICIES,
            "outer_constructions_each": OUTER,
            "inner_banks_each": INNER,
            "target_cap": 4096,
            "component_cap": 1_000_000,
            "seconds_cap": 60.0,
            "refusal_control_target_cap": 1,
            "budget_meaning": (
                "model callback node units, reserved component "
                "operations, cooperative wall-time cap"
            ),
            "stopping": "fixed caps/counts; no empirical MCSE/ESS/tail stopping",
            "streams": (
                "independent policy/outer construction and "
                "final policy/outer/inner addresses"
            ),
            "known_integral": 1.0,
            "software_control_expected_counts": {
                "ordinary_outer_estimated": 24,
                "ordinary_banks_estimated": 96,
                "adverse_construction_refused": 8,
                "adverse_banks_blocked": 32,
            },
        },
    )
    world = PolicyWorld(directory)
    result = run_grid(
        world,
        PolicyScore(),
        [{"policy": p} for p in POLICIES],
        [
            Observable("squared_error", Direction.MINIMIZE),
            Observable("seconds", Direction.MINIMIZE),
        ],
        n_reps=OUTER,
        max_retries=0,
        n_jobs=1,
        checkpoint_path=directory / "checkpoint.sqlite",
        checkpoint_key=hashlib.sha256(source).hexdigest(),
    )
    np.savez(directory / "runner-scores.npz", scores=result.scores)
    _write(directory / "runner-metadata.json", result.metadata)
    ordinary = [row for row in world.ledger if row["policy"] != "refusal_control"]
    adverse = [row for row in world.ledger if row["policy"] == "refusal_control"]
    counts = {
        "ordinary_outer_planned": 24,
        "ordinary_outer_estimated": sum(
            row["status"] == "estimated" for row in ordinary
        ),
        "ordinary_banks_planned": 96,
        "ordinary_banks_estimated": sum(
            state == "estimated" for row in ordinary for state in row["banks"]
        ),
        "adverse_outer_planned": 8,
        "adverse_construction_refused": sum(
            row["status"] == "construction_refused" for row in adverse
        ),
        "adverse_banks_planned": 32,
        "adverse_banks_blocked": sum(
            state == "blocked_by_construction"
            for row in adverse
            for state in row["banks"]
        ),
    }
    passed = (
        counts["ordinary_outer_estimated"] == 24
        and counts["ordinary_banks_estimated"] == 96
        and counts["adverse_construction_refused"] == 8
        and counts["adverse_banks_blocked"] == 32
    )
    counts["outer_status_counts"] = {
        policy: {
            status: sum(
                row["policy"] == policy and row["status"] == status
                for row in world.ledger
            )
            for status in sorted({row["status"] for row in world.ledger})
        }
        for policy in POLICIES
    }
    counts["bank_status_counts"] = {
        policy: {
            status: sum(
                row["policy"] == policy and state == status
                for row in world.ledger
                for state in row["banks"]
            )
            for status in sorted({
                state for row in world.ledger for state in row["banks"]
            })
        }
        for policy in POLICIES
    }
    _write(
        directory / "result.json",
        {
            "execution_status": "complete",
            "campaign_seconds": perf_counter() - campaign_started,
            "campaign_scope": (
                "all setup, runner, policies and persistence "
                "before this receipt; imports excluded"
            ),
            "software_control_gate": "passed" if passed else "failed",
            **counts,
        },
    )

    if not passed:
        msg = "Complete execution failed the predeclared software-control counts"
        raise RuntimeError(msg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    run(parser.parse_args().directory)
