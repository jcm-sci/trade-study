"""Compare two observation designs using all four packages and analytic controls.

This Gaussian amplitude example uses an exact conjugate estimator. The separate
compiled-inference vignette demonstrates native NUTS; no sampler is implemented
here. Experimental assays and measured compute costs have separate meanings.
"""

from __future__ import annotations

import argparse
import json
import time
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
from op_engine import CoreSolver, ModelCore
from op_engine.core_solver import RunConfig
from op_infer.observe import IIDObservation
from op_infer.rng import RandomKey
from op_system import StructuralModelIdentity, compile_spec

from trade_study import Direction, Observable, run_grid

_RATE = 0.7
_SIGMA = 0.2
_TIMES = np.linspace(0.0, 1.0, 5)
_SENSOR = IIDObservation(family="normal", scale=_SIGMA)


class _DecayMeasurements:
    def __init__(self, basis: np.ndarray) -> None:
        self.basis = basis

    def generate(
        self, config: dict[str, Any], *, rep: int = 0
    ) -> tuple[float, tuple[np.ndarray, np.ndarray]]:
        theta = float(
            RandomKey(seed=2027, stream="final-parameter", index=rep)
            .numpy_generator()
            .normal()
        )
        # Common nested measurements pair the designs within a replicate;
        # different replicate addresses remain independent evaluation cohorts.
        values = _SENSOR.sample(
            theta * self.basis,
            RandomKey(seed=2027, stream="final-measurement", index=rep),
        )
        n = config["assays"]
        return theta, (self.basis[:n], np.asarray(values)[:n])


class _AmplitudeError:
    def score(
        self,
        truth: float,
        observed: tuple[np.ndarray, np.ndarray],
        config: dict[str, Any],
    ) -> dict[str, float]:
        basis, values = observed
        variance = 1.0 / (1.0 + float(basis @ basis) / _SIGMA**2)
        mean = variance * float(basis @ values) / _SIGMA**2
        return {"squared_error": (mean - truth) ** 2, "assays": float(config["assays"])}


def main(directory: Path) -> None:
    """Freeze an analytic decision before independent evaluation and retain outputs."""
    directory.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    model = compile_spec({
        "kind": "expr",
        "state": ["x"],
        "equations": {"x": "-rate*x"},
    })
    core = ModelCore(1, 1, _TIMES)
    core.set_initial_state(np.ones((1, 1)))
    CoreSolver(core).run(
        lambda t, x: model.eval_fn(t, x[:, 0], rate=_RATE)[:, None],
        config=RunConfig(method="rk4", fixed_max_step=0.01),
    )
    basis = np.asarray(core.state_array[:, 0, 0])
    np.testing.assert_allclose(basis, np.exp(-_RATE * _TIMES), rtol=3e-11, atol=3e-11)
    designs = [{"design": "two", "assays": 2}, {"design": "five", "assays": 5}]
    risks = [
        1 / (1 + float(basis[: d["assays"]] @ basis[: d["assays"]]) / _SIGMA**2)
        for d in designs
    ]
    # Declared teaching preference: one assay costs .005 units of squared error.
    criterion = [
        risk + 0.005 * d["assays"] for risk, d in zip(risks, designs, strict=True)
    ]
    selected = designs[int(np.argmin(criterion))]["design"]
    plan = {
        "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "model_identity": StructuralModelIdentity.from_compiled(model).digest,
        "versions": {
            name: version(name)
            for name in ("trade-study", "op-system", "op-engine", "op-infer", "numpy")
        },
        "designs": designs,
        "times": _TIMES.tolist(),
        "prior": "amplitude~Normal(0,1)",
        "rate": _RATE,
        "noise_sd": _SIGMA,
        "analytic_bayes_risks": risks,
        "assay_weight": 0.005,
        "selected_before_evaluation": selected,
        "planned_replicates": 128,
        "evaluation_seed": 2027,
        "scope": "synthetic exact conjugate control; no application calibration claim",
    }
    (directory / "frozen-plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    preparation = time.perf_counter() - started
    execution_start = time.perf_counter()
    results = run_grid(
        _DecayMeasurements(basis),
        _AmplitudeError(),
        designs,
        [
            Observable("squared_error", Direction.MINIMIZE),
            Observable("assays", Direction.MINIMIZE),
        ],
        n_reps=128,
    )
    np.save(directory / "scores.npy", results.scores)
    observed_risks = results.scores[:, 0].reshape(2, 128).mean(axis=1)
    # A Normal conjugate posterior-mean error has variance equal to this risk;
    # six standard errors give a deliberately broad fixed software smoke check.
    tolerance = 6 * np.asarray(risks) * np.sqrt(2 / 128)
    np.testing.assert_array_less(np.abs(observed_risks - risks), tolerance)
    report = {
        "selected_before_evaluation": selected,
        "empirical_risks": observed_risks.tolist(),
        "analytic_risks": risks,
        "planned_per_design": 128,
        "recorded_per_design": [
            int(np.sum([c["design"] == d["design"] for c in results.configs]))
            for d in designs
        ],
        "compute_seconds": {
            "preparation": preparation,
            "evaluation": time.perf_counter() - execution_start,
        },
        "compute_scope": (
            "inside main through checks and report construction; "
            "imports/startup and final report write excluded"
        ),
        "experimental_cost": (
            "two or five assays per evaluation cohort; distinct from compute seconds"
        ),
    }
    (directory / "decision.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    main(parser.parse_args().directory)
