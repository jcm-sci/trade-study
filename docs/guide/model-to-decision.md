# From model to observation design

A useful trade study starts with a decision and its competing objectives. Here
we choose between two and five noisy measurements of a decaying signal. More
assays improve expected amplitude estimation, but also increase experimental
burden. The numerical model is deliberately small enough to check independently.

| Step | Package role | Independent control |
| --- | --- | --- |
| Declare `dx/dt=-rate*x` | op_system | Structural identity and explicit state order |
| Evaluate the signal basis | op_engine | CPU float64 RK4 versus `exp(-rate*t)` |
| Generate noisy measurements | op_infer | One declared Normal observation law and addressed random streams |
| Compare designs and objectives | trade-study | Complete fixed evaluation bank and conjugate Gaussian risk |

The rate is fixed at 0.7, amplitude has a Normal(0,1) prior, and measurement noise
has standard deviation 0.2. This is a mathematical signal example: its Gaussian
amplitude can be negative. The posterior mean is available in closed form, so
this example implements no sampler and trains no estimator. Continue to
[compiled inference](https://accidda.github.io/op_infer/dev/compiled-inference/)
for the separately qualified native NUTS calculation and calibration artifacts.

## Freeze the decision before independent evaluation

The two designs use the first two or all five times on `[0,1]`. For a design basis
`b`, the exact posterior variance and prior-predictive mean squared error are
`1 / (1 + dot(b,b)/noise_variance)`. Before simulating the evaluation bank, the
example freezes a teaching preference: minimize that risk plus `0.005 * assays`.
That exchange rate is a declared preference in squared-error units per assay;
it is not a universal scientific recommendation.

The fixed final bank contains 128 independent parameter/measurement replicates
per design. Designs share their nested observations within each replicate, making
the comparison paired. Those shared measurements are not independent replicates.
The selected design is never changed after inspecting the evaluation outcomes.
Raw errors and assay counts remain available, so a reader can inspect the two
objectives separately rather than treating the preference weight as a fact.

## Reproduce the small control

Install this source checkout with system 0.12.0, engine 0.10.1 and the reviewed
public inference source pinned by the `model-to-decision-current` CI job. The
historical `fisher-op-stack` lane is retained separately. Exact pins are in
[the workflow](https://github.com/jcm-sci/trade-study/blob/main/.github/workflows/ci.yml).
The optional OP packages are not trade-study core dependencies. Then run:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  uv run --no-sync python examples/model_to_decision.py NEW
```

The command refuses an existing output directory. It saves a source/model/version
plan before evaluation, raw score arrays and a decision receipt with planned
counts, analytic/empirical risks and compute timings. Record producer commits
alongside versions when installing development source. The model basis is checked
against the exponential solution; a deliberately broad six-standard-error smoke
check compares empirical errors with the independent Gaussian risk. This small
CPU control does not establish application calibration or a powered decision rule.

Experimental cost is two or five assays per cohort. Compute cost includes the
one-time model/basis preparation and all fixed-bank execution; startup/imports and
the final report write are excluded. Neither cost should silently replace the
other. For screening learned estimators or numerical fidelities, continue to
[frozen promotion and complete costs](fidelity.md), retaining failures and an
independent final bank rather than reusing development outcomes.
