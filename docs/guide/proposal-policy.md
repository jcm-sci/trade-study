# Compare a complete proposal policy

An integration policy includes proposal construction as well as final draws.
This manufactured comparison uses the existing grid runner to repeat that
whole process under common declared resource caps. It keeps independent
construction replicates separate from repeated evaluation of one frozen fit.
It adds no scheduler or automatic stopping rule.

## Define the experiment before construction

The target density is the normalized mixture
`0.3 Normal(-2, 0.5) + 0.7 Normal(2, 0.9)` on the real line, so its integral
is exactly one. All policies retain a positive `Normal(0,4)` defensive
component. Local components are native normalized Gaussians.

| Policy | Construction | Final evaluation |
| --- | --- | --- |
| Fixed | Two declared Gaussians at -1 and 1, scale 1.4; no target fitting | Four independent banks |
| Multistart | Three independently jittered starts, bounded native SciPy searches and retained separated local Gaussians | Four banks after freezing construction |
| Fitted | Two jittered initial Gaussians; 256 development nodes; native bounded cross-entropy fitting of locations, scales and weights | Four new banks, never used for fitting |

Each ordinary policy has eight independent outer constructions and four inner
banks per construction. Policy, outer, construction/development and inner
evaluation addresses are distinct. These are independent comparisons, not
paired common-random-number contrasts. The fixed policy deliberately has the
same declared proposal at every outer replicate.

The common cap vector is 4,096 model-node units, 1,000,000 charged component
units and a cooperative 60-second elapsed limit per whole policy replicate.
One target-density node costs one model unit. In the analytic multistart
callback, value, gradient and Hessian are computed together, so each callback
costs one unit, including repeated native requests. These are declared work
proxies, not measured FLOPs or a universal conversion to runtime.

Observed component sampling/density callbacks are counted separately from
the fitted policy's conservative reservation for internally scored Gaussian
nodes: `2 * 256 * (512+1)`. That reservation covers the two-local geometry
validation and at most 512 objective calls. Unused reservation is not reclaimed.
Receipts expose both counters and their charged sum. Complete observed elapsed
cost is reported separately; equal caps do not imply equal realized work or
wall time. Cooperative elapsed checks cannot preempt one slow native call;
use the external supervisor in the reproduction command too.

After construction, the remaining model budget is divided once among four
fixed-size final banks. Construction failures block their planned banks and
retain their spent cost. No empirical MCSE, ESS or tail statistic changes
these counts or authorizes early stopping.

## Inspect all outer outcomes and total costs

![Every outer mean of four independent importance banks compared with the known integral one, alongside complete construction-plus-evaluation costs for each outer policy replicate.](../assets/proposal-policy/figure.svg)

Every plotted point on the left is the mean of four fresh banks conditional
on one frozen proposal. Points at the same index in different policies are
independent. Displayed means are rounded to twelve decimal places after full
raw-density checks. The right panel includes construction, development,
optimization, final evaluation and history persistence; imports and final
ledger/receipt writes are excluded. The separate campaign receipt includes
shared setup, runner overhead and those policy writes before its own final write. These eight observations
per policy do not establish a general efficiency ranking or a reuse crossover.

--8<-- "docs/assets/proposal-policy/summary.txt"

The separate refusal control gives each multistart construction only one
model unit. All eight constructions refuse, all 32 planned banks remain
blocked and no fallback estimate is admitted. Their costs stay in the table.
The [execution result](../assets/proposal-policy/native-result.json)
distinguishes complete execution from the predeclared software-control gate,
with complete ordinary/adverse outer and bank denominators.

## Separate conditional and construction variability

For a fixed fitted proposal, the sample variance of its four bank estimates
describes conditional evaluation variability. The table averages that
quantity across outer fits and divides by four to match the variance of a
four-bank mean. The variance of the eight outer means instead includes both
evaluation noise and any change in their conditional expectations.

For this normalized full-support control, ordinary importance sampling is
unbiased conditional on every frozen proposal, and the broad Gaussian defense
gives a finite second moment. Thus every conditional expectation is one:
the between-fit variance of the *exact conditional mean* is zero. Fitting can
still change conditional variance and cost substantially. The displayed raw
residual, `variance(outer means) - mean(within-fit variance)/4`, estimates the
between-fit mean term noisily; it is retained even when negative. A negative
value is not truncated to zero or treated as evidence of negative variance.
Four inner and eight outer replicates are a small diagnostic bank, not a
powered comparison or a confidence certificate for an unknown target.

## Reproduce and inspect the raw calculation

The optional producer uses reviewed public inference source; it does not add
an inference dependency to the trade-study core. From a source checkout:

```sh
uv sync --extra dev --python 3.12
uv pip install --python .venv/bin/python \
  'op-infer[study] @ git+https://github.com/ACCIDDA/op_infer@fa52f8d5eedd43a4f1da21c80afcf6f42f113f03'
timeout 600 .venv/bin/python examples/proposal_policy.py /tmp/proposal-policy-new
.venv/bin/python examples/illustrate_proposal_policy.py \
  --native-directory /tmp/proposal-policy-new
.venv/bin/python examples/illustrate_proposal_policy.py --check
```

`timeout` is the external Linux supervisor. Choose a corresponding explicit
supervisor on another platform. Rendering also needs the optional Matplotlib
dependency; verification needs NumPy only. Use a fresh native directory.

The [plan](../assets/proposal-policy/native-plan.json),
[complete ledger](../assets/proposal-policy/native-attempts.json),
[normalized component laws](../assets/proposal-policy/laws.json),
[all raw final banks](../assets/proposal-policy/banks.npz) and
[vector PDF](../assets/proposal-policy/figure.pdf) accompany this page.
The independent checker reconstructs each target and whole-mixture density
from Gaussian parameters, checks every raw weight and estimate, and refuses
missing banks, failed control counts or lost resource charges. The native
directory additionally retains every local search, optimizer call, development
bank, failure, exact source/runtime identity and runner checkpoint.

This bounded experiment does not implement general optimal allocation,
data-adaptive MCSE stopping, unknown-mode discovery or applied-model
qualification. Continue with [fidelity records](fidelity.md) when declaring
screening, promotion and final-validation identities, and with the
[replicated comparison](replicated-comparison.md) for a simpler paired design.
