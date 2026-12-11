# Declared fidelity, promotion and costs

`FidelityContext`, `FidelityTask`, `FidelityAttempt` and `FidelityCost` retain a
bounded execution contract around existing runners. They do not schedule tasks,
choose an allocation policy or certify numerical accuracy. Use `run_grid`,
`Study`, adaptive/Hyperband execution and `EvaluationCache` for their existing
execution roles.

Declare the model implementation, data, score, observation and objective meanings,
replication policy and intended target fidelity. Give each task its requested
fidelity, configuration reference, phase, parent and random-stream/replicate
address. References identify caller-retained evidence; equal strings do not
establish scientific equivalence. `task.identity` includes the whole task;
`task.execution_revision` binds context, fidelity and randomness for existing
checkpoint keys. `task.cache(path)` supplies the corresponding cache declarations.
The native runner still binds actual configurations and replicate numbers.
Include every behavior-changing input in those declarations and actual configs.

Use `require_compatible_fidelity` before comparing stages. It refuses different
data, observation, score, objective, replication or target definitions. Model
implementation revisions can differ when comparing numerical implementations of
the same declared task; the caller must qualify that relationship. Different
fidelity labels are neither an accuracy ordering nor permission to compare
different observation laws.

The [record field reference](../api/fidelity.md#record-field-contracts) lists
every retained field, including requested versus actual fidelity and the exact
meaning of complete-budget accounting.

## Freeze selection and final evaluation

Create a `FidelityPromotion` containing all development tasks, selected
configuration references, the prespecified criterion, a separate final stream and
the complete planned final tasks. Freeze it to a new path before final callbacks,
then call `validate_final(tasks, path)` before invoking the existing runner.
The frozen bytes bind final task identities, configuration, replicate addresses,
fidelity, context and lineage. Subsets, renamed duplicate evaluations, missing or
cyclic parents and unrelated configuration parents are refused. Final tasks must
request the intended target fidelity and use the declared new stream. Deliberate
common random numbers across different configurations remain possible during
development.

The package checks declarations and immutable bytes. It cannot verify that the
simulator implements its named streams, authenticate the criterion, prove that
no final data were inspected, or prevent a caller running outside this boundary.
Use the existing checkpoint/cache mechanisms for replay. A selected-config record
is not an error-controlled stopping or selection procedure. Uncertainty-driven
selection requires a separately justified consumer procedure; these records do
not supply a universal precision or ESS threshold.

## Retain the whole budget

Record every planned evaluation, including failures and timeouts, in
`FidelityAttempt`. Record the actual fidelity even after fallback. A successful
fallback can still increment `non_target_validation`; complete costs do not make
it a target-fidelity result. Retain raw result/failure artifacts. If a native
runner retries, the terminal task record must include the cost of every attempt
and reference the complete retry history; do not create renamed copies at the
same evaluation address or drop failed work.

Register separate preparation/training/calibration cost identities before work.
Pass that registry explicitly as `planned_cost_ids` to `fidelity_budget` along
with all actual rows. Missing tasks and missing/unknown cost rows prevent a
`complete_budget` result. Duplicate or unplanned task, evaluation and cost
identities are refused; nonfinite/negative costs are invalid. A shared one-time
charge must not also be included in every task's cost. `observed_seconds` is a
lower bound when records are incomplete. It sums charged durations: concurrent
tasks contribute task-seconds and can overlap in elapsed wall-clock time. Completeness is conditional on the
caller having declared the entire task/cost scope; omitted registry entries or
false measurements cannot be inferred by the package. Budget completeness says
nothing about scientific adequacy or independence of statistical replicates.

## Executable non-ODE example

```sh
uv run python examples/fidelity_records.py /tmp/fidelity-records
```

The complete sample-mean example runs six development tasks at four samples,
selects between two offsets using a source-declared rule, freezes three final
tasks and evaluates them with 64 samples on a distinct random stream. It uses the
actual `run_grid`, native caches and checkpoints. It retains planned tasks/costs,
frozen promotion, raw results, attempts and budget receipts. Existing output
paths are refused. Nine evaluations and four separate charges are accounted for.
Timing starts inside the example function and ends after final execution,
excluding interpreter/import startup and the final three reporting-file writes.
Cache entries here are initially empty; a cache hit's retained original cost is
not a measurement of newly incurred reuse cost. Record acquisition cost and
reuse cost according to a declared scope in a real reused campaign.

This small example does not benchmark allocation efficiency, qualify adaptive
selection error or compare uniform/staged/adaptive policies at matched budgets.
Those are separate opt-in followups to
[#177](https://github.com/jcm-sci/trade-study/issues/177). The records introduce no
second HPC scheduler: task/parent identities can accompany the existing frozen
Slurm task and dependency records. OP solver/refinement consumers can use the same
records after separately qualifying model, observation, objective and derivative
contracts; OP packages are not core dependencies.

## Read the adverse panel before accepting a result

The same executable now retains three separate manufactured controls in
`adverse-controls/`: an actual deliberate callback failure, a successful
calculation with its cost deliberately marked unknown, and a requested 64-sample
validation executed at four samples. All three planned tasks remain visible.
The panel reports one failure, one unknown cost and one non-target validation;
its budget is incomplete. A finite fallback result does not count as the
requested final fidelity.

This panel is separate from the nine-task screening/validation campaign and
runs after that campaign's timing boundary. Its recorded callback durations
exclude panel artifact writes and interpreter/import startup. It demonstrates
accounting contracts, not a recommendation to hide costs or accept low fidelity.
Unexpected exceptions propagate; only the explicitly manufactured refusal is
handled. Keep experimental sample/assay costs separate from these compute costs.
