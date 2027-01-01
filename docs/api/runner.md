# Runner

Execute simulations across experimental grids.

For expensive grids, pass `checkpoint_path="run.sqlite"` and a caller-managed
`checkpoint_key="model-v1-data-v3"`. Successful evaluations are committed one
at a time, including by parallel workers. Resume with the same ordered grid,
replicate count, observable/annotation definitions, and revision. Completed
tasks are loaded; only unfinished tasks are evaluated. Configurations with
identical values at different grid positions remain separate design points.
Callbacks run for all rows, including recovered rows, in original task order.

`max_retries=2` permits two additional attempts for each unfinished task during
that invocation. The default is zero and propagates the first exception.
Simulator and scorer exceptions are retried with the same configuration and
replicate id. Interrupts are not retried. Metadata records total attempts across
invocations and marks recovered rows with `recovered=True`.

Checkpoint identity checks inspectable class code and structural definitions.
Change the revision when instance settings, external data, or randomness
semantics change. Use a new path for an incompatible definition. Run one grid
invocation at a time against a ledger; its workers may run in parallel. A crash
between an external side effect and saving its result may require repeating
that evaluation. Make side effects safe to repeat. Retry limits do not bound
the number of explicit resume invocations.

## Splitting a grid over jobs

`shard=(index, count)` evaluates one of `count` disjoint parts of a grid, for example in
one cluster job each. Every part is called with the complete grid, so configurations,
`design_point` and `rep` are those of the undivided run, and so are the scores of a
simulator whose randomness depends only on its configuration and `rep`. Evaluations are
dealt in turn: with designs of different cost, a number of parts that divides `n_reps`
gives each part the same number of replicates of every design.

```python
import sys

from study import grid, observables, scorer, world  # your definitions

from trade_study import merge_grid_checkpoints, run_grid

paths = [f"shard-{i}.sqlite" for i in range(8)]
options = {"n_reps": 64, "checkpoint_key": "model-v1-data-v3"}
if sys.argv[1] == "merge":  # after the jobs
    merged = merge_grid_checkpoints(paths, "grid.sqlite")
    results = run_grid(world, scorer, grid, observables, checkpoint_path=merged, **options)
else:
    i = int(sys.argv[1])
    run_grid(
        world, scorer, grid, observables,
        checkpoint_path=paths[i], shard=(i, len(paths)), **options,
    )
```

Use one checkpoint for each part, because SQLite files are not safe for writes from
several machines on network filesystems. A part that was interrupted resumes from its own
checkpoint. The merge refuses missing evaluations, checkpoints of another definition and
different scores for the same evaluation. The last `run_grid` call evaluates nothing; it
builds the table. The definition includes the module of the simulator and scorer, so
import them from the same module in every job, as above.
See [Slurm](../guide/slurm.md#split-one-grid-over-tasks) for submission.

## Reusing identified evaluations

Reuse is opt-in through an explicit cache:

```python
cache = EvaluationCache(
    "evaluations.sqlite",
    revision="simulator-v2-scorer-v1-data-v3-annotations-v1",
    replicate_namespace="experiment-2026-seed-17",
    fidelity="high",
)
results = run_grid(world, scorer, grid, observables, n_reps=3, cache=cache)
```

The key includes a typed canonical configuration, replicate id, caller revision,
replicate namespace, fidelity, inspectable simulator/scorer class code,
objective definitions and annotation semantics. Grid position and total replicate
count are excluded: reordering designs or requesting more replicates can reuse
identical existing evaluations. Raw result rows still retain the current grid's
design-point ids. Different replicate ids and independent experiment namespaces
remain distinct even when their configurations match.

The caller must update the revision when instance settings, external data,
globals or opaque callable behavior changes. The replicate namespace must
identify the actual randomness/seed convention. Use a fresh namespace for an
independent experiment; matching configuration alone never establishes reuse.
Supported scalar/container configurations preserve types; opaque values are
refused. Cached evaluators must not mutate their configuration.

`cache_bypass=True` skips reads and writes, leaving stored evidence untouched.
`cache.clear()` invalidates all contexts in the cache file. Changing identity
creates a new context. Conflicting scores for one identity are refused.
Metadata exposes `cache_hit`, `cache_key`, and the revision/namespace/fidelity
context. Cached wall time is the original evaluation's time. Completed grid
checkpoints can populate the cache without re-evaluation; bypassing the cache
does not bypass checkpoints. Concurrent workers may evaluate an absent identity
more than once before either saves; reuse does not promise exactly-once effects.

::: trade_study.EvaluationCache

::: trade_study.run_grid

::: trade_study.merge_grid_checkpoints

::: trade_study.run_adaptive

## Sequential replication

`run_sequential(..., policy=ReplicationPolicy(...))` starts every design with
`min_reps`, then allocates additional replicates among unresolved designs,
preferring the least sampled design with grid-order tie breaking. It retires
confidently infeasible or dominated designs and stops when it resolves a single
choice, a Pareto trade-off, or practical equivalence. Otherwise it reports
`max_reps` or `budget_exhausted`; a budget stop does not establish a winner.

Specify known almost-sure `score_bounds` for every observable, `min_reps`,
`max_reps`, `max_evaluations`, and joint `confidence`. Optional `equivalence`
tolerances use raw observable units. Directions guide comparisons; observable
weights do not transform scores. Monotone constraints use the simultaneous
intervals and policy confidence instead of normal standard-error bounds.

For D designs, M observables, horizon H=`max_reps`, and alpha=`1-confidence`,
the interval radius after n replicates is
`(upper_bound - lower_bound) * sqrt(log(2*D*M*H/alpha)/(2*n))`, clipped to the
declared bounds. Hoeffding's inequality bounds each failure by alpha/(D*M*H);
a union bound gives simultaneous coverage over every design, observable, and
allowed sample size. This permits data-dependent allocation and stopping under
independent replicates with a fixed mean within each design. Common random
numbers may correlate designs; the within-design replicate sequences must
still satisfy those assumptions. Bounds must be known before inspecting data,
not estimated from the observed minimum and maximum. Out-of-bounds/non-finite
scores are errors. The bounds are conservative and may spend the entire budget
on small gaps, even for a deterministic simulator with broad score bounds.

### Which looks an interval covers

`ReplicationPolicy(interval=...)` selects the method:

| `interval` | Holds at | Error for each interval |
| --- | --- | --- |
| `"hoeffding"` (default), adaptive | Every sample size up to `max_reps`. Not beyond it. | alpha/(D*M*H) |
| `"hoeffding"`, `allocation="fixed"` | The sample size `max_reps` only. | alpha/(D*M) |
| `"betting"`, `"stitched"` | Every sample size, also beyond `max_reps`. | alpha/(D*M) |

With the last two, you can look at the scores of a fixed plan before it is complete, and
extend a study with more replicates of the same designs, scores and bounds: use
[`confidence_sequence`](sequences.md) on all replicates of a design in order, with
confidence `1 - alpha/(D*M)`. `"betting"` is usually much narrower than the default,
because it adapts to the variance; see the [comparison](sequences.md#width). A narrower
interval also retires designs earlier, so `allocations` change with the method. The
recorded contract has the method `time_uniform_betting` or `time_uniform_stitched` and no
number of looks (`max_looks_per_stream` is null).

`SequentialResult.results` preserves raw scores and design-point/replicate ids;
`summary` contains design means and exportable allocation/stopping metadata.
Use `intervals` and `feasibility` for the sequential decision. Ordinary
`ResultsTable.feasible()` normal bounds and post-selection paired bootstrap/t
intervals do not inherit sequential coverage. Allocations may have unmatched
tail replicates; explicitly select a common prefix for descriptive paired
comparisons. Existing `run_grid(n_reps=...)` behavior is unchanged.

### Fixed plans and recorded policy

Set `ReplicationPolicy(..., allocation="fixed")` to collect exactly `max_reps`
for **every** design, even when an early winner or infeasible design is apparent.
The total budget must cover the entire plan before any simulator call. Feasibility
is assessed only after completion, stopping reasons are `fixed_plan_complete`,
and no winner is automatically selected. With the default interval this
mode uses the same Hoeffding method with one final look: replace H by 1 in the radius above.
It does not repeatedly inspect fixed-sample Wilson/Clopper–Pearson intervals.
`allocation="adaptive"` preserves the existing default behavior.

The runner snapshots bounds/tolerances and the outer candidate/observable lists
before evaluation; caller-owned mapping changes cannot narrow the used bounds
after results are seen. Configuration contents, scoring definitions, means and
scientific units must still remain fixed. Recorded assumptions are declarations,
not verification of the simulator or authentication of a saved artifact.

Each summary row retains the existing interval/stopping fields and adds a
primitive-JSON `replication_contract` with `schema_version=1`:

| Recorded field | Interpretation |
| --- | --- |
| Allocation, bounds, objectives, constraints, confidence | The actual used policy; constraint requests use the joint policy intervals. |
| Planned minimum, exact fixed-plan count or null, maximum and actual replicates | Counts of simulator/scorer evaluations, not individual observations inside one evaluation. |
| Total budget and actual evaluations | All completed evaluations across the declared design family. |
| Look horizon, multiplicity and per-look error | The prespecified inference family; adaptive mode includes even unvisited sample counts through the horizon. For a time-uniform interval the horizon is null, and the per-look error is the error for all sample sizes together. |
| Interval half-widths | Observed interval precision in raw score units, not gate power. |
| Gate power / gate false-failure rate | Explicitly `not_assessed`, with null values. Interval coverage does not estimate either quantity. |
| Decision status | `unresolved` for an exhausted adaptive budget/horizon, `resolved` for the existing retirement rules, or `not_assessed` for a fixed plan. This does not certify a statistical gate. |
| Failure policy / evaluability | `abort`; available completed runs have zero failed replicates. A failed run returns no successful summary. |

`replicate_unit="independent_cluster"` can declare one **independent cluster
score** per simulator/scorer evaluation. Members may be dependent inside that
cluster, but they never inflate the replicate count. The estimand is the mean
declared replicate/cluster score; it is not automatically an individual-weighted
population mean. General serial or across-cluster dependence remains unsupported.
The default is `independent_replicate`. Cross-design common random numbers remain
allowed because the union bound needs no independence across designs. Neither
mode supplies a paired-contrast interval; ordinary paired post-selection
inference does not acquire sequential coverage from this metadata.

Missing, non-finite or out-of-bound scores abort instead of producing a pass with
a reduced denominator. Simulator/scorer exceptions also propagate by default.
Opt-in abort capture, described below, preserves diagnostic rows and failed
attempt identities for the existing bundle writer. It supplies no automatic
persistence/resume or gate-specific power/false-failure thresholds. An aborted
run remains unavailable, and unresolved precision is not relabeled as assessed
power. Statistical qualification and gate operating characteristics remain
separate obligations.

[Howard et al. (2021)](https://arxiv.org/abs/1810.08240) and the authors'
[confseq implementations](https://github.com/gostevehoward/confseq) describe
these and further boundaries. Here they are written in NumPy, without a compiled
dependency.

### Aborted-run artifacts

By default, evaluator and declared-score errors retain their existing exception
behavior. With `capture_failure=True`, an ordinary evaluation or score-validation
exception raises `SequentialEvaluationError`, with the original error in
`__cause__` and a detached `SequentialFailure` in `.failure`. The runner snapshots
the declared definitions before evaluation; completed raw rows are copied only
when capturing a failure. Successful runs keep the same scores and allocation.

The failure record separates completed, attempted and failed replicate counts,
retains the failed design/replicate identity, stage and error, and distinguishes
fixed planned counts from adaptive capacity. Raw rows include their original
`evaluation_index`, even though table rows are grouped by design. All captured
rows are marked `run_status="aborted"` and `decision_status="unavailable"`.
The record supplies no intervals, feasibility pass or completed sequential result.

Given the caller's simulator, scorer, grid, objectives and policy:

```python
from trade_study import SequentialEvaluationError, run_sequential, save_result_bundle

try:
    result = run_sequential(
        world, scorer, grid, observables,
        policy=policy, capture_failure=True,
    )
except SequentialEvaluationError as error:
    abort = error.failure
    save_result_bundle(
        abort.results, "new-aborted-run-directory",
        observables=abort.observables,
        provenance={
            "model_revision": "caller-supplied-revision",
            "random_stream": "caller-supplied-stream-identity",
            "sequential_failure": abort.to_metadata(),
        },
    )
```

The existing bundle writer preserves diagnostic metadata even when the first
attempt fails and there are zero completed rows. Configuration/provenance values
must satisfy its primitive-JSON contract; it refuses existing destinations.
These artifacts support inspection and preservation of work. They supply no
automatic retries/resume, process-kill recovery or inference conditional on
successful attempts. Do not treat the completed subset as a complete fixed plan
or an available sequential decision.

::: trade_study.ReplicationPolicy

::: trade_study.SequentialResult

::: trade_study.SequentialFailure

::: trade_study.SequentialEvaluationError

::: trade_study.run_sequential

::: trade_study.run_successive_halving

::: trade_study.run_hyperband
