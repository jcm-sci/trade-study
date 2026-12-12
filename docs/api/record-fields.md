# Returned record field contracts

These tables supplement generated signatures. Mutable tables and callbacks remain caller-owned; frozen field assignment does not freeze nested containers or native buffers. Keep raw attempts, complete planned counts and operation-specific failure states. See the [task-to-example inventory](../guide/api-coverage.md) and [fidelity field contracts](fidelity.md).

## TrialResult

`trade_study.protocols.TrialResult`

| Field | Contract |
| --- | --- |
| `config` | Configuration mapping for this single trial; the mutable record does not deep-freeze nested values. |
| `metadata` | Mutable per-trial provenance and execution bookkeeping, such as replicate/design-point IDs, attempts and cache status. |
| `scores` | Named scalar observable scores in their declared raw units. A finite score is not a numerical or scientific adequacy verdict. |
| `wall_seconds` | Elapsed trial wall time in seconds, default zero for caller-constructed records; does not automatically include campaign-wide setup or fitting costs. |

## ResultsTable

`trade_study.protocols.ResultsTable`

| Field | Contract |
| --- | --- |
| `annotation_names` | Ordered column names for annotations; empty when no annotation columns are declared. |
| `annotations` | Optional NumPy array of shape (n_trials,n_annotations) aligned with configs; absent when no annotation array is supplied. |
| `configs` | Ordered list of configuration mappings, one per trial row; mutable containers are not immutable snapshots. |
| `metadata` | Per-row mutable execution/provenance dictionaries when supplied; an empty list denotes absent metadata. DataFrame export requires supplied metadata count to match trial rows. |
| `observable_names` | Ordered column names for scores; weights/directions remain separate Observable declarations. |
| `scores` | NumPy array of shape (n_trials,n_observables), columns aligned with observable_names. Grid scores retain raw observable units; adaptive session/runner results store weighted objectives and retain raw means in metadata under scores. Missing/nonfinite values retain operation-specific meaning. |

## SequentialResult

`trade_study.sequential.SequentialResult`

| Field | Contract |
| --- | --- |
| `allocations` | Completed replicate counts in original grid order, including designs retired before the maximum budget. |
| `feasibility` | Per-design interval-based feasibility labels in original grid order, separate from ordinary fixed-sample ResultsTable.feasible. |
| `intervals` | Mapping from observable name to float64 array of shape (n_designs,2), lower/upper simultaneous mean bounds in raw observable units. Guarantees require the declared bounded independent within-design replicate contract. |
| `policy` | ReplicationPolicy used for bounds, confidence, work limits and allocation. Frozen fields do not freeze nested lists, mappings or arrays. |
| `results` | Raw completed replicate ResultsTable retaining design-point and replicate IDs; do not substitute a fixed-sample interval for the sequential decision. |
| `stopping_reasons` | Per-design stopping labels in grid order, including budget limits; a budget stop is not a winner certificate. |
| `summary` | Replicate-aggregated design means with allocation, interval, stopping and replication-contract metadata. |

## SessionTrial

`trade_study.session.SessionTrial`

| Field | Contract |
| --- | --- |
| `config` | Independent snapshot of that trial’s suggested or fixed configuration. |
| `metadata` | Snapshot of native trial user attributes, including raw scores, failure reasons and retry lineage when available. Frozen fields do not prevent mutation of these detached dictionaries. |
| `state` | pending, complete, failed, waiting or pruned; pending means external evaluation has not been reported. |
| `trial_id` | Persistent native trial number used for ask/tell, failure and retry bookkeeping. |

## PredictionSupport

`trade_study.surrogate.PredictionSupport`

| Field | Contract |
| --- | --- |
| `config_index` | Zero-based position of the query configuration in the supplied batch. |
| `observable` | Fitted observable whose finite training rows define these marginal checks. |
| `outside_ranges` | Mapping from out-of-range continuous factor name to its observed (minimum,maximum) training bounds in raw factor units, including log-scaled factors. |
| `unseen_levels` | Mapping from categorical/discrete factor name to the query level absent from this observable’s finite training rows. Frozen fields do not freeze the dictionaries; marginal support does not establish joint support or calibrated uncertainty. |

## FrozenCheckout

`trade_study.slurm.FrozenCheckout`

| Field | Contract |
| --- | --- |
| `commit` | Full Git commit identity expected by verify, which checks current commit and tracked worktree/index before submission and each task boundary; untracked data are not a source-identity guarantee. |
| `path` | Detached checkout location used by the frozen plan. Construction alone does not verify its files. |

## SlurmResources

`trade_study.slurm.SlurmResources`

| Field | Contract |
| --- | --- |
| `account` | Optional Slurm account name; availability/authorization remain scheduler responsibilities. |
| `cpus_per_task` | Positive declared CPU count per child; total request is width times cpus_per_task. Children share the allocation CPU set without per-child affinity. |
| `memory` | Optional site-specific Slurm memory token for the whole allocation, not per child. |
| `partition` | Optional Slurm partition name. |
| `time_limit` | Syntactically validated Slurm wall-time token applying to the whole allocation; default 01:00:00. Actual site validity remains a scheduler responsibility. |
| `width` | Positive concurrent child-task count packed in one allocation. |

## SlurmTask

`trade_study.slurm.SlurmTask`

| Field | Contract |
| --- | --- |
| `args` | Immutable Python argument tuple defining one task; it is an argv vector, not a shell command string. |
| `outputs` | Optional tuple of absolute output file paths outside the frozen checkout. Receipts hash declared files; missing files cause reevaluation and changed content is refused. Without outputs, successful exit alone is attested. |

## SlurmPlan

`trade_study.slurm.SlurmPlan`

| Field | Contract |
| --- | --- |
| `identity` | Independently retained hash of the complete canonical plan payload. A matching identity establishes content bookkeeping, not scientific adequacy or scheduler success. |
| `path` | Location of the reviewed plan.json manifest. Local and scheduler execution both check plan/source/runtime integrity and matching completion receipts. |
