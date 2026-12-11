# Fidelity records

::: trade_study.fidelity

## Record field contracts

These frozen records retain declared strings, counts and scalar costs, not model
arrays or numerical error estimates. The library validates their bookkeeping;
it cannot authenticate referenced artifacts, random independence or scientific
equivalence. The [worked fidelity guide](../guide/fidelity.md) executes the existing
runner and preserves both successful and adverse accounting controls.

### FidelityContext

| Field | Meaning and contract |
| --- | --- |
| `model_revision` | Caller-retained implementation/behavior reference; include every behavior-changing input. |
| `data_revision` | Reference identifying the data used by the declared task. |
| `score_revision` | Reference identifying the score implementation and settings. |
| `observation_definition` | Declared scientific observation meaning shared across compared stages. |
| `objective_definition` | Declared objective meaning shared across compared stages. |
| `replication_policy` | Declared definition of a statistical replicate and its replication policy. |
| `target_fidelity` | Label for the intended final-validation fidelity; labels are not an accuracy ordering. |

`revision` hashes the complete declared context. `require_compatible_fidelity`
compares the scientific meanings above while allowing different model
implementation revisions; the caller must qualify that relationship.

### FidelityTask

| Field | Meaning and contract |
| --- | --- |
| `context` | FidelityContext binding the shared scientific meaning and implementation declarations. |
| `task_id` | Nonempty task label used by attempt records and lineage; a new label does not make an evaluation independent. |
| `configuration` | Reference to retained configuration bytes. The existing runner still receives and keys the actual configuration. |
| `phase` | Caller-declared campaign phase, such as development or final evaluation. |
| `parent_task` | Parent task label, or None for no parent; promotion validates the full registry and lineage. |
| `requested_fidelity` | Fidelity requested for this evaluation; preserve the actual executed fidelity separately in its attempt. |
| `stream_namespace` | Declared random experiment namespace, which the simulator must actually implement. |
| `replicate_id` | Nonnegative integer replicate address, without any automatic independence guarantee. |
| `role` | Screening, tuning or validation; the actual string values are "screening", "tuning" and "validation". |

`identity` hashes the whole task. `evaluation_address` is the tuple of context
revision, configuration, requested fidelity, stream namespace and replicate ID,
independent of task labels or parents. `execution_revision` binds context,
requested fidelity and stream namespace for checkpoint/cache use; existing
runners additionally bind actual configurations and replicate numbers.

### FidelityAttempt

| Field | Meaning and contract |
| --- | --- |
| `task_id` | Label of the planned task whose outcome is retained. |
| `actual_fidelity` | Fidelity actually executed, including any fallback; a finite fallback is not automatically target validation. |
| `status` | "success", "failed" or "timeout". Success is an execution outcome, not an accuracy or adequacy certificate. |
| `wall_seconds` | Finite nonnegative attempt cost in seconds, or None for unknown cost. Include applicable compilation, execution and fitting; do not double-charge separate shared costs. |
| `artifact_reference` | Caller-retained raw outcome reference, including failed or timed-out attempts. |

### FidelityCost

| Field | Meaning and contract |
| --- | --- |
| `cost_id` | Unique identity of one separately planned charge, counted once. |
| `phase` | Caller-declared setup, training, calibration or other cost phase. |
| `wall_seconds` | Finite nonnegative cost in seconds, or None when unknown. Failed preparation still needs a row. |
| `artifact_reference` | Retained evidence explaining the separately charged preparation and its outcome. |

### FidelityPromotion

| Field | Meaning and contract |
| --- | --- |
| `development` | Detached tuple of development tasks, excluding validation roles. |
| `selected_configurations` | Detached nonempty tuple of unique retained configuration references selected from development. This record does not choose them. |
| `criterion_reference` | Reference to the caller's prespecified selection criterion; its validity and prior use are not authenticated. |
| `final_stream_namespace` | Declared final random experiment, different from all development namespaces. |
| `validation` | Detached tuple of the complete planned final tasks; compatibility, target fidelity, stream and lineage are validated. |

Freeze this record to a new path before final callbacks, then call
`validate_final` against those bytes before invoking the existing runner.
The record cannot prevent evaluation outside that boundary or certify that no
final outcomes were inspected during construction.

### FidelityBudget

The following fields describe the result of `fidelity_budget`, which rejects
duplicate or unplanned task/attempt/cost identities.

| Field | Meaning and contract |
| --- | --- |
| `planned` | Number of declared planned tasks, including tasks without an attempt. |
| `success` | Number of retained successful attempts, including successful fallbacks. |
| `failed` | Number of retained failed attempts. |
| `timeout` | Number of retained timed-out attempts. |
| `missing` | Number of planned tasks with no retained attempt. |
| `unknown_costs` | Number of recorded attempt or separate-cost rows whose wall_seconds is None; absent rows are counted separately. |
| `planned_costs` | Number of separately declared planned cost identities. |
| `missing_costs` | Number of those planned separate charges without a retained cost row. |
| `non_target_validation` | Number of successful validation attempts whose actual fidelity differs from the context's target fidelity. |
| `observed_seconds` | Sum of known attempt and separate costs in seconds. It is only a lower bound when rows or costs are missing; zero does not imply an unknown charge was free. |
| `complete_budget` | True exactly when no task attempts or separate charges are missing and no recorded cost is unknown. It can remain true with failures, timeouts or non-target validation; it does not certify success, accuracy or adequacy. |
