# Public API and executed workflows

Use this task map with the API reference and the version selector. Development
references describe current main, while immutable version pages describe their
released source. Optional integrations are not installed by the NumPy-only core.

| Task | Actual complete source and executable controls |
| --- | --- |
| Run paired replicated designs | The README and `examples/replicated_study.py` retain 64 paired replicates per design, raw scores, costs and a paired interval. `tests/test_documentation.py` executes both sources and compares their output; `tests/test_paired.py` checks alignment/refusals. |
| Reuse evaluations with explicit identity | `tests/test_cache.py` exercises actual cache reuse, reordered designs, new replicates, bypass, clear, conflicts and namespace changes. The [runner contract](../api/runner.md) distinguishes reuse from independent replication and exactly-once effects. |
| Chain phases and retain results | `examples/bayesian_study.py` demonstrates actual Study execution/results/summary/stacking. `tests/test_study.py`, checkpoint and phase-comparison tests exercise persistence, methods and failure contracts. |
| Allocate sequential replication | [Runner](../api/runner.md) documents bounded-score simultaneous intervals; `tests/test_sequential.py` and `tests/test_sequential_failure.py` retain allocation, failed attempts and unresolved budget stops. Fixed-sample intervals are not substituted. |
| Manage external adaptive workers | [Sessions](../api/session.md) describes ask/tell, queued trials, explicit failure/retry and import. `tests/test_session.py` and warm-start tests exercise concrete callbacks and preserved lineage; no abstract protocol stub is counted as a simulation. |
| Fit conditional surrogates | [Table sensitivity](table-sensitivity.md), [surrogate](../api/surrogate.md) and [regime](../api/regime.md) distinguish grouped held-out error, row error and marginal support. Existing surrogate/regime tests execute each owned prediction/support/recommendation method with the required extra. |
| Retain complete fidelity and costs | `examples/fidelity_records.py` and its executed tests retain all planned tasks, non-target fallbacks, failures and unknown costs. [Field tables](../api/fidelity.md) do not claim a new allocator. |
| Freeze local or scheduler tasks | `examples/frozen_slurm.py` and `tests/test_slurm.py` execute actual local tasks and a controlled scheduler fixture, with source/runtime/output refusals. They do not require submitting a public cluster job. |
| Plan proportions, events and information | The actual [Fisher](fisher.md) and [rare-event](rare-event-planning.md) Python blocks execute with analytic references. Existing proportion, power, information and event-trial examples retain their own uncertainty scopes. |

The checked inventory classifies explicit root exports, module-owned public
imports, owned methods/properties, records and annotation-only declarations.
Typing aliases describe their concrete consumers; they are not extra algorithms.
The [record tables](../api/record-fields.md) preserve units, shapes, mutable
ownership and unsuccessful outcomes. Missing public mappings, changed source
layouts, stale rendered contracts and private lifecycle references are rejected
by the documentation checks. Semantic mapping and statistical assumptions retain
independent review; a matching anchor or path alone is not example evidence.

The tutorial inventory records each literal Python fence and its source digest.
Complete proportion, stacking, result-publication, trial and constant examples
execute in `tests/test_api_audit.py`; Fisher, rare-event and table-sensitivity
examples execute in their existing source tests. Included source snippets are
checked against their real files and marker names, then exercised by the
existing example jobs or source tests. Contextual API and assay fragments
require the setup in their linked workflow. The serosurvey CSV line is an
export recipe using an already constructed report, not a complete independently
executed tutorial. Scheduler submission likewise remains an explicit external
operation. These distinctions are checked rather than counting all snippets
as standalone programs.

The README's complete quickstart and its export continuation execute from the
actual blocks, retaining all 128 replicate rows. Its other API sketches require
caller-supplied callbacks/arrays and are explicitly contextual; their concrete
runner, design, Pareto, stacking and surrogate consumers are mapped separately.
