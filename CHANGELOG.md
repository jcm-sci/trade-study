# Changelog

All notable changes to this project will be documented in this file.

## [Unreleased]

- Add `confidence_sequence`, intervals for means that hold at every sample size at once:
  `"betting"` and `"stitched"` for bounded values, `"gaussian"` for normal values with an
  unknown variance. `ReplicationPolicy(interval="betting")` and `"stitched"` use them in
  `run_sequential`, so a study can be monitored at any time and extended. Their recorded
  contract has `max_looks_per_stream: null`. The default,
  `"hoeffding"`, and its results are unchanged (#276).
- `paired_difference` and `paired_rank` accept `"betting"`, `"stitched"` and `"gaussian"`,
  which hold at every number of replicates. Add `paired_contrast`, which compares two
  designs on several observables and bounds every weighted sum of the differences at once,
  with an ellipsoid or one interval for each observable (#276).

- Add `certify_choice` and `certify_regions`, which bound the regret of an alternative for
  every weight in a region, or of each alternative on its cell, and list the comparisons
  that prevent a certificate. `contrast_bounds` supplies bounds on the differences of all
  pairs that hold at once and at every number of replicates, and
  `ContrastBounds.from_intervals` takes other intervals (#277).
- Add `run_until_certified`, which replicates the alternatives in the comparison that
  prevents a certificate, and stops when it holds for one alternative or for every cell of
  the partition. It accepts costs, common random numbers and a region of weights that is
  refined during the run (#278).
- Add `certify_absolute_dominance`, which finds alternatives whose largest weighted loss in
  a region is certified to be below the smallest of another alternative (#300).
- `run_grid(..., shard=(index, count))` evaluates one part of a grid, for example in one
  cluster job, and `merge_grid_checkpoints` joins the checkpoints of the parts. The
  result equals that of the undivided run if randomness depends only on the configuration
  and `rep` (#174).
- `run_grid(..., n_jobs>1)` invokes `callback` during the run, once a trial, the other
  trials of its group and all earlier ones are complete. It was invoked after the last
  trial only. An exception in the callback now also stops a run with several workers.
  Joblib calls in the callback use one worker; a callback must not name another backend
  for them, because the run can then wait forever (#306).
- Add `add_cheap_source`, which gives a benchmark problem a second, cheaper source of scores
  with a controlled bias and correlated noise. Its truth is the set of weights at which
  choosing by the cheap source is good enough, and the largest regret of doing so (#280).
- Add `published_instance`, which rebuilds test problems of three publications and records
  their source, reconstruction choices and agreement with published results (#280).

## [0.10.0] - 2026-12-31

- Accept member `weights` in `score` (CRPS, energy and coverage) and in
  `coverage_curve`, so weighted posteriors such as importance samples are scored
  against their target. Weights are validated and normalized per case; metrics
  without ensemble members refuse them. Calls without weights are unchanged.
- Test the model-to-decision and Fisher examples against released op_system
  0.13.0 and op_engine 0.11.0 with op_infer 0.0.4, and the proposal-policy
  example against op_infer 0.0.4. The historical Fisher lane keeps its pins.
- Add `decision_margins`, which reports the runner-up, margin and sup-norm
  stability radius of a weighted choice, and `margin_profile`, which reports the
  share of the preference space within a given margin of a change (exact for two
  or three objectives under the simplex and sphere laws). `PreferenceSweep` gains
  a `margins` property.
- Add `decision_stability`, which compares the choices of two score tables over a
  weight domain: probability of a change, mean and worst-case regret, infeasible
  choices counted separately, and the regions where choices differ.
  `replicate_stability` repeats it over replicate or bootstrap draws, matching
  replicates by `rep`.
- Add `load_posterior_draws` and `posterior_draws`, which score op_infer posteriors
  with their importance weights and give a record, including the snapshot checksum,
  for result bundles. op_infer is imported only when a snapshot is loaded. A new
  example goes from weighted posterior snapshots to a choice of sampling schedule and
  its stability.
- Add seeded problems whose answers are known: `gaussian_selection`,
  `tied_selection` (exact ties and duplicates), both with paired or independent
  sampling, and `paired_schedules`, one set of trajectories observed under
  several schedules.
- Add `preference_regions`, which decomposes the weight simplex, or a weight
  polytope such as ordinal restrictions (`WeightDomain`), into the regions where
  each alternative is optimal. It reports cell vertices and inequalities, cell
  probabilities under the uniform simplex, uniform sphere, Dirichlet or a
  caller-supplied law, strict and weak probabilities that bracket every
  tie-breaking rule, duplicates, shared boundaries with their size and gap,
  near-optimal regions for a tolerance, potential optimality, and pairwise and
  absolute dominance over the domain. Geometry is exact for any number of
  objectives; probabilities are exact for two or three objectives under the
  simplex and sphere laws and Monte Carlo with standard errors otherwise.
  Infeasible and non-finite alternatives are excluded, not penalised.
- Publish release documentation from `main` after a release, because the documentation
  site refuses deployments from tags.

## [0.9.1] - 2026-12-12

- Complete the public API documentation audit with checked import/method/field
  contracts, explicit optional boundaries, source-bound tutorial classifications
  and executed proportion, stacking, bundle and trial guide examples.

- Document every fidelity record field, including unknown costs, requested versus
  actual fidelity and the accounting-only meaning of a complete budget.

- Add a complete optional proposal-policy comparison under declared resource
  caps, with independent construction/evaluation banks and retained costs,
  reservations and failures; present it and the replicated comparison as
  prominent illustrated on-site vignettes.

- Refresh README status, CI/docs/release links and task routes; organize the
  documentation navigation without changing existing page URLs; use the source
  dependency manifest for documentation-workflow caching.

- Retain immutable release documentation beside development docs, promote the
  latest alias only after publication, and preserve unversioned page links.

- Correct the published-release banner and 0.9.0 archive citation; update the
  notebook installation recipe and expose fidelity records in task navigation.

- Add an all-four-package observation-design control and retained fidelity
  failure, unknown-cost and lower-fidelity fallback teaching panels.

## [0.9.0] - 2026-12-10

- Add bounded fidelity task/context, frozen promotion/final-plan and complete
  declared-cost records around existing runner/cache mechanisms, with explicit
  missing costs, failed attempts and actual-fidelity diagnostics.

## [0.8.0] - 2026-12-05

### Added

- Test-negative design calculations in `trade_study.trials`: exact conditional
  efficacy intervals from the vaccination odds ratio among test-positive cases
  and test-negative controls (`tnd_efficacy_interval`, `TNDInterval`), exact
  power of the success rule (`tnd_power`) and the number of test-positive
  cases for a target power (`tnd_cases_required`), which approaches the
  case-split design of `events_required` as controls per case grow (#247).

- Rare-event planning (`trade_study.rates`): exact Garwood intervals for
  Poisson rates over person-time (`rate_interval`, `RateInterval`), the number
  tested or person-time needed to observe a number of positives with a stated
  assurance (`trials_for_positives`, `person_time_for_positives`), and the
  expected relative interval half-width averaged over binomial outcomes
  (`expected_relative_half_width`, `trials_for_relative_precision`).
  `person_time_for_events` converts an event target into person-time under a
  control rate, efficacy, allocation ratio and ascertainment (#248).

- Imperfect-test helpers (`trade_study.misclassification`): Rogan-Gladen
  corrected prevalence with mapped exact bounds (`corrected_prevalence`,
  `CorrectedPrevalence`), combined accuracy of confirmation or any-positive
  rules (`repeated_test_accuracy`), and the efficacy a cohort or test-negative
  design should expect when false events dilute it (`observed_efficacy`,
  `ObservedEfficacy`, `tnd_observed_efficacy`) (#249).

- Guide: planning rare-event studies across the layers of a surveillance
  pyramid, executed in the documentation tests.

- Example notebook and module comparing evidence designs before an efficacy
  trial (`examples/trial_evidence_study.ipynb`, `examples/trial_evidence.py`):
  a synthetic surveillance pyramid observed by a seroconversion cohort,
  active fever follow-up and hospital fever surveillance; endpoint-specific
  trial sizes; test-negative case requirements; and 27 evidence designs scored
  by cost, wrong go/no-go decisions and underpowered launches, saved as a
  result bundle (#250).

## [0.7.0] - 2026-11-11

### Added

- Public `critical_count`: the largest treatment-arm event count at which the
  exact conditional-binomial success rule holds (or `-1`), the boundary that
  `conditional_power` and `events_required` already used through a private
  helper (#243).

- Information curves along a design size (`information_curve`,
  `InformationCurve`, `InformationPoint`) and the smallest size reaching a
  target (`minimum_adequate_information`, `AdequateInformation`): the
  stratified held-out bound of `model_information` per size from replicate
  rows of log probabilities of the true structure, with optional Bonferroni
  intervals, nats or a fraction of the prior entropy, and a `monotone_above`
  flag. Non-finite or positive scores are refused (#240).

- Held-out lower bound on the mutual information between the generating
  structure and the data (`model_information`, `ModelInformation`,
  `TruthScore`): a stratified estimate of `H(M) + E[log q(M | Y)]` from the
  posterior model probabilities of replicates the reader was not fitted on,
  with a normal-approximation interval, per-structure scores, failed
  replicates kept (`failed="prior"` counts them as zero information) and the
  probability floor reported (#238).

- Exact event-driven trial design (`trade_study.trials`): conditional-binomial
  efficacy intervals, event targets, fixed-duration power, Lan-DeMets
  group-sequential boundaries with non-binding futility and exact operating
  characteristics, and calendar-time event accrual (#233). Critical counts are found by bisection and
  unspent alpha carries forward to later looks (#237).

- Confusion tables for replicated recovery and discrimination studies
  (`confusion_table`, `ConfusionTable`): counts of verdicts by truth with
  row-wise fixed-sample intervals, an optional Bonferroni level over columns,
  undeclared labels refused and failed trials kept as a column (#235).

- Monte Carlo power curves and minimum adequate design sizes from raw 0/1
  indicator replicates (`power_curve`, `minimum_adequate`), stratified by the
  other factors, with optional Bonferroni adjustment and a monotonicity flag
  (#231).

- Opt-in sequential abort capture retains raw completed rows, failed attempt
  identity and stage, declared policy/designs, separate attempted/completed/failed
  counts and diagnostic bundle metadata. Default errors and stopping methods are
  unchanged; aborted artifacts supply no inferential result or automatic retry.

- Make table sensitivity refuse varying discrete/categorical or undeclared
  inputs, with explicit observed-stratum conditioning and bookkeeping exclusions.
  Bind observed constants, retain input/sampling scope and original row identities,
  forward configuration-factor grouped validation, and preserve grouped/row R²,
  RMSE and observed support. Add explicit dataset/replicate labels to surrogate
  validation, checked before conditioning with stable numeric group identity.
  Document direct discrete contrasts and the single-partition validation limit.

- Bounded local Fisher-screen adapter for caller-qualified host information
  matrices, explicit coordinates/target directions, existing feasibility
  constraints, distinct unavailable/failed outcomes and planned-ID counts.
  Export primitive JSON context/policy/evidence without new dependencies.

### Fixed

- Compute single-objective `hypervolume` analytically instead of calling
  moocore, whose 1-D path can segfault and abort `Study.compare_phases` (#229).

### Documentation

- Correct Sobol-screen budgets to the actual second-order design:
  `N * (2*D + 2)` nominal configurations and that count times `n_reps`
  callback invocations. Qualify both entry points with deterministic counts;
  preserve sampler/analyzer settings and scientific defaults.

- Separate computational SBC, effect recovery, predictive adequacy and simulation
  support. Document PPC reference-law, conditional-denominator and sampling limits.

- Record execution ownership, host-result boundaries, Fisher-screen integration
  requirements and separate qualification targets for penalized stacking and EVSI.

- Add a private security policy and release-metadata checks.
- Derive CSTR and monitoring example seeds from a SHA-256 of the configuration
  instead of `hash()`, so regenerated figures do not depend on `PYTHONHASHSEED`.

### Infrastructure

- Validate version, citation metadata and the release tag before publishing,
  check distribution metadata with `twine --strict`, and smoke-test the wheel.
- Lint the release script and the CSTR and monitoring examples in CI.

## [0.6.0] - 2026-10-20

### Added

- Experimental frozen Slurm task plans (#174): detached commit checkouts,
  checked project import origins/runtime, immutable Python task argv and external
  data revisions, single-node CPU packing, per-task logs, locked atomic completion
  receipts and declared output hashes. Reuse native grid ledgers/adaptive journals
  inside tasks; refuse changed provenance/artifacts and rerun missing outputs.
  Check completed dependency exit codes before omitting afterok dependencies.
  Include a complete analytic normal-mean example and real Git/process/Bash
  qualification through a scheduler command fixture. A two-CPU Rockfish pilot
  also verified task execution, completed-job receipt reuse and failed-dependency
  refusal. Broader target-site qualification and direct distributed runner/session
  integration remain open.

### Documentation

- Replace issue and pull-request breadcrumbs in guides and API docstrings with
  current behavior, named interfaces and explicit limitations.
- Edit introductions and worked guides for plain language. Remove unsupported
  performance and optimizer comparisons, scope illustrative results to their
  evaluated designs, and state the Pareto dominance definition explicitly.

## [0.5.1] - 2026-10-19

### Fixed

- Solve `stack_scores`' linear supplied-score objective directly, selecting the
  best computed mean and splitting exact best-mean ties uniformly. Preserve
  the optimum under positive rescaling, reject invalid/empty/non-finite score
  matrices and avoid unscaled sum overflow. SciPy is no longer needed for this
  NumPy-core operation (#204).
- Normalize a separate weight array in `ensemble_predict`, accepting read-only
  arrays and views without mutating the caller or backing storage (#205).

### Documentation

- Add a generated precision-cost figure and summary table to the paired-study
  quickstart, with analytic MSE and Monte Carlo uncertainty clearly separated.
  Verify source, plotted data and export identities in example CI. Select Python
  3.12 explicitly when regenerating with the pinned optional plotting version.
- Audit current capabilities against public APIs; correct scope and limitations,
  add executable workflow examples and public API doctests, and document their
  CI and optional-dependency checks. Fix the Bayesian example energy-score axes
  and execute both monitoring and Bayesian guides in CI. Refresh affected tutorial
  figures and clarify positive Pareto scaling, score-weight optimization and
  empirical coverage interpretation. The documentation audit itself did not
  change core runtime APIs or dependencies; this patch release also includes
  the stacking fixes above.


## [0.5.0] - 2026-10-19

### Fixed

- `extract_front`, `pareto_rank`, `hypervolume` and `igd_plus` raise an
  `ImportError` that names `pip install 'trade-study[pareto]'` when pymoo is not
  installed, instead of a bare `ModuleNotFoundError` from inside the module
  (#200).

### Added

- `ReplicationPolicy(allocation="fixed")` collects its full prespecified count
  before one bounded-mean inference look; adaptive allocation remains the default.
  Sequential summaries export a versioned replication contract with used bounds,
  counts, objectives/constraints, multiplicity, stopping, precision and explicit
  unassessed gate power/false-failure rates. Used policies are detached from
  caller-owned mappings; cluster-score denominators and abort-on-failure behavior
  are explicit (#176, first policy/metadata increment; broader qualification and
  recoverable failure artifacts remain open).

- `examples/serosurvey_frames.py` adds a sampling-frame design factor to the
  serosurvey example: a community survey or residual specimens from facilities
  serving the same communities, with invented facility and specimen costs and a
  selection-odds model linking specimen provision to antibody status
  (`SurveyWorld(selection_odds=...)`, `sampling_frame`, `SurveyCosts`
  residual-frame costs). It runs the 36 designs at four selection-odds values,
  saves a result bundle with provenance, and reports the winners and the
  smallest subgroup error each frame reaches within the budget. With odds of
  one the residual frame reproduces the community survey exactly. The notebook
  and guide add a section citing the residual-specimen comparisons from India,
  and CI runs the script (#191).

## [0.4.0] — 2026-10-15

### Added

- The serosurvey example compares designs replicate by replicate: oversampling
  against proportional allocation at a size fixed in advance, with paired
  bootstrap intervals and the variance reduction from pairing
  (`allocation_contrast`, `plot_allocation`), and every feasible design against
  a reference design through `preference_sweep(paired_reference=...)`
  (`reference_rows`). The notebook and guide add a section on whether
  oversampling is worth it (#190).

- `examples/serosurvey_contexts.py` runs the serosurvey designs in nine
  contexts (intracluster correlation and underserved-group prevalence), keeps
  context and design keys separate, reports the winners, practically equivalent
  designs and steadiest design within each context and how often the winner
  changes along each context factor, and saves the per-design summaries as a
  version-1 result bundle with model, context, seed and objective provenance
  (`examples/data/serosurvey_contexts/`). The notebook loads the bundle, and CI
  runs the script (#188).

- The serosurvey example records a 0/1 indicator per simulated survey (the
  underserved-group estimate within ±5 percentage points of its target), sizes
  the refinement phase with `replicates_for_half_width` before running, and
  reports each feasible Pareto design's share with a fixed-sample 95% Wilson
  interval (`survey_indicators`, `planned_replicates`, `precision_rows`,
  `plot_precision`, `run_study`). The notebook and guide add a section on how
  often an estimate is close enough (#189).

- The serosurvey example declares raw-unit practical-equivalence tolerances and
  reports, for each feasible Pareto design, the priority scenarios it wins, its
  rank range, its largest regret and the scenarios for which it is practically
  equivalent to the winner (`acceptable_sets`, `robustness_rows`,
  `plot_robustness`); the priority figure outlines practically equivalent
  designs. The notebook and guide add a section on choices that hold up when
  priorities change (#187).

- Fixed-sample binomial proportion intervals record counts, estimates, bounds
  and methods: Wilson without optional dependencies and conservative
  Clopper–Pearson through the lazy `stats` extra. Worst-case Wilson replicate
  sizing plans interval half-width. Explicit indicator aggregation exports
  marginal interval metadata, rejecting fractional/non-finite outcomes and
  duplicate replicate identities; default aggregation is preserved. Sampling,
  denominator, multiplicity and sequential-stopping limits are documented (#175).

- Result publication retains immutable version-1 generations and selects the
  current generation with one atomic local-filesystem pointer replacement.
  Readers capture and validate a single generation, exposing its identifier;
  interrupted updates preserve the previous complete data. Direct/legacy files
  and older generations remain available, with explicit concurrency, retention
  and durability boundaries (#172).

- Opt-in version-1 result bundles preserve primitive JSON configs/metadata,
  ordered observable directions/weights and caller/runtime provenance. Readers
  validate parallel rows, names, numeric array shapes/dtypes and per-file
  digests, including legacy consistency checks. Initial bundle writes reserve
  new destinations and publish metadata last; repeated-generation publication
  remains the next increment of #172. Legacy stringifying export stays available.

- An executed IVAC-oriented Jupyter notebook compares synthetic serosurvey designs across cost, overall accuracy and underserved-group accuracy, with live budget/preference changes, a 15-minute presenter route and documentation figures. Install notebook tools with the `notebook` extra.
- Adaptive trial inspection, explicit failure reporting, and bounded retries with persistent failure reasons and retry lineage (#151).
- Incremental grid checkpoints preserve completed design-point/replicate evaluations across interruptions, including parallel workers and incomplete `Study` phases. `run_grid(max_retries=...)` provides opt-in bounded retries (#151).
- Grouped surrogate validation holds out whole designs or regimes alongside separate row-validation metrics. Prediction and recommendation expose observed-support diagnostics and warn on extrapolation for GP and RF (#152).
- `run_sequential()` allocates bounded extra replication to unresolved comparisons and feasibility boundaries, preserves raw replicate ids, and reports budgets, stopping reasons and simultaneous finite-horizon mean intervals under explicit bounded-score assumptions (#153).
- Adaptive sessions queue known configurations and import compatible completed observations with persistent identity/provenance and duplicate protection. Versioned session schemas validate reopened journals and refuse unverifiable legacy storage (#154).
- Opt-in `EvaluationCache` reuses grid evaluations by typed configuration, replicate namespace/id, model/scorer revision, fidelity, objective and annotation definitions; includes provenance, bypass, invalidation and conflicting-evidence checks (#154).
- `preference_sweep()` reports ranking/selection stability, regret, feasible Pareto alternatives, raw-unit practical equivalence and optional paired uncertainty under explicit normalization and preference assumptions, with exportable per-design summaries (#155).
- A synthetic assay-cost example and guide demonstrate categorical choices, external cost annotations, cost as a Pareto objective, and screening/refinement with replicated design means (#83).

### Changed

- The serosurvey simulator draws one finite population of communities per
  replicate from the seed and replicate id, and every design surveys it with the
  same participant draws (common random numbers), so smaller designs are nested
  in larger ones. The estimand is now the replicate's realized group prevalence
  (`SurveyWorld(estimand="fixed")` keeps the fixed group means). Figures, the
  notebook, the guide's numbers and the context bundle are regenerated (#190).

### Fixed

- Replicate aggregates store standard-deviation metadata as primitive Python
  floats, allowing finite summaries to round-trip through versioned result
  bundles without caller conversion. The artifact format continues to reject
  unsupported caller-supplied NumPy values (#184).

- Clean-wheel validation explicitly installs and tests with its temporary
  interpreter, preserving the editable development environment even when
  `UV_PYTHON` is set. A required CI job exercises that environment boundary (#180).

- Saving an unannotated result over an annotated result removes the stale
  annotation file, so reloaded scores/configurations cannot inherit old
  annotations. Overwriting annotated results still replaces their arrays and
  schema; unrelated files are retained (#171).

- Queued, retried and imported adaptive evaluations now join NSGA-II generations and process constraints when completed; interrupted imports resume idempotently. The adaptive extra now requires Optuna >=4.5 for its public generation API (#164).
- Strict adaptive `<`/`>` constraints now treat exact threshold equality as infeasible, matching result-table feasibility without rejecting adjacent feasible values (#167).

## [0.3.0] — 2026-10-02

### Added

- `ResultsTable.to_dataframe()` exports factor values, scores, annotations and optional flattened trial metadata; pandas remains optional via the `dataframe` extra (#85).

- Replicated trials: `run_grid(..., n_reps=N)` evaluates each design point N times; simulators may opt in to per-replicate randomness via an optional `rep` keyword on `Simulator.generate` (detected by introspection). `ResultsTable.aggregate_replicates()` collapses replicate rows back to per-design-point means with `n_reps`/`score_std` metadata. `Phase.n_reps` forwards this into `Study`, and phase filtering now runs against aggregated design points rather than raw replicates when `n_reps>1` (#112).
- Surrogate accuracy reporting: `fit_surrogate()`/`SurrogateModel` (and `fit_regime_surrogate()`/`RegimeSurrogate` via passthrough) now compute a uniform k-fold cross-validated `cv_r2`/`cv_rmse` per observable for both the `gp` and `rf` backends. Warns (`warn_below_r2`, default threshold `0.0`) at fit time and in `RegimeSurrogate.recommend()` when an observable's accuracy is too low to trust (#114).
- `sensitivity_from_table()`: post-hoc Sobol/Morris sensitivity from an already-collected `ResultsTable`, by fitting a cheap surrogate over it (`fit_surrogate`) and running `screen()`'s existing machinery against the surrogate instead of a fresh simulator. Unlike a marginal Spearman correlation, this correctly detects non-monotonic (e.g. U-shaped) factor effects. Returns a `TableSensitivity` with `importance` indices and the surrogate's `surrogate_cv_r2` (#114) so callers can judge whether to trust the result (#113).
- `sobol_indices()`: like `screen(method="sobol")`, but returns both S1 (first-order) and ST (total-order) per observable instead of discarding ST. `screen()` itself is unchanged for backward compatibility; `ST - S1` is the standard way to detect interaction effects that a first-order-only view misses entirely (#120).
- Replicate averaging in `run_adaptive()` and `screen()`/`sobol_indices()` (`n_reps`, #122): the same `run_grid(..., n_reps=N)` convention (#112), now applied consistently across every entry point that repeatedly evaluates a simulator/`run_fn`. `run_adaptive` detects an opt-in `rep` keyword on `Simulator.generate` and averages each trial's objective(s) over `n_reps` draws before Optuna sees them; `screen()`/`sobol_indices()` detect the same convention on the bare `run_fn` callable they take instead. Without this, adaptive optimization or sensitivity screening against a stochastic simulator could select a "best" config or report an "important" factor that's actually just a single lucky/unlucky data draw. Default `n_reps=1` preserves prior behavior.
- `recommend_bucketed_config()`: the discrete counterpart to `RegimeSurrogate` (#123). For a handful of named regimes too sparse (and too far outside any existing training data) for a surrogate to extrapolate across sensibly, runs `run_adaptive` independently per regime, picks each regime's best-found config by a primary objective, groups regimes into named buckets, and aggregates each bucket's per-regime best configs (median for continuous/discrete factors, mode for categorical) into one recommended config per bucket.
- `recommend_bucketed_config()` split into `recommend_per_regime()` (the expensive adaptive search) and `aggregate_bucketed_config()` (cheap post-processing), with `recommend_bucketed_config()` now a thin wrapper composing them. Lets a caller experiment with different `bucket_fn` groupings against the same search results without re-running `run_adaptive` for every attempt -- found necessary in practice deriving VBPCApy buckets, where a first grouping choice performed poorly and needed re-grouping without repeating an hours-long search.
- `stack_proportional()`: weights models proportionally to direction-aware exponential utilities of their mean score, with an explicit score-unit temperature, instead of `stack_scores()`'s linear-program optimum (which puts *all* weight on the single best model for any nonzero gap, however small -- a real problem in practice when two models are near-tied and the "winner" flips between runs on noise well within measurement uncertainty). Falls back to a uniform split when every model scores identically.
- Log-scale continuous factors: `Factor(..., log_scale=True)` samples a positive-bounded factor uniformly in log space in `build_grid` (Sobol, Halton, LHS), `run_adaptive` (optuna `log=True`), `screen()`/`sobol_indices()` (sensitivity indices then refer to the log scale), and surrogate encoding, for parameters that span orders of magnitude. `unit_to_value()`/`value_to_unit()` expose the mapping (#131).
- `AdaptiveSession`: batched ask/tell adaptive search for evaluations that run elsewhere, such as cluster job arrays. `ask(n)` proposes configs with trial ids; `tell(trial_id, scores)` accepts one value or the per-replicate values of each observable, optimizes the (weighted) means, and keeps standard errors and replicate counts with each trial; `results()` returns a `ResultsTable` with that metadata and each trial's constraint values. With `path`, the session lives in an optuna journal file so asking and telling can happen in different processes, and `Constraint`s are passed to NSGA-II. `run_adaptive` is now an in-process loop over a session and reproduces its previous trials for a fixed seed; replicate scores that are NaN are now ignored in the mean rather than failing the trial (#132).
- Uncertainty-aware choices (#115): `SurrogateModel.spread_batch()` returns the predictive spread (GP standard deviation, or the spread across random-forest trees as a relative, uncalibrated measure); `RegimeSurrogate.recommend(..., risk=k)` ranks candidates by `prediction + k * spread` (or `- k * spread` when maximizing) instead of the raw prediction. `Constraint(..., confidence=0.95)` makes `ResultsTable.feasible()` test a one-sided bound, `mean + z * se` for `<=`/`<` and `mean - z * se` for `>=`/`>`, using each row's Monte Carlo standard error from `metadata["standard_error"]` or from `aggregate_replicates()`'s `score_std` and `n_reps`; `AdaptiveSession` applies the same bound when guiding the search.
- Study checkpointing (#75): `Study.run(checkpoint_dir=...)` saves each completed phase and, on a rerun, loads phases already on disk instead of running them, replaying filters on the loaded results. Results produced elsewhere, such as reduced from cluster shards, can stand in for a phase by being written into its directory with `save_results()`. `Study.save()` and `Study.load()` write and read the same checkpoint; a checkpoint written for a different phase list is refused.
- `Study.compare_phases()` (#81): one row per completed phase with its design-point count, front size, hypervolume (against a given reference point, or by default the worst front value of each observable over all phases, padded by 10% of its range) and best value per observable, plus IGD+ against the previous phase in both directions: `igd_plus_gain` (how far the previous front falls short of this one) and `igd_plus_loss` (how far this front falls short of the previous one). Replicated phases are compared over design-point means, and rows with non-finite scores are left out of the fronts.
- Paired comparisons under common random numbers (#133): `paired_difference(results, design_a, design_b, observable)` matches replicates by `metadata["rep"]` and returns the mean per-replicate difference `a - b` with a percentile-bootstrap or paired-t interval (`PairedDifference`). Designs are given as a config subset or a `design_point` index; mismatched or repeated replicates and rows without `rep` are rejected, and pairs with a non-finite value are dropped. `paired_rank(results, observable, reference)` compares every design with a reference, best first, with Bonferroni-adjusted intervals by default.

### Fixed

- Checkpoints now validate a versioned study definition rather than phase names alone, reject incompatible/legacy manifests and phase schemas, and atomically write the manifest. `Study.checkpoint_key` identifies caller-managed model/data revisions and opaque callable behavior (#143).

- Adaptive phases now honor `Phase.n_reps`, retain raw means/standard errors/replicate counts, and filter/compare already-averaged trials without re-aggregating them. Feasibility checks use raw means in observable units even when adaptive scores are weighted (#142).

- Confidence constraints now reject non-finite means and unknown/invalid standard errors instead of treating missing uncertainty as zero. Adaptive tells require constraint scores and validate them before updating storage; rejected tells can be corrected (#141).

- `stack_proportional()` now uses direction-aware exponential utilities with an explicit score-unit `temperature`, preserving shared weight for near-tied losses as well as rewards; validates input and handles signed/extreme scores (#140).

- Strict mypy failed on `run_adaptive`'s optuna `directions` argument with current optuna stubs; directions are now typed as `Literal["minimize", "maximize"]`.
- `reduce_factors()` no longer lets a NaN-valued observable (e.g. a Type-I rate that's legitimately undefined outside null regimes) silently corrupt every other observable's importance for the same factor. It aggregated via `np.maximum`, which propagates NaN (`np.maximum(4.05, nan) == nan`); one conditionally-undefined observable could erase a real, significant importance value found via a *different* observable, dropping the factor with no warning or error. Now uses NaN-safe `np.fmax`, and warns when a factor's importance is NaN across *every* observable (dropped for lack of data, not confirmed unimportance) (#119).

## [0.2.0] — 2026-08-17

### Added

- Regime-conditional surrogate (`RegimeSurrogate`, `fit_regime_surrogate`): interpolates recommended configs across continuous regime descriptors instead of hard-coded buckets (#109).
- Surrogate modeling (`SurrogateModel`, `fit_surrogate`): GP/RF interpolation over a results table for cheap approximate scoring (#108).
- `run_successive_halving` and `run_hyperband` runners for budget-constrained multi-fidelity search (#107).
- Coupled `FactorConstraint` support in `build_grid` for constrained QMC/LHS sampling (#106).
- Multi-fidelity studies via per-`Phase` `world`/`scorer` overrides, enabling cheap-then-expensive study designs (#101).
- `Constraint` dataclass and `feasibility_filter` for constraint-aware phase filtering (#99).
- Sobol sensitivity analysis in `screen()`, alongside the existing Morris method (#98).
- Progress callback support for `run_grid` and `Study.run` (#97).
- `Observable.weight` and `weighted_sum_filter` for weighted multi-objective aggregation (#96).
- Callable `grid` support in `Phase` for dynamic, state-dependent refinement (#95).
- Visualization module: `plot_front`, `plot_parallel`, `plot_calibration`, `plot_scores`, plus domain-specific example plots (#92, #93).
- New examples and guides: Bayesian model-criticism study (#100), monitoring-station design study.
- Documentation: complete `study`/`viz` API reference, PyPI/DOI badges (#102).

### Fixed

- `screen()` usage in the CSTR example now uses continuous factors, matching Morris/Sobol screening requirements.
- Docs: corrected KaTeX delimiters and snippet-directive rendering.

## [0.1.0] — 2026-04-15

### Added

- Core protocols: `Observable`, `Direction`, `Simulator`, `Scorer`, `TrialResult`, `Annotation`, `ResultsTable`.
- Design module: `Factor`, `FactorType`, `build_grid` (full factorial, LHS, Sobol, Halton), `screen` (Morris), `reduce_factors`.
- Runner: `run_grid` (joblib parallel), `run_adaptive` (optuna NSGA-II).
- Multi-phase orchestration: `Phase`, `Study`, `top_k_pareto_filter`.
- Scoring: `score` (CRPS, WIS, interval, energy, RMSE, MAE, coverage, Brier), `coverage_curve`.
- Pareto analysis: `extract_front`, `pareto_rank`, `hypervolume`, `igd_plus`.
- Bayesian stacking: `stack_bayesian`, `stack_scores`, `ensemble_predict`.
- I/O: `save_results`, `load_results` (NumPy `.npz` + JSON metadata).
- Input validation for `Factor` (empty name/levels, invalid bounds).
- PEP 561 `py.typed` marker for downstream type checking.
- User guides: CSTR reactor design, scikit-learn hyperparameter sweep.
- Examples: `cstr_study.py`, `sklearn_study.py`.
- CI: lint + type-check + test + examples workflows.
- Documentation: mkdocs-material site with API reference.
