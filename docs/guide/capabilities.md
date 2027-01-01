# Capabilities and executable examples

`trade-study` orchestrates domain-supplied simulators and scorers. Its core
requires only NumPy. Optional libraries provide designs, Pareto algorithms,
scoring, optimization and plotting; statistical estimators belong to the caller.

## Choose a public interface

| Task | Implemented interface | Dependency and boundary |
| --- | --- | --- |
| Declare factors and objectives | `Factor`, `FactorType`, `Observable`, `Direction`, `Constraint` | Core; bounds and feasibility are caller-defined. |
| Construct designs or screen factors | `build_grid`, `FactorConstraint`, `screen`, `sobol_indices` | Full discrete factorial is core; sampled designs/sensitivity need `design`. |
| Evaluate a fixed replicated grid, also split over jobs | `run_grid`, `merge_grid_checkpoints`, `ResultsTable.aggregate_replicates` | Core; optional `parallel` for workers. Supply `generate(..., rep=...)` to vary randomness. |
| Submit frozen Python tasks | `slurm.freeze_checkout`, `prepare_slurm_plan`, `SlurmTask` | [Experimental Slurm launch layer](slurm.md); Git/POSIX/shared environment, checked source/imports and task receipts. Runner integration remains explicit. |
| Compare paired designs | `paired_difference`, `paired_rank` | Core bootstrap; t intervals need SciPy. Nonfinite pairs are excluded and `n_pairs` is reported. |
| Allocate replication | `run_sequential`, `ReplicationPolicy` | Fixed or adaptive policy with recorded bounds, counts and assumptions; power is not automatically certified. |
| Monitor a mean without fixed looks | `confidence_sequence`, `ReplicationPolicy(interval=...)` | [Confidence sequences](../api/sequences.md) for bounded or normal values; they hold at every sample size. |
| State that a choice is within a tolerance of the best for a range of weights | `certify_choice`, `certify_regions` | [Certificates](../api/certificates.md) from bounds on paired differences; the alternative, tolerance and weights may be chosen after looking at the results. |
| State that an alternative is better even if the other is judged with different weights | `certify_absolute_dominance` | [Certificates](../api/certificates.md#dominance-at-different-weights) from bounds on the scores; bounds on differences are refused. |
| Replicate only until such a statement holds | `run_until_certified`, `CertificationGoal` | [Targeted sampling](../api/targeted.md) for scores with known bounds, with optional costs, common random numbers and a region that is refined during the run; no constraints. |
| Compare two designs on several observables | `paired_contrast` | [Joint bounds](../api/paired.md#monitored-comparisons) for all weightings at every number of replicates; normal differences or bounded scores. |
| Screen local information | `screen_fisher`, `FisherScreenPolicy`, `fisher_screen_counts` | Caller-qualified bounded host matrices, declared directions, existing constraints and retained unavailable outcomes; [scope and example](fisher.md). |
| Plan fixed proportion precision | `proportion_interval`, `replicates_for_half_width` | [Proportions guide](proportion-intervals.md); Wilson precision is not a power calculation or sequential interval. |
| Estimate simulated power and minimum size | `power_curve`, `minimum_adequate` | [Power curves](../api/power.md); fixed-sample intervals on a scanned grid, optionally Bonferroni-adjusted; not an analytic sample-size formula. |
| Design event-driven comparative trials | `events_required`, `critical_count`, `design_group_sequential`, `operating_characteristics`, `expected_events_by_period` | [Event-driven trials](../api/trials.md); exact conditional-binomial calculations assuming independent events; simulate clustering or misclassification. |
| Plan rare-event follow-up and testing | `rate_interval`, `person_time_for_events`, `trials_for_positives`, `person_time_for_positives`, `expected_relative_half_width`, `trials_for_relative_precision` | [Rare-event planning](rare-event-planning.md); exact Poisson and binomial calculations for independent events at common rates; clustering needs simulation. |
| Design test-negative studies | `tnd_efficacy_interval`, `tnd_power`, `tnd_cases_required` | [Event-driven trials](../api/trials.md); exact conditional odds-ratio inference; assumes vaccination does not change test-negative illness or care-seeking. |
| Account for imperfect tests | `corrected_prevalence`, `repeated_test_accuracy`, `observed_efficacy`, `tnd_observed_efficacy` | [Imperfect tests](../api/misclassification.md); known sensitivity and specificity, conditionally independent repeated tests. |
| Tabulate replicated verdicts by truth | `confusion_table`, `ConfusionTable` | [Confusion tables](../api/confusion.md); row-wise fixed-sample intervals with an optional Bonferroni level over columns; failed trials are a column. |
| Bound the information a study carries about the model | `model_information`, `ModelInformation` | [Model information](../api/information.md); held-out lower bound on mutual information between the generating structure and the data from posterior model probabilities, with an interval; valid only for replicates the reader was not fitted on. |
| Find the smallest design that resolves the model | `information_curve`, `minimum_adequate_information` | [Model information](../api/information.md); the held-out bound per design size with intervals and the smallest size reaching a target; confirm the selected size with fresh replicates. |
| Select nondominated alternatives | `extract_front`, `pareto_rank`, `hypervolume`, `igd_plus` | `pareto`; positive objective scaling preserves front membership. |
| Report decisions across preferences | `preference_sweep`, `PreferencePolicy` | Regret, practical equivalence and optional paired uncertainty; preferences are specified by the caller. |
| Map which alternative wins over the weight space | `preference_regions`, `WeightDomain` | [Preference regions](../api/regions.md); exact cells, shared boundaries, near-optimal regions and dominance over a weight polytope; exact probabilities for two or three objectives, Monte Carlo with standard errors otherwise. |
| Check how close a choice is to changing | `decision_margins`, `margin_profile` | [Decision margins](../api/margins.md); runner-up, margin and stability radius at supplied weights, and the share of the weight space within a margin; a radius is not a probability of error. |
| Compare the decisions of two score tables | `decision_stability`, `replicate_stability` | [Decision stability](../api/stability.md); probability of a different choice, mean and worst-case regret, and where choices differ, for one pair of tables or over replicate and bootstrap draws; the reference table judges both choices. |
| Score posterior draws and record their identity | `load_posterior_draws`, `posterior_draws` | [Posterior draws](../api/posteriors.md); reading op_infer snapshots needs `op_infer[arviz]`, adapting posteriors in memory does not. Uses recorded or supplied importance weights; does not judge sampling adequacy. |
| Test a selection method against known answers | `gaussian_selection`, `tied_selection`, `add_cheap_source`, `published_instance`, `paired_schedules` | [Benchmark fixtures](../api/benchmarks.md); synthetic Gaussian problems, some with published settings, exact ties, a second biased source and paired sampling schedules; not evidence about a real simulator. |
| Chain study phases | `Study`, `Phase`, phase filters | Requirements follow each chosen filter/runner; preserve reproducibility between phases. |
| Retain fidelity decisions and complete costs | `FidelityTask`, promotion and final-plan records | [Fidelity guide](fidelity.md); preserves declared attempts, missing costs and independent validation; does not choose an allocation policy. |
| Optimize or allocate fidelity | `run_adaptive`, `AdaptiveSession`, `run_successive_halving`, `run_hyperband` | `adaptive` for Optuna; persistent sessions retain their declared objective/constraint contract. |
| Fit response models with validation diagnostics | `fit_surrogate`, `fit_regime_surrogate`, `sensitivity_from_table` | `surrogate` plus optional `design`; inspect [conditional/discrete scope](table-sensitivity.md), explicit dataset/design groups and support diagnostics. |
| Score and combine predictions | `score`, `coverage_curve`, `stack_scores`, `stack_proportional`, `stack_bayesian`, `ensemble_predict` | NumPy core selects score weights and combines predictions; scoring/Bayesian integrations use their extras. See [weight contracts](stacking.md). |
| Cache, resume and publish results | `EvaluationCache`, grid checkpoints, `save_result_bundle`, `load_result_bundle`, `publish_result_bundle` | Core; [bundles](result-bundles.md) require independently supplied expected provenance for guarded reuse. |
| Export or plot | `ResultsTable.to_dataframe`, plotting helpers | `dataframe` or `viz`. |

The API reference contains the detailed signatures. `op_infer` composes these
runners with calibration and inference callbacks; trade-study supplies no
posterior sampler or model likelihood. Slurm remains the external scheduler;
the optional launch layer runs explicitly declared Python tasks.

## Worked comparisons

Read the [replicated sample-mean vignette](replicated-comparison.md) for the
actual figure, generated results table, paired contrast and analytic MSE.
The [worked-vignette guide](worked-vignettes.md) also connects complete proposal
policies, model-to-observation design and fidelity/promotion records.

## What runs automatically

Default pytest and CI now collect source docstrings as well as tests. Public
examples cover grids/constraints, aggregation, Wilson precision, Pareto sorting,
scoring layouts and ensemble prediction. `just doctest` also executes the actual README and
standalone replicated study and checks their agreement and known costs. CI runs
the larger CSTR/sklearn/assay workflows and serosurvey scripts/notebook separately.
Monitoring and Bayesian figure-generation scripts run in a scratch directory,
with a known-answer energy-score regression test for the Bayesian scorer.

Maintain complete executable entry points and independently check a known
quantity or invariant. Optional examples must declare their extra and run in a
job that requires it; skipped optional tests are not qualification evidence.
Run `just ci` before every commit, `just build-all` for wheel validation, and
`uv run mkdocs build --strict` for documentation changes.
