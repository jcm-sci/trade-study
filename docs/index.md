# trade-study

!!! note "Choose matching documentation"

    Use the version selector for development, latest stable or an exact release.
    `dev` follows the default branch; numeric versions retain published-tag source.
    Each deployed tree includes `documentation-build.json`, identifying its source
    and any explicit documentation correction. A package version alone does not
    identify a development checkout.

`trade-study` runs replicated simulation studies and compares configurations
against multiple objectives. It supports design grids, multi-fidelity phases,
Pareto analysis, response models, sensitivity analysis, and model weighting.

For installation and quick-start examples, see the
[README](https://github.com/jcm-sci/trade-study#readme).

For a short presentation with live code, tables and saved figures, see the
[serosurvey design notebook](guide/serosurvey.md), designed for a mixed IVAC audience.

## Choose a route

| Goal | Start here |
| --- | --- |
| Run a first complete replicated study | [Capabilities and example checks](guide/capabilities.md) |
| Connect model, observation and design decisions | [Model-to-decision control](guide/model-to-decision.md) |
| Compare serosurvey or trial-evidence purchases | [Serosurvey](guide/serosurvey.md) and [trial evidence](guide/trial-evidence.md) |
| Plan precision or screen fidelity costs | [Proportion precision](guide/proportion-intervals.md), [rare events](guide/rare-event-planning.md) and [fidelity records](guide/fidelity.md) |
| Preserve outputs and execution inputs | [Result bundles](guide/result-bundles.md) and [frozen Slurm plans](guide/slurm.md) |

Navigation separates worked studies, precision/comparison/cost contracts,
execution/artifacts and API reference. See
[documentation versions](guide/documentation-versions.md) before using a newer
source example with an older installed package.

## Overview

`trade-study` provides a structured workflow for multi-objective
design-of-experiments studies:

1. **Define** observables and design factors via lightweight
   [Protocols](api/protocols.md)
2. **Build** experimental grids with [Design](api/design.md) utilities
   (full factorial, Latin hypercube, Sobol, Halton, and constraints)
3. **Run** simulations across the grid, with optional replicates, adaptive
   NSGA-II search, or multi-fidelity allocation ([Runner](api/runner.md))
4. **Score** outcomes with caller-supplied objectives or optional proper scoring
   rules ([Scoring](api/scoring.md))
5. **Filter** the Pareto front ([Pareto](api/pareto.md))
6. **Compare model weights** using score-based or optional Bayesian stacking
   ([Stacking](api/stacking.md))
7. **Orchestrate** multi-phase studies with [Study](api/study.md)
8. **Fit and validate surrogates** for interpolation, regime-specific
   recommendations, and post-hoc sensitivity ([Surrogates](api/surrogate.md))

## API Reference

| Module | Description |
|--------|-------------|
| [Protocols](api/protocols.md) | Core types: `Observable`, `Direction`, `Scorer`, `Simulator`, etc. |
| [Design](api/design.md) | `Factor`, `FactorConstraint`, `build_grid`, `screen`, `sobol_indices`, `reduce_factors` |
| [Runner](api/runner.md) | `run_grid`, `merge_grid_checkpoints`, `run_adaptive`, `run_successive_halving`, `run_hyperband` |
| [Study](api/study.md) | `Phase`, `Study`, `top_k_pareto_filter`, `weighted_sum_filter`, `feasibility_filter` |
| [Scoring](api/scoring.md) | `score`, `coverage_curve` |
| [Pareto](api/pareto.md) | `extract_front`, `pareto_rank`, `hypervolume`, `igd_plus` |
| [Stacking](api/stacking.md) | `stack_bayesian`, `stack_scores`, `stack_proportional`, `ensemble_predict` |
| [Surrogates](api/surrogate.md) | `fit_surrogate`, cross-validation diagnostics, table-based sensitivity |
| [Regimes](api/regime.md) | Continuous-regime and bucketed configuration recommendations |
| [Visualization](api/viz.md) | `plot_front`, `plot_parallel`, `plot_scores`, `plot_calibration` |
| [I/O](api/io.md) | `load_results`, `save_results` |
| [Decision certificates](api/certificates.md) | `contrast_bounds`, `certify_choice`, `certify_regions`, `certify_absolute_dominance` |
| [Sampling until certified](api/targeted.md) | `run_until_certified`, `CertificationGoal` |
| [Paired comparisons](api/paired.md) | `paired_difference`, `paired_contrast`, `paired_rank` |
| [Decision reports](api/decision.md) | `preference_sweep`, regret, practical equivalence |
| [Proportion precision](api/proportions.md) | Wilson intervals and fixed-bank sizing |
| [Event-driven trials](api/trials.md) | Exact event targets, group-sequential designs, accrual, person-time, test-negative designs |
| [Rare-event planning](api/rates.md) | Poisson rate intervals, tests or person-time for a number of positives, expected precision |
| [Imperfect tests](api/misclassification.md) | Corrected prevalence, repeated-test rules, efficacy dilution from false events |
| [Result artifacts](api/artifacts.md) | Versioned bundles and guarded provenance |
| [Fidelity records](api/fidelity.md) | Frozen promotion, independent final plans and complete declared costs |
| [Local information screens](api/fisher.md) | Declared directions, availability and bounded qualification |

`run_sequential` and `ReplicationPolicy` supply fixed/adaptive replication with
recorded bounds, counts and uncertainty assumptions, and
[confidence sequences](api/sequences.md) hold at every sample size. `EvaluationCache` and grid
checkpoints support revision-aware reuse and resume.

See [capabilities and executable examples](guide/capabilities.md) for current interfaces,
optional dependencies, limitations and the checks that run in CI.

Read the [worked vignettes](guide/worked-vignettes.md) for on-site models,
figures, interpreted results, complete denominators and reproduction commands.
