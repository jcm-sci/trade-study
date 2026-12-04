# Rare-Event Planning

Rare outcomes are estimated from few events, so precision depends on how many
events or positives are observed, not on how many people are enrolled or
tested. These functions plan follow-up and testing effort: exact Poisson rate
intervals over person-time, the number of tests or person-time needed to
observe a number of positives with a stated assurance, and the expected
relative precision of a proportion at a planned sample size. See the
[planning guide](../guide/rare-event-planning.md) for a worked example, and
[`person_time_for_events`](trials.md) to convert a trial's event target into
person-time.

Intervals assume independent events at a common rate or probability.
Clustering and heterogeneity between sites or participants widen the true
uncertainty; assess them by simulation with [`run_grid`](runner.md).

All functions require SciPy (`trade-study[stats]`).

::: trade_study.RateInterval

::: trade_study.rate_interval

::: trade_study.trials_for_positives

::: trade_study.person_time_for_positives

::: trade_study.expected_relative_half_width

::: trade_study.trials_for_relative_precision
