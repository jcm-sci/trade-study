# Event-Driven Trials

Exact, simulation-free design calculations for two-arm comparative trials
whose primary analysis counts events, such as vaccine-efficacy or
prophylaxis trials with a success criterion on `efficacy = 1 - rate ratio`.

Given `D` total events and treatment-to-control person-time ratio `rho`,
treatment-arm events are `Binomial(D, theta)` with
`theta = rho (1 - E) / (rho (1 - E) + 1)`. Conditioning on `D` removes the
unknown baseline rate, so the efficacy interval, power and group-sequential
boundaries are exact binomial calculations.

```python
from trade_study import (
    design_group_sequential,
    events_required,
    operating_characteristics,
)

events_required(0.7, margin=0.3)  # 78 events for 90% power
design = design_group_sequential([39, 78], margin=0.3, spending="obf")
operating_characteristics(design, 0.7).power
```

**Assumptions the caller establishes.** Proportional event rates over
follow-up, a known person-time ratio, and independent events across
participants. Clustering (for example by village or household), outcome
misclassification and time-varying effects inflate variance or bias the
estimate. Assess them by simulation with [`run_grid`](runner.md) and
[`power_curve`](power.md).

**Discreteness.** Exact power is saw-toothed in the number of events.
`events_required` returns the smallest target beyond which power never falls
below the goal. Group-sequential boundaries spend at most the Lan-DeMets
alpha available at each look, so the alpha actually spent (`alpha_spent`) can
be below nominal; unspent alpha carries forward to later looks. Futility is
non-binding: boundaries ignore it, so type I error is controlled whether or
not it is applied.

**Accrual.** `expected_events_by_period` integrates expected events under
staggered uniform enrolment, exponential dropout and a cosine seasonal
hazard. `periods_to_events` reads off when an event target is expected.

**Person-time.** `person_time_for_events` converts an event target into
total person-time under a control-arm rate, efficacy, allocation ratio and
ascertainment probability.

**Test-negative designs.** A facility-based test-negative design compares the
odds of vaccination among test-positive cases and test-negative controls who
present with the same syndrome; efficacy is `1 - OR`. `tnd_efficacy_interval`
gives the exact conditional interval, `tnd_power` the exact power of the
success rule `lower > margin`, and `tnd_cases_required` the number of
test-positive cases for a target power. The vaccinated share among controls,
`c`, drives the requirement: precision is lowest when few presenters are
vaccinated. As controls per case grow, the design approaches the case-split
analysis of `events_required` with `rho = c / (1 - c)`; in a test-negative
design nested in a 1:1 randomized trial `c` is near 0.5. The design assumes
that vaccination does not change the risk of the test-negative illnesses or
care-seeking for them, that cases and controls meet one case definition and
receive one test, and that observations are independent. Imperfect tests bias
the estimate toward zero; see [`tnd_observed_efficacy`](misclassification.md).

All functions require SciPy (`trade-study[stats]`).

::: trade_study.efficacy_share

::: trade_study.efficacy_from_share

::: trade_study.EfficacyInterval

::: trade_study.efficacy_interval

::: trade_study.critical_count

::: trade_study.conditional_power

::: trade_study.events_required

::: trade_study.unconditional_power

::: trade_study.alpha_spending

::: trade_study.GroupSequentialDesign

::: trade_study.design_group_sequential

::: trade_study.OperatingCharacteristics

::: trade_study.operating_characteristics

::: trade_study.max_events_for_power

::: trade_study.AccrualPlan

::: trade_study.expected_events_by_period

::: trade_study.periods_to_events

::: trade_study.person_time_for_events

::: trade_study.TNDInterval

::: trade_study.tnd_efficacy_interval

::: trade_study.tnd_power

::: trade_study.tnd_cases_required
