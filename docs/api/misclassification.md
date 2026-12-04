# Imperfect Tests

At low prevalence or low event rates, false positives from an imperfect test
can be as common as true positives. Prevalence estimates are then biased
upward, and efficacy estimates are diluted toward zero because false events
fall on both arms (or, in a test-negative design, move people between the case
and control groups). These helpers correct a prevalence estimate, combine
repeated tests into one rule, and give the efficacy a study should expect from
its endpoint calls, so that [event targets](trials.md) and
[power curves](power.md) use the right inputs.

Sensitivity and specificity are treated as known. Uncertainty in them, for
example from a small validation study, is not propagated, and repeated tests
are assumed conditionally independent given the true status.

::: trade_study.CorrectedPrevalence

::: trade_study.corrected_prevalence

::: trade_study.repeated_test_accuracy

::: trade_study.ObservedEfficacy

::: trade_study.observed_efficacy

::: trade_study.tnd_observed_efficacy
