# Decision margins

A weighted recommendation is easy to overturn when a second alternative scores
almost as well. `decision_margins` reports how close the choice is at the weights
you supply, and `margin_profile` reports how much of the weight space is close to
a change:

```python
import numpy as np

from trade_study import (
    Direction,
    Observable,
    decision_margins,
    margin_profile,
    preference_regions,
)

observables = [
    Observable("cost", Direction.MINIMIZE),
    Observable("delay", Direction.MINIMIZE),
]
scores = np.array([[0.2, 0.7], [0.6, 0.2], [0.8, 0.8], [0.38, 0.4]])
report = decision_margins(scores, observables, [[1, 1], [4, 1]])
profile = margin_profile(preference_regions(scores, observables), [0.02, 0.1])
```

At equal weights alternative 3 is chosen with a stability radius of 0.005: score
errors below 0.005 cannot change the choice, but larger ones might. When cost has
four times the weight of delay, alternative 0 is chosen with a radius of 0.042.

## Margins and radii

Weights are scaled to sum to one, and maximized objectives enter with a minus
sign, as for [preference regions](regions.md). The margin is the weighted loss of
the runner-up minus that of the choice. Both are in weighted-loss units, so put
the scores in comparable units first; no normalization is applied.

The stability radius is half the margin, because an error can worsen the choice
and improve the runner-up at the same time. It assumes the same error bound for
every score. It says nothing about how likely such an error is: compare it with
the uncertainty of your scores.

A tie has margin 0, up to roundoff in the score differences. A single eligible
alternative has an infinite margin and radius. With no eligible alternative the
choice is -1 and the margin is NaN. Infeasible alternatives and those with
non-finite scores are never the choice or the runner-up.

`PreferenceSweep.margins` gives the same margin for each preference in a
[sweep](decision.md), in that sweep's normalized units.

## Margin profile

`probability` is the share of the preference law with a margin of at most each
threshold. It is exact for two and three objectives under the simplex and sphere
laws, and a Monte Carlo estimate with standard errors otherwise. Pass the law in
`measure`: the regions record only its name.

`tie_probability` is the share with a margin of exactly 0. It is positive only
when duplicate alternatives are optimal.

`slope` is an asymptotic diagnostic: the rate at which the probability grows from
`tie_probability` for very small thresholds, computed from the edges of the
regions where another alternative ties with the choice. This includes ties at the
edge of the weight domain, where one objective may have no weight. A large slope
means that small score errors matter for many weights. Use `probability` for
thresholds of practical size.

A margin within roundoff of a threshold counts as reaching it. If all scores share
a large offset, subtract it first, because it makes that roundoff larger.

::: trade_study.decision_margins

::: trade_study.DecisionMargins

::: trade_study.margin_profile

::: trade_study.MarginProfile
