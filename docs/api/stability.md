# Decision stability

Two score tables for the same alternatives can lead to different choices: two
estimators, a cheap and an expensive evaluation, or two sets of replicates.
`decision_stability` reports how much of the weight space changes its choice, where,
and what the change costs:

```python
import numpy as np

from trade_study import Direction, Observable, decision_stability

observables = [
    Observable("cost", Direction.MINIMIZE),
    Observable("delay", Direction.MINIMIZE),
]
expensive = np.array([[0.2, 0.7], [0.6, 0.2], [0.38, 0.4]])
cheap = np.array([[0.2, 0.7], [0.6, 0.2], [0.5, 0.45]])
report = decision_stability(expensive, cheap, observables)
where = [(change.reference, change.other) for change in report.changes]
```

The cheap table never chooses alternative 2, so the choice changes for 15% of the
weights. The largest loss is 0.033 in weighted loss, and the mean over all weights is
0.0025.

## Regret

The first table is the reference: it judges both choices, so pass the more trusted
one first. Regret is the weighted loss of the other table's choice minus that of the
reference's choice, both read from the reference table. It is in weighted-loss units
for weights that sum to one, so put the scores in comparable units first.

A choice that is infeasible or not finite in the reference table has infinite regret.
`infeasible_probability` reports how often this happens. `mean_regret` and
`worst_regret` are then infinite, while `feasible_mean_regret` and
`feasible_worst_regret` describe the remaining weights. The two tables have separate
masks, `feasible` and `other_feasible`.

For two or three objectives under the simplex and sphere laws, the probabilities and
the mean regret come from the geometry of the [preference regions](regions.md), and
`changes` lists the corners of each region where the choices differ. Otherwise they
are Monte Carlo estimates with standard errors. Worst-case regret is always found
from the corners. It includes ties at single weights, whichever way they are broken.

Mark failed alternatives as infeasible instead of giving them a penalty score. When
scores differ by a factor of more than about 1e10, roundoff can make the worst-case
regret wrong, and accuracy falls gradually as that ratio is approached.

## Replicates and bootstrap draws

`replicate_stability` repeats the comparison for replicated tables with
`design_point` and `rep` metadata. There are two questions it can answer:

- **How would a decision from one replicate vary?** This is the default: each
  replicate is one draw.
- **How would a decision from the replicate mean vary?** Set `n_boot`: each draw
  averages a resample of whole replicates.

The reference is either a fixed table or a second replicated table. In the second
case replicates are matched by `rep`, and the same ones are used for both tables.
Replicates that lack a row for some design point are left out and counted in
`n_incomplete`. When the reference is itself a noisy replicate, its noise enters the
regret.

`estimates` averages over the draws, and `standard_errors` gives the Monte Carlo error
of those averages. For bootstrap draws that error shrinks with `n_boot`; it is not the
uncertainty due to the number of replicates, which the spread of `comparisons` shows.

::: trade_study.decision_stability

::: trade_study.DecisionStability

::: trade_study.DecisionChange

::: trade_study.replicate_stability

::: trade_study.ReplicateStability
