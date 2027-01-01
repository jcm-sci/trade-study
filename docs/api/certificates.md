# Decision certificates

A certificate is a statement such as "alternative 2 costs at most 0.3 more than the best
alternative, for every weight in this region, at confidence 95%". If the results do not
support it, the certificate lists the comparisons that prevent it.

```python
from trade_study import (
    WeightDomain,
    certify_choice,
    certify_regions,
    contrast_bounds,
    gaussian_selection,
    preference_regions,
)

fixture = gaussian_selection(4, 2, seed=3)
observables = list(fixture.observables)
results = fixture.sample(200, seed=1)  # per-replicate rows, as from run_grid

bounds = contrast_bounds(results, confidence=0.95)
first_matters_more = WeightDomain.ranked([0, 1], 2)
certificate = certify_choice(
    bounds, observables, 3, domain=first_matters_more, epsilon=0.3
)
statement = {
    "regret": round(certificate.regret, 2),
    "certified": certificate.certified,
    "unresolved": certificate.unresolved,
}

means = results.scores.reshape(4, 200, 2).mean(axis=1)
regions = preference_regions(means, observables, epsilon=0.3)
partition = certify_regions(bounds, observables, regions)
```

The regret of an alternative at a weight is its weighted loss minus that of the best
alternative. `regret` is an upper bound on the largest regret in the region. Weights and
losses are those of [`preference_regions`](regions.md), so the scores need comparable
units.

## What the confidence covers

`contrast_bounds` bounds the differences between all pairs of alternatives. At the stated
confidence, all of these bounds hold together and at every number of replicates. Every
certificate from them then holds too. You may therefore look at the results first and
then choose the alternative, the tolerance or the region, for example after a stakeholder
ranks the objectives. You may also add replicates with higher `rep` numbers and certify
again. `confidence` and `anytime` of the certificate record this.

This needs replicates that the alternatives share, and the assumptions of the chosen
method of [`paired_contrast`](paired.md#monitored-comparisons). The error is divided among
all pairs, so leave out alternatives that are not of interest before the study starts.

`ContrastBounds.from_intervals` takes intervals for the mean of each alternative from any
other method. They must hold together for all alternatives and objectives. Set `anytime`
only if they also hold at every number of replicates.

## Reading a certificate

- `contrasts` is the largest possible weighted loss relative to each other alternative,
  and `limiting_weight` is where the largest of them occurs.
- `unresolved` lists the alternatives whose bound is above `epsilon`. More replicates of
  these comparisons are needed, or the alternative is really worse than the tolerance.
- `dominates` marks alternatives that are certified not to be better at any weight of the
  region.

`certify_regions` certifies each alternative on its own cell of a partition. Cells next
to each other have a tie at their boundary, so a tolerance above zero is needed unless the
scores are known. `near_optimal_set` holds the alternatives that are certified to be
within the tolerance at some weight, with this weight in `witnesses`. An alternative that
is missing there is not ruled out. A Pareto-optimal alternative that no weighting selects
has no cell, so nothing is certified about it unless it is near-optimal.

Alternatives that are known to be infeasible are left out: `certify_regions` uses those of
`preference_regions`, and `certify_choice` takes a mask `feasible`. The mask must not depend
on the results.

## Dominance at different weights

`dominates` of a certificate compares two alternatives at the same weight. If two people
weigh the objectives differently, this does not say that the choice of one is better for
them than the other alternative is for somebody else. `certify_absolute_dominance` does:
entry `[i, j]` is true if the largest loss of `i` in the region is certified to be below
the smallest loss of `j`. It corresponds to `absolute_dominates` of
[`preference_regions`](regions.md) for known scores.

This needs intervals for the mean of each alternative, from `ContrastBounds.from_intervals`
or from [individual sampling](targeted.md). Bounds on paired differences are refused: they
say nothing about one alternative at one weight and the other at another weight.

## Which bounds to use

The table compares two methods of `contrast_bounds` for five alternatives with normal
scores, three objectives and 150 shared replicates, in 300 studies. The noise has standard
deviation one. `epsilon` is 0.3, and "cells certified" counts them relative to the
alternatives that are truly optimal somewhere.

| Correlation between objectives | Method | Smallest regret over all weights | Cells certified |
| --- | --- | --- | --- |
| −0.4 | `"ellipsoid"` | 1.49 | 46% |
| −0.4 | `"gaussian"` | 1.41 | 5% |
| 0 | `"ellipsoid"` | 1.49 | 10% |
| 0 | `"gaussian"` | 1.41 | 5% |
| 0.5 | `"ellipsoid"` | 1.49 | 3% |
| 0.5 | `"gaussian"` | 1.41 | 6% |
| 0.9 | `"ellipsoid"` | 1.48 | 3% |
| 0.9 | `"gaussian"` | 1.40 | 9% |

The ellipsoid uses the correlation. It is better when the noise of the objectives cancels
in the weighted sum. Otherwise one interval for each objective is slightly better, most of
all for regions that include weights on a single objective. Choose the method before
looking at the results.

In 1,000 monitored studies with confidence 80%, the tolerance was missed by a very small
amount, and the region was chosen from the results at each of four looks. A wrong
certificate for the chosen region occurred in at most 0.1% of the studies, and one for a
cell of the estimated partition in at most 0.5%. There, a wrong certificate needs errors in
several objectives at once. The rate is higher for regions that reach a weight on a single
objective: with two alternatives, a region and tolerance chosen from the results at five
looks, and confidence 60%, it was between 6% and 12%. It stays below the nominal rate.

::: trade_study.certify_choice

::: trade_study.certify_regions

::: trade_study.certify_absolute_dominance

::: trade_study.contrast_bounds

::: trade_study.ContrastBounds

::: trade_study.DecisionCertificate

::: trade_study.RegionCertificates
