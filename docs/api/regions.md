# Preference regions

When stakeholders have not fixed objective weights, `preference_regions` reports
which alternative is optimal over each part of the weight space, how much of the
space each alternative covers, which alternatives compete along a shared
boundary, and which alternatives are close to the best:

```python
import numpy as np

from trade_study import Direction, Observable, WeightDomain, preference_regions

observables = [
    Observable("cost", Direction.MINIMIZE),
    Observable("delay", Direction.MINIMIZE),
    Observable("coverage", Direction.MAXIMIZE),
]
scores = np.array([
    [0.2, 0.7, 0.6],
    [0.6, 0.2, 0.5],
    [0.5, 0.5, 0.9],
    [0.4, 0.4, 0.7],
    [0.8, 0.8, 0.4],
])
regions = preference_regions(scores, observables, epsilon=0.05)
ranked = preference_regions(
    scores, observables, domain=WeightDomain.ranked([0, 2, 1], 3)
)
summary = {
    "probability": regions.probability.round(3).tolist(),
    "within_0.05": regions.near_optimal.round(3).tolist(),
    "cost_first": ranked.probability.round(3).tolist(),
    "neighbours": [(f.first, f.second) for f in regions.facets],
}
```

Each weight vector `w` lies in the probability simplex and scores alternative `i`
by the weighted loss `w @ loss_i`. Minimized objectives enter with a plus sign
and maximized objectives with a minus sign; the smallest loss wins.
`Observable.weight` is ignored. No normalization is applied: put the scores in
comparable units first. Weighted losses are not invariant to rescaling one
objective. Multiplying an objective by a constant changes the cells unless the
weight domain is transformed accordingly.

## Cells and probabilities

The cell of an alternative is the set of weights in the domain where it is an
optimum. Cells are polytopes; `cells` holds their vertices and
`cell_halfspaces(i)` the inequalities `A @ w <= b` that, with `sum(w) = 1`,
define them. `probability` is the share of the domain covered by each cell under
the preference law, with ties broken towards the lowest index, and sums to one
over eligible alternatives. Alternatives that are never optimal have probability
zero; `potentially_optimal` marks those optimal for at least one weight,
including weights on a boundary.

`probability_strict` (the alternative is the unique optimum) and
`probability_weak` (it is an optimum) bracket the probability under any
tie-breaking rule. Ties of positive measure occur only between alternatives with
identical losses, listed in `duplicates`; otherwise the three probabilities
agree.

## Preference laws

The default law is uniform on the simplex. `measure="sphere"` draws a uniform
direction on the positive part of the unit sphere and normalizes it to sum to
one; a vector of positive values gives a Dirichlet law; a callable
`(rng, n) -> (n, K)` supplies any other law. Laws are restricted to the domain by
conditioning. Cells, boundaries, potential optimality and dominance depend only
on the domain, so they are the same under every law. Probabilities depend on the
law, which is recorded in `measure`.

Probabilities are exact for two and three objectives under the simplex and
sphere laws (`exact` is true). Otherwise they are Monte Carlo estimates from
`n_samples` accepted weights, with binomial standard errors in
`standard_errors`. Cell vertices, boundaries and dominance remain exact for any
number of objectives. They are found by enumerating candidate vertices, which
is refused when it would need more than a million linear solves per cell.

## Boundaries and near-optimal regions

`facets` lists pairs of alternatives whose cells share a boundary of dimension
`K - 2`: a breakpoint for two objectives and an edge for three. Each facet
records its vertices, its size (length for three objectives, not computed for
more) and the gap: the rate at which the weighted-loss difference grows per unit
distance from the boundary. A small gap means the two alternatives stay close
over a wide band of weights.

For a tolerance `epsilon` in weighted-loss units, `near_optimal` is the
probability that each alternative is within `epsilon` of the best and
`near_optimal_set` marks those within `epsilon` for some weight. These regions
overlap, so their probabilities are not normalized. Unlike the cell
probabilities, they change continuously when two alternatives pass through a
tie.

## Weight domains and dominance

`WeightDomain(matrix, rhs)` restricts weights to `matrix @ w <= rhs` inside the
simplex. `WeightDomain.ranked(order, K)` encodes ordinal restrictions such as
"cost matters at least as much as coverage, which matters at least as much as
delay" (the second call above). The domain must have an interior.

Over the domain, `dominates[i, j]` holds when `i` is at least as good as `j` for
every weight, checked exactly at the domain vertices. `absolute_dominates[i, j]`
holds when the worst weighted loss of `i` is below the best of `j`.
`undominated` marks eligible alternatives that no other alternative dominates
while being strictly better somewhere in the domain.

Infeasible alternatives (`feasible=False`) and alternatives with non-finite
scores are excluded from every cell, probability and comparison; they are never
given a penalty score.

::: trade_study.preference_regions

::: trade_study.PreferenceRegions

::: trade_study.PreferenceFacet

::: trade_study.WeightDomain
