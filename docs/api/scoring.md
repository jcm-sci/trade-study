# Scoring

Proper scoring rules for posterior predictive evaluation.

CRPS and coverage treat each row as a univariate case: predictions are
`(*cases, members)` and truth is `(*cases,)`. Energy instead treats each case as
a multivariate vector: predictions are `(*cases, members, variables)` and truth
is `(*cases, variables)`. A single jointly scored vector therefore uses a
`(members, variables)` ensemble. The Bayesian tutorial stores predictions as
`(test_location, member)` for marginal CRPS/coverage and transposes them for
joint energy scoring. RMSE/MAE compare aligned point predictions with truth.

## Weighted ensembles

Pass `weights` when members are not equally weighted, for example draws from an
importance sampler. Leaving the weights out scores the proposal rather than the
target, without an error. `weights` applies to CRPS, energy and coverage, and to
`coverage_curve`; other metrics refuse it. Weights are nonnegative and are
normalized per case, so subtract the largest log weight before exponentiating:

```python
import numpy as np

from trade_study import score

rng = np.random.default_rng(0)
truth = rng.normal(size=500)
draws = rng.normal(0.0, 2.0, size=(500, 1000))  # proposal N(0, 2^2)
log_weights = -0.5 * draws**2 + 0.5 * (draws / 2.0) ** 2  # target N(0, 1)
weights = np.exp(log_weights - log_weights.max(axis=-1, keepdims=True))
ignored = score("coverage", draws, truth, level=0.9)
weighted = score("coverage", draws, truth, level=0.9, weights=weights)
```

Here `ignored` is close to 1 and `weighted` is close to the nominal 0.9.
Weighted CRPS and energy score the weighted empirical distribution, and equal
weights reproduce the unweighted scores. Weighted coverage uses the inverted
distribution function: the `p` quantile is the smallest member whose cumulative
weight reaches `p`. Unweighted coverage interpolates between members, so equal
weights can give a slightly different interval. A few dominant weights leave
few effective members; check that separately, because no score reports it.

::: trade_study.score

::: trade_study.coverage_curve
