# Posterior draws

Studies that compare designs or estimators often score posteriors against a known
truth. These functions read posteriors from
[op_infer](https://accidda.github.io/op_infer/), score them with their importance
weights, and give a record of what was scored for the
[result bundle](../guide/result-bundles.md).

```python
from trade_study import load_posterior_draws

# expected is the op_infer Provenance this file must have, declared independently.
posterior = load_posterior_draws("posterior.nc", expected=expected)
scores = {
    "recovery": posterior.score("crps", "rate", true_rate),
    "covered": posterior.score("coverage", "rate", true_rate, level=0.8),
}
record = posterior.provenance
```

`load_posterior_draws` needs `op_infer[arviz]`, which is imported only when the
function is called. `posterior_draws` adapts a posterior already in memory and needs
nothing beyond NumPy; it accepts any object with the attributes of `PosteriorLike`.
The [schedule example](../guide/schedule-posteriors.md) uses both ideas in a complete
study.

## Weights

- Weights recorded in the posterior, as the sample statistic `log_weight`, are always
  used. If a partial load left them unread, the adapter refuses the draws.
- If they are not recorded, supply them with `log_weights`, shape
  `(members, draws)`. Supplying weights that are already recorded is refused.
- Otherwise the draws are treated as equally weighted. The adapter cannot detect
  importance samples whose weights were never recorded.

Weights are normalized over all members and draws together. A NaN or `+inf` log
weight is refused, and `-inf` is a zero weight. `effective_sample_size` reports how
uneven the weights are.

## Scores

`rmse` and `mae` score the posterior mean, `crps` and `coverage` average over the
elements of a quantity, and `energy` scores all its elements jointly. `crps` and
`energy` need the `scoring` extra for equally weighted draws. Coverage of one scalar
is 0 or 1; average it over independent replicates to estimate calibration.

Chains or training seeds are pooled. `sample_axis` keeps their meaning, because seeds
are not independent chains. NaN draws are not dropped: they give NaN scores and count
as not covered.

## Record for the result bundle

`PosteriorDraws.provenance` is a JSON mapping with the SHA-256 checksum of the
snapshot file, the identity of its op_infer provenance, the number of members and
draws, the source and checksum of the weights, and any variables that a partial load
did not read or verify. Put one record per posterior in the bundle's `provenance`:

```python
save_result_bundle(
    results,
    "study-results",
    observables=observables,
    provenance={"posteriors": [posterior.provenance for posterior in posteriors]},
)
```

The checksum identifies the file; it does not show that the posterior is right or
adequately sampled. A posterior adapted from memory has no checksum, and its
provenance identity does not cover the draws. Write a snapshot when the record must
identify them.

The expected provenance only protects you if it identifies the data. Include the
observations or their checksum, not just a seed.

::: trade_study.load_posterior_draws

::: trade_study.posterior_draws

::: trade_study.PosteriorDraws

::: trade_study.PosteriorLike

::: trade_study.PosteriorVariable
