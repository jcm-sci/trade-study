# Benchmark fixtures

These generators build small synthetic problems whose correct answers are known.
Use them to test a selection rule, an interval or an allocation policy before
applying it to a real simulator.

## Selecting among noisy alternatives

`gaussian_selection` draws true means at random. `tied_selection` builds exact
ties, duplicates and a point where several preference regions meet, where interval
methods can fail. Both return a `SelectionFixture`:

```python
import numpy as np

from trade_study import gaussian_selection

problem = gaussian_selection(8, 2, seed=1, alternative_correlation=0.8)
truth = problem.truth(epsilon=0.1)
table = problem.sample(20, seed=2)
means = table.scores.reshape(8, 20, 2).mean(axis=1)
dominated = [
    any(np.all(b <= a) and np.any(b < a) for b in means) for a in means
]
missed = int(np.sum(truth.pareto & np.array(dominated)))
```

`missed` counts the true Pareto alternatives that the sample means place off the
front. Repeat over many sampling seeds to estimate an error rate, and report its
Monte Carlo error. The sampling seed has its own random stream, so it may equal the
generator's seed.

`truth()` takes a weight domain and a tolerance, and returns the
[preference regions](regions.md) of the true means. `regions.potentially_optimal`
marks the supported alternatives: those that are best for some weight. An
alternative can be on the Pareto front and not be supported.

Noise has the stated covariance across objectives. Paired sampling, the default,
also correlates alternatives within a replicate, as common random numbers would.
With `paired=False` every row is independent and has its own `rep` label, so
[paired comparisons](paired.md) refuse the table instead of pairing unrelated
rows.

## Deciding from a cheaper source

`add_cheap_source` gives a problem a second source of scores, such as a coarse
simulator: cheaper, biased, and with noise that is correlated with that of the
reference.

```python
from trade_study import add_cheap_source

sources = add_cheap_source(problem, bias=0.6, seed=4, source_correlation=0.9)
answer = sources.truth(epsilon=0.1)
tables = sources.sample(20, seed=5, extra_cheap=200)
spent = sum(sources.costs[name] * len(t.scores) for name, t in tables.items())
```

- `bias` is the largest difference in bias between two alternatives on any objective.
  The same bias for all alternatives changes no decision. An array sets each bias.
- `answer.adequate_probability` is the share of weights at which the alternative that
  the cheap source prefers is within `epsilon` of the best in the reference, and
  `answer.worst_regret` is the largest loss from choosing by the cheap source. Both
  compare true means, so they say what a method could find out with unlimited samples.
- Rows of both tables with the same `design_point` and `rep` share their random inputs.
  `extra_cheap` adds rows to the cheap table only.

## Comparing sampling schedules

`paired_schedules` simulates one set of trajectories and observes them under each
schedule. The truth is the onset, growth rate and peak level of each trajectory:

```python
from trade_study import paired_schedules

fixture = paired_schedules(
    {"weekly": [0, 7, 14, 21], "around_peak": [6, 8, 9, 11]},
    n_trajectories=2000,
    seed=3,
)
peak = fixture.features[:, 2]
peak_error = {
    name: float(np.sqrt(np.mean((values.max(axis=1) - peak) ** 2)))
    for name, values in fixture.observations.items()
}
```

Both schedules cost four samples, and here the highest observed value estimates
the peak better when samples fall around it. The highest value is a crude
estimator, used only to keep the example short. The comparison is paired: every
row is the same trajectory in each schedule, and shared sampling times share the
observed value.

## Published instances

`published_instance` rebuilds problems from publications. Each one records its source,
the choices made to rebuild it, and how it compares with what the source reports:

```python
from trade_study import published_instance

vaccines = published_instance("kone-2023-vaccines")
optimal = np.flatnonzero(vaccines.fixture.truth().pareto).tolist()
```

| Name | Problem | Agreement with the source |
| --- | --- | --- |
| `kone-2023-vaccines` | 20 vaccine strategies, three immune responses ([Kone et al. 2023](https://arxiv.org/abs/2307.00424)) | Same two Pareto-optimal strategies. |
| `frazier-kazachkov-2011` | 20 random alternatives, two objectives, five weight vectors ([Frazier and Kazachkov 2011](https://www.informs-sim.org/wsc11papers/385.pdf)) | Settings as stated, but not reproduced: the published utilities of equal allocation are 0.59 to 0.77, and these settings give 1.70 to 1.84. Means of variance 1/5 instead of 1 would explain the figure. |
| `wang-you-2026-1`, `-2`, `-3` | Two sources with fixed bias; the cheap one is misleading in the second ([Wang and You 2026](https://arxiv.org/abs/2606.21889)) | Best alternative of each source as published. Extended to two objectives here. |

Published objectives are maximized, and the fixtures hold their negatives. Sample
sizes and costs that the sources report for their procedures are not checked. An
inventory problem and a problem with four fidelities are still missing
([issue 280](https://github.com/jcm-sci/trade-study/issues/280)).

## Scope

These fixtures are synthetic and Gaussian. Good performance on them does not show
that a method suits a real simulator with skewed, heavy-tailed or
input-dependent noise.

::: trade_study.gaussian_selection

::: trade_study.tied_selection

::: trade_study.add_cheap_source

::: trade_study.SelectionFixture

::: trade_study.SelectionTruth

::: trade_study.TwoSourceFixture

::: trade_study.TwoSourceTruth

::: trade_study.published_instance

::: trade_study.PublishedInstance

::: trade_study.paired_schedules

::: trade_study.ScheduleFixture

::: trade_study.trajectory_level
