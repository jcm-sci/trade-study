# Sampling until certified

`run_until_certified` replicates a simulator until a [decision certificate](certificates.md)
holds, and then stops. After each action it finds the comparison that prevents the
certificate, and replicates the alternatives in it. Alternatives that do not affect the
decision get few replicates.

```python
import numpy as np

from trade_study import (
    CertificationGoal,
    Direction,
    Observable,
    ReplicationPolicy,
    WeightDomain,
    run_until_certified,
)

MEANS = np.array([[0.35, 0.60], [0.45, 0.42], [0.62, 0.38], [0.60, 0.62]])


class Service:
    """Delay and cost of a plan, as fractions of their limits."""

    def generate(self, config, *, rep=0):
        shared = np.random.default_rng([1, rep]).uniform(-0.2, 0.2, 2)
        own = np.random.default_rng([2, rep, config["plan"]]).uniform(-0.1, 0.1, 2)
        return None, MEANS[config["plan"]] + shared + own


class Losses:
    def score(self, truth, observations, config):
        return {"delay": float(observations[0]), "cost": float(observations[1])}


observables = [
    Observable("delay", Direction.MINIMIZE),
    Observable("cost", Direction.MINIMIZE),
]
run = run_until_certified(
    Service(),
    Losses(),
    [{"plan": i} for i in range(4)],
    observables,
    goal=CertificationGoal(epsilon=0.1, domain=WeightDomain.ranked([1, 0], 2)),
    policy=ReplicationPolicy(
        score_bounds={"delay": (0.0, 1.0), "cost": (0.0, 1.0)},
        max_reps=2000,
        max_evaluations=8000,
        confidence=0.95,
        interval="betting",
    ),
)
decision = {
    "certified": run.certified,
    "plan": run.certificate.alternative,
    "replicates": run.replicates,
}
```

Here the cost matters at least as much as the delay. The run certifies plan 1, which is at
most 0.1 worse than the best plan for all of these weights.

## What to certify

- `target="choice"` stops when one alternative is certified for the whole region of
  weights. If no alternative is within `epsilon` of the best everywhere in the region, the
  run uses its whole budget. Use a smaller region, a larger tolerance or a partition then.
- `target="partition"` stops when every cell of the
  [partition by the mean scores](regions.md) is certified. Enough replicates always make
  this possible with `interval="stitched"` and `epsilon` above zero, so you need not know
  in advance whether a single alternative is good enough. `"betting"` needs fewer
  replicates, but its intervals stop narrowing near 0.001 of the score range. Regrets
  below about 0.002 of the range then cannot be certified.

If the budget ends first, `certified` is false. `certificate.regret` is then the tolerance
that the data support, `looks` shows how it changed, and `stopping_reason` names the limit.

`refine` is called after each look without a certificate, and may return a further region,
for example after a stakeholder ranks the objectives. Sampling then continues for the
weights in both regions, with all earlier replicates. An error in `refine`, or a region
that leaves no weight, ends the run, and its replicates are lost.

## What the confidence covers

All bounds hold together at every number of replicates, at the stated confidence. This is
why the run may use the results to choose the next alternative, the time to stop and the
region. It needs independent replicates with a fixed mean, and scores within the declared
bounds. `interval` must be `"betting"` or `"stitched"`.

We tested this at confidence 50% with two alternatives and scores of zero or one. Each
alternative is worse than the other by slightly more than the tolerance for one of the
objectives, so every certificate for the whole region is wrong. Of 300 runs, 4% gave a
wrong certificate with individual sampling and 14% with paired sampling. When the results
were also used to choose a smaller region during the run, it was 4% and 12%. The
confidence allows 50%.

## How to sample

`sampling="individual"` replicates one alternative at a time and has one interval for each
mean. `"paired"` replicates the two alternatives of a comparison and has intervals for
their differences. `"joint"` does the same and replicates all alternatives in each action;
set `joint_cost` instead of `costs` if that is cheaper than separate runs. Paired and
joint sampling need a simulator that gives all alternatives the same random inputs for the
same `rep`.

`costs` are the costs of a replicate of each alternative. They affect which alternative of
the comparison is sampled next for `"individual"`. For `"paired"` both are sampled, so the
costs are only added up. One action in ten goes to the alternative with the fewest
replicates, so that no alternative is left out because of a few unusual results.

The table shows the mean number of replicates until the certificate, for six alternatives,
two objectives, uniform noise of ±0.25 and confidence 90%. It covers 30 runs, ten for each
of three sets of random means. For the partition `epsilon` is 0.1, and for a choice it is
0.1 more than the regret of the best single choice. The correlation is that between
alternatives in the same replicate. All runs were certified. "All intervals narrow" stops
when the interval of every mean is at most 0.1 wide. That is usually enough for a
certificate of the partition, but does not look at the decision.

| Sampling | Allocation | Choice, correlation 0 | Choice, 0.9 | Partition, 0 | Partition, 0.9 |
| --- | --- | --- | --- | --- | --- |
| individual | all intervals narrow | | | 910 | 910 |
| individual | equal | 761 | 761 | 853 | 844 |
| individual | targeted | 430 | 426 | 524 | 526 |
| paired | equal | 706 | 639 | 810 | 738 |
| paired | targeted | 472 | 419 | 604 | 561 |
| joint | all | 709 | 641 | 812 | 740 |

Targeted sampling needs 24% to 44% fewer replicates than equal sampling. Common random
numbers help less than one may expect. The possible differences have twice the range of
the scores, and there are more pairs than alternatives, so the intervals start wider.
Paired sampling is clearly better when the noise is large compared with the tolerance and
mostly shared. With individual sampling, common random numbers have no effect on the
intervals. Joint sampling needs a low `joint_cost` to be worthwhile.

## Limits

- Constraints are not supported. Leave out infeasible alternatives before the run.
- The number of alternatives of a partition is limited, for four objectives to about 180.
  Larger ones are refused before the run. Constraints that `refine` adds can also reach the
  limit, which ends the run and loses its replicates.
- Each alternative is sampled anew. Use [`run_sequential`](runner.md) to rank designs with
  constraints or practical equivalence.
- The time for each look grows with the number of pairs for paired and joint sampling, and
  the partition is computed again at each look. This is small compared with a simulator
  that takes a second, but not compared with one that takes a microsecond.

::: trade_study.run_until_certified

::: trade_study.CertificationGoal

::: trade_study.CertifiedRun

::: trade_study.SamplingLook
