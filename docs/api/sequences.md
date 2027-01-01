# Confidence sequences

A 95% interval for a fixed sample size is wrong more than 5% of the time if a study
computes it after every replicate and stops when it likes the result. A confidence
sequence holds at every sample size at once. You can look at it after each replicate,
stop for any reason, and add replicates later.

```python
import numpy as np
from trade_study import confidence_sequence

losses = np.random.default_rng(1).beta(2, 18, size=400)
sequence = confidence_sequence(losses, method="betting", bounds=(0, 1))
print(sequence.lower[-1], sequence.upper[-1])
```

`run_sequential` uses the same methods with
`ReplicationPolicy(interval="betting")` or `"stitched"`.

## Methods

| Method | Assumes | Use it for |
| --- | --- | --- |
| `"betting"` | Values within `bounds` | Most bounded scores. It adapts to the variance. |
| `"stitched"` | Values within `bounds` | A width that is known before the data, or scores with the largest possible variance. |
| `"gaussian"` | Normal values, unknown variance | Scores without bounds, such as means of many draws. |

All of them need independent replicates with the same mean. The bounds must be known
before the data, and not taken from the observed minimum and maximum. The normal method
can miss the mean too often for strongly skewed values, and at small sample sizes no
data can show that they are not.

## Width

Half of the average interval width for one mean with 95% confidence, for values from zero
to one (40 simulated runs). The first two rows are Hoeffding intervals, whose width does
not depend on the data.

| Method | Values | n = 20 | n = 100 | n = 1000 |
| --- | --- | --- | --- | --- |
| Hoeffding, one look | any | 0.304 | 0.136 | 0.043 |
| Hoeffding, 1000 looks | any | 0.515 | 0.230 | 0.073 |
| stitched | fair coin | 0.398 | 0.189 | 0.060 |
| stitched | uniform | 0.424 | 0.196 | 0.064 |
| stitched | Beta(2, 18) | 0.266 | 0.150 | 0.065 |
| betting | fair coin | 0.279 | 0.153 | 0.064 |
| betting | uniform | 0.185 | 0.081 | 0.031 |
| betting | Beta(2, 18) | 0.165 | 0.043 | 0.007 |
| gaussian | fair coin | 0.329 | 0.137 | 0.046 |
| gaussian | uniform | 0.207 | 0.085 | 0.028 |
| gaussian | Beta(2, 18) | 0.043 | 0.018 | 0.006 |

The Hoeffding interval for one look is narrower than `"stitched"`, but it holds only at
that look. If it is computed after each of 2000 tosses of a fair coin, it misses the mean
at some point in about 12% of the runs. The normal method is shown for its width only;
coins are not normal.

Widths of the bounded methods are cut at the bounds, which is why the stitched intervals
of Beta(2, 18) start narrow.

::: trade_study.ConfidenceSequence

::: trade_study.confidence_sequence
