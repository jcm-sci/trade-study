# From posteriors to a sampling schedule

Samples cost money, and their timing decides what can be learned. This example chooses
between three schedules for observing a quantity that rises to a peak and then falls.
It scores posteriors of the unknown onset, growth rate and peak level, and then asks
how far the resulting choice can be trusted.

| Schedule | Sample times |
| --- | --- |
| `early` | 1, 2, 3, 4, 5, 6 |
| `spread` | 2, 4, 6, 8, 10, 12 |
| `sparse` | 4, 6, 9 |

All data are synthetic, from [`paired_schedules`](../api/benchmarks.md). The 40
trajectories are the same for every schedule, and so is the noise at times that two
schedules share.

## What it does

1. Fit each trajectory under each schedule by importance sampling: 8,000 draws from the
   prior, weighted by the likelihood.
2. Write each weighted posterior as an op_infer snapshot, then
   [read it back](../api/posteriors.md) against independently declared provenance.
3. Score each posterior against the true features. The objectives are the CRPS of the
   onset, the CRPS of the peak level and the number of samples.
4. Divide the objectives by amounts judged equally bad: an onset error of 0.5, a level
   error of 0.5 and 6 samples. This exchange rate is a preference, not a result.
5. Compare the schedules over all weights of the three objectives.

## What it finds

| Scaled mean score (lower is better) | Onset | Peak level | Samples |
| --- | --- | --- | --- |
| `early` | 0.684 | 0.720 | 1.0 |
| `spread` | 0.517 | 0.491 | 1.0 |
| `sparse` | 0.539 | 0.688 | 0.5 |

- `early` is never the best choice. `spread` estimates both features better for the
  same number of samples.
- `sparse` is best for 69% of the [weight space](../api/regions.md) and `spread` for
  the other 31%. At equal weights the choice is `sparse`.
- A decision from a single trajectory would differ from the 40-trajectory decision for
  31% of the weights. Resampling the 40 trajectories changes it for 10%, with a
  [mean regret](../api/stability.md) of 0.003. The remaining uncertainty is therefore
  mostly about preferences near the boundary, where the two schedules are almost
  equally good.
- Ignoring the cost of samples would change the choice for 69% of the weights.

The 80% intervals cover the true features in 73% to 83% of the 120 fits. Fits of one
trajectory under different schedules are not independent, so 40 trajectories are too
few to judge calibration. The smallest effective sample size is 26 of 8,000 draws; a
real study should improve the proposal for such fits before relying on them.

## Run it

```sh
uv pip install -e . "op-infer[arviz] @ git+https://github.com/ACCIDDA/op_infer@v0.0.4"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  uv run --no-sync python examples/schedule_posteriors.py NEW-FOLDER
```

It takes about ten seconds and writes 120 snapshots (about 50 MB) and a result bundle,
which records the checksum of every snapshot. The
[source](https://github.com/jcm-sci/trade-study/blob/main/examples/schedule_posteriors.py)
includes a small scorer, `SnapshotScorer`, that can serve as a template.
