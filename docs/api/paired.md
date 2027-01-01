# Paired comparisons

Use common random numbers in your simulator: replicate index `rep` must identify
the same random realization across configurations. Matching replicate labels
alone does not establish this scientific assumption. Keep raw replicated grid
results for these comparisons; aggregated means cannot recover paired draws.

`paired_difference()` estimates the mean difference A minus B and a bootstrap or
paired-t interval. `paired_rank()` compares designs with a reference and applies
Bonferroni adjustment by default. These comparisons address one observable;
they do not replace multi-objective Pareto analysis.

## Monitored comparisons

The bootstrap and the t interval hold for a number of replicates that was fixed before the
study. They miss the difference too often if you look at them while replicates are added.
The methods of [`confidence_sequence`](sequences.md) hold at every number of replicates at
once:

```python
from trade_study import paired_contrast, paired_difference

difference = paired_difference(
    results, {"samples": 32}, {"samples": 8}, "loss", method="betting", bounds=(0, 1)
)
```

`bounds` are the lowest and highest possible score of a design. `paired_rank()` takes the
same arguments.

These methods use the replicates in the order of `rep`. If you extend a study, give new
replicates higher numbers. With parallel runs, look at the results only when no lower
number is missing. Otherwise a later look is not a continuation of an earlier one, and the
bounds miss too often. Use integers, because text sorts `"10"` before `"2"`.

`paired_contrast()` compares two designs on several observables. Its bounds also hold for
every weighted sum of the differences at once, so you can choose the weights after looking
at the results:

```python
contrast = paired_contrast(results, {"samples": 32}, {"samples": 8}, ["loss", "cost"])
lower, upper = contrast.weighted({"loss": 0.7, "cost": 0.3})
```

If `upper` is below zero, the first design has the lower weighted mean. Use a negative
weight for an observable to be maximized.

| Method | Region | Assumes |
| --- | --- | --- |
| `"ellipsoid"` | One ellipsoid with the estimated covariance | Normal differences |
| `"gaussian"` | One interval for each observable | Normal differences |
| `"betting"`, `"stitched"` | One interval for each observable | Scores within `bounds` |

An observable whose difference is the same in every replicate, such as a fixed cost, has
infinite bounds with the methods for normal differences: normal values are never constant.
So has every weighted sum with it. Leave it out and add its known difference to the bounds
yourself. If an observable is constant only in the first replicates, it has no bounds
until it varies, and the ellipsoid then starts again. Its bounds for the other observables
can therefore become wider than at an earlier look. The ellipsoid cannot tell two rare
events that have only happened together from two observables that always agree, and then
gives a narrow interval for their difference. Differences that are mostly
zero are far from normal, so use bounds for them if you can.

The methods with one interval for each observable divide the error among them. They are
narrower for single observables, and for weightings that are dominated by one. The
ellipsoid is narrower if the weighted sum varies less than its parts, as for sums of
independent differences, or for the difference of two that are positively correlated. Half of the average interval width with
95% confidence, for differences with variance one and the given correlation (200 simulated
runs). Each cell has the width for one observable and for the mean of all:

| Observables | Correlation | Method | n = 20 | n = 100 | n = 500 |
| --- | --- | --- | --- | --- | --- |
| 2 | 0.0 | `"gaussian"` | 0.78, 0.77 | 0.32, 0.32 | 0.15, 0.15 |
| 2 | 0.0 | `"ellipsoid"` | 0.87, 0.61 | 0.37, 0.26 | 0.18, 0.13 |
| 2 | 0.5 | `"gaussian"` | 0.79, 0.78 | 0.32, 0.32 | 0.15, 0.15 |
| 2 | 0.5 | `"ellipsoid"` | 0.88, 0.75 | 0.37, 0.32 | 0.18, 0.16 |
| 2 | 0.9 | `"gaussian"` | 0.77, 0.77 | 0.32, 0.32 | 0.15, 0.15 |
| 2 | 0.9 | `"ellipsoid"` | 0.86, 0.83 | 0.37, 0.36 | 0.18, 0.17 |
| 4 | 0.0 | `"gaussian"` | 0.84, 0.85 | 0.34, 0.34 | 0.16, 0.16 |
| 4 | 0.0 | `"ellipsoid"` | 1.18, 0.60 | 0.50, 0.25 | 0.24, 0.12 |
| 4 | 0.5 | `"gaussian"` | 0.87, 0.86 | 0.34, 0.34 | 0.16, 0.16 |
| 4 | 0.5 | `"ellipsoid"` | 1.24, 0.97 | 0.50, 0.39 | 0.24, 0.19 |
| 4 | 0.9 | `"gaussian"` | 0.85, 0.86 | 0.35, 0.34 | 0.16, 0.16 |
| 4 | 0.9 | `"ellipsoid"` | 1.21, 1.17 | 0.50, 0.48 | 0.24, 0.23 |

The ellipsoid missed the true differences for some weighting, at one of 400 looks, in 3% to
4% of 1500 simulated runs, for one, two and four observables, with shared and with
independent noise. The nominal error was 5%.

Pairing is not required for these bounds. Independent noise in the two designs only makes
the differences vary more.

::: trade_study.PairedDifference

::: trade_study.paired_difference

::: trade_study.PairedContrast

::: trade_study.paired_contrast

::: trade_study.paired_rank
