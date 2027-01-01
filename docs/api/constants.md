# Version, constants and typing

These declarations describe development source. Use the version selector for a
released distribution; an import here does not add an interface to older wheels.
Typing aliases describe accepted values, not independently executable operations.
Their concrete consumers below validate behavior; no shared typing object is
mutated to add documentation.

<span id="trade_study.__version__"></span>

`trade_study.__version__` is the installed distribution version string. It does
not certify publication or compatibility of optional integrations.

<span id="trade_study.paired.Design"></span>

`paired.Design` accepts a configuration mapping or integer design-point ID for
paired comparisons. Replicate alignment and target scope remain explicit in the
[paired API](paired.md); `tests/test_paired.py` checks actual consumers.

<span id="trade_study.paired.METHODS"></span>

`paired.METHODS` contains `"bootstrap"`, `"t"`, `"betting"`, `"stitched"` and
`"gaussian"`, the supported interval methods of `paired_difference`. Their sampling
assumptions and failure conditions are documented in the paired API. No method turns an
incomplete pair into an independent replicate.

<span id="trade_study.fisher.ScreenStatus"></span>

`fisher.ScreenStatus` is the literal vocabulary `feasible`, `infeasible`,
`unreadable`, `failed`. These distinguish screen thresholds from unavailable
numerical results. The [actual Fisher guide](../guide/fisher.md) retains all
planned statuses and missing tasks; a screen is not a calibration certificate.

<span id="trade_study.runner.ProgressCallback"></span>

`runner.ProgressCallback` is an annotation-only alias declared under
`TYPE_CHECKING`, not a runtime import. It describes a callback taking `(zero_based_task_index, total_count, trial_result)`
and returning `None`. The runner reports rows, including checkpoint
recovery, in the documented execution contract. This alias does not provide an
executor or authenticate external callback side effects.

<span id="trade_study.study.GridCallable"></span>

`study.GridCallable` is also annotation-only under `TYPE_CHECKING`, not a runtime
import. The callback receives `(previous_phase_results, observables)` and returns
configurations for the next phase. A callable initial-phase grid is refused
because no previous results exist; the callback owns its selection policy. See the [Study API](study.md).

```python
from trade_study import __version__
from trade_study.paired import METHODS

assert isinstance(__version__, str)
assert METHODS == ("bootstrap", "t", "betting", "stitched", "gaussian")
```
