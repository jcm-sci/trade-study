"""Adapting and scoring posterior draws without op_infer (issue #284)."""

from __future__ import annotations

import json
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from trade_study import load_posterior_draws, posterior_draws


def _posterior(
    *,
    weights: Any = None,
    axis: str = "chain",
    unread: Any = None,
    **values: np.ndarray,
) -> Any:
    """Build a stand-in with the attributes the adapter reads.

    Returns:
        Two members of three draws by default.
    """
    draws = values or {"theta": np.arange(6.0).reshape(2, 3)}
    return SimpleNamespace(
        draws=[
            SimpleNamespace(
                name=name,
                values=array,
                dims=tuple(f"d{i}" for i in range(array.ndim - 2)),
            )
            for name, array in draws.items()
        ],
        sample_stats=(
            []
            if weights is None
            else [SimpleNamespace(name="log_weight", values=weights, dims=())]
        ),
        coordinates=[
            SimpleNamespace(name=axis, labels=(5, 9)),
            SimpleNamespace(name="draw", labels=(0, 1, 2)),
        ],
        sample_axis=axis,
        provenance=SimpleNamespace(identity="sha256:example"),
        selection=None if unread is None else SimpleNamespace(unread=unread),
    )


def test_members_are_pooled_in_order_with_their_weights() -> None:
    """Row m * n_draws + d holds draw d of member m, for values and weights."""
    log_weights = np.log(np.arange(1.0, 7.0).reshape(2, 3))
    for adapted, source in (
        (posterior_draws(_posterior(weights=log_weights)), "recorded"),
        (posterior_draws(_posterior(), log_weights=log_weights), "supplied"),
    ):
        np.testing.assert_array_equal(adapted.draws["theta"], np.arange(6.0))
        np.testing.assert_allclose(adapted.weights, np.arange(1.0, 7.0) / 21)
        assert adapted.weight_source == source
        assert adapted.mean("theta") == pytest.approx(70 / 21)
        assert adapted.effective_sample_size == pytest.approx(21**2 / 91)
    plain = posterior_draws(_posterior())
    assert plain.weights is None
    assert plain.weight_source == "none"
    assert plain.effective_sample_size == 6
    assert plain.mean("theta") == pytest.approx(2.5)


def test_weights_are_normalized_across_members_and_ignore_offsets() -> None:
    """A member with less weight counts less; a common offset does not matter."""
    log_weights = np.array([[0.0, 0.0, 0.0], [-np.inf, -np.inf, np.log(3)]])
    for offset in (0.0, -5000.0, 5000.0):
        adapted = posterior_draws(_posterior(), log_weights=log_weights + offset)
        np.testing.assert_allclose(adapted.weights, [1 / 6] * 3 + [0, 0, 0.5])


def test_scores_match_hand_calculations() -> None:
    """Weighted scores agree with their definitions, per element and jointly."""
    vector = np.array([[[0.0, 1], [2, 1], [4, 1]], [[9, 9], [9, 9], [9, 9]]])
    log_weights = np.array([[0.0, np.log(2), 0.0], [-np.inf] * 3])
    adapted = posterior_draws(_posterior(v=vector), log_weights=log_weights)
    truth = [3.0, 1.0]
    assert adapted.score("mae", "v", truth) == pytest.approx(0.5)
    assert adapted.score("rmse", "v", truth) == pytest.approx(np.sqrt(0.5))
    # E|X - 3| - E|X - X'| / 2 for X in {0, 2, 4} with weights 1/4, 1/2, 1/4
    crps = (3 + 2 * 1 + 1) / 4 - 0.5 * (2 * (0.125 * 2 + 0.0625 * 4 + 0.125 * 2))
    assert adapted.score("crps", "v", truth) == pytest.approx(crps / 2)
    assert adapted.score("energy", "v", truth) == pytest.approx(crps)
    assert adapted.score("coverage", "v", truth, level=0.4) == pytest.approx(0.5)
    assert adapted.score("coverage", "v", truth, level=0.8) == pytest.approx(1.0)


def test_equally_weighted_scores_need_no_weights() -> None:
    """Scalars and unweighted draws use the ordinary metrics."""
    adapted = posterior_draws(_posterior())
    assert adapted.score("mae", "theta", 0.5) == pytest.approx(2.0)
    assert adapted.score("coverage", "theta", 2.5) == 1
    assert adapted.score("coverage", "theta", 9.0) == 0


def test_nan_draws_are_not_hidden() -> None:
    """A failed draw makes the score undefined instead of disappearing."""
    values = np.arange(6.0).reshape(2, 3)
    values[1, 1] = np.nan
    for log_weights in (None, np.zeros((2, 3))):
        adapted = posterior_draws(_posterior(theta=values), log_weights=log_weights)
        assert np.isnan(adapted.score("rmse", "theta", 2.0))
        assert adapted.score("coverage", "theta", 2.0) == 0


def test_draws_and_weights_are_copied() -> None:
    """Later changes to the caller's arrays do not change the scores or record."""
    values, log_weights = np.arange(6.0).reshape(2, 3), np.zeros((2, 3))
    adapted = posterior_draws(_posterior(theta=values), log_weights=log_weights)
    record = adapted.provenance
    values[:] = 99
    log_weights[0] = 5
    assert adapted.mean("theta") == pytest.approx(2.5)
    assert adapted.provenance == record


def test_unread_weights_are_refused() -> None:
    """A partial load cannot turn weighted draws into equally weighted ones."""
    unread = (("sample_stats", ("diverging", "log_weight")),)
    with pytest.raises(ValueError, match="load the 'sample_stats' group"):
        posterior_draws(_posterior(unread=unread))
    with pytest.raises(ValueError, match="load the 'sample_stats' group"):
        posterior_draws(_posterior(unread=unread), log_weights=np.zeros((2, 3)))
    partial = posterior_draws(_posterior(unread=(("posterior", ("trajectory",)),)))
    assert partial.provenance["partial"] is True
    assert partial.provenance["unread"] == {"posterior": ["trajectory"]}


def test_record_is_json_and_identifies_the_weights() -> None:
    """The bundle record round-trips and changes when the weights change."""
    first = posterior_draws(_posterior(axis="seed"), log_weights=np.zeros((2, 3)))
    second = posterior_draws(_posterior(axis="seed"), log_weights=np.eye(2, 3))
    record = first.provenance
    assert json.loads(json.dumps(record, allow_nan=False)) == record
    assert record["sample_axis"] == "seed"
    assert (record["n_members"], record["n_draws"]) == (2, 3)
    assert record["posterior_identity"] == "sha256:example"
    assert record["snapshot_sha256"] is None
    assert record["partial"] is False
    assert record["log_weights_sha256"] != second.provenance["log_weights_sha256"]
    assert posterior_draws(_posterior()).provenance["log_weights_sha256"] is None


@pytest.mark.parametrize(
    "log_weights",
    [
        np.zeros(6),
        np.zeros((3, 2)),
        np.zeros((2, 3), dtype=int),
        np.full((2, 3), -np.inf),
        np.array([[0, np.nan, 0], [0, 0, 0]]),
        np.array([[0, np.inf, 0], [0, 0, 0]]),
    ],
)
def test_invalid_weights_are_refused(log_weights: np.ndarray) -> None:
    """Weights that cannot be normalized or matched to draws raise."""
    with pytest.raises(ValueError, match=r"[Ll]og.weights"):
        posterior_draws(_posterior(), log_weights=log_weights)


def test_ambiguous_or_unusable_inputs_are_refused() -> None:
    """Two sets of weights, device arrays and wrong shapes are errors."""
    zeros = np.zeros((2, 3))
    with pytest.raises(ValueError, match="already records"):
        posterior_draws(_posterior(weights=zeros), log_weights=zeros)
    with pytest.raises(ValueError, match="one real floating value"):
        posterior_draws(_posterior(weights=np.zeros((2, 3, 1))))
    with pytest.raises(ValueError, match="member and draw axes"):
        posterior_draws(_posterior(theta=np.zeros((3, 2))))
    listed: Any = SimpleNamespace(ndim=2)
    with pytest.raises(TypeError, match="NumPy array"):
        posterior_draws(_posterior(theta=listed))
    with pytest.raises(TypeError, match="NumPy array"):
        posterior_draws(_posterior(theta=np.ma.masked_array(zeros)))
    anonymous = _posterior()
    anonymous.provenance = SimpleNamespace()
    with pytest.raises(ValueError, match="identity"):
        posterior_draws(anonymous)


def test_invalid_scores_are_refused() -> None:
    """Unknown quantities or metrics and mismatched truth raise."""
    adapted = posterior_draws(_posterior())
    with pytest.raises(ValueError, match="available"):
        adapted.score("rmse", "phi", 0.0)
    with pytest.raises(ValueError, match="needs shape"):
        adapted.score("rmse", "theta", [0.0, 1.0])
    with pytest.raises(ValueError, match="Unknown posterior metric"):
        adapted.score("wis", "theta", 0.0)
    with pytest.raises(ValueError, match="level"):
        adapted.score("coverage", "theta", 0.0, level=-1)


def test_core_import_does_not_load_op_infer(monkeypatch: pytest.MonkeyPatch) -> None:
    """The optional package is needed only to read a snapshot."""
    code = "import sys, trade_study; assert 'op_infer' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)
    monkeypatch.setitem(sys.modules, "op_infer.adapters.arviz", None)
    with pytest.raises(ImportError, match=r"op_infer\[arviz\]"):
        load_posterior_draws("missing.nc", expected=None)
