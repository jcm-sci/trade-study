"""Scoring functions wrapping scoringrules and scipy.

Provides a uniform ``score(metric, predictions, truth)`` interface
for all proper scoring rules and calibration diagnostics.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray


def score(
    metric: str,
    predictions: NDArray[np.floating[Any]],
    truth: NDArray[np.floating[Any]],
    *,
    alpha: float | NDArray[np.floating[Any]] | None = None,
    level: float = 0.95,
    weights: ArrayLike | None = None,
) -> float:
    """Compute a scalar scoring rule.

    Args:
        metric: One of "crps", "wis", "interval", "energy",
            "rmse", "mae", "coverage", "brier".
        predictions: For CRPS/coverage, ``(*cases, members)`` with truth
            ``(*cases,)``. For energy, ``(*cases, members, variables)`` with
            truth ``(*cases, variables)``. RMSE/MAE use arrays aligned with
            truth; interval uses a trailing lower/upper pair. WIS uses
            trailing interval-level and lower/median/upper dimensions.
        truth: Known ground truth values.
        alpha: Significance level for interval-based scores.
        level: Nominal coverage level for coverage metric.
        weights: Optional nonnegative member weights for "crps", "energy" and
            "coverage", shape ``(members,)`` shared by all cases or
            ``(*cases, members)``. They are normalized per case; pass weights,
            not log weights. Omit them for equally weighted members. Zero
            weight does not hide a NaN member.

    Returns:
        Scalar score value.

    Raises:
        ValueError: If the metric name is not recognized, the metric does not
            take ensemble members, or the weights, the shapes they apply to
            or a weighted coverage level are invalid.

    Examples:
        >>> predictions = np.array([1.0, 3.0])
        >>> score("rmse", predictions, np.array([0.0, 2.0]))
        1.0
        >>> members = np.array([[0.0, 0.0], [2.0, 0.0]])
        >>> score("energy", members, np.zeros(2))
        0.5
        >>> score(
        ...     "coverage", np.array([[0.0, 9.0]]), np.array([9.0]), weights=[1, 0]
        ... )
        0.0
    """
    if weights is not None:
        return _weighted_score(metric, predictions, truth, weights, level=level)
    simple = {
        "crps": _crps,
        "energy": _energy,
        "brier": _brier,
        "rmse": _rmse,
        "mae": _mae,
    }
    if metric in simple:
        return simple[metric](predictions, truth)
    if metric == "wis":
        return _wis(predictions, truth, alpha=alpha)
    if metric == "interval":
        return _interval(predictions, truth, alpha=alpha)
    if metric == "coverage":
        return _coverage(predictions, truth, level=level)
    msg = f"Unknown metric: {metric!r}"
    raise ValueError(msg)


def _member_weights(
    weights: ArrayLike, cases: tuple[int, ...], members: int
) -> NDArray[np.float64]:
    """Validate member weights and normalize them per case.

    Returns:
        New array of shape ``(*cases, members)`` summing to one per case.

    Raises:
        ValueError: If the shape or values are invalid.
    """
    raw = np.asarray(weights, dtype=np.float64)
    if raw.shape not in {(members,), (*cases, members)}:
        msg = (
            f"weights must have shape {(members,)} or {(*cases, members)}, "
            f"got {raw.shape}"
        )
        raise ValueError(msg)
    if not np.all(np.isfinite(raw)) or np.any(raw < 0):
        msg = "weights must be finite and nonnegative"
        raise ValueError(msg)
    largest = raw.max(axis=-1, keepdims=True, initial=0.0)
    if np.any(largest <= 0):
        msg = "weights must have a positive total for every case"
        raise ValueError(msg)
    # dividing by the largest first keeps the sum finite
    scaled = raw / largest
    normalized = scaled / scaled.sum(axis=-1, keepdims=True)
    return np.array(np.broadcast_to(normalized, (*cases, members)))


def _weighted_score(
    metric: str,
    predictions: NDArray[np.floating[Any]],
    truth: NDArray[np.floating[Any]],
    weights: ArrayLike,
    *,
    level: float,
) -> float:
    """Score a weighted ensemble.

    Returns:
        Mean score across cases.

    Raises:
        ValueError: If the metric does not take members or the inputs disagree.
    """
    member_axis = {"crps": -1, "coverage": -1, "energy": -2}
    if metric not in member_axis:
        msg = f"weights are only supported for {sorted(member_axis)}, got {metric!r}"
        raise ValueError(msg)
    axis = member_axis[metric]
    ensemble = np.asarray(predictions, dtype=np.float64)
    target = np.asarray(truth, dtype=np.float64)
    if ensemble.ndim < -axis or target.shape != (
        *ensemble.shape[:axis],
        *ensemble.shape[ensemble.ndim + axis + 1 :],
    ):
        msg = (
            "weighted predictions and truth have incompatible shapes "
            f"{ensemble.shape} and {target.shape}"
        )
        raise ValueError(msg)
    member = _member_weights(weights, ensemble.shape[:axis], ensemble.shape[axis])
    if metric == "coverage":
        return _weighted_coverage(ensemble, target, member, np.array([level]))[0]
    if metric == "crps":
        return _weighted_crps(ensemble, target, member)
    return _weighted_energy(ensemble, target, member)


def _weighted_coverage(
    ensemble: NDArray[np.float64],
    truth: NDArray[np.float64],
    weights: NDArray[np.float64],
    levels: NDArray[np.float64],
) -> list[float]:
    """Coverage of central intervals between weighted quantiles.

    The ``p`` quantile is the smallest member whose cumulative weight reaches
    ``p`` (the inverted distribution function). A case with a NaN member is
    not covered, as in the unweighted metric.

    Returns:
        Fraction of covered cases at each level.

    Raises:
        ValueError: If a level is outside ``[0, 1]``.
    """
    if not np.all((levels >= 0) & (levels <= 1)):
        msg = "coverage levels must lie in [0, 1]"
        raise ValueError(msg)
    order = np.argsort(ensemble, axis=-1)
    members = np.take_along_axis(ensemble, order, axis=-1)
    sorted_w = np.take_along_axis(weights, order, axis=-1)
    mass = np.cumsum(sorted_w, axis=-1)
    undefined = np.isnan(ensemble).any(axis=-1)
    slack = 4 * np.finfo(np.float64).eps * members.shape[-1]

    def quantile(p: float) -> NDArray[np.float64]:
        if p >= 1:  # the last positive weight, however small
            first = members.shape[-1] - 1 - np.argmax(sorted_w[..., ::-1] > 0, axis=-1)
        else:  # mass > 0 skips leading zero-weight members when p is zero
            first = np.argmax((mass >= p - slack) & (mass > 0), axis=-1)
        return np.take_along_axis(members, first[..., None], axis=-1)[..., 0]

    covered = []
    for level in levels:
        tail = (1.0 - float(level)) / 2
        inside = (truth >= quantile(tail)) & (truth <= quantile(1 - tail))
        covered.append(float(np.mean(inside & ~undefined)))
    return covered


def _weighted_crps(
    ensemble: NDArray[np.float64],
    truth: NDArray[np.float64],
    weights: NDArray[np.float64],
) -> float:
    """CRPS of the weighted empirical distribution, by quantile decomposition.

    Returns:
        Mean CRPS across cases.
    """
    order = np.argsort(ensemble, axis=-1)
    members = np.take_along_axis(ensemble, order, axis=-1)
    w = np.take_along_axis(weights, order, axis=-1)
    midpoint = np.cumsum(w, axis=-1) - 0.5 * w
    error = members - truth[..., None]
    return float(np.mean(2 * np.sum(w * ((error > 0) - midpoint) * error, axis=-1)))


def _weighted_energy(
    ensemble: NDArray[np.float64],
    truth: NDArray[np.float64],
    weights: NDArray[np.float64],
) -> float:
    """Energy score of the weighted empirical distribution.

    Returns:
        Mean energy score across cases.
    """
    n_members, n_variables = ensemble.shape[-2:]
    scores = []
    for members, target, w in zip(
        ensemble.reshape(-1, n_members, n_variables),
        truth.reshape(-1, n_variables),
        weights.reshape(-1, n_members),
        strict=True,
    ):
        accuracy = w @ np.linalg.norm(members - target, axis=-1)
        # one row of pairwise distances at a time keeps memory linear in members
        spread = sum(
            w[i] * (w @ np.linalg.norm(members - members[i], axis=-1))
            for i in range(n_members)
        )
        scores.append(accuracy - 0.5 * spread)
    return float(np.mean(scores))


def _crps(
    ensemble: NDArray[np.floating[Any]],
    truth: NDArray[np.floating[Any]],
) -> float:
    """CRPS via scoringrules.

    Returns:
        Mean CRPS across observations.
    """
    import scoringrules as sr  # type: ignore[import-untyped]

    return float(np.mean(sr.crps_ensemble(truth, ensemble)))


def _wis(
    predictions: NDArray[np.floating[Any]],
    truth: NDArray[np.floating[Any]],
    *,
    alpha: float | NDArray[np.floating[Any]] | None = None,
) -> float:
    """Weighted interval score via scoringrules.

    Returns:
        Mean WIS across observations.
    """
    import scoringrules as sr

    if alpha is None:
        alpha = np.array([0.02, 0.05, 0.1, 0.2, 0.5])
    return float(
        np.mean(
            sr.weighted_interval_score(
                truth,
                predictions[..., 0],
                predictions[..., 1],
                predictions[..., 2],
                alpha,
            ),
        ),
    )


def _interval(
    predictions: NDArray[np.floating[Any]],
    truth: NDArray[np.floating[Any]],
    *,
    alpha: float | NDArray[np.floating[Any]] | None = None,
) -> float:
    """Interval score via scoringrules.

    Returns:
        Mean interval score across observations.
    """
    import scoringrules as sr

    if alpha is None:
        alpha = 0.05
    return float(
        np.mean(
            sr.interval_score(truth, predictions[..., 0], predictions[..., 1], alpha),
        ),
    )


def _coverage(
    predictions: NDArray[np.floating[Any]],
    truth: NDArray[np.floating[Any]],
    *,
    level: float = 0.95,
) -> float:
    """Empirical coverage rate at a given nominal level.

    Returns:
        Fraction of truth values within the predicted interval.
    """
    cov_alpha = 1.0 - level
    lower = np.quantile(predictions, cov_alpha / 2, axis=-1)
    upper = np.quantile(predictions, 1 - cov_alpha / 2, axis=-1)
    return float(np.mean((truth >= lower) & (truth <= upper)))


def _energy(
    ensemble: NDArray[np.floating[Any]],
    truth: NDArray[np.floating[Any]],
) -> float:
    """Energy score via scoringrules.

    Returns:
        Mean energy score across observations.
    """
    import scoringrules as sr

    return float(np.mean(sr.es_ensemble(truth, ensemble)))


def _brier(
    predictions: NDArray[np.floating[Any]],
    truth: NDArray[np.floating[Any]],
) -> float:
    """Brier score via scoringrules.

    Returns:
        Mean Brier score across observations.
    """
    import scoringrules as sr

    return float(np.mean(sr.brier_score(truth, predictions)))


def _rmse(
    predictions: NDArray[np.floating[Any]],
    truth: NDArray[np.floating[Any]],
) -> float:
    """Root mean squared error.

    Returns:
        RMSE value.
    """
    return float(np.sqrt(np.mean((predictions - truth) ** 2)))


def _mae(
    predictions: NDArray[np.floating[Any]],
    truth: NDArray[np.floating[Any]],
) -> float:
    """Mean absolute error.

    Returns:
        MAE value.
    """
    return float(np.mean(np.abs(predictions - truth)))


def coverage_curve(
    posteriors: NDArray[np.floating[Any]],
    truth: NDArray[np.floating[Any]],
    levels: NDArray[np.floating[Any]] | None = None,
    *,
    weights: ArrayLike | None = None,
) -> tuple[NDArray[np.floating[Any]], NDArray[np.floating[Any]]]:
    """Compute empirical coverage across nominal levels.

    Args:
        posteriors: Posterior samples, shape (n_obs, n_samples).
        truth: True values, shape (n_obs,).
        levels: Nominal coverage levels (default: 0.05 to 0.99).
        weights: Optional nonnegative sample weights, shape ``(n_samples,)`` or
            ``(n_obs, n_samples)``, as in :func:`score`.

    Returns:
        Tuple of (nominal_levels, empirical_coverage).

    Raises:
        ValueError: If the weights or the shapes they apply to are invalid.
    """
    if levels is None:
        levels = np.linspace(0.05, 0.99, 50)
    if weights is not None:
        ensemble = np.asarray(posteriors, dtype=np.float64)
        target = np.asarray(truth, dtype=np.float64)
        if ensemble.ndim < 1 or target.shape != ensemble.shape[:-1]:
            msg = (
                "weighted posteriors and truth have incompatible shapes "
                f"{ensemble.shape} and {target.shape}"
            )
            raise ValueError(msg)
        member = _member_weights(weights, target.shape, ensemble.shape[-1])
        return levels, np.array(
            _weighted_coverage(ensemble, target, member, np.asarray(levels))
        )
    empirical = np.array([
        _coverage(posteriors, truth, level=float(lv)) for lv in levels
    ])
    return levels, empirical
