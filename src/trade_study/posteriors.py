"""Score posterior draws, with their weights and identity, from op_infer.

``load_posterior_draws`` reads an op_infer netCDF snapshot and records its checksum;
``posterior_draws`` adapts a posterior already in memory. Both return
``PosteriorDraws``, which scores named quantities against known truth and gives a
record for the provenance of a result bundle. Only ``load_posterior_draws`` needs
op_infer, and only when it is called.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

from ._scoring import score

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from numpy.typing import ArrayLike, NDArray

# sample statistic that op_infer reserves for unnormalised log weights
_LOG_WEIGHT = "log_weight"


class PosteriorVariable(Protocol):
    """Named values with member and draw axes first, then event dimensions.

    Attributes:
        name: Quantity name.
        values: Host array of shape ``(members, draws, *event)``.
        dims: Names of the event dimensions.
    """

    @property
    def name(self) -> str:
        """Quantity name."""

    @property
    def values(self) -> object:
        """Host array of shape ``(members, draws, *event)``."""

    @property
    def dims(self) -> tuple[str, ...]:
        """Names of the event dimensions."""


class PosteriorLike(Protocol):
    """The parts of an ``op_infer.posterior.Posterior`` that the adapter reads.

    Attributes:
        draws: Parameter variables.
        sample_stats: Sample statistics, which may include ``log_weight``.
        coordinates: Records with a ``name`` and ordered ``labels``.
        sample_axis: ``chain`` or ``seed``.
        provenance: Record with a string ``identity``.
        selection: Scope of a partial load, or None.
    """

    @property
    def draws(self) -> Sequence[PosteriorVariable]:
        """Parameter variables."""

    @property
    def sample_stats(self) -> Sequence[PosteriorVariable]:
        """Sample statistics, which may include ``log_weight``."""

    @property
    def coordinates(self) -> Sequence[Any]:
        """Records with a ``name`` and ordered ``labels``."""

    @property
    def sample_axis(self) -> str:
        """``chain`` or ``seed``."""

    @property
    def provenance(self) -> object:
        """Record with a string ``identity``."""

    @property
    def selection(self) -> object:
        """Scope of a partial load, or None."""


@dataclass(frozen=True)
class PosteriorDraws:
    """Pooled posterior draws ready for scoring.

    Members (chains or training seeds) are pooled in order, so draw ``d`` of member
    ``m`` is row ``m * n_draws + d``.

    Attributes:
        draws: Values by quantity name, shape ``(S, *event)``.
        coordinates: Ordered labels of the member, draw and event dimensions.
        dims: Event dimension names by quantity name.
        sample_axis: ``chain`` or ``seed``. Seeds are not independent chains.
        log_weights: Unnormalised log weights, shape ``(S,)``; None for equally
            weighted draws.
        weight_source: ``none``, ``recorded`` in the posterior or ``supplied``.
        identity: Identity of the posterior's provenance.
        snapshot_sha256: Checksum of the snapshot file; None for a posterior
            adapted from memory, whose draws are then not identified.
        unread: Recorded variables that a partial load did not read or verify, by
            group; empty for a complete posterior.
    """

    draws: dict[str, NDArray[Any]]
    coordinates: dict[str, tuple[Any, ...]]
    dims: dict[str, tuple[str, ...]]
    sample_axis: str
    log_weights: NDArray[np.float64] | None
    weight_source: str
    identity: str
    snapshot_sha256: str | None
    unread: dict[str, tuple[str, ...]]

    @property
    def weights(self) -> NDArray[np.float64] | None:
        """Weights summing to one over all members and draws; None if equal."""
        if self.log_weights is None:
            return None
        raw = np.exp(self.log_weights - self.log_weights.max())
        return np.asarray(raw / raw.sum(), dtype=np.float64)

    @property
    def effective_sample_size(self) -> float:
        """Kish effective number of draws implied by the weights alone.

        It ignores autocorrelation, and a high value does not show that the
        weights are right.
        """
        weights = self.weights
        if weights is None:
            return float(len(next(iter(self.draws.values()))))
        return float(1 / np.sum(weights**2))

    @property
    def provenance(self) -> dict[str, Any]:
        """Primitive JSON record for the ``provenance`` of a result bundle.

        It holds the snapshot checksum, posterior identity, number and meaning of
        the members, weight source with a checksum of the weights, and the scope of
        a partial load.
        """
        weights = self.log_weights
        return {
            "snapshot_sha256": self.snapshot_sha256,
            "posterior_identity": self.identity,
            "sample_axis": self.sample_axis,
            "n_members": len(self.coordinates[self.sample_axis]),
            "n_draws": len(self.coordinates["draw"]),
            "weights": self.weight_source,
            "log_weights_sha256": (
                None
                if weights is None
                else hashlib.sha256(weights.astype("<f8").tobytes()).hexdigest()
            ),
            "partial": bool(self.unread),
            "unread": {group: list(names) for group, names in self.unread.items()},
        }

    def mean(self, name: str) -> NDArray[np.float64]:
        """Return the posterior mean of a quantity, using the weights if any.

        Args:
            name: Quantity name.

        Returns:
            Array with the quantity's event shape.
        """
        values = np.asarray(self._values(name), dtype=np.float64)
        weights = self.weights
        if weights is None:
            return np.asarray(values.mean(axis=0))
        return np.asarray(np.tensordot(weights, values, axes=1))

    def score(
        self, metric: str, name: str, truth: ArrayLike, *, level: float = 0.95
    ) -> float:
        """Score one quantity against its known value.

        Args:
            metric: ``rmse`` or ``mae`` of the posterior mean, ``crps`` or
                ``coverage`` averaged over the elements of the quantity, or
                ``energy`` for all its elements jointly.
            name: Quantity name.
            truth: Known values with the quantity's event shape.
            level: Nominal level for ``coverage``.

        Returns:
            Score from :func:`score`. With weights, coverage uses quantiles of the
            weighted draws. NaN draws are kept: they give NaN scores and count as
            not covered.

        Raises:
            ValueError: If the metric or name is unknown, the truth has another
                shape or the level is outside ``[0, 1]``.
        """
        if not 0 <= level <= 1:
            msg = "level must lie in [0, 1]"
            raise ValueError(msg)
        values = np.asarray(self._values(name), dtype=np.float64)
        target = np.asarray(truth, dtype=np.float64)
        if target.shape != values.shape[1:]:
            msg = f"truth for {name!r} needs shape {values.shape[1:]}"
            raise ValueError(msg)
        flat, target = values.reshape(len(values), -1), target.reshape(-1)
        if metric in {"rmse", "mae"}:
            return score(metric, self.mean(name).reshape(-1), target)
        if metric in {"crps", "coverage"}:
            return score(metric, flat.T, target, level=level, weights=self.weights)
        if metric == "energy":
            return score(metric, flat, target, weights=self.weights)
        msg = f"Unknown posterior metric: {metric!r}"
        raise ValueError(msg)

    def _values(self, name: str) -> NDArray[Any]:
        if name not in self.draws:
            msg = f"Unknown quantity {name!r}; available: {sorted(self.draws)}"
            raise ValueError(msg)
        return self.draws[name]


def _host(variable: PosteriorVariable, samples: tuple[int, int]) -> NDArray[Any]:
    """Pool the sample axes of a host array.

    Returns:
        Copied values of shape ``(members * draws, *event)``.

    Raises:
        TypeError: If the values are not an unmasked NumPy array.
        ValueError: If the sample axes disagree with the coordinates.
    """
    values = variable.values
    if not isinstance(values, np.ndarray) or isinstance(values, np.ma.MaskedArray):
        msg = f"{variable.name!r} must be transferred to an unmasked NumPy array first"
        raise TypeError(msg)
    if values.shape[:2] != samples:
        msg = f"{variable.name!r} needs member and draw axes of shape {samples}"
        raise ValueError(msg)
    return np.array(values.reshape(-1, *values.shape[2:]))


def _recorded_weights(
    posterior: PosteriorLike, unread: Mapping[str, Sequence[str]]
) -> PosteriorVariable | None:
    for variable in posterior.sample_stats:
        if variable.name == _LOG_WEIGHT:
            return variable
    if _LOG_WEIGHT in unread.get("sample_stats", ()):
        msg = "These draws are weighted; load the 'sample_stats' group as well"
        raise ValueError(msg)
    return None


def _checked_weights(pooled: NDArray[Any]) -> NDArray[np.float64]:
    if pooled.ndim != 1 or pooled.dtype.kind != "f":
        msg = "Log weights need one real floating value per member and draw"
        raise ValueError(msg)
    if np.any(np.isnan(pooled) | (pooled == np.inf)) or not np.any(np.isfinite(pooled)):
        msg = "Log weights must be finite or -inf, with at least one finite value"
        raise ValueError(msg)
    return np.array(pooled, dtype=np.float64)


def posterior_draws(
    posterior: PosteriorLike, *, log_weights: NDArray[np.floating[Any]] | None = None
) -> PosteriorDraws:
    """Adapt an op_infer posterior, or a compatible object, for scoring.

    Args:
        posterior: An ``op_infer.posterior.Posterior`` holding NumPy arrays, or any
            object with the attributes of :class:`PosteriorLike`.
        log_weights: Unnormalised log weights, shape ``(members, draws)``, for
            weighted draws whose posterior does not record them. All values share
            one unknown constant; ``-inf`` is a zero weight.

    Returns:
        Pooled draws with weights and identity.

    Raises:
        ValueError: If shapes disagree, the provenance has no identity, or weights
            are invalid, both recorded and supplied, or were left unread by a
            partial load. Values that are not NumPy arrays raise ``TypeError``.

    Notes:
        Weights are taken from the sample statistic ``log_weight`` when the
        posterior records it. Without recorded or supplied weights the draws are
        treated as equally weighted, which is wrong for importance samples.

    Examples:
        >>> from types import SimpleNamespace as Record
        >>> posterior = Record(
        ...     draws=[Record(name="rate", values=np.array([[1.0, 3.0]]), dims=())],
        ...     sample_stats=[],
        ...     coordinates=[
        ...         Record(name="chain", labels=(0,)),
        ...         Record(name="draw", labels=(0, 1)),
        ...     ],
        ...     sample_axis="chain",
        ...     provenance=Record(identity="example"),
        ...     selection=None,
        ... )
        >>> weighted = posterior_draws(posterior, log_weights=np.log([[3.0, 1.0]]))
        >>> weighted.score("mae", "rate", 1.0)
        0.5
    """
    coordinates = {c.name: tuple(c.labels) for c in posterior.coordinates}
    samples = (len(coordinates[posterior.sample_axis]), len(coordinates["draw"]))
    scope: Iterable[tuple[str, Sequence[str]]] = getattr(
        posterior.selection, "unread", ()
    )
    unread = {group: tuple(names) for group, names in scope}
    identity = getattr(posterior.provenance, "identity", None)
    if not isinstance(identity, str):
        msg = "The posterior's provenance needs a string identity"
        raise ValueError(msg)  # ruff: ignore[type-check-without-type-error] -- a missing record, not a type
    recorded = _recorded_weights(posterior, unread)
    source = "none"
    pooled = None
    if recorded is not None:
        if log_weights is not None:
            msg = "The posterior already records log weights; do not supply others"
            raise ValueError(msg)
        source, pooled = "recorded", _checked_weights(_host(recorded, samples))
    elif log_weights is not None:
        supplied = np.asarray(log_weights)
        if supplied.shape != samples:
            msg = f"log_weights needs shape {samples}"
            raise ValueError(msg)
        source, pooled = "supplied", _checked_weights(supplied.reshape(-1))
    return PosteriorDraws(
        draws={v.name: _host(v, samples) for v in posterior.draws},
        coordinates=coordinates,
        dims={v.name: tuple(v.dims) for v in posterior.draws},
        sample_axis=posterior.sample_axis,
        log_weights=pooled,
        weight_source=source,
        identity=identity,
        snapshot_sha256=None,
        unread=unread,
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while block := file.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def load_posterior_draws(
    path: str | Path,
    *,
    expected: object,
    variables: Sequence[str] | None = None,
    groups: Sequence[str] | None = None,
    log_weights: NDArray[np.floating[Any]] | None = None,
) -> PosteriorDraws:
    """Load an op_infer netCDF snapshot for scoring and record its checksum.

    Args:
        path: File written by ``op_infer.adapters.arviz.write_netcdf``.
        expected: The ``op_infer.posterior.Provenance`` the snapshot must have,
            obtained independently of the file. op_infer refuses any other.
        variables: Parameter variables to load; all by default.
        groups: Groups to load; all by default. Leaving out ``sample_stats`` is
            refused when it holds the weights.
        log_weights: As in :func:`posterior_draws`.

    Returns:
        Pooled draws. ``provenance`` holds the checksum of the whole file, and says
        which variables were left unread.

    Raises:
        ImportError: If ``op_infer[arviz]`` is not installed.
        ValueError: If op_infer refuses the snapshot, the weights are invalid or
            the file changes while it is read.
    """
    try:
        from op_infer.adapters.arviz import (  # type: ignore[import-not-found,unused-ignore]
            load_netcdf,
        )
    except ImportError as error:
        msg = "Reading posterior snapshots requires op_infer[arviz]"
        raise ImportError(msg) from error
    file = Path(path)
    checksum = _sha256(file)
    loaded = load_netcdf(file, expected=expected, variables=variables, groups=groups)
    if _sha256(file) != checksum:
        msg = f"{file} changed while it was read"
        raise ValueError(msg)
    adapted = posterior_draws(loaded, log_weights=log_weights)
    return replace(adapted, snapshot_sha256=checksum)
