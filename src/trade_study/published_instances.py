"""Selection problems with the settings of published studies.

Each instance names its source, the choices made to rebuild it, and how it compares
with what the source reports. Published objectives are maximized; fixtures minimize,
so their means are the negatives of the published ones.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .benchmarks import (
    SelectionFixture,
    TwoSourceFixture,
    _read_only,
    add_cheap_source,
    gaussian_selection,
)
from .protocols import Direction, Observable

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray

# Kone, Kaufmann and Richert (2023), Table 4: mean log responses of three markers.
_VACCINE_MEANS = (
    (9.50, 6.86, 4.56),
    (9.29, 6.64, 4.04),
    (9.05, 6.41, 3.56),
    (10.21, 7.49, 4.43),
    (10.05, 7.20, 4.36),
    (8.34, 5.67, 3.51),
    (8.22, 5.46, 3.64),
    (9.75, 7.27, 4.71),
    (10.43, 7.61, 4.72),
    (8.94, 6.19, 3.84),
    (7.81, 5.26, 3.97),
    (8.85, 6.59, 4.73),
    (8.44, 6.15, 4.59),
    (9.93, 7.39, 4.75),
    (8.71, 7.20, 4.91),
    (7.51, 5.31, 3.96),
    (7.27, 4.99, 4.02),
    (8.62, 6.33, 4.66),
    (10.35, 7.77, 5.00),
    (8.29, 5.92, 3.87),
)
# Table 5: pooled variances.
_VACCINE_VARIANCES = (0.70, 0.83, 1.54)

# Wang and You (2026), section 4.2: cheap means, reference means, costs and
# the bound on the bias.
_FIDELITY = {
    1: ((0.4, 0.4, 0.4, 0.4, 0.5), (0.5, 0.5, 0.5, 0.5, 0.6), (0.5, 5.0), 0.1),
    2: ((0.9, 0.4, 0.4, 0.3), (0.5, 0.6, 0.7, 0.85), (0.1, 5.0), 0.55),
    3: ((0.15, 0.25, 0.55, 0.85), (0.1, 0.2, 0.6, 0.8), (0.5, 5.0), 0.1),
}


@dataclass(frozen=True)
class PublishedInstance:
    """A test problem rebuilt from a publication.

    Attributes:
        name: Name accepted by :func:`published_instance`.
        fixture: The problem, with one or two sources of scores.
        source: Publication, with the section or table of the settings.
        reconstruction: Choices that the publication does not make, and changes.
        comparison: What the publication reports about the problem, and whether the
            fixture agrees.
        weights: Objective weights that the publication uses, one row each, scaled to
            sum to one; None if it uses none. They have equal probability.
    """

    name: str
    fixture: SelectionFixture | TwoSourceFixture
    source: str
    reconstruction: tuple[str, ...]
    comparison: str
    weights: NDArray[np.float64] | None = None


_NEGATED = "Means are the negatives of the published ones, because fixtures minimize."


def _known(name: str, means: ArrayLike, variances: ArrayLike) -> SelectionFixture:
    """Build a fixture with independent noise from published maximized means.

    Returns:
        Fixture with negated means.
    """
    values = -np.asarray(means, dtype=float)
    return SelectionFixture(
        name=name,
        observables=tuple(
            Observable(f"objective_{j}", Direction.MINIMIZE)
            for j in range(values.shape[1])
        ),
        means=_read_only(values),
        covariance=_read_only(np.diag(np.asarray(variances, dtype=float))),
        alternative_correlation=0.0,
        specification={"published_instance": name},
    )


def _vaccines() -> PublishedInstance:
    name = "kone-2023-vaccines"
    return PublishedInstance(
        name=name,
        fixture=_known(name, _VACCINE_MEANS, _VACCINE_VARIANCES),
        source=(
            "Kone, Kaufmann and Richert, Adaptive Algorithms for Relaxed Pareto Set "
            "Identification, NeurIPS 2023 (arXiv 2307.00424), Tables 4 and 5: 20 "
            "booster strategies and three immune responses on the log scale, from the "
            "COV-BOOST trial"
        ),
        reconstruction=(_NEGATED,),
        comparison=(
            "The source reports two Pareto-optimal strategies, the m1273 booster after "
            "either pair of first doses. The fixture has the same ones, 8 and 18."
        ),
    )


def _quarter_circle(seed: int) -> PublishedInstance:
    angles = np.pi / 8 * np.arange(5)
    directions = np.column_stack([np.cos(angles), np.sin(angles)])
    directions[-1, 0] = 0.0
    return PublishedInstance(
        name="frazier-kazachkov-2011",
        fixture=gaussian_selection(
            20, 2, seed=seed, noise_sd=1.0, alternative_correlation=0.0
        ),
        source=(
            "Frazier and Kazachkov, Guessing Preferences: A New Approach to "
            "Multi-Attribute Ranking and Selection, Winter Simulation Conference 2011, "
            "section 4, Figure 1: 20 alternatives with standard normal means of two "
            "attributes, noise variance 1, and five preference vectors"
        ),
        reconstruction=(
            (
                "The means are drawn anew for each seed, as in each published "
                "replication. Scores are losses, which changes nothing because the "
                "means are symmetric about zero."
            ),
            (
                "The preference vectors have unit length on the quarter circle. Here "
                "they are scaled to sum to one, which changes no choice. Multiply the "
                "weighted loss by -1 / norm(weights) to get the published utility."
            ),
        ),
        comparison=(
            "Not reproduced. With equal allocation, the published utility rises from "
            "about 0.59 after 100 samples to 0.77 after 600. The stated settings give "
            "1.70 and 1.84, and 1.87 with known means. Both published figures agree "
            "with means of variance 1/5 instead of 1, for which equal allocation gives "
            "0.59 and 0.77. The source does not say this, and this record follows its "
            "text. Use the problem to compare methods with each other, not with the "
            "published curve."
        ),
        weights=_read_only(directions / directions.sum(axis=1, keepdims=True)),
    )


def _two_fidelities(number: int) -> PublishedInstance:
    *values, bound = _FIDELITY[number]
    cheap, reference, costs = (np.array(x) for x in values)
    name = f"wang-you-2026-{number}"
    means = np.column_stack([reference, reference[::-1]])
    fixture = add_cheap_source(
        _known(name, means, (1.0, 1.0)),
        bias=-(np.column_stack([cheap, cheap[::-1]]) - means),
        source_correlation=0.0,
        costs=(float(costs[0]), float(costs[1])),
    )
    role = {
        1: "the best allocation samples both sources",
        2: "the cheap source is misleading, and the best allocation ignores it",
        3: "the best allocation samples only the cheap source",
    }[number]
    agrees = (
        "prefers another alternative than" if number == 2 else "has the same best as"
    )
    return PublishedInstance(
        name=name,
        fixture=fixture,
        source=(
            "Wang and You, Ranking-and-Selection with Multiple Correct Answers and "
            f"Non-Answerable Estimates, 2026 (arXiv 2606.21889), section 4.2, instance "
            f"{number}: two fidelities, noise variance 1; {role}"
        ),
        reconstruction=(
            _NEGATED,
            (
                "The published problem has one objective. The second one has the same "
                "means in reverse order of the alternatives, in both sources. With all "
                "weight on the first objective, this is the published problem."
            ),
            (
                "The noise of the second objective has variance 1 and is independent "
                "of the first."
            ),
            (
                "The noise of both sources is independent, as in the model of the "
                "publication, which samples one of them at a time."
            ),
            f"The publication states a bound of {bound} on the absolute bias.",
        ),
        comparison=(
            f"With all weight on the first objective, the cheap source {agrees} the "
            "reference, as published. Published stopping costs are not checked."
        ),
    )


_NAMES = (
    "kone-2023-vaccines",
    "frazier-kazachkov-2011",
    "wang-you-2026-1",
    "wang-you-2026-2",
    "wang-you-2026-3",
)


def published_instance(name: str, *, seed: int = 0) -> PublishedInstance:
    """Rebuild a test problem from a publication.

    Args:
        name: One of ``"kone-2023-vaccines"`` (20 alternatives, three objectives),
            ``"frazier-kazachkov-2011"`` (20 random alternatives, two objectives, five
            weight vectors), and ``"wang-you-2026-1"`` to ``"wang-you-2026-3"`` (two
            sources of scores, extended to two objectives).
        seed: Seed of the means of ``"frazier-kazachkov-2011"``; other instances have
            fixed means.

    Returns:
        The problem with its source, reconstruction choices and comparison with the
        published results.

    Raises:
        ValueError: If the name is unknown.

    Examples:
        >>> instance = published_instance("kone-2023-vaccines")
        >>> np.flatnonzero(instance.fixture.truth().pareto).tolist()
        [8, 18]
    """
    if name not in _NAMES:
        msg = f"Unknown instance {name!r}; choose from {', '.join(_NAMES)}"
        raise ValueError(msg)
    if name == "kone-2023-vaccines":
        return _vaccines()
    if name == "frazier-kazachkov-2011":
        return _quarter_circle(seed)
    return _two_fidelities(int(name[-1]))
