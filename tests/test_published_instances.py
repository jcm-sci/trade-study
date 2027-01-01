"""Published test problems agree with what their sources state (issue #280)."""

from __future__ import annotations

import numpy as np
import pytest

from trade_study import (
    SelectionFixture,
    TwoSourceFixture,
    WeightDomain,
    published_instance,
)


def test_vaccine_instance_has_the_published_pareto_set() -> None:
    """Two strategies are optimal; the noise has the pooled variances."""
    fixture = published_instance("kone-2023-vaccines").fixture
    assert isinstance(fixture, SelectionFixture)
    assert fixture.means.shape == (20, 3)
    # Row sums of the published table guard against typing errors.
    np.testing.assert_allclose(
        -fixture.means.sum(axis=0), [179.56, 129.71, 85.83], atol=1e-9
    )
    assert np.flatnonzero(fixture.truth().pareto).tolist() == [8, 18]
    np.testing.assert_array_equal(fixture.means[18], [-10.35, -7.77, -5.0])
    noise = fixture.sample(20_000, seed=1).scores.reshape(20, -1, 3)
    noise = (noise - fixture.means[:, None]).reshape(-1, 3)
    np.testing.assert_allclose(
        np.cov(noise, rowvar=False), np.diag([0.70, 0.83, 1.54]), atol=0.01
    )


def test_quarter_circle_instance_and_its_documented_discrepancy() -> None:
    """Equal allocation has the utilities that the record states."""
    instance = published_instance("frazier-kazachkov-2011", seed=3)
    weights = instance.weights
    assert weights is not None
    np.testing.assert_allclose(weights.sum(axis=1), 1.0)
    angles = np.arctan2(weights[:, 1], weights[:, 0])
    np.testing.assert_allclose(angles, np.arange(5) * np.pi / 8, atol=1e-15)
    scale = 1 / np.linalg.norm(weights, axis=1)
    utilities = []
    for seed in range(600):
        fixture = published_instance("frazier-kazachkov-2011", seed=seed).fixture
        assert isinstance(fixture, SelectionFixture)
        truth = fixture.means @ weights.T * scale
        scores = fixture.sample(30, seed=seed).scores.reshape(20, 30, 2)
        row = [-truth.min(axis=0).mean()]
        for n in (5, 30):
            choice = (scores[:, :n].mean(axis=1) @ weights.T).argmin(axis=0)
            row.append(-truth[choice, range(5)].mean())
        utilities.append(row)
    np.testing.assert_allclose(
        np.mean(utilities, axis=0), [1.87, 1.70, 1.84], atol=0.05
    )
    assert "Not reproduced" in instance.comparison


@pytest.mark.parametrize(
    ("number", "best", "cheap_best"), [(1, 4, 4), (2, 3, 0), (3, 3, 3)]
)
def test_fidelity_instances_have_the_published_best(
    number: int, best: int, cheap_best: int
) -> None:
    """All weight on the first objective gives the published problem."""
    fixture = published_instance(f"wang-you-2026-{number}").fixture
    assert isinstance(fixture, TwoSourceFixture)
    assert fixture.reference.means[:, 0].argmin() == best
    assert fixture.cheap.means[:, 0].argmin() == cheap_best
    np.testing.assert_array_equal(
        fixture.cheap.means[:, 1], fixture.cheap.means[::-1, 0]
    )
    # The published bound on the absolute bias of the cheap source.
    bound = {1: 0.1, 2: 0.55, 3: 0.1}[number]
    assert np.abs(fixture.bias).max() <= bound + 1e-12
    assert fixture.costs == {"cheap": 0.1 if number == 2 else 0.5, "reference": 5.0}
    np.testing.assert_array_equal(fixture.cheap.covariance, np.eye(2))
    near = WeightDomain(np.array([[-1.0, 0.0]]), np.array([-0.95]))
    truth = fixture.truth(domain=near)
    assert truth.adequate_probability == pytest.approx(float(best == cheap_best))


def test_records_and_names() -> None:
    """Every record is complete, and unknown names are refused."""
    for name in ("kone-2023-vaccines", "frazier-kazachkov-2011", "wang-you-2026-2"):
        instance = published_instance(name)
        assert instance.name == name
        assert instance.source
        assert instance.reconstruction
        assert instance.comparison
    with pytest.raises(ValueError, match="kone-2023-vaccines"):
        published_instance("inventory")
