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
    # Column sums of the published table guard against typing errors.
    np.testing.assert_allclose(
        -fixture.means.sum(axis=0), [179.56, 129.71, 85.83], atol=1e-9
    )
    assert np.flatnonzero(fixture.truth().pareto).tolist() == [8, 18]
    for row, values in (
        (8, [10.43, 7.61, 4.72]),
        (9, [8.94, 6.19, 3.84]),
        (10, [7.81, 5.26, 3.97]),
        (18, [10.35, 7.77, 5.0]),
    ):
        np.testing.assert_array_equal(-fixture.means[row], values)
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
    # The second case has the ratio of variances that agrees with the published figure.
    for noise_sd, expected in (
        (1.0, [1.87, 1.70, 1.84]),
        (np.sqrt(5), [0.835, 0.59, 0.77]),
    ):
        utilities = []
        for seed in range(600):
            fixture = published_instance("frazier-kazachkov-2011", seed=seed).fixture
            assert isinstance(fixture, SelectionFixture)
            truth = fixture.means @ weights.T * scale / noise_sd
            scores = fixture.sample(30, seed=seed).scores.reshape(20, 30, 2)
            scores = fixture.means[:, None] + noise_sd * (
                scores - fixture.means[:, None]
            )
            row = [-truth.min(axis=0).mean()]
            for n in (5, 30):
                choice = (scores[:, :n].mean(axis=1) @ weights.T).argmin(axis=0)
                row.append(-truth[choice, range(5)].mean())
            utilities.append(row)
        np.testing.assert_allclose(np.mean(utilities, axis=0), expected, atol=0.05)
    assert "Not reproduced" in instance.comparison


@pytest.mark.parametrize(
    ("number", "cheap", "reference", "bound"),
    [
        (1, [0.4, 0.4, 0.4, 0.4, 0.5], [0.5, 0.5, 0.5, 0.5, 0.6], 0.1),
        (2, [0.9, 0.4, 0.4, 0.3], [0.5, 0.6, 0.7, 0.85], 0.55),
        (3, [0.15, 0.25, 0.55, 0.85], [0.1, 0.2, 0.6, 0.8], 0.1),
    ],
)
def test_fidelity_instances_have_the_published_values(
    number: int, cheap: list[float], reference: list[float], bound: float
) -> None:
    """All weight on the first objective gives the published problem."""
    instance = published_instance(f"wang-you-2026-{number}")
    fixture = instance.fixture
    assert isinstance(fixture, TwoSourceFixture)
    for source, values in ((fixture.cheap, cheap), (fixture.reference, reference)):
        expected = -np.column_stack([values, values[::-1]])
        np.testing.assert_allclose(source.means, expected, atol=1e-15)
        np.testing.assert_array_equal(source.covariance, np.eye(2))
    assert np.abs(fixture.bias).max() <= bound + 1e-12
    assert any(f"bound of {bound} " in note for note in instance.reconstruction)
    assert fixture.source_correlation == pytest.approx(0.0)
    assert fixture.costs == {"cheap": 0.1 if number == 2 else 0.5, "reference": 5.0}
    same = np.argmax(cheap) == np.argmax(reference)
    assert same == (number != 2)
    near = WeightDomain(np.array([[-1.0, 0.0]]), np.array([-0.95]))
    truth = fixture.truth(domain=near)
    assert truth.adequate_probability == pytest.approx(float(same))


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
