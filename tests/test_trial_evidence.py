"""Synthetic evidence-pyramid example for trial planning (#250)."""

from __future__ import annotations

import numpy as np
import pytest

from examples import trial_evidence as te
from trade_study import (
    events_required,
    load_result_bundle,
    run_grid,
    unconditional_power,
)


def test_grid_has_unique_designs_and_labels() -> None:
    grid = te.evidence_grid()
    assert len(grid) == 27
    labels = [te.label(config) for config in grid]
    assert len(set(labels)) == len(labels)


def test_costs_follow_the_listed_prices() -> None:
    costs = te.EvidenceCosts()
    assert (
        costs.total({
            "cohort": 0,
            "serology": "confirmed",
            "followup": "none",
            "fevers": 0,
        })
        == 0
    )
    config = {
        "cohort": 500,
        "serology": "confirmed",
        "followup": "active",
        "fevers": 1_000,
    }
    per_site = 40_000 + 500 * (50 + 4 * 15) + 500 * 40 + 30_000 + 1_000 * 35
    assert costs.total(config) == pytest.approx(3 * per_site)


def test_designs_are_nested_under_common_random_numbers() -> None:
    world = te.EvidenceWorld()
    small = {
        "cohort": 500,
        "serology": "confirmed",
        "followup": "active",
        "fevers": 1_000,
    }
    large = {**small, "cohort": 1_500, "fevers": 3_000}
    single = {**small, "serology": "single"}
    for rep in range(5):
        truth_small, a = world.generate(small, rep=rep)
        truth_large, b = world.generate(large, rep=rep)
        _, c = world.generate(single, rep=rep)
        np.testing.assert_array_equal(truth_small.hazard, truth_large.hazard)
        assert np.all(a.conversions <= b.conversions)
        assert np.all(a.symptomatic <= b.symptomatic)
        assert np.all(a.positives <= b.positives)
        np.testing.assert_array_equal(a.symptomatic, c.symptomatic)
        assert np.all(c.conversions >= a.conversions)


def test_estimator_recovers_disease_incidence_with_large_exact_counts() -> None:
    truth = te.Truth(
        hazard=2.0 * np.asarray(te.PRIOR_HAZARD),
        symptomatic=0.2,
        attended=te.ATTENDED_MEAN,
    )
    n, fevers = 10**7, 10**8
    se, sp = te.SEROLOGY["confirmed"]
    risk = 1 - np.exp(-truth.hazard)
    evidence = te.Evidence(
        cohort=n,
        conversions=np.round(n * (se * risk + (1 - sp) * (1 - risk))).astype(np.int64),
        symptomatic=np.round(
            n * risk * truth.symptomatic * te.FOLLOWUP_ASCERTAINMENT
        ).astype(np.int64),
        fevers=fevers,
        positives=np.round(
            fevers
            * (te.PCR[0] * truth.positivity + (1 - te.PCR[1]) * (1 - truth.positivity))
        ).astype(np.int64),
        followup=True,
    )
    estimate = te.estimate_disease(evidence, "confirmed")
    # Both routes are exact here: the hospital route uses the planning
    # attended share, which equals the truth in this test.
    np.testing.assert_allclose(estimate, truth.disease, rtol=0.01)


def test_plan_meets_the_event_target_or_declines() -> None:
    high = np.array([0.01, 0.005, 0.002])
    allocation = te.plan_trial(high)
    assert allocation is not None
    expected = float(np.dot(allocation, te.events_per_participant(high)))
    assert expected >= events_required(te.VE_DISEASE, margin=te.MARGIN) - 1e-9
    assert np.all(allocation <= te.CAPACITY)
    assert te.plan_trial(high / 50) is None


def test_realized_power_matches_unconditional_power() -> None:
    disease = np.array([0.004, 0.002, 0.001])
    allocation = np.array([8_000, 8_000, 3_000])
    mean = float(np.dot(allocation, te.events_per_participant(disease)))
    control = mean / (2 - te.VE_DISEASE)
    expected = unconditional_power(control, te.VE_DISEASE, margin=te.MARGIN)
    assert te.realized_power(allocation, disease) == pytest.approx(expected, abs=1e-9)


def test_scores_are_reproducible_by_replicate() -> None:
    grid = te.evidence_grid()[-3:]
    observables = te.evidence_observables() + te.diagnostic_observables()
    first = run_grid(
        te.EvidenceWorld(), te.EvidenceScorer(), grid, observables, n_reps=4
    )
    second = run_grid(
        te.EvidenceWorld(), te.EvidenceScorer(), grid, observables, n_reps=4
    )
    np.testing.assert_array_equal(first.scores, second.scores)


def test_saved_bundle_shows_evidence_improving_the_decision() -> None:
    summary = load_result_bundle(te.BUNDLE_DIR).results
    names = summary.observable_names
    scores = {
        te.label(config): row
        for config, row in zip(summary.configs, summary.scores, strict=True)
    }
    wrong = names.index("wrong_decision")
    assert scores["none/0"][wrong] > 0.4
    assert scores["1500C+F/3000"][wrong] < scores["none/0"][wrong] - 0.2
    report = te.evidence_report(summary)
    assert report.feasible.sum() < len(summary.configs)


def test_endpoint_rows_rank_the_endpoints() -> None:
    rows = {row["endpoint"]: row for row in te.endpoint_rows()}
    primary = rows["Symptomatic disease (primary)"]["participants"]
    assert rows["Infection, confirmed serology"]["participants"] < primary
    assert rows["Hospital-attended disease"]["participants"] > primary
    single = rows["Infection, single serology"]
    assert (
        single["observed_efficacy"]
        < rows["Infection, confirmed serology"]["observed_efficacy"]
    )


def test_guide_quotes_the_saved_run() -> None:
    summary = load_result_bundle(te.BUNDLE_DIR).results
    rows = {row["design"]: row for row in te.decision_rows(te.evidence_report(summary))}
    assert rows["none/0"]["wrong_decision"] == pytest.approx(0.516)
    assert rows["none/1000"]["wrong_decision"] == pytest.approx(0.268)
    assert rows["none/1000"]["underpowered"] == pytest.approx(0.063)
    assert rows["1500S+F/0"]["wrong_decision"] == pytest.approx(0.156)
    assert rows["1500S+F/0"]["wrong_decision"] == min(
        row["wrong_decision"] for row in rows.values()
    )
    assert rows["1500S+F/0"]["wins"] == "Right decision"
    assert rows["500C+F/1000"]["wrong_decision"] == pytest.approx(0.183)
    assert rows["500C+F/1000"]["underpowered"] == pytest.approx(0.048)
    assert rows["500C+F/1000"]["wins"] == "Protect the trial"
    assert "1500C+F/0" not in rows
    serology_only = [rows[d] for d in ("500S/0", "500C/0", "1500S/0", "1500C/0")]
    assert {round(r["underpowered"], 3) for r in serology_only} <= {
        0.118,
        0.131,
        0.134,
        0.137,
    }
    assert all(
        r["cost_usd"] > rows["none/1000"]["cost_usd"]
        and r["underpowered"] > 1.8 * rows["none/1000"]["underpowered"]
        for r in serology_only
    )
    tight = te.decision_rows(te.evidence_report(summary, budget=450_000))
    winners = {row["design"]: row["wins"] for row in tight if row["wins"]}
    assert winners["500C+F/0"] == "Right decision"
    assert winners["500S/1000"] == "Protect the trial"


def _evidence(**counts: object) -> te.Evidence:
    base: dict[str, object] = {
        "cohort": 500,
        "conversions": np.zeros(3, dtype=np.int64),
        "symptomatic": np.zeros(3, dtype=np.int64),
        "fevers": 1_000,
        "positives": np.zeros(3, dtype=np.int64),
        "followup": True,
    }
    return te.Evidence(**{**base, **counts})  # type: ignore[arg-type]


@pytest.mark.parametrize("serology", ["single", "confirmed"])
def test_hazard_never_falls_with_more_conversions(serology: str) -> None:
    hazards = [
        te._cohort_estimates(  # ruff: ignore[private-member-access]
            _evidence(conversions=np.full(3, k), followup=False), serology
        )[0][0]
        for k in range(60)
    ]
    assert np.all(np.diff(hazards) >= -1e-12)
    assert hazards[-1] > hazards[0]


def test_disease_never_falls_with_more_cases_or_positives() -> None:
    by_cases = [
        te.estimate_disease(_evidence(symptomatic=np.full(3, k)), "confirmed")[0]
        for k in range(10)
    ]
    by_positives = [
        te.estimate_disease(_evidence(positives=np.full(3, k)), "confirmed")[0]
        for k in range(20)
    ]
    for values in (by_cases, by_positives):
        assert np.all(np.diff(values) >= -1e-15)
        assert values[-1] > values[0]


def test_follow_up_with_no_cases_lowers_the_symptomatic_share() -> None:
    with_followup = te._cohort_estimates(  # ruff: ignore[private-member-access]
        _evidence(conversions=np.full(3, 15)), "confirmed"
    )
    without = te._cohort_estimates(  # ruff: ignore[private-member-access]
        _evidence(conversions=np.full(3, 15), followup=False), "confirmed"
    )
    assert with_followup[2] < without[2]
    np.testing.assert_allclose(with_followup[0], without[0])


def test_endpoint_sizes_match_the_guide() -> None:
    rows = {row["endpoint"]: row for row in te.endpoint_rows()}
    expected = {
        "Symptomatic disease (primary)": 14_000,
        "Infection, confirmed serology": 2_800,
        "Infection, single serology": 5_300,
        "Hospital-attended disease": 49_000,
    }
    for name, value in expected.items():
        assert rows[name]["participants"] == pytest.approx(value, rel=0.02)
    assert rows["Infection, single serology"]["observed_efficacy"] == pytest.approx(
        0.28, abs=0.005
    )
