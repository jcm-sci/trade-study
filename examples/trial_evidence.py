"""Which evidence to buy before an efficacy trial: a synthetic surveillance pyramid.

A hypothetical vaccine targets a rare infection at three candidate sites. A
trial with symptomatic disease as its primary endpoint is feasible only if the
sites together can produce enough confirmed cases within their enrolment
capacity. Planners know the infection hazard at each site only roughly, and the
share of infections that cause symptoms, and the share of symptomatic people
who attend a facility, are uncertain.

Evidence streams each observe one layer of the surveillance pyramid:

* a **seroconversion cohort** followed for a year measures infection, read
  with single or confirmed serological calls;
* optional **active fever follow-up** of the same cohort (visits or
  wearables with RT-PCR) measures symptomatic disease;
* **hospital fever surveillance** tests febrile presenters and measures
  hospital-attended disease.

Each stream has its own blind spot: serology alone says nothing about the
symptomatic share, which sizes the primary endpoint, and the hospital stream
depends on care-seeking. The study
compares evidence designs by their cost, the chance of a wrong go/no-go
decision, and the chance of launching an underpowered trial. All populations,
rates, accuracies, capacities and prices are invented.

Run (regenerates the committed bundle and documentation figures):
    uv run --extra notebook python -m examples.trial_evidence --overwrite
"""

from __future__ import annotations

import argparse
import hashlib
import math
import shutil
from dataclasses import dataclass, field
from functools import cache
from operator import itemgetter
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
from scipy import stats

from trade_study import (
    Constraint,
    Direction,
    Observable,
    PreferencePolicy,
    critical_count,
    efficacy_share,
    events_required,
    observed_efficacy,
    person_time_for_events,
    preference_sweep,
    repeated_test_accuracy,
    replicates_for_half_width,
    run_grid,
    save_result_bundle,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from matplotlib.figure import Figure
    from numpy.typing import NDArray

    from trade_study import PreferenceSweep, ResultsTable

BUNDLE_DIR = Path(__file__).resolve().parent / "data" / "trial_evidence"
SEED = 2031
SITES = ("A", "B", "C")
# Planners' median annual infection hazard by site; truth varies around it.
PRIOR_HAZARD = (0.03, 0.015, 0.006)
HAZARD_LOG_SD = 0.6
# Beta parameters of the symptomatic share of infections and the share of
# symptomatic illness attending hospital (means 0.15 and 0.3), common to all
# sites.
SYMPTOMATIC_BETA = (6.0, 34.0)
ATTENDED_BETA = (6.0, 14.0)
# Febrile hospital presentations from other causes per person-year in a
# catchment.
BACKGROUND_FEVERS = 0.2
# Trial plan: symptomatic primary endpoint, 1:1, fixed two-year follow-up.
VE_DISEASE = 0.7
MARGIN = 0.3
TRIAL_YEARS = 2.0
TRIAL_ASCERTAINMENT = 0.95
CAPACITY = 8_000
UNDERPOWERED = 0.8
# Serology per year: two visits; a single call is positive at either visit
# (specificity 0.99 each); a confirmed call needs two independent positives.
SEROLOGY = {
    "single": (0.9, 0.99**2),
    "confirmed": repeated_test_accuracy(0.9, 0.99, tests=2, rule="all"),
}
PCR = (0.9, 0.999)
# Active follow-up confirms this share of symptomatic infections in the cohort.
FOLLOWUP_ASCERTAINMENT = 0.85
MAX_COHORT = 2_000
MAX_FEVERS = 3_000
REPS = 1_000
BUDGET = 700_000.0
# Never launching avoids every underpowered trial, so the trial-protecting
# priority also weights wrong decisions.
PRIORITIES = {
    "Lowest cost": {"cost_usd": 0.8, "wrong_decision": 0.1, "underpowered": 0.1},
    "Right decision": {"cost_usd": 0.1, "wrong_decision": 0.8, "underpowered": 0.1},
    "Protect the trial": {"cost_usd": 0.1, "wrong_decision": 0.4, "underpowered": 0.5},
}
REFERENCE_BOUNDS = {
    "cost_usd": (0.0, 1_200_000.0),
    "wrong_decision": (0.0, 0.5),
    "underpowered": (0.0, 0.3),
}
EQUIVALENCE = {"cost_usd": 25_000.0, "wrong_decision": 0.02, "underpowered": 0.02}
DESIGN_KEYS = ("cohort", "serology", "followup", "fevers")


def _beta_mean_log_var(a: float, b: float) -> tuple[float, float]:
    mean = a / (a + b)
    variance = a * b / ((a + b) ** 2 * (a + b + 1))
    return mean, variance / mean**2


SYMPTOMATIC_MEAN, SYMPTOMATIC_LOG_VAR = _beta_mean_log_var(*SYMPTOMATIC_BETA)
ATTENDED_MEAN, ATTENDED_LOG_VAR = _beta_mean_log_var(*ATTENDED_BETA)


@dataclass(frozen=True)
class EvidenceCosts:
    """Illustrative evidence costs in USD.

    Attributes:
        cohort_site: Fixed cost per site running a cohort.
        cohort_person: Follow-up cost per cohort participant-year.
        serology_test: Cost of one serological assay.
        facility_site: Fixed cost per site running fever surveillance.
        fever_test: Cost of testing one febrile presenter.
        followup_person: Active fever follow-up per cohort participant-year.
    """

    cohort_site: float = 40_000.0
    cohort_person: float = 50.0
    serology_test: float = 15.0
    facility_site: float = 30_000.0
    fever_test: float = 35.0
    followup_person: float = 40.0

    def total(self, config: dict[str, Any]) -> float:
        """Return the financial cost of an evidence design across all sites.

        Args:
            config: Cohort size, serology rule, follow-up and fevers per site.

        Returns:
            Total cost in USD.
        """
        cohort, fevers = int(config["cohort"]), int(config["fevers"])
        assays = 4 if config["serology"] == "confirmed" else 2
        per_site = 0.0
        if cohort:
            per_site += self.cohort_site + cohort * (
                self.cohort_person + assays * self.serology_test
            )
            if config["followup"] == "active":
                per_site += cohort * self.followup_person
        if fevers:
            per_site += self.facility_site + fevers * self.fever_test
        return len(SITES) * per_site


@dataclass(frozen=True)
class Truth:
    """One replicate's true site hazards and shared pyramid ratios.

    Attributes:
        hazard: Annual infection hazard by site.
        symptomatic: Share of infections that are symptomatic.
        attended: Share of symptomatic illness that attends hospital.
    """

    hazard: NDArray[np.float64]
    symptomatic: float
    attended: float

    @property
    def disease(self) -> NDArray[np.float64]:
        """Annual symptomatic incidence by site."""
        return self.symptomatic * self.hazard

    @property
    def positivity(self) -> NDArray[np.float64]:
        """Share of febrile presenters with the target infection, by site."""
        attended = self.attended * self.disease
        return attended / (attended + BACKGROUND_FEVERS)


@dataclass(frozen=True)
class Evidence:
    """Counts observed by each stream at each site.

    Attributes:
        cohort: Cohort participants followed per site.
        conversions: Positive serological calls per site.
        symptomatic: Confirmed symptomatic cases found by active follow-up
            per site (zero without follow-up).
        fevers: Febrile presenters tested per site.
        positives: Positive tests per site.
        followup: Whether the cohort had active fever follow-up.
    """

    cohort: int
    conversions: NDArray[np.int64]
    symptomatic: NDArray[np.int64]
    fevers: int
    positives: NDArray[np.int64]
    followup: bool = False


@dataclass(frozen=True)
class EvidenceWorld:
    """Draw a shared truth per replicate and observe it with each design.

    Random streams depend only on the seed and replicate. Each replicate
    draws uniforms for the largest cohort and fever sample, and smaller
    designs use their leading entries, so designs are nested and compared
    under common random numbers. Serology rules share the same draws.

    Attributes:
        seed: Base seed.
    """

    seed: int = SEED

    def truth(self, rep: int) -> tuple[Truth, dict[str, NDArray[np.float64]]]:
        """Draw the replicate's truth and its observation uniforms.

        Args:
            rep: Nonnegative replicate id.

        Returns:
            Truth and the uniforms used by every design.
        """
        rng = np.random.default_rng([self.seed, rep])
        hazard = np.asarray(PRIOR_HAZARD) * np.exp(
            HAZARD_LOG_SD * rng.standard_normal(len(SITES))
        )
        truth = Truth(
            hazard=hazard,
            symptomatic=float(rng.beta(*SYMPTOMATIC_BETA)),
            attended=float(rng.beta(*ATTENDED_BETA)),
        )
        draws = {
            name: rng.random((len(SITES), size))
            for name, size in (
                ("infection", MAX_COHORT),
                ("call", MAX_COHORT),
                ("symptom", MAX_COHORT),
                ("cause", MAX_FEVERS),
                ("test", MAX_FEVERS),
            )
        }
        return truth, draws

    def generate(
        self, config: dict[str, Any], *, rep: int = 0
    ) -> tuple[Truth, Evidence]:
        """Observe the replicate's truth with one evidence design.

        Args:
            config: Cohort size, serology rule, follow-up and fevers per site.
            rep: Nonnegative replicate id.

        Returns:
            The truth and the observed stream counts.

        Raises:
            ValueError: If a stream size exceeds its maximum.
        """
        cohort, fevers = int(config["cohort"]), int(config["fevers"])
        if not (0 <= cohort <= MAX_COHORT and 0 <= fevers <= MAX_FEVERS):
            msg = "Stream sizes exceed the example's maxima"
            raise ValueError(msg)
        truth, draws = self.truth(rep)
        se, sp = SEROLOGY[str(config["serology"])]
        risk = 1.0 - np.exp(-truth.hazard)[:, None]
        infected = draws["infection"][:, :cohort] < risk
        called = np.where(
            infected, draws["call"][:, :cohort] < se, draws["call"][:, :cohort] < 1 - sp
        )
        found = (
            infected
            & (
                draws["symptom"][:, :cohort]
                < truth.symptomatic * FOLLOWUP_ASCERTAINMENT
            )
            if config["followup"] == "active"
            else np.zeros_like(infected)
        )
        target = draws["cause"][:, :fevers] < truth.positivity[:, None]
        positive = np.where(
            target,
            draws["test"][:, :fevers] < PCR[0],
            draws["test"][:, :fevers] < 1 - PCR[1],
        )
        evidence = Evidence(
            cohort=cohort,
            conversions=called.sum(axis=1).astype(np.int64),
            symptomatic=found.sum(axis=1).astype(np.int64),
            fevers=fevers,
            positives=positive.sum(axis=1).astype(np.int64),
            followup=cohort > 0 and config["followup"] == "active",
        )
        return truth, evidence


def _corrected_log(
    k: NDArray[np.int64], n: int, se: float, sp: float, expected: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Log Rogan-Gladen proportion and a count-independent log variance.

    The corrected proportion is floored at half a true event, so a site with
    no excess positives contributes an estimate near zero rather than minus
    infinity. The variance is evaluated at the planners' expected
    proportion, not at the observed one: the weight given to the data then
    does not depend on the count, and the estimate cannot fall when more
    positives are observed.

    Returns:
        Log proportion and its variance by site.
    """
    scale = se + sp - 1.0
    corrected = np.maximum((k / n - (1.0 - sp)) / scale, 0.5 / n)
    apparent = se * expected + (1.0 - sp) * (1.0 - expected)
    variance = apparent * (1.0 - apparent) / n / scale**2
    return np.log(corrected), variance / expected**2


def _pool(
    log_a: NDArray[np.float64],
    var_a: NDArray[np.float64],
    log_b: NDArray[np.float64],
    var_b: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Precision-weighted average of two log-scale estimates.

    Returns:
        Pooled log estimate and its variance.
    """
    precision = 1.0 / var_a + 1.0 / var_b
    return (log_a / var_a + log_b / var_b) / precision, 1.0 / precision


def _cohort_estimates(
    evidence: Evidence, serology: str
) -> tuple[NDArray[np.float64], NDArray[np.float64], float, float]:
    """Log infection hazard by site and log symptomatic share, with variances.

    With active follow-up the symptomatic share is always updated, including
    when no cases are found: the count gets a continuity correction of one
    half and the precision of its expected value under the planning share.

    Returns:
        Log hazard, its variance, log symptomatic share and its variance.
    """
    prior = np.asarray(PRIOR_HAZARD)
    log_hazard = np.log(prior)
    var_hazard = np.full(len(SITES), HAZARD_LOG_SD**2)
    log_share, var_share = float(np.log(SYMPTOMATIC_MEAN)), SYMPTOMATIC_LOG_VAR
    if not evidence.cohort:
        return log_hazard, var_hazard, log_share, var_share
    se, sp = SEROLOGY[serology]
    log_risk, var_risk = _corrected_log(
        evidence.conversions, evidence.cohort, se, sp, -np.expm1(-prior)
    )
    # One-year risk to hazard; for small risks the log variance carries over.
    log_data = np.log(-np.log1p(-np.exp(log_risk)))
    log_hazard, var_hazard = _pool(log_hazard, var_hazard, log_data, var_risk)
    if evidence.followup:
        infections = evidence.cohort * float((-np.expm1(-np.exp(log_hazard))).sum())
        cases = float(evidence.symptomatic.sum()) + 0.5
        log_found = float(np.log(cases / (FOLLOWUP_ASCERTAINMENT * infections)))
        expected = FOLLOWUP_ASCERTAINMENT * SYMPTOMATIC_MEAN * infections
        precision = 1.0 / var_share + expected
        log_share = (log_share / var_share + expected * log_found) / precision
        var_share = 1.0 / precision
    return log_hazard, var_hazard, log_share, var_share


def _planning_positivity() -> NDArray[np.float64]:
    """Hospital positivity at the planners' median hazards and mean shares.

    Returns:
        Expected positivity by site.
    """
    return Truth(
        hazard=np.asarray(PRIOR_HAZARD),
        symptomatic=SYMPTOMATIC_MEAN,
        attended=ATTENDED_MEAN,
    ).positivity


def _hospital_estimate(
    evidence: Evidence,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Log symptomatic incidence by site from hospital positivity, with variance.

    Returns:
        Log incidence and its variance.
    """
    log_pos, var_pos = _corrected_log(
        evidence.positives, evidence.fevers, *PCR, _planning_positivity()
    )
    positivity = np.exp(log_pos)
    log_attended = np.log(positivity * BACKGROUND_FEVERS / (1 - positivity))
    return log_attended - np.log(ATTENDED_MEAN), ATTENDED_LOG_VAR + var_pos


def estimate_disease(evidence: Evidence, serology: str) -> NDArray[np.float64]:
    """Estimate annual symptomatic incidence by site from the evidence.

    Each quantity combines the planning prior with the data on the log scale
    by precision weighting:

    * the infection hazard, from the prior median and the cohort's corrected
      seroconversions;
    * the symptomatic share, from its prior and, with active follow-up, the
      confirmed symptomatic cases pooled across sites relative to the
      estimated infections;
    * their product gives one disease estimate; hospital positivity,
      converted with the known background fever rate and the planning
      attended share, gives another, with an independent blind spot
      (care-seeking), and the two are combined.

    Assay accuracy is assumed known and corrected for; single calls remain
    noisy. This is a planning estimator, not a joint posterior.

    Args:
        evidence: Observed stream counts.
        serology: Serology rule used by the cohort.

    Returns:
        Estimated symptomatic incidence per person-year by site.
    """
    log_hazard, var_hazard, log_share, var_share = _cohort_estimates(evidence, serology)
    log_disease = log_share + log_hazard
    var_disease = var_share + var_hazard
    if evidence.fevers:
        log_hospital, var_hospital = _hospital_estimate(evidence)
        log_disease, _ = _pool(log_disease, var_disease, log_hospital, var_hospital)
    return np.exp(log_disease)


@cache
def event_target(efficacy: float, margin: float) -> int | None:
    """Exact event target for 90% power, cached; ``None`` above 1,500 events.

    Args:
        efficacy: Efficacy the analysis will observe.
        margin: Null efficacy margin.

    Returns:
        Events required, or ``None`` when more than 1,500 are needed.
    """
    try:
        return events_required(efficacy, margin=margin, max_events=1_500)
    except ValueError:
        return None


def events_per_participant(disease: NDArray[np.float64]) -> NDArray[np.float64]:
    """Expected ascertained cases per enrolled participant (both arms, 1:1).

    Args:
        disease: Symptomatic incidence per person-year by site.

    Returns:
        Expected cases per participant over the trial's follow-up.
    """
    arm_mean = (2.0 - VE_DISEASE) / 2.0
    return TRIAL_YEARS * TRIAL_ASCERTAINMENT * arm_mean * disease


def plan_trial(disease: NDArray[np.float64]) -> NDArray[np.int64] | None:
    """Allocate enrolment to sites in order of incidence until the event target.

    Args:
        disease: Symptomatic incidence by site used for planning.

    Returns:
        Participants per site, or ``None`` if total capacity cannot reach the
        event target (a no-go decision).
    """
    target = float(event_target(VE_DISEASE, MARGIN) or 0)
    yields = events_per_participant(disease)
    allocation = np.zeros(len(SITES), dtype=np.int64)
    expected = 0.0
    for site in np.argsort(-yields):
        needed = math.ceil((target - expected) / yields[site])
        take = min(CAPACITY, needed)
        allocation[site] = take
        expected += take * yields[site]
        if expected >= target - 1e-9:
            return allocation
    return None


@cache
def _critical_counts(limit: int = 1_000) -> NDArray[np.int64]:
    """Critical treatment-arm counts for every event total below ``limit``.

    Returns:
        Array indexed by total events.
    """
    return np.array([critical_count(d, margin=MARGIN) for d in range(limit)])


def realized_power(
    allocation: NDArray[np.int64], disease: NDArray[np.float64]
) -> float:
    """Power of the fixed-duration trial at the true incidence.

    The total case count is Poisson; the analysis is the exact conditional
    binomial rule of :func:`trade_study.events_required`, evaluated through
    :func:`trade_study.critical_count`. Beyond 700 expected cases power is 1
    to many decimal places and is returned as 1.

    Args:
        allocation: Participants per site.
        disease: True symptomatic incidence by site.

    Returns:
        Probability that the trial meets its success criterion.
    """
    mean = float(np.dot(allocation, events_per_participant(disease)))
    if mean > 700:
        return 1.0
    critical = _critical_counts()
    totals = np.arange(min(len(critical), int(stats.poisson.ppf(1 - 1e-12, mean)) + 2))
    theta = efficacy_share(VE_DISEASE)
    conditional = np.where(
        critical[totals] >= 0, stats.binom.cdf(critical[totals], totals, theta), 0.0
    )
    return float(np.dot(stats.poisson.pmf(totals, mean), conditional))


@dataclass(frozen=True)
class EvidenceScorer:
    """Score the decision an evidence design leads to.

    Attributes:
        costs: Illustrative evidence costs.
    """

    costs: EvidenceCosts = field(default_factory=EvidenceCosts)

    def score(
        self, truth: Truth, observations: Evidence, config: dict[str, Any]
    ) -> dict[str, float]:
        """Compare the planned decision with the decision under the truth.

        Args:
            truth: True hazards and pyramid ratios.
            observations: Observed stream counts.
            config: Evidence design.

        Returns:
            Cost, a 0/1 wrong go/no-go decision, a 0/1 underpowered launch
            (go with realized power below UNDERPOWERED) and a 0/1 launch.
        """
        estimate = estimate_disease(observations, str(config["serology"]))
        planned = plan_trial(estimate)
        feasible = plan_trial(truth.disease) is not None
        underpowered = (
            planned is not None
            and realized_power(planned, truth.disease) < UNDERPOWERED
        )
        return {
            "cost_usd": self.costs.total(config),
            "wrong_decision": float((planned is not None) != feasible),
            "underpowered": float(underpowered),
            "launched": float(planned is not None),
        }


def evidence_grid() -> list[dict[str, Any]]:
    """Return the 27 evidence designs; cohort options are moot without a cohort.

    Returns:
        Configurations with cohort size per site, serology rule, active
        follow-up and fevers tested per site.
    """
    cohorts: list[tuple[int, str, str]] = [(0, "confirmed", "none")]
    cohorts += [
        (size, rule, followup)
        for size in (500, 1_500)
        for rule in ("single", "confirmed")
        for followup in ("none", "active")
    ]
    return [
        {"cohort": size, "serology": rule, "followup": followup, "fevers": fevers}
        for size, rule, followup in cohorts
        for fevers in (0, 1_000, 3_000)
    ]


def evidence_observables() -> list[Observable]:
    """Return the three objectives, all minimized.

    Returns:
        Cost, wrong-decision and underpowered-launch observables.
    """
    return [Observable(name, Direction.MINIMIZE) for name in REFERENCE_BOUNDS]


def diagnostic_observables() -> list[Observable]:
    """Return reported diagnostics that do not enter the priorities.

    Returns:
        The 0/1 launch indicator.
    """
    return [Observable("launched", Direction.MAXIMIZE)]


def preference_policy() -> PreferencePolicy:
    """Return three hypothetical priorities with fixed reference anchors.

    Returns:
        Policy over cost, wrong decisions and underpowered launches.
    """
    return PreferencePolicy(
        weights=list(PRIORITIES.values()),
        normalization="reference",
        reference_bounds=dict(REFERENCE_BOUNDS),
        equivalence=dict(EQUIVALENCE),
    )


def run_evidence(n_reps: int = REPS) -> ResultsTable:
    """Run every evidence design and summarize each.

    Args:
        n_reps: Replicates per design, fixed in advance.

    Returns:
        One row per design with mean scores and fixed-sample Wilson intervals
        for the two decision indicators.

    Raises:
        ValueError: If n_reps is below the planned indicator precision.
    """
    if n_reps < replicates_for_half_width(0.035):
        msg = "n_reps is below the planned indicator precision"
        raise ValueError(msg)
    raw = run_grid(
        EvidenceWorld(),
        EvidenceScorer(),
        evidence_grid(),
        evidence_observables() + diagnostic_observables(),
        n_reps=n_reps,
    )
    return raw.aggregate_replicates(
        proportion_observables=["wrong_decision", "underpowered", "launched"]
    )


def bundle_provenance(n_reps: int) -> dict[str, object]:
    """Describe the model, seed, designs and decision rule of the bundle.

    Args:
        n_reps: Replicates per design.

    Returns:
        Primitive JSON provenance for save_result_bundle.
    """
    here = Path(__file__).resolve()
    return {
        "model": "examples/trial_evidence.py EvidenceWorld and EvidenceScorer",
        "source_sha256": hashlib.sha256(here.read_bytes()).hexdigest(),
        "seed": SEED,
        "random_streams": "seed and replicate; nested designs share uniforms",
        "sites": list(SITES),
        "prior_hazard": list(PRIOR_HAZARD),
        "hazard_log_sd": HAZARD_LOG_SD,
        "symptomatic_beta": list(SYMPTOMATIC_BETA),
        "attended_beta": list(ATTENDED_BETA),
        "background_fevers": BACKGROUND_FEVERS,
        "serology": {k: list(v) for k, v in SEROLOGY.items()},
        "pcr": list(PCR),
        "followup_ascertainment": FOLLOWUP_ASCERTAINMENT,
        "trial": {
            "ve_disease": VE_DISEASE,
            "margin": MARGIN,
            "years": TRIAL_YEARS,
            "ascertainment": TRIAL_ASCERTAINMENT,
            "capacity_per_site": CAPACITY,
            "underpowered_below": UNDERPOWERED,
        },
        "designs": list(DESIGN_KEYS),
        "replicates_per_design": n_reps,
        "decision": {
            "budget_usd": BUDGET,
            "priorities": {k: dict(v) for k, v in PRIORITIES.items()},
            "equivalence": dict(EQUIVALENCE),
        },
        "hypothetical": True,
    }


def save_evidence(
    summary: ResultsTable, path: Path, *, n_reps: int, overwrite: bool = False
) -> None:
    """Save the per-design summaries as a validated result bundle.

    Args:
        summary: Output of run_evidence.
        path: Destination directory.
        n_reps: Replicates per design.
        overwrite: Remove an existing destination first.
    """
    if overwrite and path.exists():
        shutil.rmtree(path)
    save_result_bundle(
        summary,
        path,
        observables=evidence_observables() + diagnostic_observables(),
        provenance=bundle_provenance(n_reps),
    )


def evidence_report(summary: ResultsTable, budget: float = BUDGET) -> PreferenceSweep:
    """Run the preference sweep over evidence designs under a budget.

    Args:
        summary: Per-design summaries (from run_evidence or a loaded bundle).
        budget: Evidence budget in USD.

    Returns:
        The preference report.
    """
    return preference_sweep(
        summary,
        evidence_observables(),
        policy=preference_policy(),
        constraints=[Constraint("evidence_budget", "cost_usd", "<=", budget)],
    )


def label(config: dict[str, Any]) -> str:
    """Short design label: cohort, serology, follow-up and fevers per site.

    Args:
        config: Evidence design.

    Returns:
        For example ``"1500C+F/1000"``: cohort of 1,500 with confirmed
        serology and active follow-up, 1,000 fevers tested per site.
    """
    if not config["cohort"]:
        return f"none/{config['fevers']}"
    rule = "C" if config["serology"] == "confirmed" else "S"
    followup = "+F" if config["followup"] == "active" else ""
    return f"{config['cohort']}{rule}{followup}/{config['fevers']}"


def decision_rows(report: PreferenceSweep) -> list[dict[str, Any]]:
    """Summarize feasible designs with their decision outcomes and wins.

    Args:
        report: Output of evidence_report.

    Returns:
        One row per feasible design, sorted by cost, with the priorities it
        wins and Wilson intervals for the two decision indicators.
    """
    rows: list[dict[str, Any]] = []
    summary = report.summary
    names = list(summary.observable_names)
    for i, config in enumerate(summary.configs):
        if not report.feasible[i]:
            continue
        intervals = summary.metadata[i]["proportion_intervals"]
        wins = [
            name
            for name, ranks in zip(PRIORITIES, report.ranks, strict=True)
            if ranks[i] == 1
        ]
        rows.append({
            "design": label(config),
            "cost_usd": float(summary.scores[i, names.index("cost_usd")]),
            "wrong_decision": float(intervals["wrong_decision"]["estimate"]),
            "wrong_low": float(intervals["wrong_decision"]["low"]),
            "wrong_high": float(intervals["wrong_decision"]["high"]),
            "underpowered": float(intervals["underpowered"]["estimate"]),
            "under_low": float(intervals["underpowered"]["low"]),
            "under_high": float(intervals["underpowered"]["high"]),
            "pareto": bool(report.pareto[i]),
            "wins": ", ".join(wins),
        })
    return sorted(rows, key=itemgetter("cost_usd"))


def endpoint_rows(
    *,
    hazard: float = PRIOR_HAZARD[0],
    symptomatic: float = SYMPTOMATIC_MEAN,
    attended: float = ATTENDED_MEAN,
    ve_disease: float = VE_DISEASE,
    ve_infection: float = 0.5,
    years: float = TRIAL_YEARS,
) -> list[dict[str, Any]]:
    """Events and enrolment for each endpoint at one site's incidence.

    Disease endpoints count confirmed cases (95% ascertained by active
    surveillance for symptomatic disease, 90% at hospital for
    hospital-attended disease). Infection is read by serology to a
    non-vaccine antigen; its false conversions are events too and dilute the
    observed efficacy, so its event target uses the diluted efficacy and its
    enrolment uses the expected positive calls per participant.

    Args:
        hazard: Annual infection hazard.
        symptomatic: Share of infections that are symptomatic.
        attended: Share of symptomatic illness attending hospital.
        ve_disease: Efficacy against disease (both disease endpoints).
        ve_infection: Efficacy against infection.
        years: Follow-up per participant.

    Returns:
        One row per endpoint: margin, true and observed efficacy, events
        required (``None`` above 1,500) and participants (``inf`` then).
    """
    rows: list[dict[str, Any]] = []
    disease = (
        ("Symptomatic disease (primary)", symptomatic * hazard, 0.95),
        ("Hospital-attended disease", attended * symptomatic * hazard, 0.9),
    )
    for name, rate, ascertainment in disease:
        events = event_target(ve_disease, MARGIN)
        person_years = (
            person_time_for_events(
                events, rate, efficacy=ve_disease, ascertainment=ascertainment
            )
            if events is not None
            else math.inf
        )
        rows.append({
            "endpoint": name,
            "margin": MARGIN,
            "efficacy": ve_disease,
            "observed_efficacy": ve_disease,
            "events": events,
            "participants": person_years / years,
        })
    risk = 1.0 - math.exp(-hazard * years)
    for rule in ("confirmed", "single"):
        se, sp_year = SEROLOGY[rule]
        calls = observed_efficacy(
            ve_infection, risk, sensitivity=se, specificity=sp_year**years
        )
        events = event_target(round(calls.observed, 4), 0.0)
        per_participant = (calls.control_positive + calls.treatment_positive) / 2
        rows.append({
            "endpoint": f"Infection, {rule} serology",
            "margin": 0.0,
            "efficacy": ve_infection,
            "observed_efficacy": calls.observed,
            "events": events,
            "participants": (
                events / per_participant if events is not None else math.inf
            ),
        })
    return rows


def plot_endpoints(rows: Sequence[dict[str, Any]]) -> Figure:
    """Bar chart of participants needed by endpoint (log scale).

    Args:
        rows: Output of endpoint_rows.

    Returns:
        The figure.
    """
    fig, ax = plt.subplots(figsize=(9, 3.6), layout="constrained")
    names = [row["endpoint"] for row in rows]
    values = [row["participants"] for row in rows]
    finite = [v if math.isfinite(v) else np.nan for v in values]
    colors = ["#1b6ca8", "#8c5fb0", "#3a9d5d", "#d98c1f"]
    ax.barh(names, finite, color=colors[: len(names)])
    for y, (value, row) in enumerate(zip(values, rows, strict=True)):
        text = (
            f"{value:,.0f}  ({row['events']} events)"
            if math.isfinite(value)
            else "not feasible"
        )
        ax.text(
            (value if math.isfinite(value) else 1.0) * 1.05,
            y,
            text,
            va="center",
            fontsize=10,
        )
    ax.set_xscale("log")
    ax.set_xlim(1_000, 300_000)
    ax.xaxis.set_major_locator(FixedLocator([1e3, 3e3, 1e4, 3e4, 1e5, 3e5]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax.invert_yaxis()
    ax.set_xlabel("Participants followed for the trial (log scale)")
    ax.set_title("Each endpoint needs its own trial size", loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    return fig


def plot_pyramid() -> Figure:
    """Draw the surveillance pyramid at the planners' median site hazards.

    Returns:
        The figure: incidence per 100,000 per year for each layer and site.
    """
    fig, ax = plt.subplots(figsize=(9, 3.8), layout="constrained")
    layers = {
        "Infection": 1.0,
        "Symptomatic": SYMPTOMATIC_MEAN,
        "Hospital-attended": SYMPTOMATIC_MEAN * ATTENDED_MEAN,
    }
    width = 0.25
    x = np.arange(len(layers))
    for k, (site, hazard) in enumerate(zip(SITES, PRIOR_HAZARD, strict=True)):
        values = [1e5 * hazard * share for share in layers.values()]
        ax.bar(x + (k - 1) * width, values, width, label=f"Site {site}")
    ax.set_xticks(x, list(layers))
    ax.set_yscale("log")
    ax.set_ylabel("Per 100,000 per year (log scale)")
    ax.set_title(
        "Planners' median incidence by layer; each layer is measured differently",
        loc="left",
    )
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    return fig


def _style(design: str) -> dict[str, Any]:
    """Marker style for a design label: colour by follow-up, shape by fevers.

    Returns:
        Matplotlib marker keyword values.
    """
    cohort, fevers = design.split("/")
    followup = cohort.endswith("+F")
    color = "#2e8b57" if followup else "#1b6ca8"
    shape = {"0": "o", "1000": "s", "3000": "^"}[fevers]
    single = "S" in cohort
    return {
        "marker": shape,
        "color": color,
        "mfc": "white" if single else color,
        "mec": color,
    }


def plot_evidence(rows: Sequence[dict[str, Any]], budget: float = BUDGET) -> Figure:
    """Cost against wrong decisions and underpowered launches.

    Args:
        rows: Output of decision_rows (designs within the budget).
        budget: Evidence budget, shown as a dashed line.

    Returns:
        A two-panel figure with 95% Wilson intervals.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained")
    panels = (
        ("wrong_decision", "wrong_low", "wrong_high", "Wrong go/no-go decision"),
        ("underpowered", "under_low", "under_high", "Underpowered trial launched"),
    )
    for ax, (key, low, high, title) in zip(axes, panels, strict=True):
        for row in rows:
            cost = row["cost_usd"] / 1e3
            style = _style(row["design"])
            ax.errorbar(
                cost,
                row[key],
                yerr=[[row[key] - row[low]], [row[high] - row[key]]],
                fmt=style["marker"],
                color=style["color"],
                mfc=style["mfc"],
                mec=style["mec"],
                ms=8,
                mew=1.6,
                capsize=2,
                elinewidth=1,
            )
            if row["wins"] or row["design"] == "none/1000":
                ax.annotate(
                    row["design"],
                    (cost, row[key]),
                    textcoords="offset points",
                    xytext=(6, 6),
                    fontsize=9,
                )
        ax.axvline(budget / 1e3, color="gray", ls="--", lw=1)
        ax.set_xlabel("Evidence cost (thousand USD, hypothetical)")
        ax.set_title(title, loc="left")
        ax.set_ylim(bottom=0)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Share of simulated replicates")
    handles = [
        Line2D([], [], color="#1b6ca8", marker="o", ls="", label="no follow-up"),
        Line2D([], [], color="#2e8b57", marker="o", ls="", label="active follow-up"),
        Line2D(
            [],
            [],
            color="gray",
            marker="o",
            ls="",
            mfc="white",
            label="single serology",
        ),
        Line2D([], [], color="gray", marker="o", ls="", label="0 hospital fevers"),
        Line2D([], [], color="gray", marker="s", ls="", label="1,000 fevers"),
        Line2D([], [], color="gray", marker="^", ls="", label="3,000 fevers"),
    ]
    axes[1].legend(handles=handles, frameon=False, fontsize=9, loc="upper right")
    return fig


def main(argv: Sequence[str] | None = None) -> None:
    """Run the evidence designs, save the bundle and the documentation figures.

    Args:
        argv: Command-line arguments (default: sys.argv).
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=BUNDLE_DIR)
    parser.add_argument("--reps", type=int, default=REPS)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--figures", type=Path, default=None)
    args = parser.parse_args(argv)
    started = perf_counter()
    summary = run_evidence(args.reps)
    save_evidence(summary, args.out, n_reps=args.reps, overwrite=args.overwrite)
    assets = args.figures or Path(__file__).resolve().parents[1] / "docs" / "assets"
    report = evidence_report(summary)
    figures = {
        "trial_evidence_pyramid.png": plot_pyramid(),
        "trial_evidence_endpoints.png": plot_endpoints(endpoint_rows()),
        "trial_evidence_decisions.png": plot_evidence(decision_rows(report)),
    }
    for name, figure in figures.items():
        figure.savefig(assets / name, dpi=160)
        plt.close(figure)
    print(
        f"{len(summary.configs)} designs, {args.reps} replicates each, "
        f"{perf_counter() - started:.1f}s; bundle: {args.out}"
    )
    for row in decision_rows(report):
        print(row)


if __name__ == "__main__":
    main()
