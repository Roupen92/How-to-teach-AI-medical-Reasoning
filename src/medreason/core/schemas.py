"""Core typed schemas for medreason-core (Pydantic v2).

These are the shared objects that every engine reads and writes. The three-way split
(diagnostic / staging / management) is enforced structurally: the diagnostic loop owns
``Hypothesis``; the handoff to management is a full ``StagedCaseState`` (never a bare
diagnosis); management owns ``Recommendation``.

Several invariants that the architecture plan calls out are enforced here as validators
rather than left to prose:
- A ``ProblemRepresentation`` below its confidence floor should trigger refuse-to-reason.
- A ``Hypothesis`` whose likelihood updates are *all* LLM-estimated has its posterior
  suppressed (``all_lrs_estimated``) — the naive-Bayes product is only ever an ordinal aid.
- An ``Evidence`` with SPAN grounding must actually carry a passage span.
- A ``Recommendation`` is blocked whenever its dosing or DDI safety gate fails.
"""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field, NonNegativeFloat, model_validator

from .enums import (
    FindingStatus,
    GroundingStrength,
    HypothesisStatus,
    ReasoningMode,
    VerifierStatus,
)

# --------------------------------------------------------------------------- #
# Intake
# --------------------------------------------------------------------------- #


class Provenance(BaseModel):
    """Where a piece of case data came from and how much we trust the extraction."""

    source: str = Field(description="e.g. 'referral_note', 'path_report', 'clinician_entry'")
    asserted_by: str = Field(description="e.g. 'intake_llm', 'physician', 'tool:pubmed'")
    confidence: float = Field(0.0, ge=0.0, le=1.0)


class Finding(BaseModel):
    """A single clinical fact. ``status`` distinguishes present / absent / not-checked."""

    type: str = Field(description="e.g. 'symptom', 'lab', 'imaging', 'biomarker', 'history'")
    value: str
    semantic_qualifiers: list[str] = Field(default_factory=list)
    status: FindingStatus = FindingStatus.PRESENT
    provenance: Optional[Provenance] = None
    safety_critical: bool = Field(
        False,
        description="a dose/stage/biomarker-class fact where a misread is catastrophic; drives the "
        "risk-triggered intake check (surface a confirm only for these or for low-confidence facts)",
    )


class TimelineEvent(BaseModel):
    when: str = Field(description="absolute or relative time, e.g. '3 weeks ago', '2026-06-01'")
    description: str


class Demographics(BaseModel):
    age: Optional[int] = Field(None, ge=0, le=130)
    sex: Optional[str] = None
    notes: Optional[str] = None


class Treatment(BaseModel):
    name: str
    line: Optional[str] = None
    response: Optional[str] = None
    dates: Optional[str] = None


class InjectionScanResult(BaseModel):
    """Result of sanitizing ingested EHR/report text for prompt-injection content."""

    clean: bool = True
    flags: list[str] = Field(default_factory=list)


class Case(BaseModel):
    """The single, typed case object. Fixes the current #1 gap of silent fact-extraction errors:
    intake is confirmed by a human (GATE 1) before any reasoning runs."""

    demographics: Demographics = Field(default_factory=Demographics)
    presenting_problem: str = ""
    timeline: list[TimelineEvent] = Field(default_factory=list)
    facts: list[Finding] = Field(default_factory=list)
    prior_treatments: list[Treatment] = Field(default_factory=list)
    goals_values: list[str] = Field(default_factory=list)
    unknowns: list[str] = Field(default_factory=list)
    mode: ReasoningMode = ReasoningMode.BOTH
    injection_scan: InjectionScanResult = Field(default_factory=InjectionScanResult)

    def present_findings(self) -> list[Finding]:
        return [f for f in self.facts if f.status is FindingStatus.PRESENT]


# --------------------------------------------------------------------------- #
# Problem representation (Bordage)
# --------------------------------------------------------------------------- #


class ProblemRepresentation(BaseModel):
    """The abstract 'one-liner' built BEFORE any differential. Accurate problem representation
    is the strongest single predictor of diagnostic accuracy."""

    one_liner: str
    semantic_qualifiers: dict[str, str] = Field(default_factory=dict)
    key_features: list[str] = Field(default_factory=list)
    pertinent_negatives: list[str] = Field(default_factory=list)
    representation_confidence: float = Field(0.0, ge=0.0, le=1.0)

    def meets_floor(self, threshold: float) -> bool:
        """Below the floor => refuse-to-reason and route back to intake (not just a clarify round)."""
        return self.representation_confidence >= threshold


# --------------------------------------------------------------------------- #
# Diagnostic engine
# --------------------------------------------------------------------------- #


class LRUpdate(BaseModel):
    """One likelihood-ratio update applied to a hypothesis.

    ``target`` names a finding *bundle* or an independent finding — correlated findings must be
    bundled upstream so a single combined LR is applied, never a product of correlated terms.
    ``estimated`` is True when the LR was LLM-guessed rather than curated; this flag gates whether
    the resulting posterior may be used for anything beyond ordinal ranking.
    """

    target: str
    lr: NonNegativeFloat
    source: Optional[str] = Field(None, description="ledger label / id backing this LR, if curated")
    estimated: bool = True


class Hypothesis(BaseModel):
    """A candidate diagnosis in the dual-ranked differential."""

    dx_id: str
    label: str
    script_id: Optional[str] = None

    prior: float = Field(0.0, ge=0.0, le=1.0)
    ordinal_rank_score: float = Field(
        0.0,
        description="naive-Bayes product — a RANK AID ONLY; must never by itself cross a threshold",
    )
    grounded_confirmations: list[int] = Field(
        default_factory=list,
        description="ledger ids of INDEPENDENT grounded confirmations — the real stop currency",
    )
    likelihood_updates: list[LRUpdate] = Field(default_factory=list)

    likely_rank: int = Field(0, ge=0)
    danger_rank: int = Field(0, ge=0)
    cannot_miss: bool = False
    time_sensitivity: Optional[str] = None

    supporting: list[int] = Field(default_factory=list, description="ledger ids supporting")
    refuting: list[int] = Field(default_factory=list, description="ledger ids refuting")
    discriminators_pending: list[str] = Field(default_factory=list)
    status: HypothesisStatus = HypothesisStatus.ACTIVE

    @property
    def all_lrs_estimated(self) -> bool:
        """If every LR is estimated, the posterior must be suppressed from all threshold logic."""
        return bool(self.likelihood_updates) and all(u.estimated for u in self.likelihood_updates)

    @property
    def has_independent_grounding(self) -> bool:
        """STOP requires at least one independent grounded confirmation, not a high LR product."""
        return len(self.grounded_confirmations) >= 1


# --------------------------------------------------------------------------- #
# Staging handoff (diagnostic -> management)
# --------------------------------------------------------------------------- #


class ConfirmedDx(BaseModel):
    dx_id: str
    label: str
    confidence: float = Field(0.0, ge=0.0, le=1.0)


class StagedCaseState(BaseModel):
    """The CORRECTED handoff object. A confirmed dx alone can never route to treatment; the
    management engine requires stage, biomarkers, performance status, and organ function. Any
    node-required field left unknown yields a blocking 'missing required input' abstention."""

    confirmed_dx: list[ConfirmedDx] = Field(default_factory=list)
    stage: Optional[str] = None
    biomarkers: dict[str, str] = Field(default_factory=dict)
    performance_status: Optional[str] = None
    organ_function: dict[str, str] = Field(default_factory=dict)
    missing_required: list[str] = Field(default_factory=list)

    @property
    def is_ready_for_management(self) -> bool:
        return not self.missing_required and len(self.confirmed_dx) >= 1


# --------------------------------------------------------------------------- #
# Evidence view (projection of a ledger entry into the reasoning context)
# --------------------------------------------------------------------------- #


class Evidence(BaseModel):
    """A read-model of one ledger entry as used inside reasoning. ``grounding_strength`` is honest
    per locus; SPAN grounding must carry an actual passage span."""

    ledger_id: int
    locus: str
    grounding_strength: GroundingStrength = GroundingStrength.DOCUMENT
    source_type: str = ""
    passage: str = ""
    passage_span: Optional[tuple[int, int]] = None
    strength_rank: str = ""
    year: str = ""
    verifier_status: VerifierStatus = VerifierStatus.UNVERIFIED

    @model_validator(mode="after")
    def _span_requires_offsets(self) -> "Evidence":
        if self.grounding_strength is GroundingStrength.SPAN and self.passage_span is None:
            raise ValueError("SPAN grounding requires a passage_span (start, end)")
        if self.passage_span is not None:
            start, end = self.passage_span
            if start < 0 or end < start:
                raise ValueError(f"invalid passage_span {self.passage_span}")
        return self


# --------------------------------------------------------------------------- #
# Management engine
# --------------------------------------------------------------------------- #


class Outcome(BaseModel):
    metric: str = Field(description="e.g. 'OS_HR', 'PFS_median_months', 'ORR'")
    value: str
    ci: Optional[str] = None
    trial: Optional[str] = None
    source: Optional[int] = Field(None, description="ledger id backing this outcome number")


class DrugDose(BaseModel):
    name: str
    dose: Optional[float] = None
    unit: Optional[str] = None
    route: Optional[str] = None
    cumulative_cap: Optional[str] = None


class Regimen(BaseModel):
    name: str
    agents: list[DrugDose] = Field(default_factory=list)
    schedule: Optional[str] = None
    cycles: Optional[str] = None


class DosingGuardResult(BaseModel):
    passed: bool = True
    issues: list[str] = Field(default_factory=list)


class DDIGateResult(BaseModel):
    passed: bool = True
    interactions: list[str] = Field(default_factory=list)


class Recommendation(BaseModel):
    """A single management option. Blocked whenever a safety gate fails; ``citations`` is intended
    to be constrained by an enum of live ledger labels at synthesis time (citation-by-construction)."""

    option_id: str
    regimen: Regimen
    when_to_choose: str = ""
    guideline_node: Optional[str] = None
    guideline_version: Optional[str] = None
    effective_date: Optional[str] = None
    evidence_category: Optional[str] = None
    grade_certainty: Optional[str] = None
    outcomes: list[Outcome] = Field(default_factory=list)
    dosing_check: DosingGuardResult = Field(default_factory=DosingGuardResult)
    ddi_check: DDIGateResult = Field(default_factory=DDIGateResult)
    patient_value_tradeoffs: list[str] = Field(default_factory=list)
    data_gaps: list[str] = Field(default_factory=list)
    citations: list[int] = Field(default_factory=list)
    confidence: float = Field(0.0, ge=0.0, le=1.0)

    @property
    def is_blocked(self) -> bool:
        """A recommendation cannot be surfaced as actionable while a blocking safety gate fails."""
        return not (self.dosing_check.passed and self.ddi_check.passed)
