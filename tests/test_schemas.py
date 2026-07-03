"""Tests for core schema invariants that encode safety rules."""

import pytest
from pydantic import ValidationError

from medreason.core import (
    ConfirmedDx,
    DDIGateResult,
    DosingGuardResult,
    Evidence,
    Finding,
    FindingStatus,
    GroundingStrength,
    Hypothesis,
    LRUpdate,
    ProblemRepresentation,
    Recommendation,
    Regimen,
    StagedCaseState,
    VerifierStatus,
)


def test_problem_representation_floor() -> None:
    pr = ProblemRepresentation(one_liner="elderly man, acute monoarticular arthritis",
                               representation_confidence=0.4)
    assert pr.meets_floor(0.3) is True
    assert pr.meets_floor(0.6) is False


def test_hypothesis_posterior_suppressed_when_all_lrs_estimated() -> None:
    h = Hypothesis(dx_id="dlbcl", label="DLBCL",
                   likelihood_updates=[LRUpdate(target="bulk_burden", lr=5.0, estimated=True),
                                       LRUpdate(target="ldh", lr=2.0, estimated=True)])
    assert h.all_lrs_estimated is True
    assert h.has_independent_grounding is False

    h2 = Hypothesis(dx_id="dlbcl", label="DLBCL",
                    grounded_confirmations=[7],
                    likelihood_updates=[LRUpdate(target="bulk_burden", lr=5.0, source="3", estimated=False),
                                        LRUpdate(target="ldh", lr=2.0, estimated=True)])
    assert h2.all_lrs_estimated is False
    assert h2.has_independent_grounding is True


def test_evidence_span_requires_offsets() -> None:
    with pytest.raises(ValidationError):
        Evidence(ledger_id=1, locus="pmc", grounding_strength=GroundingStrength.SPAN)
    ok = Evidence(ledger_id=1, locus="pmc", grounding_strength=GroundingStrength.SPAN, passage_span=(0, 10))
    assert ok.verifier_status is VerifierStatus.UNVERIFIED
    with pytest.raises(ValidationError):
        Evidence(ledger_id=1, locus="pmc", grounding_strength=GroundingStrength.DOCUMENT, passage_span=(10, 3))


def test_recommendation_is_blocked_when_safety_gate_fails() -> None:
    rec = Recommendation(option_id="rchop", regimen=Regimen(name="R-CHOP-21"))
    assert rec.is_blocked is False
    rec.ddi_check = DDIGateResult(passed=False, interactions=["QT prolongation"])
    assert rec.is_blocked is True
    rec2 = Recommendation(option_id="x", regimen=Regimen(name="y"),
                          dosing_check=DosingGuardResult(passed=False, issues=["exceeds anthracycline cap"]))
    assert rec2.is_blocked is True


def test_staged_case_state_blocks_management_when_required_fields_missing() -> None:
    s = StagedCaseState(confirmed_dx=[ConfirmedDx(dx_id="dlbcl", label="DLBCL", confidence=0.9)],
                        missing_required=["stage", "LVEF"])
    assert s.is_ready_for_management is False
    s.missing_required = []
    assert s.is_ready_for_management is True
    # a confirmed dx with no missing fields but empty dx list is still not ready
    assert StagedCaseState(missing_required=[]).is_ready_for_management is False


def test_case_present_findings_excludes_unknown_and_absent() -> None:
    from medreason.core import Case

    c = Case(
        presenting_problem="fatigue",
        facts=[
            Finding(type="symptom", value="B-symptoms", status=FindingStatus.PRESENT),
            Finding(type="symptom", value="fever", status=FindingStatus.ABSENT),
            Finding(type="lab", value="LDH", status=FindingStatus.UNKNOWN),
        ],
    )
    assert [f.value for f in c.present_findings()] == ["B-symptoms"]
