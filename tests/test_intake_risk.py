"""Tests for the risk-triggered intake check and safety-critical tagging."""

from medreason.core import Case, Finding, FindingStatus, Provenance
from medreason.engine.intake import build_case, intake_risk_check
from medreason.llm import MockLLMClient


def _finding(value, *, conf=0.95, status=FindingStatus.PRESENT, safety=False, ftype="symptom") -> Finding:
    return Finding(type=ftype, value=value, status=status, safety_critical=safety,
                   provenance=Provenance(source="intake", asserted_by="mock", confidence=conf))


def test_routine_high_confidence_case_is_not_interrupted() -> None:
    case = Case(facts=[_finding("cough"), _finding("fever")])
    review = intake_risk_check(case)
    assert review.needs_confirmation is False
    assert review.flagged == []


def test_safety_critical_fact_triggers_confirmation() -> None:
    case = Case(facts=[_finding("cough"), _finding("LVEF 55%", safety=True, ftype="lab")])
    review = intake_risk_check(case)
    assert review.needs_confirmation is True
    assert any("safety-critical" in r for r in review.reasons)


def test_low_confidence_fact_triggers_confirmation() -> None:
    case = Case(facts=[_finding("possible night sweats", conf=0.3)])
    review = intake_risk_check(case)
    assert review.needs_confirmation is True
    assert any("low extraction confidence" in r for r in review.reasons)


def test_safety_critical_unknown_is_flagged_as_not_established() -> None:
    case = Case(facts=[_finding("Ann Arbor stage", status=FindingStatus.UNKNOWN, safety=True, ftype="stage")])
    review = intake_risk_check(case)
    assert review.needs_confirmation is True
    assert any("not established" in r for r in review.reasons)


def test_build_case_tags_stage_and_biomarker_safety_critical() -> None:
    script = {
        "intake": {
            "demographics": {"age": 60, "sex": "female"},
            "presenting_problem": "breast mass",
            "facts": [
                {"type": "symptom", "value": "breast lump", "status": "present", "confidence": 0.95},
                {"type": "biomarker", "value": "HER2 positive", "status": "present", "confidence": 0.9},
                {"type": "stage", "value": "clinical stage II", "status": "present", "confidence": 0.9},
            ],
        }
    }
    case = build_case("60F breast mass, HER2+, stage II", MockLLMClient(script))
    by_value = {f.value: f for f in case.facts}
    assert by_value["HER2 positive"].safety_critical is True
    assert by_value["clinical stage II"].safety_critical is True
    assert by_value["breast lump"].safety_critical is False
