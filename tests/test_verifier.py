"""Tests for the grounding verifier — citation-by-construction + claim-type-routed faithfulness."""

from medreason.core import ClaimType, EvidenceGraph, EvidenceLedger, VerifierStatus
from medreason.engine.verifier import (
    ClaimDraft,
    enforce_citation_labels,
    ground_and_verify,
    verify_claim,
)


def test_citation_by_construction_drops_nonexistent_labels() -> None:
    kept, dropped = enforce_citation_labels(["1", "9", "[2]", "1"], ["1", "2", "3"])
    assert kept == ["1", "2"]        # de-duped, brackets stripped, only real labels
    assert dropped == ["9"]


def test_numeric_claim_requires_every_number_in_passage() -> None:
    passage = "R-CHOP is given every 21 days for 6 cycles."
    ok, _ = verify_claim("given every 21 days for 6 cycles", passage, ClaimType.DOSING)
    assert ok is VerifierStatus.SUPPORTED
    bad, _ = verify_claim("given for 8 cycles", passage, ClaimType.DOSING)
    assert bad is VerifierStatus.UNSUPPORTED  # 8 never appears -> exact-match fails


def test_narrative_claim_uses_overlap() -> None:
    passage = "Elevated LDH and advanced stage are adverse prognostic factors in lymphoma."
    ok, score = verify_claim("elevated LDH and advanced stage are adverse prognostic factors",
                             passage, ClaimType.NARRATIVE)
    assert ok is VerifierStatus.SUPPORTED and score > 0.5
    no, _ = verify_claim("the tumor responds to immunotherapy checkpoint blockade", passage, ClaimType.NARRATIVE)
    assert no is VerifierStatus.UNSUPPORTED


def _ledger_with_one_source() -> EvidenceLedger:
    led = EvidenceLedger()
    led.add(source_kind="pubmed", source_id="111",
            title="DLBCL therapy", year="2002",
            summary="Rituximab plus CHOP given every 21 days for 6 cycles is standard first-line therapy.",
            retrieved_by="synthesis")
    return led


def test_ground_and_verify_keeps_supported_and_marks_cited() -> None:
    led = _ledger_with_one_source()
    graph = EvidenceGraph()
    drafts = [ClaimDraft(text="R-CHOP every 21 days for 6 cycles", citations=["1"], claim_type=ClaimType.DOSING)]
    [vc] = ground_and_verify(drafts, led, graph)
    assert vc.is_grounded and vc.kept_citations == ["1"]
    assert graph.is_grounded(vc.claim_id)
    assert vc.coverage > 0.0
    # only-cited-surfaces: the source now appears in the references
    assert [e["label"] for e in led.public_list()] == ["1"]


def test_ground_and_verify_deletes_fabricated_citation() -> None:
    led = _ledger_with_one_source()
    graph = EvidenceGraph()
    drafts = [ClaimDraft(text="Radiotherapy to 45 Gy cures everyone", citations=["9"], claim_type=ClaimType.NUMERIC)]
    [vc] = ground_and_verify(drafts, led, graph)
    assert not vc.is_grounded
    assert vc.dropped_citations == ["9"] and vc.kept_citations == []
    assert led.public_list() == []  # nothing got cited


def test_ground_and_verify_deletes_wrong_number_even_with_real_citation() -> None:
    led = _ledger_with_one_source()
    graph = EvidenceGraph()
    drafts = [ClaimDraft(text="R-CHOP is given for 8 cycles", citations=["1"], claim_type=ClaimType.DOSING)]
    [vc] = ground_and_verify(drafts, led, graph)
    assert not vc.is_grounded
    assert "1" in vc.dropped_citations
    assert led.public_list() == []
