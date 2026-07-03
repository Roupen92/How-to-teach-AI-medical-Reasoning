"""End-to-end test of the offline demo session — the whole v0 slice, deterministically."""

from medreason.core import VerifierStatus
from medreason.engine.samples import DEMO_CASE_TEXT, demo_session


def _run():
    events = []
    session = demo_session(emit=events.append)
    result = session.run(DEMO_CASE_TEXT)
    return result, events


def test_demo_reasons_and_does_not_refuse() -> None:
    result, events = _run()
    assert result.refused is False
    assert result.problem_rep is not None
    assert result.problem_rep.representation_confidence >= 0.5
    # streamed the full pipeline
    stages = [e.stage for e in events]
    for s in ("intake", "risk_check", "problem_rep", "retrieval", "differential", "verification", "final"):
        assert s in stages


def test_demo_intake_check_is_risk_triggered() -> None:
    result, _ = _run()
    # the unstaged, safety-critical case SHOULD surface a confirm
    assert result.intake_review.needs_confirmation is True
    assert any("not established" in r for r in result.intake_review.reasons)


def test_demo_differential_has_a_cannot_miss() -> None:
    result, _ = _run()
    assert result.differential
    assert any(h.cannot_miss for h in result.differential)
    # dual ranks are assigned
    assert {h.likely_rank for h in result.differential} == set(range(1, len(result.differential) + 1))


def test_demo_keeps_grounded_claims_and_deletes_ungrounded() -> None:
    result, _ = _run()
    assert len(result.grounded_claims) == 4
    assert len(result.dropped_claims) == 2
    # every surviving claim has at least one real, verified citation
    valid = set(result.ledger.valid_labels())
    for c in result.grounded_claims:
        assert c.kept_citations
        assert set(c.kept_citations) <= valid
        assert c.status in (VerifierStatus.SUPPORTED, VerifierStatus.PARTIAL)


def test_demo_deletes_both_a_fabricated_citation_and_a_wrong_number() -> None:
    result, _ = _run()
    reasons = {c.text: c for c in result.dropped_claims}
    fabricated = [c for c in result.dropped_claims if not c.kept_citations and "9" in c.dropped_citations]
    wrong_number = [c for c in result.dropped_claims if "8 cycles" in c.text]
    assert fabricated, "the [9] fabricated-citation claim must be deleted"
    assert wrong_number, "the wrong-cycle-count claim must be deleted by numeric check"


def test_demo_references_only_show_cited_sources() -> None:
    result, _ = _run()
    # 4 sources retrieved, but only the ones actually cited surface
    assert len(result.ledger.all()) == 4
    cited_labels = {e["label"] for e in result.references}
    assert cited_labels == {"1", "2", "4"}  # source 3 (cell-of-origin) was never cited
