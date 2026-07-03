"""Tests for the EvidenceGraph — grounding honesty, coverage monotonicity, contradiction damping."""

import pytest

from medreason.core import Claim, ClaimType, EvidenceGraph, GroundingStrength, Source, SourceKind


def _claim(cid: str = "c1", ctype: ClaimType = ClaimType.NARRATIVE) -> Claim:
    return Claim(claim_id=cid, text="text", claim_type=ctype)


def _source(sid: str, strength: GroundingStrength, span=None) -> Source:
    return Source(
        source_id=sid,
        kind=SourceKind.PUBMED,
        grounding_strength=strength,
        passage="a supporting passage",
        passage_span=span,
    )


def test_span_source_requires_a_span() -> None:
    with pytest.raises(ValueError):
        Source(source_id="s", kind=SourceKind.PMC_FULLTEXT, grounding_strength=GroundingStrength.SPAN)
    ok = Source(source_id="s", kind=SourceKind.PMC_FULLTEXT, grounding_strength=GroundingStrength.SPAN,
                passage="x", passage_span=(0, 1))
    assert ok.passage_hash  # auto-filled


def test_ungrounded_claim_has_zero_coverage() -> None:
    g = EvidenceGraph()
    g.add_claim(_claim())
    assert g.is_grounded("c1") is False
    assert g.coverage_score("c1") == 0.0


def test_coverage_is_monotonic_in_support_and_damped_by_contradiction() -> None:
    g = EvidenceGraph()
    g.add_claim(_claim())
    g.add_source(_source("s1", GroundingStrength.DOCUMENT))
    g.support("c1", "s1")
    one = g.coverage_score("c1")
    assert 0.0 < one < 1.0

    # a second independent source can only raise coverage
    g.add_source(_source("s2", GroundingStrength.SPAN, span=(0, 5)))
    g.support("c1", "s2")
    two = g.coverage_score("c1")
    assert two > one

    # a contradiction can only lower it
    g.add_source(_source("s3", GroundingStrength.DOCUMENT))
    g.contradict("c1", "s3")
    assert g.coverage_score("c1") < two


def test_span_beats_document_for_coverage() -> None:
    g = EvidenceGraph()
    g.add_claim(_claim("span_claim"))
    g.add_claim(_claim("doc_claim"))
    g.add_source(_source("span_src", GroundingStrength.SPAN, span=(0, 5)))
    g.add_source(_source("doc_src", GroundingStrength.DOCUMENT))
    g.support("span_claim", "span_src")
    g.support("doc_claim", "doc_src")
    assert g.coverage_score("span_claim") > g.coverage_score("doc_claim")


def test_claims_with_grounding_reports_only_matching_strength() -> None:
    g = EvidenceGraph()
    g.add_claim(_claim("c1"))
    g.add_source(_source("s1", GroundingStrength.SPAN, span=(0, 3)))
    g.support("c1", "s1")
    assert [c.claim_id for c in g.claims_with_grounding(GroundingStrength.SPAN)] == ["c1"]
    assert g.claims_with_grounding(GroundingStrength.CURATED_NODE) == []


def test_linking_unknown_nodes_raises() -> None:
    g = EvidenceGraph()
    g.add_claim(_claim("c1"))
    with pytest.raises(KeyError):
        g.support("c1", "missing_source")
    with pytest.raises(KeyError):
        g.support("missing_claim", "c1")


def test_contradiction_feeds_challenger_view() -> None:
    g = EvidenceGraph()
    g.add_claim(_claim("c1"))
    g.add_source(_source("s1", GroundingStrength.DOCUMENT))
    g.contradict("c1", "s1")
    assert [s.source_id for s in g.contradicting_sources("c1")] == ["s1"]
    assert g.supporting_sources("c1") == []
