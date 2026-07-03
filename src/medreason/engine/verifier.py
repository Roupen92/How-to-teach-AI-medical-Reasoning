"""Grounding & verification — the v0 anti-hallucination core.

Two layers, both real:

1. CITATION-BY-CONSTRUCTION (structural, unbreakable): a claim may only cite labels that actually
   exist in the session's EvidenceLedger. Any other ``[N]`` is dropped before anything else runs —
   a fabricated citation is unrepresentable, exactly as in the AI Tumor Board's synthesis schema.

2. CLAIM-FAITHFULNESS (content check): each cited passage must actually support the claim. v0 uses a
   deterministic, claim-type-routed check — numeric/dosing claims require every number in the claim
   to appear in the passage (exact-match spirit); narrative claims require sufficient content-word
   overlap. This is deliberately simple and honest; v1 swaps in an LLM entailment + structured
   numeric extractor behind the SAME interface. A claim that survives neither layer is DELETED.

Verified claims are written into the ``EvidenceGraph`` (Claim + Source + SUPPORTED_BY edges), so the
coverage signal and the audit trail fall out for free.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..core import (
    Claim,
    ClaimType,
    EvidenceGraph,
    EvidenceLedger,
    GroundingStrength,
    Source,
    SourceKind,
    VerifierStatus,
)

_NARRATIVE_OVERLAP_THRESHOLD = 0.34

_STOP = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "has", "have", "had",
    "not", "but", "its", "his", "her", "their", "which", "who", "whom", "into", "than", "then",
    "per", "may", "can", "will", "shall", "should", "would", "could", "such", "also", "more", "most",
    "less", "least", "each", "any", "all", "some", "case", "patient", "patients", "given", "due",
}


@dataclass
class ClaimDraft:
    """A drafted assertion that must be grounded. ``citations`` are ledger labels the drafter cited."""

    text: str
    citations: list[str]
    claim_type: ClaimType = ClaimType.NARRATIVE
    claim_id: str = ""


@dataclass
class VerifiedClaim:
    claim_id: str
    text: str
    claim_type: ClaimType
    status: VerifierStatus
    kept_citations: list[str] = field(default_factory=list)
    dropped_citations: list[str] = field(default_factory=list)
    coverage: float = 0.0

    @property
    def is_grounded(self) -> bool:
        return self.status in (VerifierStatus.SUPPORTED, VerifierStatus.PARTIAL)


def enforce_citation_labels(citations: list[str], valid_labels: list[str]) -> tuple[list[str], list[str]]:
    """Split cited labels into (kept, dropped-because-not-in-ledger). The structural guarantee."""
    valid = set(valid_labels)
    kept, dropped = [], []
    seen = set()
    for c in citations:
        c = str(c).strip().lstrip("[").rstrip("]")
        if c in seen:
            continue
        seen.add(c)
        (kept if c in valid else dropped).append(c)
    return kept, dropped


def _content_tokens(s: str) -> set[str]:
    toks = re.findall(r"[a-zA-Z][a-zA-Z\-]{2,}", s.lower())
    return {t for t in toks if t not in _STOP}


def _numbers(s: str) -> set[str]:
    return set(re.findall(r"\d+(?:\.\d+)?", s))


def verify_claim(claim_text: str, passage: str, claim_type: ClaimType) -> tuple[VerifierStatus, float]:
    """Deterministic faithfulness check, routed by claim type. Returns (status, score 0-1)."""
    if not passage.strip():
        return VerifierStatus.UNSUPPORTED, 0.0

    if claim_type.needs_exact_match:
        claim_nums = _numbers(claim_text)
        passage_nums = _numbers(passage)
        if claim_nums:
            # every number asserted must appear verbatim in the cited passage
            if claim_nums.issubset(passage_nums):
                return VerifierStatus.SUPPORTED, 1.0
            missing = claim_nums - passage_nums
            return VerifierStatus.UNSUPPORTED, round(1.0 - len(missing) / len(claim_nums), 3)
        # no numbers to check -> fall through to lexical

    claim_toks = _content_tokens(claim_text)
    if not claim_toks:
        return VerifierStatus.PARTIAL, 0.0
    overlap = len(claim_toks & _content_tokens(passage)) / len(claim_toks)
    if overlap >= _NARRATIVE_OVERLAP_THRESHOLD:
        return VerifierStatus.SUPPORTED, round(overlap, 3)
    if overlap > 0.0:
        return VerifierStatus.PARTIAL, round(overlap, 3)
    return VerifierStatus.UNSUPPORTED, 0.0


def _source_kind(raw: str) -> SourceKind:
    try:
        return SourceKind(raw)
    except ValueError:
        return SourceKind.WEB


def ground_and_verify(
    drafts: list[ClaimDraft],
    ledger: EvidenceLedger,
    graph: EvidenceGraph,
    *,
    cited_by: str = "synthesis",
) -> list[VerifiedClaim]:
    """Run every draft through citation-by-construction then faithfulness; write survivors into the
    graph and mark their sources cited in the ledger. Unsupported claims are returned but flagged so
    the caller can DELETE them from the final report."""
    out: list[VerifiedClaim] = []
    valid_labels = ledger.valid_labels()

    for i, draft in enumerate(drafts):
        claim_id = draft.claim_id or f"claim_{i+1}"
        kept, dropped = enforce_citation_labels(draft.citations, valid_labels)

        graph.add_claim(Claim(claim_id=claim_id, text=draft.text, claim_type=draft.claim_type, asserted_by=cited_by))

        best = VerifierStatus.UNSUPPORTED
        supporting_labels: list[str] = []
        for label in kept:
            entry = ledger.get_by_label(label)
            if entry is None:
                dropped.append(label)
                continue
            status, _score = verify_claim(draft.text, entry.summary, draft.claim_type)
            if status is VerifierStatus.UNSUPPORTED:
                dropped.append(label)
                continue
            # mirror the ledger entry into the graph as a Source and link support
            src_id = f"L{label}"
            if graph.get_source(src_id) is None:
                strength = entry.grounding_strength
                span = None
                if strength is GroundingStrength.SPAN:
                    # we have no verified offsets here -> be honest, treat as document-level
                    strength = GroundingStrength.DOCUMENT
                graph.add_source(
                    Source(
                        source_id=src_id,
                        kind=_source_kind(entry.source_kind),
                        grounding_strength=strength,
                        ledger_label=label,
                        passage=entry.summary,
                        passage_span=span,
                        strength_rank=entry.article_type,
                        year=entry.year,
                    )
                )
            graph.support(claim_id, src_id, verifier=status.value)
            ledger.mark_cited(label, cited_by)
            supporting_labels.append(label)
            if status is VerifierStatus.SUPPORTED:
                best = VerifierStatus.SUPPORTED
            elif best is not VerifierStatus.SUPPORTED:
                best = VerifierStatus.PARTIAL

        coverage = graph.coverage_score(claim_id) if supporting_labels else 0.0
        claim = graph.get_claim(claim_id)
        if claim is not None:
            claim.verifier_status = best
        out.append(
            VerifiedClaim(
                claim_id=claim_id,
                text=draft.text,
                claim_type=draft.claim_type,
                status=best,
                kept_citations=supporting_labels,
                dropped_citations=dropped,
                coverage=coverage,
            )
        )
    return out
