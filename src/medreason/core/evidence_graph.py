"""EvidenceGraph — the auditable spine that grounds reasoning.

Where the ledger answers 'what did we retrieve and who cited it?', the graph answers
'what claim is supported (or contradicted) by which passage, and how strongly?'. It is the
substrate for three plan invariants:

- ``grounding_strength`` is explicit *per source locus* — we never advertise uniform passage-span
  verification when only the PMC full-text subset actually has spans.
- CONTRADICTED_BY edges feed the Challenger.
- ``coverage_score`` for a claim/hypothesis is a first-class, confidence-lowering signal: thin
  grounding independently reduces confidence and can trigger escalation.

The graph holds no LLM logic — it is pure, deterministic bookkeeping so it is trivially testable.
"""

from __future__ import annotations

import hashlib
from typing import Optional

from pydantic import BaseModel, Field, model_validator

from .enums import ClaimType, EdgeType, GroundingStrength, SourceKind, VerifierStatus

# Relative contribution of a single supporting source to coverage, by how verifiable it is.
_GROUNDING_WEIGHT: dict[GroundingStrength, float] = {
    GroundingStrength.SPAN: 1.0,
    GroundingStrength.CURATED_NODE: 0.8,
    GroundingStrength.DOCUMENT: 0.6,
}


def _passage_hash(passage: str) -> str:
    """Stable content hash so a stored span can be re-checked against the source later."""
    return hashlib.sha256(passage.encode("utf-8")).hexdigest()[:16] if passage else ""


class Claim(BaseModel):
    claim_id: str
    text: str
    claim_type: ClaimType = ClaimType.NARRATIVE
    asserted_by: str = ""
    confidence: float = Field(0.0, ge=0.0, le=1.0)
    verifier_status: VerifierStatus = VerifierStatus.UNVERIFIED


class Source(BaseModel):
    source_id: str
    kind: SourceKind
    grounding_strength: GroundingStrength = GroundingStrength.DOCUMENT
    ledger_label: Optional[str] = Field(None, description="link back to the EvidenceLedger [N] token")
    passage: str = ""
    passage_span: Optional[tuple[int, int]] = None
    passage_hash: str = ""
    strength_rank: str = ""
    year: str = ""

    @model_validator(mode="after")
    def _fill_and_check(self) -> "Source":
        if self.passage and not self.passage_hash:
            self.passage_hash = _passage_hash(self.passage)
        if self.grounding_strength is GroundingStrength.SPAN and self.passage_span is None:
            raise ValueError(f"SPAN source {self.source_id!r} requires a passage_span")
        if self.passage_span is not None:
            start, end = self.passage_span
            if start < 0 or end < start:
                raise ValueError(f"invalid passage_span {self.passage_span} on {self.source_id!r}")
        return self


class Edge(BaseModel):
    edge_type: EdgeType
    src: str = Field(description="claim_id or source_id, per edge semantics")
    dst: str
    metadata: dict[str, str] = Field(default_factory=dict)


class EvidenceGraph:
    """Deterministic claim/source/edge store with a coverage signal."""

    def __init__(self) -> None:
        self._claims: dict[str, Claim] = {}
        self._sources: dict[str, Source] = {}
        self._edges: list[Edge] = []

    # -- construction ------------------------------------------------------- #

    def add_claim(self, claim: Claim) -> Claim:
        self._claims[claim.claim_id] = claim
        return claim

    def add_source(self, source: Source) -> Source:
        self._sources[source.source_id] = source
        return source

    def support(self, claim_id: str, source_id: str, **metadata: str) -> Edge:
        return self._link(EdgeType.SUPPORTED_BY, claim_id, source_id, metadata, need_claim=True, need_source=True)

    def contradict(self, claim_id: str, source_id: str, **metadata: str) -> Edge:
        return self._link(EdgeType.CONTRADICTED_BY, claim_id, source_id, metadata, need_claim=True, need_source=True)

    def instantiates(self, source_id: str, guideline_node_id: str, **metadata: str) -> Edge:
        # Source -> GuidelineNode. The node need not be a registered Source here.
        if source_id not in self._sources:
            raise KeyError(f"unknown source {source_id!r}")
        edge = Edge(edge_type=EdgeType.INSTANTIATES, src=source_id, dst=guideline_node_id, metadata=metadata)
        self._edges.append(edge)
        return edge

    def refines(self, claim_id: str, refines_claim_id: str, **metadata: str) -> Edge:
        return self._link(EdgeType.REFINES, claim_id, refines_claim_id, metadata, need_claim=True, need_dst_claim=True)

    def replaces(self, claim_id: str, replaces_claim_id: str, **metadata: str) -> Edge:
        return self._link(EdgeType.REPLACES, claim_id, replaces_claim_id, metadata, need_claim=True, need_dst_claim=True)

    def _link(
        self,
        edge_type: EdgeType,
        src: str,
        dst: str,
        metadata: dict[str, str],
        *,
        need_claim: bool = False,
        need_source: bool = False,
        need_dst_claim: bool = False,
    ) -> Edge:
        if need_claim and src not in self._claims:
            raise KeyError(f"unknown claim {src!r}")
        if need_source and dst not in self._sources:
            raise KeyError(f"unknown source {dst!r}")
        if need_dst_claim and dst not in self._claims:
            raise KeyError(f"unknown claim {dst!r}")
        edge = Edge(edge_type=edge_type, src=src, dst=dst, metadata=metadata)
        self._edges.append(edge)
        return edge

    # -- queries ------------------------------------------------------------ #

    def get_claim(self, claim_id: str) -> Optional[Claim]:
        return self._claims.get(claim_id)

    def get_source(self, source_id: str) -> Optional[Source]:
        return self._sources.get(source_id)

    def supporting_sources(self, claim_id: str) -> list[Source]:
        ids = {e.dst for e in self._edges if e.edge_type is EdgeType.SUPPORTED_BY and e.src == claim_id}
        return [self._sources[s] for s in ids if s in self._sources]

    def contradicting_sources(self, claim_id: str) -> list[Source]:
        ids = {e.dst for e in self._edges if e.edge_type is EdgeType.CONTRADICTED_BY and e.src == claim_id}
        return [self._sources[s] for s in ids if s in self._sources]

    def is_grounded(self, claim_id: str) -> bool:
        """A claim is grounded iff at least one supporting source exists. Ungrounded actionable
        claims are deleted by the verification gauntlet upstream; this is the structural check."""
        return len(self.supporting_sources(claim_id)) >= 1

    def coverage_score(self, claim_id: str) -> float:
        """0..1 coverage for a claim: a noisy-OR over distinct supporting sources weighted by
        grounding strength, damped by any contradictions. Thin/absent grounding => low score.

        Deterministic and monotonic: adding an independent supporting source never lowers the score;
        adding a contradiction never raises it.
        """
        support = self.supporting_sources(claim_id)
        if not support:
            return 0.0
        # noisy-OR: 1 - prod(1 - w_i) over distinct sources
        prod_absent = 1.0
        for s in support:
            prod_absent *= (1.0 - _GROUNDING_WEIGHT[s.grounding_strength])
        base = 1.0 - prod_absent
        contradictions = len(self.contradicting_sources(claim_id))
        return round(base / (1.0 + contradictions), 6)

    def claims_with_grounding(self, strength: GroundingStrength) -> list[Claim]:
        """Which claims got at least one source at the given grounding strength (UI honesty)."""
        out: list[Claim] = []
        for cid, claim in self._claims.items():
            if any(s.grounding_strength is strength for s in self.supporting_sources(cid)):
                out.append(claim)
        return out

    def to_dict(self) -> dict:
        return {
            "claims": {cid: c.model_dump() for cid, c in self._claims.items()},
            "sources": {sid: s.model_dump() for sid, s in self._sources.items()},
            "edges": [e.model_dump() for e in self._edges],
        }

    @property
    def n_claims(self) -> int:
        return len(self._claims)

    @property
    def n_sources(self) -> int:
        return len(self._sources)
