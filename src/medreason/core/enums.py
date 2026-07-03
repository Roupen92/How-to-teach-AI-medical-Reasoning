"""Cross-cutting enumerations for medreason-core.

These are deliberately small, closed vocabularies. Several of them are load-bearing
for safety invariants documented in the architecture plan:

- ``GroundingStrength`` makes the honesty of a citation explicit per locus. Span-level
  entailment only exists for full-text sources; abstracts / labels / registries / curated
  nodes are weaker and must be labelled as such so the UI never overclaims verification.
- ``ClaimType`` drives the verification router: numeric/dosing/CI claims take the
  exact-match path, narrative claims take the span-entailment path.
"""

from __future__ import annotations

from enum import Enum


class ReasoningMode(str, Enum):
    """Which engine(s) a case is routed through. The three-way split is a hard boundary."""

    DIAGNOSTIC = "diagnostic"
    MANAGEMENT = "management"
    BOTH = "both"


class FindingStatus(str, Enum):
    """Whether a clinical finding is asserted present, absent, or simply unknown.

    ``UNKNOWN`` is first-class: 'we did not check' must never be silently treated as 'absent'.
    """

    PRESENT = "present"
    ABSENT = "absent"
    UNKNOWN = "unknown"


class GroundingStrength(str, Enum):
    """How strongly a source can back a claim. Ordered weakest-support-visibility to strongest.

    - ``SPAN``: an exact character span in retrieved full text supports the claim (strongest).
    - ``DOCUMENT``: the source document supports the claim but no verified span is pinned
      (e.g. abstract-only, FDA record, trial registry).
    - ``CURATED_NODE``: a human/LLM-curated knowledge node — authoritative *only after* it has
      itself been verified against its cited primary sources; never exempt from verification.
    """

    SPAN = "span"
    DOCUMENT = "document"
    CURATED_NODE = "curated_node"


class ClaimType(str, Enum):
    """Claim taxonomy that routes verification.

    NUMERIC / DOSING / directional claims -> structured extraction + exact match.
    NARRATIVE / DX / PROGNOSIS / THERAPY  -> NLI entailment vs the retrieved passage span.
    """

    DX = "dx"
    PROGNOSIS = "prognosis"
    THERAPY = "therapy"
    DOSING = "dosing"
    NUMERIC = "numeric"
    NARRATIVE = "narrative"

    @property
    def needs_exact_match(self) -> bool:
        """True for claim types whose correctness hinges on exact values, not paraphrase."""
        return self in (ClaimType.NUMERIC, ClaimType.DOSING)


class SourceKind(str, Enum):
    """Origin of an evidence source. Kept aligned with the reused evidence tools."""

    PUBMED = "pubmed"
    PMC_FULLTEXT = "pmc_fulltext"
    CLINICAL_TRIAL = "clinical_trial"
    FDA = "fda"
    DAILYMED = "dailymed"
    RXNORM = "rxnorm"
    CIVIC = "civic"
    STATPEARLS = "statpearls"
    EUROPE_PMC = "europe_pmc"
    SEMANTIC_SCHOLAR = "semantic_scholar"
    GUIDELINE_NODE = "guideline_node"
    ILLNESS_SCRIPT = "illness_script"
    WEB = "web"


class VerifierStatus(str, Enum):
    """Result of running a claim through the verification gauntlet."""

    UNVERIFIED = "unverified"
    SUPPORTED = "supported"
    PARTIAL = "partial"
    UNSUPPORTED = "unsupported"


class HypothesisStatus(str, Enum):
    """Lifecycle of a differential hypothesis inside the diagnostic loop."""

    ACTIVE = "active"
    REFUTED = "refuted"
    CONFIRMED = "confirmed"
    PARKED = "parked"


class EdgeType(str, Enum):
    """Typed edges in the EvidenceGraph."""

    SUPPORTED_BY = "supported_by"      # Claim -> Source
    CONTRADICTED_BY = "contradicted_by"  # Claim -> Source (feeds the Challenger)
    INSTANTIATES = "instantiates"      # Source -> GuidelineNode
    REFINES = "refines"                # Claim -> Claim
    REPLACES = "replaces"              # Claim -> Claim
