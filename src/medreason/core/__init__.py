"""medreason-core — the shared, single-owner state layer.

Every engine and plugin depends on this package; it owns the Case, the evidence layer, and the
schemas. Nothing here contains LLM logic — it is pure, deterministic, trivially testable.
"""

from __future__ import annotations

from .enums import (
    ClaimType,
    EdgeType,
    FindingStatus,
    GroundingStrength,
    HypothesisStatus,
    ReasoningMode,
    SourceKind,
    VerifierStatus,
)
from .evidence_graph import Claim, Edge, EvidenceGraph, Source
from .ledger import EvidenceEntry, EvidenceLedger
from .schemas import (
    Case,
    ConfirmedDx,
    Demographics,
    DDIGateResult,
    DosingGuardResult,
    DrugDose,
    Evidence,
    Finding,
    Hypothesis,
    InjectionScanResult,
    LRUpdate,
    Outcome,
    ProblemRepresentation,
    Provenance,
    Recommendation,
    Regimen,
    StagedCaseState,
    TimelineEvent,
    Treatment,
)

__all__ = [
    # enums
    "ClaimType",
    "EdgeType",
    "FindingStatus",
    "GroundingStrength",
    "HypothesisStatus",
    "ReasoningMode",
    "SourceKind",
    "VerifierStatus",
    # evidence layer
    "Claim",
    "Edge",
    "EvidenceGraph",
    "Source",
    "EvidenceEntry",
    "EvidenceLedger",
    # schemas
    "Case",
    "ConfirmedDx",
    "Demographics",
    "DDIGateResult",
    "DosingGuardResult",
    "DrugDose",
    "Evidence",
    "Finding",
    "Hypothesis",
    "InjectionScanResult",
    "LRUpdate",
    "Outcome",
    "ProblemRepresentation",
    "Provenance",
    "Recommendation",
    "Regimen",
    "StagedCaseState",
    "TimelineEvent",
    "Treatment",
]
