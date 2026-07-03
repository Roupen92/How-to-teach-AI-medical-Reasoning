"""medreason engine — the v0 reasoning slice built on medreason-core.

Flow: intake (+ risk-triggered check) -> problem representation (refuse-to-reason floor) ->
retrieval into the evidence ledger -> dual-ranked differential -> grounded, verified synthesis
(citation-faithfulness + citation-by-construction). Orchestrated by ``ReasoningSession``.
"""

from __future__ import annotations

from .differential import generate_differential
from .intake import IntakeReview, build_case, intake_risk_check
from .problem_rep import REPRESENTATION_FLOOR, RefuseToReason, build_problem_representation
from .session import ReasoningSession, SessionEvent, SessionResult
from .verifier import ClaimDraft, VerifiedClaim, enforce_citation_labels, ground_and_verify

__all__ = [
    "build_case",
    "intake_risk_check",
    "IntakeReview",
    "build_problem_representation",
    "REPRESENTATION_FLOOR",
    "RefuseToReason",
    "generate_differential",
    "ground_and_verify",
    "enforce_citation_labels",
    "ClaimDraft",
    "VerifiedClaim",
    "ReasoningSession",
    "SessionEvent",
    "SessionResult",
]
