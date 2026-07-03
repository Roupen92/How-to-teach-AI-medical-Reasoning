"""ReasoningSession — orchestrates the v0 slice end to end and streams events.

    intake -> risk check -> problem representation (floor) -> retrieval -> differential
           -> grounded synthesis -> verification -> grounded report

Every stage emits a ``SessionEvent`` so a CLI (or later an SSE UI) can render the deliberation live.
The session owns the per-run ledger and evidence graph (from medreason-core).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from ..core import Case, EvidenceGraph, EvidenceLedger, Hypothesis, ProblemRepresentation
from ..llm import LLMClient
from ..retrieval import Retriever
from .differential import generate_differential
from .intake import IntakeReview, build_case, intake_risk_check
from .problem_rep import REPRESENTATION_FLOOR, RefuseToReason, build_problem_representation
from .verifier import ClaimDraft, VerifiedClaim, ground_and_verify

SYNTHESIS_SYSTEM = (
    "You are an expert clinician writing the ASSESSMENT for a case, grounded strictly in the "
    "provided evidence. Write 3-6 short, decision-relevant statements about the leading assessment "
    "and the immediate next steps. EVERY statement must cite at least one evidence label [N] from "
    "the EVIDENCE list. Do not state anything not supported by a cited passage. Prefer specific, "
    "actionable content. Classify each statement's type."
)

SYNTHESIS_INSTRUCTIONS = """Return a JSON array:
[
  {"text": "<one grounded statement>",
   "claim_type": "dx|therapy|prognosis|numeric|dosing|narrative",
   "citations": ["<evidence label, e.g. 1>", "..."]}
]

DIFFERENTIAL (top): {differential}

EVIDENCE (cite by label):
{evidence}
"""


@dataclass
class SessionEvent:
    stage: str
    title: str
    detail: str = ""
    data: Any = None


@dataclass
class SessionResult:
    case: Case | None = None
    intake_review: IntakeReview | None = None
    problem_rep: ProblemRepresentation | None = None
    refused: bool = False
    differential: list[Hypothesis] = field(default_factory=list)
    grounded_claims: list[VerifiedClaim] = field(default_factory=list)
    dropped_claims: list[VerifiedClaim] = field(default_factory=list)
    references: list[dict] = field(default_factory=list)
    ledger: EvidenceLedger | None = None
    graph: EvidenceGraph | None = None


EmitFn = Callable[[SessionEvent], None]


class ReasoningSession:
    def __init__(
        self,
        llm: LLMClient,
        retriever: Retriever,
        *,
        emit: EmitFn | None = None,
        representation_floor: float = REPRESENTATION_FLOOR,
        top_k: int = 5,
    ) -> None:
        self.llm = llm
        self.retriever = retriever
        self._emit = emit or (lambda e: None)
        self.floor = representation_floor
        self.top_k = top_k

    def _e(self, stage: str, title: str, detail: str = "", data: Any = None) -> None:
        self._emit(SessionEvent(stage=stage, title=title, detail=detail, data=data))

    def run(self, case_text: str) -> SessionResult:
        result = SessionResult(ledger=EvidenceLedger(), graph=EvidenceGraph())

        # 1) intake
        self._e("intake", "Reading the case", "extracting a typed Case")
        case = build_case(case_text, self.llm)
        result.case = case
        self._e("intake", "Case compiled", f"{len(case.facts)} facts", data=case)

        # 2) risk-triggered intake check (non-blocking)
        review = intake_risk_check(case)
        result.intake_review = review
        if review.needs_confirmation:
            self._e("risk_check", "Intake check — confirm surfaced",
                     f"{len(review.flagged)} fact(s) need a glance", data=review)
        else:
            self._e("risk_check", "Intake check — clear", "no interruption", data=review)

        # 3) problem representation (refuse-to-reason floor)
        try:
            rep = build_problem_representation(case, self.llm, floor=self.floor)
        except RefuseToReason as rr:
            result.refused = True
            result.problem_rep = rr.representation
            self._e("refuse", "Refusing to reason",
                    f"representation confidence {rr.representation.representation_confidence:.2f} "
                    f"< floor {rr.floor:.2f} — routing back to intake", data=rr.representation)
            return result
        result.problem_rep = rep
        self._e("problem_rep", "Problem representation", rep.one_liner, data=rep)

        # 4) retrieval into the ledger
        query = self._query(rep)
        sources = self.retriever.search(query, top_k=self.top_k)
        for s in sources:
            result.ledger.add(
                source_kind=s.source_kind.value,
                source_id=s.source_id,
                grounding_strength=s.grounding_strength,
                title=s.title,
                journal=s.journal,
                year=s.year,
                url=s.url,
                summary=s.passage,
                full_text_available=s.full_text_available,
                article_type=s.article_type,
                article_type_raw=s.article_type_raw,
                retrieved_by="synthesis",
            )
        self._e("retrieval", "Evidence retrieved",
                f"{len(sources)} source(s) via {self.retriever.name}", data=result.ledger.all())

        # 5) differential
        differential = generate_differential(case, rep, self.llm)
        result.differential = differential
        self._e("differential", "Differential", f"{len(differential)} hypotheses", data=differential)

        # 6) grounded synthesis draft
        drafts = self._draft(differential, result.ledger)
        self._e("draft", "Drafted assessment", f"{len(drafts)} statement(s)", data=drafts)

        # 7) verification (citation-by-construction + faithfulness)
        verified = ground_and_verify(drafts, result.ledger, result.graph)
        result.grounded_claims = [v for v in verified if v.is_grounded]
        result.dropped_claims = [v for v in verified if not v.is_grounded]
        result.references = result.ledger.public_list()
        self._e("verification", "Grounding & verification",
                f"{len(result.grounded_claims)} grounded, {len(result.dropped_claims)} deleted", data=verified)

        self._e("final", "Grounded assessment", "verified claims only", data=result)
        return result

    # -- helpers ------------------------------------------------------------ #

    def _query(self, rep: ProblemRepresentation) -> str:
        parts = [rep.one_liner] + rep.key_features[:3]
        return " ".join(p for p in parts if p).strip()

    def _draft(self, differential: list[Hypothesis], ledger: EvidenceLedger) -> list[ClaimDraft]:
        dx = "; ".join(f"{h.label} (likely #{h.likely_rank}, danger #{h.danger_rank})"
                       for h in differential[:4])
        evidence = "\n".join(f"[{e.label}] {e.title} ({e.year}). {e.summary[:280]}" for e in ledger.all())
        prompt = SYNTHESIS_INSTRUCTIONS.replace("{differential}", dx).replace("{evidence}", evidence or "(none)")
        data = self.llm.json(task="synthesis", system=SYNTHESIS_SYSTEM, prompt=prompt)
        drafts: list[ClaimDraft] = []
        if isinstance(data, list):
            for i, d in enumerate(data):
                if not isinstance(d, dict):
                    continue
                text = str(d.get("text", "")).strip()
                if not text:
                    continue
                from ..core import ClaimType

                try:
                    ctype = ClaimType(str(d.get("claim_type", "narrative")).strip().lower())
                except ValueError:
                    ctype = ClaimType.NARRATIVE
                cites = [str(c) for c in (d.get("citations") or [])]
                drafts.append(ClaimDraft(text=text, citations=cites, claim_type=ctype, claim_id=f"claim_{i+1}"))
        return drafts
