"""Problem representation (Bordage) — the one-liner + semantic qualifiers, built BEFORE any
differential. Below a confidence floor the engine REFUSES TO REASON and routes back to intake
rather than building a differential on a shaky representation."""

from __future__ import annotations

from ..core import Case, ProblemRepresentation
from ..llm import LLMClient

REPRESENTATION_FLOOR = 0.5

PROBLEM_REP_SYSTEM = (
    "You are an expert diagnostician building a PROBLEM REPRESENTATION before any differential. "
    "Produce an abstract one-liner using semantic qualifiers (paired abstract descriptors such as "
    "acute/chronic, unilateral/bilateral, proximal/distal, localized/diffuse). List the key "
    "features that most constrain the differential and the pertinent negatives. Set "
    "representation_confidence (0-1): low if the case is too sparse or ambiguous to represent well."
)

PROBLEM_REP_INSTRUCTIONS = """Return JSON:
{
  "one_liner": "<e.g. 'elderly man with subacute, constitutional, painless progressive lymphadenopathy'>",
  "semantic_qualifiers": {"tempo": "acute|subacute|chronic", "distribution": "...", "...": "..."},
  "key_features": ["..."],
  "pertinent_negatives": ["..."],
  "representation_confidence": <0-1>
}
CASE FACTS:
"""


class RefuseToReason(Exception):
    """Raised when the problem representation is too weak to reason on. Carries the partial rep."""

    def __init__(self, representation: ProblemRepresentation, floor: float) -> None:
        self.representation = representation
        self.floor = floor
        super().__init__(
            f"representation_confidence {representation.representation_confidence:.2f} "
            f"below floor {floor:.2f} — routing back to intake"
        )


def _case_digest(case: Case) -> str:
    lines = [f"Presenting problem: {case.presenting_problem}"]
    if case.demographics.age or case.demographics.sex:
        lines.append(f"Demographics: age={case.demographics.age}, sex={case.demographics.sex}")
    for f in case.facts:
        q = f" [{', '.join(f.semantic_qualifiers)}]" if f.semantic_qualifiers else ""
        lines.append(f"- ({f.status.value}) {f.type}: {f.value}{q}")
    if case.unknowns:
        lines.append("Not established: " + "; ".join(case.unknowns))
    return "\n".join(lines)


def build_problem_representation(
    case: Case, llm: LLMClient, floor: float = REPRESENTATION_FLOOR
) -> ProblemRepresentation:
    data = llm.json(task="problem_rep", system=PROBLEM_REP_SYSTEM,
                    prompt=PROBLEM_REP_INSTRUCTIONS + _case_digest(case))
    if not isinstance(data, dict):
        raise ValueError("problem-rep builder did not return a JSON object")
    rep = ProblemRepresentation(
        one_liner=str(data.get("one_liner", "")).strip(),
        semantic_qualifiers={str(k): str(v) for k, v in (data.get("semantic_qualifiers") or {}).items()},
        key_features=[str(x) for x in (data.get("key_features") or [])],
        pertinent_negatives=[str(x) for x in (data.get("pertinent_negatives") or [])],
        representation_confidence=_clamp(data.get("representation_confidence")),
    )
    if not rep.meets_floor(floor):
        raise RefuseToReason(rep, floor)
    return rep


def _clamp(v: object) -> float:
    try:
        return max(0.0, min(1.0, float(v)))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0.0
