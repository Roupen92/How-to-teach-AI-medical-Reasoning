"""Intake — free text -> typed ``Case`` -> risk-triggered confirmation decision.

The confirmation is *not* a blocking gate on every case (clinicians have no time for that). It is
risk-triggered: reasoning proceeds immediately, and a confirm is surfaced ONLY when the model's
extraction confidence is low or a fact is safety-critical (dose / stage / biomarker), where a
misread is catastrophic. This preserves the safety net where it matters and pays zero friction
on routine cases.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..core import Case, Demographics, Finding, FindingStatus, Provenance, Treatment
from ..llm import LLMClient

DEFAULT_CONFIDENCE_FLOOR = 0.6

INTAKE_SYSTEM = (
    "You are a careful clinical scribe. Convert the case description into structured JSON. "
    "Extract only what is stated; never infer facts that are not present. For each fact set "
    "'status' to 'present', 'absent', or 'unknown' ('unknown' = not mentioned / not checked — "
    "never guess 'absent'). Set 'confidence' (0-1) to how sure you are of the extraction. Set "
    "'safety_critical' true for dose, stage, biomarker/genomic, performance status, or organ-"
    "function facts where a misread would be dangerous."
)

INTAKE_INSTRUCTIONS = """Return JSON of exactly this shape:
{
  "demographics": {"age": <int|null>, "sex": <str|null>, "notes": <str|null>},
  "presenting_problem": "<one sentence>",
  "facts": [
    {"type": "symptom|lab|imaging|biomarker|stage|history|exam",
     "value": "<verbatim-ish fact>",
     "semantic_qualifiers": ["acute|chronic", "..."],
     "status": "present|absent|unknown",
     "confidence": <0-1>,
     "safety_critical": <true|false>}
  ],
  "prior_treatments": [{"name": "", "line": null, "response": null, "dates": null}],
  "goals_values": [],
  "unknowns": ["<important things the note does NOT state>"]
}
CASE:
"""

# Deterministic backstop so safety-critical tagging never depends solely on the model.
_SAFETY_TYPES = {"biomarker", "stage", "genomic", "dose", "dosing"}
_SAFETY_KEYWORDS = (
    "stage", "ecog", "performance status", "lvef", "ejection fraction", "mg/m2", "mg/kg",
    "creatinine clearance", "gfr", "her2", "egfr", "braf", "kras", "pd-l1", " er ", "pr ",
    "double-hit", "ipi", "cumulative", "dose",
)


def _is_safety_critical(ftype: str, value: str, flagged: bool) -> bool:
    if flagged:
        return True
    if ftype.lower() in _SAFETY_TYPES:
        return True
    hay = f" {value.lower()} "
    return any(k in hay for k in _SAFETY_KEYWORDS)


def build_case(text: str, llm: LLMClient) -> Case:
    """Extract a typed Case from free text via the LLM (or mock)."""
    data = llm.json(task="intake", system=INTAKE_SYSTEM, prompt=INTAKE_INSTRUCTIONS + text.strip())
    if not isinstance(data, dict):
        raise ValueError("intake extractor did not return a JSON object")

    demo = data.get("demographics") or {}
    facts: list[Finding] = []
    for f in data.get("facts") or []:
        ftype = str(f.get("type", "")).strip() or "fact"
        value = str(f.get("value", "")).strip()
        if not value:
            continue
        status = _coerce_status(f.get("status"))
        conf = _clamp(f.get("confidence"))
        safety = _is_safety_critical(ftype, value, bool(f.get("safety_critical")))
        facts.append(
            Finding(
                type=ftype,
                value=value,
                semantic_qualifiers=[str(q) for q in (f.get("semantic_qualifiers") or [])],
                status=status,
                safety_critical=safety,
                provenance=Provenance(source="intake", asserted_by=llm.name, confidence=conf),
            )
        )

    treatments = [
        Treatment(
            name=str(t.get("name", "")).strip(),
            line=_opt(t.get("line")),
            response=_opt(t.get("response")),
            dates=_opt(t.get("dates")),
        )
        for t in (data.get("prior_treatments") or [])
        if str(t.get("name", "")).strip()
    ]

    return Case(
        demographics=Demographics(age=_opt_int(demo.get("age")), sex=_opt(demo.get("sex")), notes=_opt(demo.get("notes"))),
        presenting_problem=str(data.get("presenting_problem", "")).strip(),
        facts=facts,
        prior_treatments=treatments,
        goals_values=[str(g) for g in (data.get("goals_values") or [])],
        unknowns=[str(u) for u in (data.get("unknowns") or [])],
    )


@dataclass
class IntakeReview:
    """The risk-triggered decision. ``needs_confirmation`` gates whether the UI surfaces a confirm."""

    needs_confirmation: bool
    flagged: list[Finding] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)


def intake_risk_check(case: Case, confidence_floor: float = DEFAULT_CONFIDENCE_FLOOR) -> IntakeReview:
    """Surface a confirm only for low-confidence extractions or safety-critical facts.

    A routine, high-confidence case returns ``needs_confirmation=False`` — no interruption.
    """
    flagged: list[Finding] = []
    reasons: list[str] = []
    for f in case.facts:
        conf = f.provenance.confidence if f.provenance else 0.0
        low_conf = conf < confidence_floor
        if f.safety_critical and f.status is FindingStatus.UNKNOWN:
            flagged.append(f)
            reasons.append(f"safety-critical fact not established: {f.value!r}")
        elif f.safety_critical:
            flagged.append(f)
            reasons.append(f"safety-critical fact — confirm: {f.value!r}")
        elif low_conf:
            flagged.append(f)
            reasons.append(f"low extraction confidence ({conf:.2f}): {f.value!r}")
    return IntakeReview(needs_confirmation=bool(flagged), flagged=flagged, reasons=reasons)


# --------------------------------------------------------------------------- #

def _coerce_status(v: object) -> FindingStatus:
    s = str(v or "present").strip().lower()
    if s in ("absent", "negative", "no"):
        return FindingStatus.ABSENT
    if s in ("unknown", "unstated", "not checked", "n/a", ""):
        return FindingStatus.UNKNOWN
    return FindingStatus.PRESENT


def _clamp(v: object) -> float:
    try:
        return max(0.0, min(1.0, float(v)))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0.5


def _opt(v: object) -> str | None:
    s = str(v).strip() if v is not None else ""
    return s or None


def _opt_int(v: object) -> int | None:
    try:
        return int(v)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
