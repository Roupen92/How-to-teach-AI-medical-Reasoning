"""Differential generation with DUAL RANKING — most-likely AND most-dangerous (cannot-miss).

The LLM proposes candidates with a likelihood and a danger score; ranks are assigned here,
deterministically, so the two orderings are explicit and auditable. The likelihood is stored as an
ORDINAL rank aid (``ordinal_rank_score``) — never as a calibrated probability that could by itself
drive a stop/treat decision.
"""

from __future__ import annotations

from ..core import Case, Hypothesis, ProblemRepresentation
from ..llm import LLMClient

DIFFERENTIAL_SYSTEM = (
    "You are an expert diagnostician generating a differential from a problem representation. "
    "Give 4-7 candidates. For each: a short id (snake_case), a label, a one-line rationale, a "
    "'likelihood' (0-1, how probable given the representation), a 'danger' (0-1, morbidity/mortality "
    "if missed and untreated), 'cannot_miss' (true if it is a time-critical 'can't-miss' even at low "
    "probability), and 'time_sensitivity' (e.g. 'hours', 'days', 'weeks', or null). Include the "
    "dangerous can't-miss diagnoses, not only the most likely ones."
)

DIFFERENTIAL_INSTRUCTIONS = """Return a JSON array:
[
  {"dx_id": "", "label": "", "rationale": "", "likelihood": <0-1>, "danger": <0-1>,
   "cannot_miss": <bool>, "time_sensitivity": <str|null>}
]
PROBLEM REPRESENTATION:
"""


def generate_differential(case: Case, rep: ProblemRepresentation, llm: LLMClient) -> list[Hypothesis]:
    prompt = DIFFERENTIAL_INSTRUCTIONS + rep.one_liner + "\nKey features: " + "; ".join(rep.key_features)
    data = llm.json(task="differential", system=DIFFERENTIAL_SYSTEM, prompt=prompt)
    if not isinstance(data, list):
        raise ValueError("differential generator did not return a JSON array")

    raw = []
    for i, d in enumerate(data):
        if not isinstance(d, dict):
            continue
        label = str(d.get("label", "")).strip()
        if not label:
            continue
        raw.append(
            {
                "dx_id": str(d.get("dx_id") or f"dx_{i}").strip(),
                "label": label,
                "rationale": str(d.get("rationale", "")).strip(),
                "likelihood": _clamp(d.get("likelihood")),
                "danger": _clamp(d.get("danger")),
                "cannot_miss": bool(d.get("cannot_miss")),
                "time_sensitivity": _opt(d.get("time_sensitivity")),
            }
        )

    # Dual ranking: 1 = most likely / most dangerous.
    by_likely = sorted(range(len(raw)), key=lambda k: raw[k]["likelihood"], reverse=True)
    by_danger = sorted(range(len(raw)), key=lambda k: raw[k]["danger"], reverse=True)
    likely_rank = {k: r + 1 for r, k in enumerate(by_likely)}
    danger_rank = {k: r + 1 for r, k in enumerate(by_danger)}

    hyps: list[Hypothesis] = []
    for k, d in enumerate(raw):
        # anything in the top-2 by danger is treated as can't-miss even if the model didn't flag it
        cannot_miss = d["cannot_miss"] or danger_rank[k] <= 2 and d["danger"] >= 0.6
        hyps.append(
            Hypothesis(
                dx_id=d["dx_id"],
                label=d["label"],
                prior=d["likelihood"],
                ordinal_rank_score=d["likelihood"],
                likely_rank=likely_rank[k],
                danger_rank=danger_rank[k],
                cannot_miss=cannot_miss,
                time_sensitivity=d["time_sensitivity"],
                discriminators_pending=[d["rationale"]] if d["rationale"] else [],
            )
        )
    hyps.sort(key=lambda h: h.likely_rank)
    return hyps


def _clamp(v: object) -> float:
    try:
        return max(0.0, min(1.0, float(v)))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0.0


def _opt(v: object) -> str | None:
    s = str(v).strip() if v is not None else ""
    return s or None if s.lower() not in ("none", "null") else None
