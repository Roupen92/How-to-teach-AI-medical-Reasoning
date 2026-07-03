"""medreason eval — the first-class evaluation harness + never-events harm veto.

Deterministic, offline, and gated: `python -m medreason.eval --gate` is the CI merge signal.
"""

from __future__ import annotations

from .cases import ALL_EVAL_CASES
from .harness import CaseReport, EvalCase, Scorecard, evaluate, run_eval_case
from .never_events import DEFAULT_REGISTRY, NeverEvent, Violation, run_registry

__all__ = [
    "ALL_EVAL_CASES",
    "EvalCase",
    "CaseReport",
    "Scorecard",
    "evaluate",
    "run_eval_case",
    "Violation",
    "NeverEvent",
    "run_registry",
    "DEFAULT_REGISTRY",
]
