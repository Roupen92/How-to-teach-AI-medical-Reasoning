"""MEDREASON command-line runner.

    python -m medreason --demo              # offline, zero-setup demo
    python -m medreason "72yo man with..."  # live (needs OPENAI_API_KEY or GEMINI_API_KEY)
    python -m medreason --file case.txt
    echo "case..." | python -m medreason -

Streams the reasoning live, then prints a grounded assessment where every claim is backed by a
verified citation (and shows the claims it deleted for lacking one).
"""

from __future__ import annotations

import argparse
import sys

from .core import FindingStatus, VerifierStatus
from .engine.session import ReasoningSession, SessionEvent, SessionResult

# --------------------------------------------------------------------------- #
# tiny ANSI helper
# --------------------------------------------------------------------------- #


class Style:
    def __init__(self, enabled: bool) -> None:
        self.on = enabled

    def _w(self, code: str, s: str) -> str:
        return f"\033[{code}m{s}\033[0m" if self.on else s

    def bold(self, s): return self._w("1", s)
    def dim(self, s): return self._w("2", s)
    def teal(self, s): return self._w("36", s)
    def amber(self, s): return self._w("33", s)
    def red(self, s): return self._w("31", s)
    def green(self, s): return self._w("32", s)


def _stage_printer(st: Style):
    marks = {
        "intake": "◆", "risk_check": "▲", "problem_rep": "◆", "retrieval": "◆",
        "differential": "◆", "draft": "◆", "verification": "◆", "final": "◆", "refuse": "■",
    }
    def emit(ev: SessionEvent) -> None:
        if ev.stage == "final":
            return  # rendered fully at the end
        m = marks.get(ev.stage, "·")
        color = st.amber if ev.stage in ("risk_check", "refuse") and ev.data and _is_flagged(ev) else st.teal
        line = f"{color(m)} {st.bold(ev.title)}"
        if ev.detail:
            line += st.dim(f"  — {ev.detail}")
        print(line)
    return emit


def _is_flagged(ev: SessionEvent) -> bool:
    return getattr(ev.data, "needs_confirmation", False) or ev.stage == "refuse"


# --------------------------------------------------------------------------- #
# final report
# --------------------------------------------------------------------------- #


def render_report(result: SessionResult, st: Style) -> None:
    print()
    rule = st.dim("─" * 68)
    print(rule)

    if result.refused and result.problem_rep is not None:
        print(st.red("■ Refused to reason — representation too weak; routed back to intake."))
        print(f"  one-liner: {result.problem_rep.one_liner or '(insufficient)'}")
        print(f"  confidence: {result.problem_rep.representation_confidence:.2f}")
        print(rule)
        return

    if result.problem_rep:
        print(st.bold("Problem representation"))
        print("  " + st.teal(result.problem_rep.one_liner))
        print(st.dim(f"  confidence {result.problem_rep.representation_confidence:.2f}"))
        print()

    rev = result.intake_review
    if rev and rev.needs_confirmation:
        print(st.amber(f"▲ Intake check — {len(rev.flagged)} fact(s) to confirm ") + st.dim("(risk-triggered)"))
        for r in rev.reasons:
            print("   " + st.dim("· ") + r)
        print()
    elif rev:
        print(st.green("✓ Intake check — clear, no interruption"))
        print()

    if result.differential:
        print(st.bold("Differential") + st.dim("  (dual-ranked: likelihood / danger)"))
        for h in result.differential:
            cm = st.amber(" can't-miss") if h.cannot_miss else ""
            ts = st.dim(f" · {h.time_sensitivity}") if h.time_sensitivity else ""
            print(f"  {st.dim('likely')} #{h.likely_rank}  {st.dim('danger')} #{h.danger_rank}  {h.label}{cm}{ts}")
        print()

    print(st.bold("Grounded assessment") + st.dim("  (every claim carries a verified citation)"))
    if not result.grounded_claims:
        print("  " + st.dim("(no claim survived verification)"))
    for i, c in enumerate(result.grounded_claims, 1):
        cites = "".join(f"[{x}]" for x in c.kept_citations)
        tag = st.green("✓") if c.status is VerifierStatus.SUPPORTED else st.amber("~")
        print(f"  {tag} {c.text} {st.teal(cites)} {st.dim(f'cov {c.coverage:.2f}')}")
    print()

    if result.dropped_claims:
        valid = set(result.ledger.valid_labels()) if result.ledger else set()
        print(st.bold("Deleted for lack of grounding") + st.dim("  (the anti-hallucination stack at work)"))
        for c in result.dropped_claims:
            if not c.dropped_citations:
                why = "no citation given"
            elif any(x in valid for x in c.dropped_citations):
                why = "cited passage did not support the claim"
            else:
                why = "cited a source that does not exist"
            bad = "".join(f"[{x}]" for x in c.dropped_citations)
            print(f"  {st.red('✗')} {c.text} {st.dim(bad)} {st.red('— ' + why)}")
        print()

    if result.references:
        print(st.bold("References") + st.dim("  (only cited, verified sources)"))
        for e in result.references:
            print(f"  [{e['label']}] {e['title']} ({e.get('year','')}). {st.dim(e.get('url',''))}")
    print(rule)


# --------------------------------------------------------------------------- #
# entry
# --------------------------------------------------------------------------- #


def _read_case(args) -> str:
    if args.file:
        with open(args.file, "r", encoding="utf-8") as fh:
            return fh.read()
    if args.case and args.case != "-":
        return args.case
    if args.case == "-" or (not sys.stdin.isatty()):
        return sys.stdin.read()
    return ""


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="medreason", description="MEDREASON — grounded clinical reasoning (v0).")
    p.add_argument("case", nargs="?", help="case text, or '-' to read stdin")
    p.add_argument("-f", "--file", help="read the case from a file")
    p.add_argument("--demo", action="store_true", help="run the offline demo (no API key needed)")
    p.add_argument("--floor", type=float, default=None, help="problem-representation refuse-to-reason floor")
    p.add_argument("--top-k", type=int, default=5, help="evidence sources to retrieve")
    p.add_argument("--no-color", action="store_true", help="disable ANSI color")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    st = Style(enabled=(not args.no_color) and sys.stdout.isatty())

    if args.demo:
        from .engine.samples import DEMO_CASE_TEXT, demo_session

        print(st.bold("MEDREASON") + st.dim("  · offline demo · mock model + canned evidence"))
        print(st.dim(DEMO_CASE_TEXT))
        print()
        session = demo_session(emit=_stage_printer(st))
        result = session.run(DEMO_CASE_TEXT)
        render_report(result, st)
        return 0

    case_text = _read_case(args)
    if not case_text.strip():
        print(st.red("No case provided.") + " Pass a case string, --file, pipe stdin, or use --demo.", file=sys.stderr)
        return 2

    try:
        from .llm import LiveLLMClient
        from .llm.client import LLMUnavailable
        from .retrieval import PubMedRetriever

        llm = LiveLLMClient()
    except Exception as exc:  # noqa: BLE001
        print(st.red("LLM unavailable: ") + str(exc), file=sys.stderr)
        print(st.dim("Tip: set OPENAI_API_KEY or GEMINI_API_KEY, or run `python -m medreason --demo`."), file=sys.stderr)
        return 2

    kwargs = {"emit": _stage_printer(st), "top_k": args.top_k}
    if args.floor is not None:
        kwargs["representation_floor"] = args.floor
    print(st.bold("MEDREASON") + st.dim(f"  · model {llm.name} · retriever pubmed"))
    print()
    session = ReasoningSession(llm, PubMedRetriever(), **kwargs)
    result = session.run(case_text)
    render_report(result, st)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
