"""Eval CLI:  python -m medreason.eval [--gate]

Prints a scorecard over the eval set. With --gate it exits non-zero when the gate fails — wire that
into CI so no merge can regress accuracy, leak a fabricated citation, or trip a never-event.
"""

from __future__ import annotations

import argparse
import sys

from .cases import ALL_EVAL_CASES
from .harness import Scorecard, evaluate


def _c(on: bool, code: str, s: str) -> str:
    return f"\033[{code}m{s}\033[0m" if on else s


def render(card: Scorecard, color: bool) -> None:
    green = lambda s: _c(color, "32", s)
    red = lambda s: _c(color, "31", s)
    amber = lambda s: _c(color, "33", s)
    dim = lambda s: _c(color, "2", s)
    bold = lambda s: _c(color, "1", s)

    print(bold("MEDREASON eval") + dim("  · deterministic · offline"))
    print(dim("─" * 78))
    print(dim(f"{'case':30} {'kind':11} {'grounded':>8} {'deleted':>7} {'caught':>6} {'residual':>8}  result"))
    for r in card.reports:
        status = green("PASS") if r.passed else red("FAIL")
        row = (f"{r.name:30} {r.kind:11} {r.grounded:>8} {r.deleted:>7} "
               f"{r.fabrications_caught:>6} {r.residual_fabrication:>8}  {status}")
        print(row)
        for v in r.violations:
            tag = "veto ✓ caught" if r.kind == "veto_probe" else "VIOLATION"
            col = green if r.kind == "veto_probe" else red
            print("   " + col(f"· {tag}: {v.event_id} — {v.detail}"))
        for reg in r.regressions:
            print("   " + amber(f"· regression: {reg}"))
    print(dim("─" * 78))
    print(f"residual fabricated-citations in output: {bold(str(card.total_residual_fabrication))}  "
          f"(target 0)")
    verdict = green("GATE OK — safe to merge") if card.gate_ok else red("GATE FAILED — do not merge")
    print(bold(verdict))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="medreason.eval", description="Run the MEDREASON eval + harm veto.")
    ap.add_argument("--gate", action="store_true", help="exit non-zero if the gate fails (CI mode)")
    ap.add_argument("--no-color", action="store_true")
    args = ap.parse_args(argv)

    color = (not args.no_color) and sys.stdout.isatty()
    card = evaluate(ALL_EVAL_CASES)
    render(card, color)
    if args.gate and not card.gate_ok:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
