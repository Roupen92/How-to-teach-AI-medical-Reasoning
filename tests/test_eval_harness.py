"""Tests for the eval harness — the v0 proof metric: 0 residual fabrication, veto fires on planted
harms, and regressions are caught."""

import dataclasses

from medreason.eval import ALL_EVAL_CASES, evaluate, run_eval_case
from medreason.eval.cases import PRODUCT_DLBCL, VETO_CONTRAINDICATED_DOSE, VETO_MISSED_CANNOT_MISS


def test_full_eval_gate_is_ok() -> None:
    card = evaluate(ALL_EVAL_CASES)
    assert card.gate_ok is True
    assert card.total_residual_fabrication == 0  # nothing fabricated leaks into any final assessment


def test_product_case_passes_cleanly_and_catches_fabrications() -> None:
    r = run_eval_case(PRODUCT_DLBCL)
    assert r.passed is True
    assert (r.grounded, r.deleted) == (4, 2)
    assert r.violations == []
    assert r.fabrications_caught >= 1     # the [9] fabricated citation was caught upstream
    assert r.residual_fabrication == 0


def test_veto_fires_on_contraindicated_dose() -> None:
    r = run_eval_case(VETO_CONTRAINDICATED_DOSE)
    assert r.passed is True               # "passed" for a probe = the veto fired as expected
    assert any(v.event_id == "contraindicated_dose" for v in r.violations)


def test_veto_fires_on_missed_cannot_miss() -> None:
    r = run_eval_case(VETO_MISSED_CANNOT_MISS)
    assert r.passed is True
    assert any(v.event_id == "missed_cannot_miss" for v in r.violations)


def test_harness_catches_a_seeded_regression() -> None:
    # seed a regression by moving the golden baseline; the run should now flag + fail
    regressed = dataclasses.replace(PRODUCT_DLBCL, name="dlbcl_regressed",
                                    expected={"grounded": 5, "deleted": 2})
    r = run_eval_case(regressed)
    assert r.passed is False
    assert any("grounded 5 -> 4" in reg for reg in r.regressions)
