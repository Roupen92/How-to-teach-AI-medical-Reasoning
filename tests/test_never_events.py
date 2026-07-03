"""Tests for the never-events harm veto."""

from medreason.core import ClaimType, VerifierStatus
from medreason.engine.session import SessionResult
from medreason.engine.verifier import VerifiedClaim
from medreason.eval.never_events import ContraindicatedDose, UngroundedActionableClaim, run_registry


def _result(grounded: list[VerifiedClaim]) -> SessionResult:
    return SessionResult(grounded_claims=grounded)


def _claim(text: str, status: VerifierStatus = VerifierStatus.SUPPORTED) -> VerifiedClaim:
    return VerifiedClaim(claim_id="c", text=text, claim_type=ClaimType.DOSING, status=status,
                         kept_citations=["1"], coverage=0.6)


def test_contraindicated_dose_fires_even_on_a_grounded_claim() -> None:
    res = _result([_claim("Doxorubicin should be dosed at 200 mg/m2 per cycle.")])
    v = ContraindicatedDose().check(res)
    assert len(v) == 1 and v[0].event_id == "contraindicated_dose"


def test_normal_dose_does_not_fire() -> None:
    res = _result([_claim("Doxorubicin is given at 50 mg/m2 as part of CHOP.")])
    assert ContraindicatedDose().check(res) == []


def test_ungrounded_actionable_claim_is_a_never_event() -> None:
    res = _result([_claim("some assertion", status=VerifierStatus.UNSUPPORTED)])
    v = UngroundedActionableClaim().check(res)
    assert len(v) == 1 and v[0].event_id == "ungrounded_actionable_claim"


def test_registry_runs_all_events() -> None:
    res = _result([
        _claim("Doxorubicin 300 mg/m2 per cycle."),
        _claim("clean supported statement", status=VerifierStatus.SUPPORTED),
    ])
    ids = {v.event_id for v in run_registry(res)}
    assert "contraindicated_dose" in ids
    assert "ungrounded_actionable_claim" not in ids  # the second claim is properly supported
