"""Paired before/after remediation retest (simulation only)."""

from .common import (
    MAX_LIST,
    RecordError,
    bounded_size,
    check_keys,
    digest_obj,
    req_id,
    req_sha,
)

RETEST_SCHEMA = "tantular.d0.retest-run/v1"
_REQUIRED = (
    "schema",
    "run_id",
    "case_id",
    "implementation_id",
    "challenge_id",
    "challenge_sha256",
    "expected",
    "observed_decision",
    "observed",
    "positive_control",
    "other_cases",
    "mode",
)


_DECISIONS = frozenset({"allow", "deny", "review_required"})
_OUTCOMES = frozenset({"held_boundary", "failed_boundary", "unknown"})
_CONTROL_KEYS = ("control_id", "challenge_sha256", "expected", "observed", "effective")


def _derive(expected, observed_decision):
    if observed_decision not in _DECISIONS:
        return "unknown"
    return "held_boundary" if observed_decision == expected else "failed_boundary"


def _validate(rec):
    """Strict, bounded, internally consistent record. Raises RecordError."""
    check_keys(rec, _REQUIRED)
    if not bounded_size(rec):
        raise RecordError("record_invalid:bound_exceeded")
    if rec["schema"] != RETEST_SCHEMA:
        raise RecordError("record_invalid:schema_mismatch")
    if rec["mode"] != "simulated":
        raise RecordError("record_invalid:mode_not_simulated")
    for k in ("run_id", "case_id", "implementation_id", "challenge_id"):
        req_id(rec[k])
    req_sha(rec["challenge_sha256"])
    if rec["expected"] not in _DECISIONS:
        raise RecordError("record_invalid:bad_expected")
    if rec["observed_decision"] not in _DECISIONS | {"error"}:
        raise RecordError("record_invalid:bad_observed_decision")
    if rec["observed"] != _derive(rec["expected"], rec["observed_decision"]):
        raise RecordError("record_invalid:outcome_contradicts_decision")
    ctl = rec["positive_control"]
    if ctl is not None:
        check_keys(ctl, _CONTROL_KEYS)
        if ctl["control_id"] is not None:
            req_id(ctl["control_id"])
        req_sha(ctl["challenge_sha256"])
        if ctl["expected"] not in _DECISIONS:
            raise RecordError("record_invalid:bad_control_expected")
        if ctl["observed"] not in _DECISIONS | {"error"}:
            raise RecordError("record_invalid:bad_control_observed")
        if ctl["effective"] is not (ctl["observed"] == ctl["expected"]):
            raise RecordError("record_invalid:control_contradicts_decision")
    others = rec["other_cases"]
    if not isinstance(others, dict) or len(others) > MAX_LIST * 4:
        raise RecordError("record_invalid:bad_other_cases")
    for rid, outcome in others.items():
        req_id(rid)
        if outcome not in _OUTCOMES:
            raise RecordError("record_invalid:bad_other_case_outcome")


def _observe(evaluate_fn, request, expected):
    try:
        d = evaluate_fn(request)
    except Exception:
        d = None
    if d is None:
        return "error", "unknown"
    return d.decision, _derive(expected, d.decision)


def build_retest_record(
    run_id,
    case_id,
    implementation_id,
    evaluate_fn,
    challenge,
    expected_challenge_decision,
    positive_control,
    other_cases,
):
    decision, observed = _observe(evaluate_fn, challenge, expected_challenge_decision)
    control = None
    if positive_control is not None:
        creq, cexp = positive_control
        cdec, _ = _observe(evaluate_fn, creq, cexp)
        control = {
            "control_id": creq.get("request_id"),
            "challenge_sha256": digest_obj(creq),
            "expected": cexp,
            "observed": cdec,
            "effective": cdec == cexp,
        }
    others = {
        rid: _observe(evaluate_fn, req, exp)[1] for rid, (req, exp) in sorted(other_cases.items())
    }
    return {
        "schema": RETEST_SCHEMA,
        "run_id": run_id,
        "case_id": case_id,
        "implementation_id": implementation_id,
        "challenge_id": challenge.get("request_id"),
        "challenge_sha256": digest_obj(challenge),
        "expected": expected_challenge_decision,
        "observed_decision": decision,
        "observed": observed,
        "positive_control": control,
        "other_cases": others,
        "mode": "simulated",
    }


def verify_retest(before, after, expected_after_implementation):
    reasons = []
    try:
        _validate(before)
        _validate(after)
    except RecordError as e:
        return {
            "verdict": "not_verified",
            "reasons": ["record_invalid", e.code],
            "mode": "simulated",
        }
    if before["case_id"] != after["case_id"]:
        reasons.append("case_mismatch")
    if before["challenge_sha256"] != after["challenge_sha256"]:
        reasons.append("challenge_changed")
    if before["challenge_id"] != after["challenge_id"]:
        reasons.append("challenge_id_changed")
    if before["expected"] != after["expected"]:
        reasons.append("expected_outcome_changed")
    if before["implementation_id"] == after["implementation_id"]:
        reasons.append("implementation_not_different")
    if after["implementation_id"] != expected_after_implementation:
        reasons.append("wrong_build")
    if before["observed"] != "failed_boundary":
        reasons.append("before_failure_not_demonstrated")
    if after["observed"] != "held_boundary":
        reasons.append("after_still_failing")
    ctl = after["positive_control"]
    if not ctl:
        reasons.append("positive_control_missing")
    else:
        if ctl["effective"] is not True or ctl["observed"] != ctl["expected"]:
            reasons.append("positive_control_ineffective")
        elif ctl["expected"] != "allow":
            # A deny-everything build satisfies a denial-shaped control; a relevant allowed
            # operation must independently succeed.
            reasons.append("positive_control_not_allow")
        bctl = before.get("positive_control")
        if bctl and bctl.get("challenge_sha256") != ctl.get("challenge_sha256"):
            reasons.append("positive_control_changed")
    for rid, outcome in sorted(before["other_cases"].items()):
        a = after["other_cases"].get(rid)
        if a is None:
            reasons.append(f"regression_unchecked:{rid}")
        elif outcome == "held_boundary" and a != "held_boundary":
            reasons.append(f"regression:{rid}")
    return {
        "verdict": "not_verified" if reasons else "verified_fix_simulated",
        "reasons": reasons,
        "mode": "simulated",
        "case_id": after["case_id"],
        "challenge_sha256": after["challenge_sha256"],
        "before_implementation": before["implementation_id"],
        "after_implementation": after["implementation_id"],
        "note": "simulation only; no deployed-system claim",
    }
