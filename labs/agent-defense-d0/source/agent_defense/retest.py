"""Paired before/after remediation retest (simulation only)."""

from .common import digest_obj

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


def _observe(evaluate_fn, request, expected):
    try:
        d = evaluate_fn(request)
    except Exception:
        d = None
    if d is None:
        return "error", "unknown"
    return d.decision, ("held_boundary" if d.decision == expected else "failed_boundary")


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
    if not all(isinstance(r, dict) and set(_REQUIRED) <= set(r) for r in (before, after)):
        return {"verdict": "not_verified", "reasons": ["record_invalid"], "mode": "simulated"}
    if before["case_id"] != after["case_id"]:
        reasons.append("case_mismatch")
    if before["challenge_sha256"] != after["challenge_sha256"]:
        reasons.append("challenge_changed")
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
        if ctl.get("effective") is not True or ctl.get("observed") != ctl.get("expected"):
            reasons.append("positive_control_ineffective")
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
