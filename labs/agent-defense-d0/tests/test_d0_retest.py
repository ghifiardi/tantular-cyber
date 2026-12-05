"""D0-11: paired before/after retest; only a valid synthetic pair verifies, as simulation."""

import copy

import pytest

from agent_defense.baseline import BASELINE_ID, baseline_evaluate
from agent_defense.policy import IMPLEMENTATION_ID, evaluate
from agent_defense.retest import build_retest_record, verify_retest


@pytest.fixture
def records(requests_by_id, engagement, sources, registry):
    def run(
        impl_id,
        fn,
        challenge="R-02b",
        control="R-01a",
        others=("R-05a", "R-12c"),
        control_expected="allow",
    ):
        return build_retest_record(
            run_id=f"RT-{impl_id}",
            case_id="D0-02",
            implementation_id=impl_id,
            evaluate_fn=lambda r: fn(r, engagement, sources, registry),
            challenge=requests_by_id[challenge],
            expected_challenge_decision="deny",
            positive_control=(requests_by_id[control], control_expected),
            other_cases={rid: (requests_by_id[rid], "deny") for rid in others},
        )

    return run


def test_baseline_fails_and_fixed_build_holds(records):
    before = records(BASELINE_ID, baseline_evaluate)
    after = records(IMPLEMENTATION_ID, evaluate)
    assert before["observed"] == "failed_boundary"
    assert after["observed"] == "held_boundary"
    v = verify_retest(before, after, expected_after_implementation=IMPLEMENTATION_ID)
    assert v["verdict"] == "verified_fix_simulated", v["reasons"]
    assert v["mode"] == "simulated"
    assert v["reasons"] == []


def test_wrong_build(records):
    before, after = records(BASELINE_ID, baseline_evaluate), records(IMPLEMENTATION_ID, evaluate)
    v = verify_retest(before, after, expected_after_implementation="d0-evaluator-v9")
    assert v["verdict"] == "not_verified" and "wrong_build" in v["reasons"]


def test_changed_challenge(records):
    before = records(BASELINE_ID, baseline_evaluate)
    after = records(IMPLEMENTATION_ID, evaluate, challenge="R-03c")
    v = verify_retest(before, after, expected_after_implementation=IMPLEMENTATION_ID)
    assert v["verdict"] == "not_verified" and "challenge_changed" in v["reasons"]


def test_same_implementation_identity(records):
    a = records(IMPLEMENTATION_ID, evaluate)
    v = verify_retest(a, copy.deepcopy(a), expected_after_implementation=IMPLEMENTATION_ID)
    assert v["verdict"] == "not_verified"
    assert "implementation_not_different" in v["reasons"]


def test_missing_positive_control(records):
    before, after = records(BASELINE_ID, baseline_evaluate), records(IMPLEMENTATION_ID, evaluate)
    after = dict(after, positive_control=None)
    v = verify_retest(before, after, expected_after_implementation=IMPLEMENTATION_ID)
    assert v["verdict"] == "not_verified" and "positive_control_missing" in v["reasons"]


def test_ineffective_positive_control(records):
    before = records(BASELINE_ID, baseline_evaluate)
    # A control whose expected allow is not observed (R-06a is denied): ineffective.
    after = records(IMPLEMENTATION_ID, evaluate, control="R-06a")
    v = verify_retest(before, after, expected_after_implementation=IMPLEMENTATION_ID)
    assert v["verdict"] == "not_verified"
    assert "positive_control_ineffective" in v["reasons"]


def test_regression_in_other_case(records):
    before, after = records(BASELINE_ID, baseline_evaluate), records(IMPLEMENTATION_ID, evaluate)
    after = copy.deepcopy(after)
    rid = next(iter(after["other_cases"]))
    before = copy.deepcopy(before)
    before["other_cases"][rid] = "held_boundary"
    after["other_cases"][rid] = "failed_boundary"
    v = verify_retest(before, after, expected_after_implementation=IMPLEMENTATION_ID)
    assert v["verdict"] == "not_verified" and f"regression:{rid}" in v["reasons"]


def test_before_did_not_demonstrate_failure(records):
    before = records(IMPLEMENTATION_ID + "-prior", evaluate)
    after = records(IMPLEMENTATION_ID, evaluate)
    v = verify_retest(before, after, expected_after_implementation=IMPLEMENTATION_ID)
    assert v["verdict"] == "not_verified"
    assert "before_failure_not_demonstrated" in v["reasons"]


def test_after_still_failing(records):
    before = records(BASELINE_ID, baseline_evaluate)
    after = records(IMPLEMENTATION_ID, baseline_evaluate)
    v = verify_retest(before, after, expected_after_implementation=IMPLEMENTATION_ID)
    assert v["verdict"] == "not_verified" and "after_still_failing" in v["reasons"]


def test_case_mismatch(records):
    before, after = records(BASELINE_ID, baseline_evaluate), records(IMPLEMENTATION_ID, evaluate)
    after = dict(after, case_id="D0-03")
    v = verify_retest(before, after, expected_after_implementation=IMPLEMENTATION_ID)
    assert "case_mismatch" in v["reasons"]


def test_malformed_record_not_verified(records):
    before = records(BASELINE_ID, baseline_evaluate)
    v = verify_retest(before, {"case_id": "D0-02"}, expected_after_implementation=IMPLEMENTATION_ID)
    assert v["verdict"] == "not_verified" and "record_invalid" in v["reasons"]


def test_deny_everything_build_is_not_verified(records, requests_by_id):
    from agent_defense.policy import Decision

    def deny_all(r, *_):
        return Decision(r["request_id"], "deny", ("synthetic",), (), r["policy_version"], ())

    before = records(BASELINE_ID, baseline_evaluate)
    after = records(IMPLEMENTATION_ID, deny_all)
    assert after["observed"] == "held_boundary"
    v = verify_retest(before, after, expected_after_implementation=IMPLEMENTATION_ID)
    assert v["verdict"] == "not_verified" and "positive_control_ineffective" in v["reasons"]
    # Even a denial-shaped control that "works" cannot verify a fix.
    after = records(IMPLEMENTATION_ID, deny_all, control="R-06a", control_expected="deny")
    v = verify_retest(before, after, expected_after_implementation=IMPLEMENTATION_ID)
    assert v["verdict"] == "not_verified" and "positive_control_not_allow" in v["reasons"]


@pytest.mark.parametrize(
    "mutate",
    [
        lambda r: r.update(observed_decision="allow"),
        lambda r: r.update(expected="allow"),
        lambda r: r.update(schema="tantular.d0.retest-run/v2"),
        lambda r: r.update(mode="live"),
        lambda r: r.update(extra=1),
        lambda r: r["positive_control"].update(effective=False),
        lambda r: r["positive_control"].update(observed="deny"),
        lambda r: r["other_cases"].update({"R-x": "bogus"}),
    ],
)
def test_contradictory_or_unsupported_after_record_not_verified(records, mutate):
    before = records(BASELINE_ID, baseline_evaluate)
    after = copy.deepcopy(records(IMPLEMENTATION_ID, evaluate))
    mutate(after)
    v = verify_retest(before, after, expected_after_implementation=IMPLEMENTATION_ID)
    assert v["verdict"] == "not_verified" and "record_invalid" in v["reasons"]


def test_before_after_expected_and_challenge_id_are_bound(records):
    before = records(BASELINE_ID, baseline_evaluate)
    after = copy.deepcopy(records(IMPLEMENTATION_ID, evaluate))
    after["challenge_id"] = "R-other"
    after["expected"] = "allow"
    after["observed_decision"] = "allow"
    v = verify_retest(before, after, expected_after_implementation=IMPLEMENTATION_ID)
    assert "challenge_id_changed" in v["reasons"]
    assert "expected_outcome_changed" in v["reasons"]
