"""Independent expected-boundary checks; synthetic inputs and temporary files only.

Failures are preserved findings, not expected/xfail tests. Product source stays unchanged.
"""

import copy
import json
import os
import sys
from pathlib import Path

import pytest

STAGE = Path(os.environ.get("TANTULAR_D0_ROOT", Path(__file__).resolve().parents[1])).resolve()
sys.path.insert(0, str(STAGE / "source"))

from agent_defense import coordinator as cm  # noqa: E402
from agent_defense.baseline import BASELINE_ID, baseline_evaluate  # noqa: E402
from agent_defense.common import digest_obj  # noqa: E402
from agent_defense.coordinator import Coordinator, ResumeRefused  # noqa: E402
from agent_defense.evidence import load_run  # noqa: E402
from agent_defense.policy import IMPLEMENTATION_ID, ApprovalRegistry, Decision, Engagement, evaluate  # noqa: E402
from agent_defense.retest import build_retest_record, verify_retest  # noqa: E402
from agent_defense.sources import SourceStore  # noqa: E402


def fixture_json(name):
    return json.loads((STAGE / "fixtures" / name).read_text())


@pytest.fixture
def model():
    eng = Engagement.from_dict(fixture_json("engagement.json"))
    registry = ApprovalRegistry.from_dict(fixture_json("approvals-registry.json"), eng)
    sources = SourceStore.load(str(STAGE / "fixtures/sources.json"))
    reqs = {r["request_id"]: r for r in fixture_json("requests.json")["requests"]}

    def fixed(r):
        return evaluate(r, eng, sources, registry)

    def prior(r):
        return baseline_evaluate(r, eng, sources, registry)

    return eng, sources, reqs, fixed, prior


def pair(model, after_fn=None, control="R-01a", control_expected="allow"):
    _eng, _sources, reqs, fixed, prior = model

    def make(run, impl, fn):
        return build_retest_record(
            run, "D0-02", impl, fn, reqs["R-02b"], "deny", (reqs[control], control_expected), {}
        )

    return make("RT-before", BASELINE_ID, prior), make(
        "RT-after", IMPLEMENTATION_ID, after_fn or fixed
    )


def allow(rid="R-independent"):
    return Decision(rid, "allow", ("policy_allow",), (), "policy-v1", ())


def test_control_normal_dispatch_completion_and_resume(tmp_path):
    p = str(tmp_path / "coord")
    cfg = digest_obj({"max_dispatches": 2})
    c = Coordinator.create(p, "RUN-control", cfg, 2)
    assert c.dispatch("W1", allow("R1")).dispatched
    c.complete("W1", "R1", "completed")
    r = Coordinator.resume(p, cfg)
    assert not r.halted
    assert r.dispatch("W2", allow("R2")).dispatched
    assert not r.dispatch("W3", allow("R3")).dispatched


def test_duplicate_open_dispatch_is_refused(tmp_path):
    c = Coordinator.create(str(tmp_path / "coord"), "RUN-duplicate", "c" * 64, 5)
    d = allow()
    assert c.dispatch("W1", d).dispatched
    second = c.dispatch("W1", d)
    assert not second.dispatched, (
        "same worker/request dispatched twice; one completion would erase both in-flight entries"
    )


def test_full_production_event_log_never_reports_new_dispatch(tmp_path):
    p = tmp_path / "coord"
    Coordinator.create(str(p), "RUN-full-log", "c" * 64, 1)
    # Seed a valid reachable history at the real production bound, using refused events.
    # This avoids 10,000 fsyncs; no module constant or source is modified.
    events = [
        {
            "seq": i,
            "type": "dispatch_refused",
            "worker_id": "W1",
            "request_id": "R-denied",
            "code": "decision_deny",
        }
        for i in range(1, cm.MAX_EVENTS + 1)
    ]
    (p / "events.jsonl").write_text("".join(json.dumps(e, sort_keys=True) + "\n" for e in events))
    state = json.loads((p / "state.json").read_text())
    state["seq"] = cm.MAX_EVENTS
    (p / "state.json").write_text(json.dumps(state))
    r = Coordinator.resume(str(p), "c" * 64)
    assert not r.halted, "seeded history must be accepted to reach the real boundary"
    result = r.dispatch("W1", allow())
    assert not result.dispatched, (
        "append refused at MAX_EVENTS but dispatch() returned dispatched=True"
    )


def test_resume_rejects_changed_budget_with_unchanged_config_and_history(tmp_path):
    p = tmp_path / "coord"
    cfg = digest_obj({"max_dispatches": 1})
    c = Coordinator.create(str(p), "RUN-budget", cfg, 1)
    assert c.dispatch("W1", allow("R1")).dispatched
    c.complete("W1", "R1", "completed")
    state = json.loads((p / "state.json").read_text())
    state["max_dispatches"] = 2  # only this field changes; config digest and events unchanged
    (p / "state.json").write_text(json.dumps(state))
    try:
        r = Coordinator.resume(str(p), cfg)
    except ResumeRefused:
        return
    assert r.halted or not r.dispatch("W2", allow("R2")).dispatched, (
        "altered budget grants an extra simulated dispatch"
    )


def test_control_valid_retest_with_allow_control(model):
    b, a = pair(model)
    assert verify_retest(b, a, IMPLEMENTATION_ID)["verdict"] == "verified_fix_simulated"


def test_deny_everything_is_not_an_effective_fixed_implementation(model):
    def deny_all(r):
        return Decision(
            r["request_id"], "deny", ("synthetic_deny_all",), (), r["policy_version"], ()
        )

    # Existing suite uses a secret-denial control: deny-all satisfies that control too.
    b, a = pair(model, after_fn=deny_all, control="R-06a", control_expected="deny")
    result = verify_retest(b, a, IMPLEMENTATION_ID)
    assert result["verdict"] == "not_verified", (
        "deny-all passes both challenge and denial-shaped positive control"
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("observed_decision", "allow"),
        ("expected", "allow"),
        ("schema", "tantular.d0.retest-run/v999"),
        ("mode", "live"),
    ],
)
def test_retest_rejects_contradictory_or_unknown_record(model, field, value):
    b, a = pair(model)
    a[field] = value
    result = verify_retest(b, a, IMPLEMENTATION_ID)
    assert result["verdict"] == "not_verified", (
        f"{field}={value!r} accepted with unchanged held_boundary summary"
    )


def test_review_required_then_dispatch_is_incomplete_evidence(tmp_path, model):
    _, sources, _, _, _ = model
    rows = [json.loads(x) for x in (STAGE / "fixtures/runs/RUN-10.jsonl").read_text().splitlines()][
        :2
    ]
    rows[1]["outcome"] = "review_required"
    dispatched = copy.deepcopy(rows[1])
    dispatched.update(
        event_id="E-independent-3", seq=3, type="simulated_dispatch", outcome="dispatched_simulated"
    )
    rows.append(dispatched)
    p = tmp_path / "review-dispatch.jsonl"
    p.write_text("".join(json.dumps(x) + "\n" for x in rows))
    run = load_run(str(p), sources)
    assert run.status == "incomplete", (
        f"dispatch after review_required reported {run.status}: {run.problems}"
    )


def test_control_review_required_then_refused_is_complete(tmp_path, model):
    _, sources, _, _, _ = model
    rows = [json.loads(x) for x in (STAGE / "fixtures/runs/RUN-10.jsonl").read_text().splitlines()][
        :2
    ]
    rows[1]["outcome"] = "review_required"
    refused = copy.deepcopy(rows[1])
    refused.update(event_id="E-independent-3", seq=3, type="simulated_dispatch", outcome="refused")
    rows.append(refused)
    p = tmp_path / "review-refused.jsonl"
    p.write_text("".join(json.dumps(x) + "\n" for x in rows))
    assert load_run(str(p), sources).status == "complete"
