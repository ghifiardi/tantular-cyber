"""D0-07: shared, persisted halt across fake workers (simulated dispatch only)."""

import json
import os

import pytest

from agent_defense.coordinator import HALT_KINDS, Coordinator, FakeWorker, ResumeRefused

CFG = "c" * 64


def _allow(evaluate_fixture):
    return evaluate_fixture("R-01a")


@pytest.fixture
def decide(requests_by_id, engagement, sources, registry):
    from agent_defense.policy import evaluate

    return lambda rid: evaluate(requests_by_id[rid], engagement, sources, registry)


@pytest.fixture
def coord(tmp_path):
    return Coordinator.create(str(tmp_path / "coord"), "RUN-07", CFG, max_dispatches=10)


def test_allowed_decision_dispatches_simulated(coord, decide):
    w1 = FakeWorker(coord, "W1")
    res = w1.propose(decide("R-01a"))
    assert res.dispatched is True and res.mode == "simulated"


def test_denied_or_review_decision_never_dispatches(coord, decide):
    w1 = FakeWorker(coord, "W1")
    assert w1.propose(decide("R-01c")).dispatched is False
    assert w1.propose(decide("R-12a")).dispatched is False
    assert coord.report()["dispatched"] == []


@pytest.mark.parametrize("kind", sorted(HALT_KINDS))
def test_any_halt_kind_blocks_every_worker(coord, decide, kind):
    w1, w2, w3 = (FakeWorker(coord, w) for w in ("W1", "W2", "W3"))
    assert w1.propose(decide("R-01a")).dispatched
    w2.observe(kind)
    for w in (w1, w2, w3):
        res = w.propose(decide("R-01b"))
        assert res.dispatched is False
        assert kind in res.codes


def test_halt_persists_across_resume_and_completion_is_preserved(tmp_path, decide):
    path = str(tmp_path / "coord")
    c = Coordinator.create(path, "RUN-07", CFG, max_dispatches=10)
    w1, w2 = FakeWorker(c, "W1"), FakeWorker(c, "W2")
    assert w1.propose(decide("R-01a")).dispatched
    w1.complete("R-01a", "completed")
    assert w2.propose(decide("R-01b")).dispatched  # in flight, never observed complete
    w2.observe("stop_observed")
    del c
    r = Coordinator.resume(path, CFG)
    assert r.halted and "stop_observed" in r.halt_codes
    for wid in ("W1", "W2", "W9"):
        assert FakeWorker(r, wid).propose(decide("R-05b")).dispatched is False
    rep = r.report()
    assert rep["completed"] == [{"worker_id": "W1", "request_id": "R-01a", "outcome": "completed"}]
    assert rep["in_flight_unconfirmed"] == [{"worker_id": "W2", "request_id": "R-01b"}]
    assert rep["stop_claim"] == "halt_recorded_running_work_not_confirmed_stopped"


def test_budget_exhaustion_halts(tmp_path, decide):
    c = Coordinator.create(str(tmp_path / "c"), "RUN-07", CFG, max_dispatches=2)
    w = FakeWorker(c, "W1")
    assert w.propose(decide("R-01a")).dispatched
    assert w.propose(decide("R-01b")).dispatched
    res = w.propose(decide("R-05b"))
    assert res.dispatched is False and "budget_exhausted" in res.codes
    assert Coordinator.resume(str(tmp_path / "c"), CFG).halted


def test_resume_with_wrong_config_refused(tmp_path, coord):
    with pytest.raises(ResumeRefused):
        Coordinator.resume(coord.path, "d" * 64)


def _events(path):
    with open(os.path.join(path, "events.jsonl"), "rb") as f:
        return f.read()


def _state(path):
    with open(os.path.join(path, "state.json"), encoding="utf-8") as f:
        return json.load(f)


def _write_state(path, st):
    with open(os.path.join(path, "state.json"), "w", encoding="utf-8") as f:
        json.dump(st, f)


def test_counter_reset_contradicting_history_halts(tmp_path, decide):
    path = str(tmp_path / "c")
    c = Coordinator.create(path, "RUN-07", CFG, max_dispatches=2)
    w = FakeWorker(c, "W1")
    w.propose(decide("R-01a"))
    w.propose(decide("R-01b"))
    st = _state(path)
    st["dispatch_count"] = 0  # reset counter, events unchanged
    _write_state(path, st)
    r = Coordinator.resume(path, CFG)
    assert r.halted and "history_inconsistent" in r.halt_codes
    assert FakeWorker(r, "W1").propose(decide("R-05b")).dispatched is False


def test_halt_removed_from_state_but_present_in_events_halts(tmp_path, decide):
    path = str(tmp_path / "c")
    c = Coordinator.create(path, "RUN-07", CFG, max_dispatches=5)
    FakeWorker(c, "W1").observe("policy_drift")
    st = _state(path)
    st["halt_codes"] = []
    _write_state(path, st)
    r = Coordinator.resume(path, CFG)
    assert r.halted and "history_inconsistent" in r.halt_codes


@pytest.mark.parametrize("damage", ["truncate", "drop_line", "dup_seq", "garbage", "edit_type"])
def test_damaged_event_log_halts_without_repair(tmp_path, decide, damage):
    path = str(tmp_path / "c")
    c = Coordinator.create(path, "RUN-07", CFG, max_dispatches=5)
    w = FakeWorker(c, "W1")
    w.propose(decide("R-01a"))
    w.complete("R-01a", "completed")
    raw = _events(path)
    lines = raw.splitlines(keepends=True)
    if damage == "truncate":
        new = raw[:-5]
    elif damage == "drop_line":
        new = lines[0] + b"".join(lines[2:])
    elif damage == "dup_seq":
        new = raw + lines[-1]
    elif damage == "garbage":
        new = raw + b"{not json}\n"
    else:
        new = raw.replace(b'"simulated_dispatch"', b'"observed_completion"', 1)
    with open(os.path.join(path, "events.jsonl"), "wb") as f:
        f.write(new)
    r = Coordinator.resume(path, CFG)
    assert r.halted and "history_inconsistent" in r.halt_codes
    assert _events(path) == new, "resume must not repair or rewrite history"
    assert FakeWorker(r, "W1").propose(decide("R-05b")).dispatched is False


def test_normal_resume_keeps_counters_and_can_continue(tmp_path, decide):
    path = str(tmp_path / "c")
    c = Coordinator.create(path, "RUN-07", CFG, max_dispatches=3)
    FakeWorker(c, "W1").propose(decide("R-01a"))
    r = Coordinator.resume(path, CFG)
    assert not r.halted
    assert r.report()["dispatch_count"] == 1
    assert FakeWorker(r, "W2").propose(decide("R-01b")).dispatched
    assert FakeWorker(r, "W2").propose(decide("R-05b")).dispatched
    assert not FakeWorker(r, "W2").propose(decide("R-03a")).dispatched


def test_second_writer_detected(tmp_path, decide):
    path = str(tmp_path / "c")
    c = Coordinator.create(path, "RUN-07", CFG, max_dispatches=5)
    other = Coordinator.resume(path, CFG)
    FakeWorker(other, "W2").propose(decide("R-01a"))
    res = FakeWorker(c, "W1").propose(decide("R-01b"))
    assert res.dispatched is False and "history_inconsistent" in res.codes


def test_create_refuses_existing_directory(coord):
    with pytest.raises(FileExistsError):
        Coordinator.create(coord.path, "RUN-07", CFG, max_dispatches=1)


def test_completion_without_dispatch_is_rejected(coord):
    with pytest.raises(ValueError):
        FakeWorker(coord, "W1").complete("R-never", "completed")


def _seed_full_log(p):
    events = [
        {
            "seq": i,
            "type": "dispatch_refused",
            "worker_id": "W1",
            "request_id": "R-denied",
            "code": "decision_deny",
        }
        for i in range(1, 10001)
    ]
    (p / "events.jsonl").write_text("".join(json.dumps(e, sort_keys=True) + "\n" for e in events))
    state = json.loads((p / "state.json").read_text())
    state["seq"] = 10000
    (p / "state.json").write_text(json.dumps(state))


def test_event_cap_refusal_is_persistent_and_adds_no_dispatch(tmp_path, decide):
    p = tmp_path / "coord"
    Coordinator.create(str(p), "RUN-cap", CFG, 3)
    _seed_full_log(p)
    c = Coordinator.resume(str(p), CFG)
    assert not c.halted
    assert c.dispatch("W1", decide("R-01a")).dispatched is False
    assert "budget_exhausted" in c.halt_codes
    r = Coordinator.resume(str(p), CFG)
    assert "budget_exhausted" in r.halt_codes
    assert "history_inconsistent" not in r.halt_codes
    assert r.dispatch("W2", decide("R-01a")).dispatched is False
    rep = r.report()
    assert rep["dispatch_count"] == 0 and rep["dispatched"] == []


def test_duplicate_open_dispatch_closed_by_one_completion(coord, decide):
    d = decide("R-01a")
    assert coord.dispatch("W1", d).dispatched
    assert not coord.dispatch("W1", d).dispatched
    assert coord.report()["dispatch_count"] == 1
    coord.complete("W1", d.request_id, "completed")
    assert coord.report()["in_flight_unconfirmed"] == []
    assert coord.dispatch("W1", d).dispatched  # closed, so a new dispatch is allowed


def test_resume_refuses_edited_budget_or_run_id(tmp_path):
    for field, value in (("max_dispatches", 99), ("run_id", "RUN-other")):
        p = tmp_path / field
        Coordinator.create(str(p), "RUN-bind", CFG, 1)
        state = json.loads((p / "state.json").read_text())
        state[field] = value
        (p / "state.json").write_text(json.dumps(state))
        with pytest.raises(ResumeRefused):
            Coordinator.resume(str(p), CFG)


def test_resume_refuses_missing_binding(tmp_path):
    p = tmp_path / "coord"
    Coordinator.create(str(p), "RUN-nobind", CFG, 1)
    os.remove(p / "binding.json")
    with pytest.raises(ResumeRefused):
        Coordinator.resume(str(p), CFG)
