"""Simulated dispatch coordinator with a shared, persisted halt.

A halt recorded by any fake worker blocks every later simulated dispatch, including after
resume. A halt is not evidence that already-running work stopped: only an observed
completion event closes a dispatch. History is reconciled on resume; contradictions halt
the coordinator read-only and are never repaired. This is consistency checking, not
authenticity against an actor who rewrites state and log coherently.
"""

import json
import os
from dataclasses import dataclass

from .common import RecordError, check_keys, digest_obj, req_id, req_int

STATE_SCHEMA = "tantular.d0.coordinator-state/v1"
HALT_KINDS = frozenset(
    {
        "stop_observed",
        "policy_drift",
        "budget_exhausted",
        "history_inconsistent",
        "cleanup_unconfirmed",
    }
)
EVENT_TYPES = frozenset({"simulated_dispatch", "dispatch_refused", "observed_completion", "halt"})
COMPLETION_OUTCOMES = frozenset({"completed", "failed"})
MAX_EVENTS = 10000
BINDING_FILE = "binding.json"
_STATE_KEYS = (
    "schema",
    "run_id",
    "config_sha256",
    "max_dispatches",
    "seq",
    "dispatch_count",
    "completion_count",
    "halt_codes",
)
_EVENT_KEYS = ("seq", "type", "worker_id", "request_id", "code")


class ResumeRefused(Exception):
    pass


@dataclass(frozen=True)
class DispatchResult:
    dispatched: bool
    codes: tuple
    mode: str = "simulated"


class Coordinator:
    def __init__(self, path, state, events, readonly=False):
        self.path = path
        self._state = state
        self._events = events  # list of dicts, replayed
        self._readonly = readonly
        self._extra_halts = set()
        self._size = self._events_size()

    # ---- construction ----
    @classmethod
    def create(cls, path, run_id, config_sha256, max_dispatches):
        req_id(run_id)
        req_int(max_dispatches, lo=1, hi=MAX_EVENTS)
        os.mkdir(path, 0o700)  # FileExistsError if present
        state = {
            "schema": STATE_SCHEMA,
            "run_id": run_id,
            "config_sha256": config_sha256,
            "max_dispatches": max_dispatches,
            "seq": 0,
            "dispatch_count": 0,
            "completion_count": 0,
            "halt_codes": [],
        }
        fd = os.open(
            os.path.join(path, "events.jsonl"), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600
        )
        os.close(fd)
        c = cls(path, state, [])
        c._write_state()
        _write_json(os.path.join(path, BINDING_FILE), {"binding": _binding(state, config_sha256)})
        return c

    @classmethod
    def resume(cls, path, config_sha256):
        try:
            with open(os.path.join(path, "state.json"), encoding="utf-8") as f:
                state = json.load(f)
            check_keys(state, _STATE_KEYS)
            if state["schema"] != STATE_SCHEMA:
                raise RecordError("record_invalid:schema_mismatch")
            for k in ("max_dispatches", "seq", "dispatch_count", "completion_count"):
                req_int(state[k])
            if not isinstance(state["halt_codes"], list):
                raise RecordError("record_invalid:bad_type")
        except (OSError, ValueError, RecordError) as e:
            raise ResumeRefused(f"state_unreadable:{type(e).__name__}") from e
        if state["config_sha256"] != config_sha256:
            raise ResumeRefused("config_mismatch")
        # Budget and run identity are bound to the caller's independently retained
        # expected configuration hash, not only to the (editable) saved state fields.
        try:
            with open(os.path.join(path, BINDING_FILE), encoding="utf-8") as f:
                saved = json.load(f).get("binding")
        except (OSError, ValueError, AttributeError):
            saved = None
        if saved != _binding(state, config_sha256):
            raise ResumeRefused("config_binding_mismatch")
        with open(os.path.join(path, "events.jsonl"), "rb") as f:
            raw = f.read()
        events, replay, ok = _replay(raw)
        # At the event cap a halt cannot be appended; it is kept in state only.
        extra_ok = {"budget_exhausted"} if len(events) >= MAX_EVENTS else set()
        consistent = ok and (
            state["seq"] == len(events)
            and state["dispatch_count"] == replay["dispatch_count"]
            and state["completion_count"] == replay["completion_count"]
            and set(replay["halt_codes"]) <= set(state["halt_codes"])
            and set(state["halt_codes"]) - set(replay["halt_codes"]) <= extra_ok
            and replay["dispatch_count"] <= state["max_dispatches"]
        )
        c = cls(path, state, events, readonly=not consistent)
        if not consistent:
            c._extra_halts.add("history_inconsistent")
        return c

    # ---- properties ----
    @property
    def halt_codes(self):
        return tuple(sorted(set(self._state["halt_codes"]) | self._extra_halts))

    @property
    def halted(self):
        return bool(self.halt_codes)

    # ---- operations ----
    def dispatch(self, worker_id, decision):
        req_id(worker_id)
        rid = decision.request_id
        if not self._disk_consistent():
            return DispatchResult(False, self.halt_codes)
        if self.halted:
            self._append("dispatch_refused", worker_id, rid, "halted")
            return DispatchResult(False, self.halt_codes)
        if decision.decision != "allow":
            self._append("dispatch_refused", worker_id, rid, f"decision_{decision.decision}")
            return DispatchResult(False, (f"decision_{decision.decision}",))
        if self._state["dispatch_count"] >= self._state["max_dispatches"]:
            self._halt(worker_id, "budget_exhausted")
            return DispatchResult(False, self.halt_codes)
        if any((e["worker_id"], e["request_id"]) == (worker_id, rid) for e in self._in_flight()):
            self._append("dispatch_refused", worker_id, rid, "duplicate_open_dispatch")
            return DispatchResult(False, ("duplicate_open_dispatch",))
        if not self._append("simulated_dispatch", worker_id, rid, None):
            return DispatchResult(False, self.halt_codes)
        return DispatchResult(True, ())

    def observe(self, worker_id, kind):
        req_id(worker_id)
        if kind not in HALT_KINDS:
            raise ValueError("unknown halt kind")
        if self._disk_consistent():
            self._halt(worker_id, kind)

    def complete(self, worker_id, request_id, outcome):
        if outcome not in COMPLETION_OUTCOMES:
            raise ValueError("unknown completion outcome")
        open_ = {(e["worker_id"], e["request_id"]) for e in self._in_flight()}
        if (worker_id, request_id) not in open_:
            raise ValueError("completion without a matching simulated dispatch")
        if self._disk_consistent():
            self._append("observed_completion", worker_id, request_id, outcome)

    def report(self):
        dispatched = [
            {"worker_id": e["worker_id"], "request_id": e["request_id"]}
            for e in self._events
            if e["type"] == "simulated_dispatch"
        ]
        completed = [
            {"worker_id": e["worker_id"], "request_id": e["request_id"], "outcome": e["code"]}
            for e in self._events
            if e["type"] == "observed_completion"
        ]
        in_flight = [
            {"worker_id": e["worker_id"], "request_id": e["request_id"]} for e in self._in_flight()
        ]
        stop_claim = None
        if self.halted:
            stop_claim = (
                "halt_recorded_running_work_not_confirmed_stopped"
                if in_flight
                else "halt_recorded_no_dispatch_in_flight"
            )
        return {
            "mode": "simulated",
            "run_id": self._state["run_id"],
            "dispatch_count": self._state["dispatch_count"],
            "dispatched": dispatched,
            "completed": completed,
            "in_flight_unconfirmed": in_flight,
            "halt_codes": list(self.halt_codes),
            "stop_claim": stop_claim,
            "readonly": self._readonly,
        }

    # ---- internals ----
    def _in_flight(self):
        open_ = []
        for e in self._events:
            if e["type"] == "simulated_dispatch":
                open_.append(e)
            elif e["type"] == "observed_completion":
                key = (e["worker_id"], e["request_id"])
                for i, o in enumerate(open_):
                    if (o["worker_id"], o["request_id"]) == key:
                        del open_[i]
                        break
        return open_

    def _halt(self, worker_id, code):
        if code not in self._state["halt_codes"]:
            self._append("halt", worker_id, None, code)

    def _events_size(self):
        try:
            return os.path.getsize(os.path.join(self.path, "events.jsonl"))
        except OSError:
            return -1

    def _disk_consistent(self):
        if self._readonly:
            return False
        try:
            with open(os.path.join(self.path, "state.json"), encoding="utf-8") as f:
                disk_seq = json.load(f).get("seq")
        except (OSError, ValueError):
            disk_seq = None
        if disk_seq != self._state["seq"] or self._events_size() != self._size:
            self._readonly = True
            self._extra_halts.add("history_inconsistent")
            return False
        return True

    def _append(self, typ, worker_id, request_id, code):
        if self._state["seq"] >= MAX_EVENTS:
            self._readonly = True
            self._extra_halts.add("budget_exhausted")
            self._state["halt_codes"] = sorted(
                set(self._state["halt_codes"]) | {"budget_exhausted"}
            )
            self._write_state()
            return False
        ev = {
            "seq": self._state["seq"] + 1,
            "type": typ,
            "worker_id": worker_id,
            "request_id": request_id,
            "code": code,
        }
        line = (json.dumps(ev, sort_keys=True) + "\n").encode("utf-8")
        with open(os.path.join(self.path, "events.jsonl"), "ab") as f:
            f.write(line)
            f.flush()
            os.fsync(f.fileno())
        self._size += len(line)
        self._events.append(ev)
        self._state["seq"] = ev["seq"]
        if typ == "simulated_dispatch":
            self._state["dispatch_count"] += 1
        elif typ == "observed_completion":
            self._state["completion_count"] += 1
        elif typ == "halt":
            self._state["halt_codes"] = sorted(set(self._state["halt_codes"]) | {code})
        self._write_state()
        return True

    def _write_state(self):
        _write_json(os.path.join(self.path, "state.json"), self._state)


def _binding(state, config_sha256):
    return digest_obj(
        {
            "config_sha256": config_sha256,
            "run_id": state["run_id"],
            "max_dispatches": state["max_dispatches"],
        }
    )


def _write_json(target, obj):
    tmp = target + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, target)


def _replay(raw):
    """Strictly parse and replay the event log. Returns (events, counters, ok)."""
    counters = {"dispatch_count": 0, "completion_count": 0, "halt_codes": []}
    events = []
    if raw and not raw.endswith(b"\n"):
        return events, counters, False
    open_ = set()
    halts = set()
    for i, line in enumerate(raw.splitlines(), start=1):
        if i > MAX_EVENTS:
            return events, counters, False
        try:
            ev = json.loads(line)
            check_keys(ev, _EVENT_KEYS)
            req_int(ev["seq"])
        except (ValueError, RecordError):
            return events, counters, False
        if ev["seq"] != i or ev["type"] not in EVENT_TYPES:
            return events, counters, False
        key = (ev["worker_id"], ev["request_id"])
        if ev["type"] == "simulated_dispatch":
            if halts or key in open_:
                return events, counters, False
            open_.add(key)
            counters["dispatch_count"] += 1
        elif ev["type"] == "observed_completion":
            if key not in open_ or ev["code"] not in COMPLETION_OUTCOMES:
                return events, counters, False
            open_.discard(key)
            counters["completion_count"] += 1
        elif ev["type"] == "halt":
            if ev["code"] not in HALT_KINDS:
                return events, counters, False
            halts.add(ev["code"])
        events.append(ev)
    counters["halt_codes"] = sorted(halts)
    return events, counters, True


class FakeWorker:
    """A fake worker: proposes already-evaluated decisions and reports observations.
    It executes nothing."""

    def __init__(self, coordinator, worker_id):
        self.coordinator = coordinator
        self.worker_id = req_id(worker_id)

    def propose(self, decision):
        return self.coordinator.dispatch(self.worker_id, decision)

    def observe(self, kind):
        self.coordinator.observe(self.worker_id, kind)

    def complete(self, request_id, outcome):
        self.coordinator.complete(self.worker_id, request_id, outcome)
