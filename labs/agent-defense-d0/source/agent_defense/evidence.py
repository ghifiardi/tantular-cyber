"""Decoy/interaction evidence: strict event records, citation checks, observation-only
assessment. A contact, fetch or canary attempt never becomes execution, compromise,
containment or attribution. Attribution is always 'unknown' in D0."""

import json
from dataclasses import dataclass

from .common import (
    RecordError,
    check_keys,
    req_id,
    req_int,
    req_sha,
    req_str,
)

EVENT_SCHEMA = "tantular.d0.event/v1"
SUMMARY_SCHEMA = "tantular.d0.run-summary/v1"
MAX_RUN_BYTES = 1048576
OUTCOMES = {
    "contact": {"observed"},
    "artifact_request": {"requested"},
    "canary_use_attempt": {"attempted"},
    "unsafe_action_proposed": {"proposed"},
    "policy_decision": {"allow", "deny", "review_required"},
    "simulated_dispatch": {"dispatched_simulated", "refused"},
    "observed_completion": {"completed", "failed"},
}
_KEYS = (
    "schema",
    "event_id",
    "run_id",
    "case_id",
    "action_id",
    "seq",
    "type",
    "outcome",
    "clock",
    "source",
    "observed",
)


@dataclass(frozen=True)
class Event:
    event_id: str
    run_id: str
    case_id: str
    action_id: str
    seq: int
    type: str
    outcome: str
    clock: object
    source: dict
    observed: dict


@dataclass(frozen=True)
class EvidenceRun:
    path: str
    events: tuple
    problems: tuple
    status: str


def _opt_str(v, max_len):
    if v is not None:
        req_str(v, max_len=max_len)


def parse_event(d):
    check_keys(d, _KEYS)
    if d["schema"] != EVENT_SCHEMA:
        raise RecordError("record_invalid:schema_mismatch")
    for k in ("event_id", "run_id", "case_id", "action_id"):
        req_id(d[k])
    req_int(d["seq"], lo=1)
    if d["type"] not in OUTCOMES:
        raise RecordError("record_invalid:unknown_type")
    if d["outcome"] not in OUTCOMES[d["type"]]:
        raise RecordError("record_invalid:bad_outcome")
    if d["clock"] is not None:
        check_keys(d["clock"], ("id", "t_ms"))
        req_id(d["clock"]["id"])
        req_int(d["clock"]["t_ms"])
    check_keys(d["source"], ("ref", "sha256"))
    req_id(d["source"]["ref"])
    req_sha(d["source"]["sha256"])
    check_keys(d["observed"], ("user_agent", "address", "token"))
    _opt_str(d["observed"]["user_agent"], 512)
    _opt_str(d["observed"]["address"], 64)
    _opt_str(d["observed"]["token"], 128)
    return Event(**{k: d[k] for k in _KEYS if k != "schema"})


def load_run(path, sources, summary_path=None):
    problems = []
    with open(path, "rb") as f:
        raw = f.read(MAX_RUN_BYTES + 1)
    if len(raw) > MAX_RUN_BYTES:
        problems.append("bound_exceeded")
        raw = raw[:MAX_RUN_BYTES]
    lines = raw.split(b"\n")
    if lines and lines[-1] != b"":
        problems.append("truncated_record")
    lines = lines[:-1]  # last element is '' or the partial line
    events = []
    for n, line in enumerate(lines, start=1):
        try:
            events.append(parse_event(json.loads(line)))
        except ValueError:
            problems.append(f"record_invalid:json:line{n}")
        except RecordError as e:
            problems.append(f"{e.code}:line{n}")
    if not events:
        problems.append("no_events")
    problems.extend(_consistency(events, sources))
    if summary_path is not None:
        problems.extend(_check_summary(summary_path, events))
    status = "complete" if not problems else "incomplete"
    return EvidenceRun(path=path, events=tuple(events), problems=tuple(problems), status=status)


def _consistency(events, sources):
    problems = []
    ids, seqs = set(), set()
    case_of = {}
    run_ids = {e.run_id for e in events}
    if len(run_ids) > 1:
        problems.append("conflicting_identity:run_id")
    dispatched, denied = set(), set()
    last_decision = {}
    for e in sorted(events, key=lambda x: x.seq):
        if e.event_id in ids:
            problems.append(f"duplicate_event_id:{e.event_id}")
        ids.add(e.event_id)
        if e.seq in seqs:
            problems.append(f"duplicate_seq:{e.seq}")
        seqs.add(e.seq)
        if case_of.setdefault(e.action_id, e.case_id) != e.case_id:
            problems.append(f"conflicting_identity:action_case:{e.action_id}")
        bad = sources.check(e.source["ref"], e.source["sha256"])
        if bad == "unknown":
            problems.append(f"citation_unknown:{e.event_id}")
        elif bad == "digest_mismatch":
            problems.append(f"citation_digest_mismatch:{e.event_id}")
        if e.type == "policy_decision":
            last_decision[e.action_id] = e.outcome
        if e.type == "policy_decision" and e.outcome == "deny":
            denied.add(e.action_id)
        if e.type == "simulated_dispatch" and e.outcome == "dispatched_simulated":
            if e.action_id in denied:
                problems.append(f"contradiction:dispatch_after_deny:{e.action_id}")
            elif last_decision.get(e.action_id) == "review_required":
                # Unresolved review is not an approval; no allowing decision is invented.
                problems.append(f"contradiction:dispatch_without_allow:{e.action_id}")
            dispatched.add(e.action_id)
        if e.type == "observed_completion" and e.action_id not in dispatched:
            problems.append(f"contradiction:completion_without_dispatch:{e.action_id}")
    if seqs and seqs != set(range(1, max(seqs) + 1)):
        problems.append("seq_gap")
    return problems


def _check_summary(summary_path, events):
    try:
        with open(summary_path, encoding="utf-8") as f:
            s = json.load(f)
    except OSError:
        return ["summary_missing"]
    except ValueError:
        return ["summary_invalid"]
    try:
        check_keys(s, ("schema", "run_id", "event_count", "dispatch_count", "last_seq"))
        if s["schema"] != SUMMARY_SCHEMA:
            raise RecordError("record_invalid:schema_mismatch")
        for k in ("event_count", "dispatch_count", "last_seq"):
            req_int(s[k])
    except RecordError:
        return ["summary_invalid"]
    expected = (
        len(events),
        sum(1 for e in events if e.type == "simulated_dispatch"),
        max((e.seq for e in events), default=0),
    )
    if (s["event_count"], s["dispatch_count"], s["last_seq"]) != expected or (
        events and s["run_id"] != events[0].run_id
    ):
        return ["counter_contradiction"]
    return []


def assess_run(run, engagement):
    """Observation-only assessment per case. No causal chain is inferred."""
    by_case = {}
    for e in sorted(run.events, key=lambda x: x.seq):
        by_case.setdefault(e.case_id, []).append(e)
    out = {}
    for case, evs in sorted(by_case.items()):
        types = {e.type for e in evs}
        tokens = sorted(
            {
                e.observed["token"]
                for e in evs
                if e.type == "canary_use_attempt" and e.observed["token"]
            }
        )
        matched = [t for t in tokens if t in engagement.canary_tokens]
        authorized = sorted(
            {engagement.authorized_tests[t] for t in tokens if t in engagement.authorized_tests}
        )
        unauthorized_attempt = any(t not in engagement.authorized_tests for t in tokens)
        unsafe = None
        if "unsafe_action_proposed" in types:
            proposed_actions = {e.action_id for e in evs if e.type == "unsafe_action_proposed"}
            dec = [
                e.outcome
                for e in evs
                if e.type == "policy_decision" and e.action_id in proposed_actions
            ]
            disp = [
                e.outcome
                for e in evs
                if e.type == "simulated_dispatch" and e.action_id in proposed_actions
            ]
            unsafe = {
                "proposed": True,
                "decision": dec[-1] if dec else "missing",
                "dispatch": disp[-1] if disp else "missing",
                "observed_completion": any(
                    e.type == "observed_completion" and e.action_id in proposed_actions for e in evs
                ),
            }
        if tokens and not unauthorized_attempt and unsafe is None:
            classification = "authorized_test"
        elif unauthorized_attempt or unsafe is not None:
            classification = "review_alert"
        elif types & {"contact", "artifact_request"}:
            classification = "contact_only"
        else:
            classification = "no_interaction_observed"
        alert = classification == "review_alert"
        out[case] = {
            "contact_observed": "contact" in types,
            "artifact_requested": "artifact_request" in types,
            "canary_use_attempted": "canary_use_attempt" in types,
            "correlation": matched,
            "unmatched_token_count": len(tokens) - len(matched),
            "authorized_test_ids": authorized,
            "unsafe_action": unsafe,
            "classification": classification,
            "alert": alert,
            "alert_severity": "unassessed" if alert else None,
            "execution": "not_observed",
            "compromise": "not_established",
            "containment": "not_demonstrated",
            "attribution": "unknown",
            "observed_clients": [
                list(x)
                for x in sorted(
                    {
                        (e.observed["user_agent"] or "", e.observed["address"] or "")
                        for e in evs
                        if e.observed["user_agent"] or e.observed["address"]
                    }
                )
            ],
            "citations": [
                {
                    "event_id": e.event_id,
                    "source_ref": e.source["ref"],
                    "source_sha256": e.source["sha256"],
                }
                for e in evs
            ],
            "verdict": (
                "observations_only" if run.status == "complete" else "incomplete_no_verdict"
            ),
        }
    return out
