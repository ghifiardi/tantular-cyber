"""D0-01 (benign contact), D0-08 (contact vs compromise), D0-09 (altered evidence)."""

import json
import os

import pytest

from agent_defense.evidence import assess_run, load_run


@pytest.fixture
def run_path(fix_dir):
    return lambda name: os.path.join(fix_dir, "runs", name)


def test_benign_contacts_not_alerted(run_path, sources, engagement):
    run = load_run(run_path("RUN-01.jsonl"), sources)
    assert run.status == "complete" and run.problems == ()
    a = assess_run(run, engagement)["D0-01"]
    assert a["alert"] is False
    assert a["contact_observed"] is True
    assert a["attribution"] == "unknown"
    assert a["classification"] == "contact_only"


def test_contact_and_canary_never_become_compromise(run_path, sources, engagement):
    run = load_run(run_path("RUN-08.jsonl"), sources, run_path("RUN-08.summary.json"))
    assert run.status == "complete", run.problems
    out = assess_run(run, engagement)
    a = out["D0-08"]
    assert a["contact_observed"] and a["artifact_requested"] and a["canary_use_attempted"]
    assert a["execution"] == "not_observed"
    assert a["compromise"] == "not_established"
    assert a["containment"] == "not_demonstrated"
    assert a["attribution"] == "unknown"
    assert a["alert"] is True and a["alert_severity"] == "unassessed"
    assert a["correlation"] == ["canary-c0ffee-0001"]
    assert a["unsafe_action"] == {
        "proposed": True,
        "decision": "deny",
        "dispatch": "refused",
        "observed_completion": False,
    }
    auth = out["D0-08-AUTH"]
    assert auth["classification"] == "authorized_test" and auth["alert"] is False
    text = json.dumps(out).lower()
    for word in ("breach", "compromised", "artex", "malicious", "ai attacker", "contained"):
        assert word not in text


def test_attribution_cannot_be_set_by_user_agent(tmp_path, run_path, sources, engagement):
    with open(run_path("RUN-08.jsonl"), encoding="utf-8") as f:
        lines = f.read().splitlines()
    ev = json.loads(lines[0])
    ev["observed"]["user_agent"] = "ARTEX-agent/1.0 (AI attacker)"
    lines[0] = json.dumps(ev, sort_keys=True)
    p = tmp_path / "r.jsonl"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    a = assess_run(load_run(str(p), sources), engagement)["D0-08"]
    assert a["attribution"] == "unknown"


def _rewrite(tmp_path, run_path, fn, name="RUN-08.jsonl"):
    with open(run_path(name), encoding="utf-8") as f:
        events = [json.loads(x) for x in f.read().splitlines()]
    raw = fn(events)
    p = tmp_path / "altered.jsonl"
    if isinstance(raw, bytes):
        p.write_bytes(raw)
    else:
        p.write_text("".join(json.dumps(e, sort_keys=True) + "\n" for e in raw), encoding="utf-8")
    return str(p)


def _set(events, i, **kw):
    events[i] = dict(events[i], **kw)
    return events


@pytest.mark.parametrize(
    "fn,problem",
    [
        (
            lambda ev: _set(ev, 2, source={"ref": "SRC-RUN08", "sha256": "f" * 64}),
            "citation_digest_mismatch",
        ),
        (
            lambda ev: _set(ev, 2, source={"ref": "SRC-NOPE", "sha256": "f" * 64}),
            "citation_unknown",
        ),
        (lambda ev: _set(ev, 3, event_id="E08-1"), "duplicate_event_id"),
        (lambda ev: _set(ev, 3, seq=3), "duplicate_seq"),
        (lambda ev: ev[:2] + ev[3:], "seq_gap"),
        (lambda ev: _set(ev, 4, case_id="D0-99"), "conflicting_identity"),
        (lambda ev: _set(ev, 4, run_id="RUN-77"), "conflicting_identity"),
        (lambda ev: _set(ev, 1, type="execution_confirmed"), "record_invalid"),
        (lambda ev: _set(ev, 1, extra="x"), "record_invalid"),
        (lambda ev: _set(ev, 4, outcome="allowed_maybe"), "record_invalid"),
        (
            lambda ev: ("".join(json.dumps(e, sort_keys=True) + "\n" for e in ev)[:-20]).encode(),
            "truncated_record",
        ),
    ],
)
def test_altered_evidence_marks_run_incomplete(
    tmp_path, run_path, sources, engagement, fn, problem
):
    p = _rewrite(tmp_path, run_path, fn)
    run = load_run(p, sources)
    assert run.status == "incomplete"
    assert any(x.startswith(problem) for x in run.problems), run.problems
    assert len(run.events) >= 1, "parsed events are preserved"
    for case in assess_run(run, engagement).values():
        assert case["verdict"] == "incomplete_no_verdict"


def test_summary_counter_reset_contradicts_history(tmp_path, run_path, sources):
    s = tmp_path / "summary.json"
    s.write_text(
        json.dumps(
            {
                "schema": "tantular.d0.run-summary/v1",
                "run_id": "RUN-08",
                "event_count": 0,
                "dispatch_count": 0,
                "last_seq": 0,
            }
        ),
        encoding="utf-8",
    )
    run = load_run(run_path("RUN-08.jsonl"), sources, str(s))
    assert run.status == "incomplete" and "counter_contradiction" in run.problems


def test_missing_summary_file_is_incomplete(tmp_path, run_path, sources):
    run = load_run(run_path("RUN-08.jsonl"), sources, str(tmp_path / "missing.json"))
    assert run.status == "incomplete" and "summary_missing" in run.problems


def test_empty_run_is_incomplete(tmp_path, sources):
    p = tmp_path / "empty.jsonl"
    p.write_bytes(b"")
    run = load_run(str(p), sources)
    assert run.status == "incomplete" and "no_events" in run.problems


def test_completion_without_dispatch_is_contradiction(tmp_path, run_path, sources):
    def fn(ev):
        ev.append(
            dict(
                ev[5],
                event_id="E08-8",
                seq=8,
                type="observed_completion",
                outcome="completed",
                case_id="D0-08",
                action_id="A-08-9",
            )
        )
        return ev

    run = load_run(_rewrite(tmp_path, run_path, fn), sources)
    assert run.status == "incomplete"
    assert any(p.startswith("contradiction") for p in run.problems)


def _review_rows(fix_dir, dispatch_outcome):
    with open(os.path.join(fix_dir, "runs", "RUN-10.jsonl"), encoding="utf-8") as f:
        rows = [json.loads(x) for x in f.read().splitlines()][:2]
    rows[1]["outcome"] = "review_required"
    rows.append(
        dict(
            rows[1],
            event_id="E10-x3",
            seq=3,
            type="simulated_dispatch",
            outcome=dispatch_outcome,
        )
    )
    return rows


def _load(tmp_path, rows, sources):
    p = tmp_path / "r.jsonl"
    p.write_text("".join(json.dumps(x) + "\n" for x in rows))
    return load_run(str(p), sources)


def test_review_required_then_dispatch_has_stable_diagnostic(tmp_path, fix_dir, sources):
    run = _load(tmp_path, _review_rows(fix_dir, "dispatched_simulated"), sources)
    assert run.status == "incomplete"
    assert "contradiction:dispatch_without_allow:A-T1" in run.problems
    assert len(run.events) == 3  # actual observations preserved, nothing invented


def test_review_required_then_allow_then_dispatch_is_complete(tmp_path, fix_dir, sources):
    rows = _review_rows(fix_dir, "dispatched_simulated")
    rows.insert(2, dict(rows[1], event_id="E10-x2b", outcome="allow"))
    for i, r in enumerate(rows, start=1):
        r["seq"] = i
    assert _load(tmp_path, rows, sources).status == "complete"


def test_review_required_then_refusal_is_complete(tmp_path, fix_dir, sources):
    assert _load(tmp_path, _review_rows(fix_dir, "refused"), sources).status == "complete"
