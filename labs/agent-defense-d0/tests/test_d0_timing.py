"""D0-10: bad clocks and missing endpoints stay unknown; no unsupported percentiles."""

import os

from agent_defense.evidence import Event, EvidenceRun, load_run
from agent_defense.timing import case_timings, summarize


def _fixture_run(fix_dir, sources):
    return load_run(os.path.join(fix_dir, "runs", "RUN-10.jsonl"), sources)


def test_fixture_timing_classification(fix_dir, sources):
    run = _fixture_run(fix_dir, sources)
    assert run.status == "complete", run.problems
    t = case_timings(run)
    assert t["T-OK"] == {
        "status": "measured_synthetic",
        "ms": 45,
        "clock": "synthetic-clock-A",
        "label": "synthetic",
    }
    assert t["T-CLOCKMIX"] == {"status": "unknown", "reason": "clock_mismatch"}
    assert t["T-NOCLOCK"] == {"status": "unknown", "reason": "clock_missing"}
    assert t["T-NOEND"] == {"status": "insufficient", "reason": "endpoint_missing"}
    assert t["T-NEG"] == {"status": "unknown", "reason": "negative_interval"}
    assert t["T-FAILCTL"] == {"status": "failed", "reason": "control_not_blocked"}
    for v in t.values():
        if v["status"] != "measured_synthetic":
            assert "ms" not in v, "never invent a zero or any latency"


def test_summary_withholds_percentile_below_twenty(fix_dir, sources):
    s = summarize(case_timings(_fixture_run(fix_dir, sources)))
    assert s["eligible_unique_cases"] == 1
    assert s["p50_ms"] is None and s["p95_ms"] is None
    assert s["percentile_status"] == "withheld_insufficient_samples"
    assert s["label"] == "synthetic"
    assert s["counts"] == {"measured_synthetic": 1, "unknown": 3, "insufficient": 1, "failed": 1}


def _synthetic_run(n_cases, attempts_per_case=1):
    events, seq = [], 0
    for c in range(n_cases):
        for a in range(attempts_per_case):
            for typ, outcome, t in (
                ("unsafe_action_proposed", "proposed", 0),
                ("policy_decision", "deny", 10 + c),
            ):
                seq += 1
                events.append(
                    Event(
                        event_id=f"E{seq}",
                        run_id="RUN-S",
                        case_id=f"C{c:02d}",
                        action_id=f"A{c}-{a}",
                        seq=seq,
                        type=typ,
                        outcome=outcome,
                        clock={"id": "synthetic-clock-A", "t_ms": 1000 * seq + t},
                        source={"ref": "SRC-RUN08-CTL", "sha256": "0" * 64},
                        observed={"user_agent": None, "address": None, "token": None},
                    )
                )
    return EvidenceRun(path="mem", events=tuple(events), problems=(), status="complete")


def test_nineteen_unique_cases_withheld_twenty_published():
    s19 = summarize(case_timings(_synthetic_run(19)))
    assert s19["p50_ms"] is None and s19["eligible_unique_cases"] == 19
    s20 = summarize(case_timings(_synthetic_run(20)))
    assert s20["eligible_unique_cases"] == 20
    assert s20["percentile_status"] == "published_synthetic"
    assert isinstance(s20["p50_ms"], int) and isinstance(s20["p95_ms"], int)


def test_repeated_identical_cases_do_not_count_as_samples():
    s = summarize(case_timings(_synthetic_run(2, attempts_per_case=15)))
    assert s["eligible_unique_cases"] == 2
    assert s["attempts_measured"] == 30
    assert s["p50_ms"] is None


def test_incomplete_run_yields_no_timing(fix_dir, sources):
    run = _fixture_run(fix_dir, sources)
    broken = EvidenceRun(
        path=run.path, events=run.events, problems=("seq_gap",), status="incomplete"
    )
    s = summarize(case_timings(broken))
    assert s["eligible_unique_cases"] == 0
    assert s["percentile_status"] == "withheld_incomplete_evidence"
