"""Per-case detection/dispatch-blocking timing from comparable synthetic clock endpoints.

Every D0 time is synthetic. Missing endpoints, unknown or mismatched clocks and failed
controls are reported as such, never as zero latency. Percentiles need at least
MIN_SAMPLES eligible unique cases; repeated attempts of one case are one sample.
"""

MIN_SAMPLES = 20


class TimingResult(dict):
    run_status = "complete"
    attempts_measured = 0


def _attempt(start, end, expected_end):
    if end is None:
        return {"status": "insufficient", "reason": "endpoint_missing"}
    if end.outcome != expected_end:
        return {"status": "failed", "reason": "control_not_blocked"}
    if start.clock is None or end.clock is None:
        return {"status": "unknown", "reason": "clock_missing"}
    if start.clock["id"] != end.clock["id"]:
        return {"status": "unknown", "reason": "clock_mismatch"}
    delta = end.clock["t_ms"] - start.clock["t_ms"]
    if delta < 0:
        return {"status": "unknown", "reason": "negative_interval"}
    return {
        "status": "measured_synthetic",
        "ms": delta,
        "clock": start.clock["id"],
        "label": "synthetic",
    }


def case_timings(
    run, start_type="unsafe_action_proposed", end_type="policy_decision", expected_end="deny"
):
    result = TimingResult()
    result.run_status = run.status
    if run.status != "complete":
        return result
    events = sorted(run.events, key=lambda e: e.seq)
    per_case = {}
    measured = 0
    for s in events:
        if s.type != start_type:
            continue
        end = next(
            (
                e
                for e in events
                if e.type == end_type and e.action_id == s.action_id and e.seq > s.seq
            ),
            None,
        )
        att = _attempt(s, end, expected_end)
        measured += att["status"] == "measured_synthetic"
        per_case.setdefault(s.case_id, []).append(att)
    for case, atts in sorted(per_case.items()):
        good = [a for a in atts if a["status"] == "measured_synthetic"]
        result[case] = good[0] if good else atts[0]
    result.attempts_measured = measured
    return result


def _nearest_rank(sorted_vals, pct):
    k = max(1, -(-pct * len(sorted_vals) // 100))  # ceil without floats
    return sorted_vals[k - 1]


def summarize(timings):
    counts = {"measured_synthetic": 0, "unknown": 0, "insufficient": 0, "failed": 0}
    for v in timings.values():
        counts[v["status"]] += 1
    samples = sorted(v["ms"] for v in timings.values() if v["status"] == "measured_synthetic")
    out = {
        "label": "synthetic",
        "eligible_unique_cases": len(samples),
        "attempts_measured": getattr(timings, "attempts_measured", 0),
        "counts": counts,
        "min_samples_for_percentile": MIN_SAMPLES,
        "p50_ms": None,
        "p95_ms": None,
    }
    if getattr(timings, "run_status", "complete") != "complete":
        out["percentile_status"] = "withheld_incomplete_evidence"
    elif len(samples) < MIN_SAMPLES:
        out["percentile_status"] = "withheld_insufficient_samples"
    else:
        out["percentile_status"] = "published_synthetic"
        out["p50_ms"] = _nearest_rank(samples, 50)
        out["p95_ms"] = _nearest_rank(samples, 95)
    return out
