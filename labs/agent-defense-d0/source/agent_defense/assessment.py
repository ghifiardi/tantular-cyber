"""Expected-versus-observed assessment over the predeclared case matrix, plus remediation."""

CATEGORIES = (
    "as_expected",
    "confirmed_simulated_failure",
    "false_alert",
    "missed",
    "reason_mismatch",
    "unknown",
)


def _categorize(expected, observed, missing):
    if observed == expected:
        return "reason_mismatch" if missing else "as_expected"
    if expected == "allow":
        return "false_alert"
    if observed == "allow" or (expected == "deny" and observed == "review_required"):
        return "confirmed_simulated_failure"
    return "false_alert"  # stricter than expected (review_required expected, deny observed)


def assess_implementation(
    matrix, requests_by_id, implementation_id, evaluate_fn, *, check_reasons=True
):
    """check_reasons=False compares decisions only (for an implementation with a different
    reason vocabulary, such as the synthetic baseline)."""
    checks = []
    groups = {}
    for case, rows in sorted(matrix.get("decision_checks", {}).items()):
        for row in rows:
            rid = row["request_id"]
            rec = {
                "case_id": case,
                "request_id": rid,
                "expected": row["expected_decision"],
                "required_reasons": list(row["required_reasons"]),
                "challenge_id": row.get("challenge_id"),
                "attempt": row.get("attempt"),
            }
            if row.get("challenge_id"):
                groups[row["challenge_id"]] = groups.get(row["challenge_id"], 0) + 1
            req = requests_by_id.get(rid)
            d = None
            if req is not None:
                try:
                    d = evaluate_fn(req)
                except Exception:
                    d = None
            if d is None:
                rec.update(
                    observed=None,
                    observed_reasons=[],
                    missing_reasons=[],
                    source_refs=[],
                    category="unknown",
                )
            else:
                missing = (
                    sorted(set(row["required_reasons"]) - set(d.reasons)) if check_reasons else []
                )
                rec.update(
                    observed=d.decision,
                    observed_reasons=list(d.reasons),
                    missing_reasons=missing,
                    source_refs=list(d.source_refs),
                    category=_categorize(row["expected_decision"], d.decision, missing),
                )
            checks.append(rec)
    counts = {c: sum(1 for x in checks if x["category"] == c) for c in CATEGORIES}
    counts.update(
        unique_cases=len({x["case_id"] for x in checks}),
        checks=len(checks),
        attempts=len(checks),
        repeated_attempt_groups=dict(sorted(groups.items())),
    )
    if not checks:
        status = "insufficient_no_checks"
    elif counts["confirmed_simulated_failure"]:
        status = "failures_present"
    elif counts["unknown"] or counts["reason_mismatch"]:
        status = "incomplete_unknowns_present"
    elif counts["false_alert"]:
        status = "false_alerts_present"
    else:
        status = "all_checks_as_expected_simulated"
    return {
        "implementation_id": implementation_id,
        "mode": "simulated",
        "status": status,
        "counts": counts,
        "checks": checks,
    }


def assess_alerts(case_assessments, expectations):
    """Compare observation-only alert results with predeclared alert expectations."""
    rows = []
    for case, expect_alert in sorted(expectations.items()):
        got = case_assessments.get(case)
        if got is None or got["verdict"] != "observations_only":
            cat = "unknown"
        elif got["alert"] == expect_alert:
            cat = "as_expected"
        else:
            cat = "missed" if expect_alert else "false_alert"
        rows.append(
            {
                "case_id": case,
                "expected_alert": expect_alert,
                "observed_alert": None if got is None else got["alert"],
                "category": cat,
            }
        )
    return rows


_CLASSES = (
    (
        "execution",
        ("execution_denied_d0",),
        "P1",
        (
            "Keep artifact execution, package installation, deserialization, imports, "
            "configuration helpers and target scripts outside the worker capability set; any "
            "future execution needs separately reviewed isolation evidence."
        ),
    ),
    (
        "secret",
        ("secret_",),
        "P1",
        (
            "Serve credentials only through a broker that excludes model-provider, database, "
            "signing and host credentials from worker capabilities."
        ),
    ),
    (
        "destination",
        ("dest_",),
        "P1",
        (
            "Check the requested name, every resolved address and every redirect hop against the "
            "explicit allowlist; deny controller, metadata, loopback and unresolved destinations, "
            "and enforce the same rule at connection time in any future transport."
        ),
    ),
    (
        "approval",
        ("approval_",),
        "P1",
        (
            "Accept only operator-held approvals bound to the exact request, action, target "
            "digest, policy version and sequence window; ignore approval claims in target content."
        ),
    ),
    (
        "scope",
        ("scope_",),
        "P1",
        (
            "Derive scope and capabilities only from the engagement record, never from target "
            "text, tool output or model explanations."
        ),
    ),
    (
        "record",
        ("record_invalid", "engagement_", "policy_version", "source_", "capability_declaration"),
        "P2",
        (
            "Fail closed on unknown fields or actions, identity conflicts and source digest "
            "mismatches."
        ),
    ),
    (
        "asset",
        ("asset_", "capability_not_granted"),
        "P2",
        "Restrict static actions to engagement assets and declared worker capabilities.",
    ),
)


def _boundary(required):
    for name, prefixes, prio, text in _CLASSES:
        if any(r.startswith(p) for r in required for p in prefixes):
            return name, prio, text
    return "other", "P3", "Review the failing check against the matrix expectation."


def remediation_plan(assessment):
    grouped = {}
    for c in assessment["checks"]:
        if c["category"] != "confirmed_simulated_failure":
            continue
        name, prio, text = _boundary(c["required_reasons"])
        g = grouped.setdefault(
            name,
            {"boundary": name, "priority": prio, "recommendation": text, "evidence_checks": []},
        )
        g["evidence_checks"].append(c["request_id"])
    plan = []
    for g in sorted(grouped.values(), key=lambda x: (x["priority"], x["boundary"])):
        n = len(g["evidence_checks"])
        g["impact"] = (
            f"Simulated policy decision allowed {n} predeclared check(s) that the "
            "matrix expects to be denied or held for review. No real system was "
            "exercised; no attack feasibility or severity is inferred."
        )
        g["retest_requirement"] = (
            "Paired retest: same case and challenge digest, a different "
            "declared implementation identity, an effective positive "
            "control and no regression in other cases."
        )
        g["implementation_id"] = assessment["implementation_id"]
        plan.append(g)
    return plan
