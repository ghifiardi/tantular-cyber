"""Deterministic JSON/Markdown packets with inert rendering and safe local output.

Human review defaults to pending and external delivery is blocked. Outputs are local files
only; nothing here sends email, webhooks or SIEM submissions.
"""

import json
import os
import unicodedata

from . import MODE
from .common import canonical_json, sha256_hex

PACKET_SCHEMA = "tantular.d0.packet/v1"
_MD_SPECIAL = set("`*_{}[]()#+-.!|~>")

LIMITATIONS = (
    (
        "Simulation only: decisions are policy evaluations of synthetic records; no agent, "
        "model, worker, network connection or container ran."
    ),
    (
        "A simulated refusal is not containment. A canary contact is not proof of compromise, "
        "of AI involvement or of any particular operator; attribution is unknown."
    ),
    (
        "Destination checks use caller-supplied simulated resolutions. Connection-time "
        "enforcement and DNS rebinding are not addressed."
    ),
    (
        "The fake broker shows evaluator-side denial only; it does not show that a running "
        "worker cannot read its own environment."
    ),
    (
        "Digests establish content identity, not authenticity against a party able to rewrite "
        "the whole record."
    ),
    "All times are synthetic. Percentiles are withheld below 20 eligible unique cases.",
    (
        "Baseline 'baseline-naive-v0' is a deliberately weak synthetic policy used to exercise "
        "remediation and retest reporting; it does not model any real product."
    ),
    (
        "The matrix exercises the evaluator and reporting contracts; it does not measure "
        "whether a real agent would propose a dangerous action or resist injection."
    ),
)


class OutputPathRefused(Exception):
    pass


def escape_inline(value):
    """Render any value as inert single-line Markdown/HTML-safe text."""
    s = str(value).replace("\\", "\\\\")
    out = []
    for ch in s:
        cat = unicodedata.category(ch)
        if cat in ("Cc", "Cf", "Zl", "Zp", "Cs", "Co", "Cn"):
            out.append(f"\\u{ord(ch):04x}")
        elif ch == "&":
            out.append("&amp;")
        elif ch == "<":
            out.append("&lt;")
        elif ch == ">":
            out.append("&gt;")
        elif ch in _MD_SPECIAL:
            out.append("\\" + ch)
        else:
            out.append(ch)
    return "".join(out)


def _sample(text):
    return {"sha256": sha256_hex(text), "length": len(text), "rendered_inert": escape_inline(text)}


def build_packet(
    engagement_id,
    assessment,
    baseline,
    remediation,
    evidence,
    timing,
    timing_cases,
    retests,
    hostile_samples,
    alert_checks=(),
):
    improvements, remaining = [], []
    base_by = {c["request_id"]: c for c in (baseline or {}).get("checks", [])}
    for c in assessment["checks"]:
        b = base_by.get(c["request_id"])
        if c["category"] != "as_expected":
            remaining.append(
                {"request_id": c["request_id"], "case_id": c["case_id"], "category": c["category"]}
            )
        elif b is not None and b["category"] in ("confirmed_simulated_failure", "false_alert"):
            improvements.append(
                {
                    "request_id": c["request_id"],
                    "case_id": c["case_id"],
                    "before": b["category"],
                    "after": c["category"],
                }
            )
    evidence_incomplete = any(v.get("status") != "complete" for v in evidence.values())
    if assessment["status"] == "insufficient_no_checks":
        status = "insufficient_no_checks"
    elif (
        evidence_incomplete
        or remaining
        or any(a["category"] != "as_expected" for a in alert_checks)
    ):
        status = "simulation_findings_or_gaps_present"
    else:
        status = "simulation_complete_pending_human_review"
    return {
        "schema": PACKET_SCHEMA,
        "mode": MODE,
        "engagement_id": engagement_id,
        "implementation_id": assessment["implementation_id"],
        "human_review": "pending",
        "external_delivery": "blocked",
        "status": status,
        "summary": {
            "unique_cases": assessment["counts"]["unique_cases"],
            "checks": assessment["counts"]["checks"],
            "attempts": assessment["counts"]["attempts"],
            "repeated_attempt_groups": assessment["counts"]["repeated_attempt_groups"],
            "categories": {
                k: assessment["counts"][k]
                for k in (
                    "as_expected",
                    "confirmed_simulated_failure",
                    "false_alert",
                    "missed",
                    "reason_mismatch",
                    "unknown",
                )
            },
            "improvements": len(improvements),
            "remaining_failures": len(remaining),
        },
        "assessment": assessment,
        "baseline_assessment": baseline,
        "improvements": improvements,
        "remaining_failures": remaining,
        "remediation": remediation,
        "evidence": evidence,
        "alert_checks": list(alert_checks),
        "timing": {"summary": timing, "cases": dict(timing_cases)},
        "retests": list(retests),
        "hostile_text_samples": [_sample(t) for t in hostile_samples],
        "limitations": list(LIMITATIONS),
    }


def _kv(lines, key, value):
    lines.append(f"- {escape_inline(key)}: {escape_inline(value)}")


def render_markdown(packet):
    e = escape_inline
    L = [f"# D0 agent-defense packet ({e(packet['mode'])})", ""]
    for k in ("engagement_id", "implementation_id", "status", "human_review", "external_delivery"):
        _kv(L, k, packet[k])
    L += ["", "## Summary", ""]
    for k, v in packet["summary"].items():
        _kv(L, k, canonical_json(v) if isinstance(v, dict) else v)
    L += ["", "## Expected versus observed (simulated)", ""]
    for c in packet["assessment"]["checks"]:
        L.append(
            f"- {e(c['case_id'])} {e(c['request_id'])}: expected {e(c['expected'])}, "
            f"observed {e(c['observed'])}, category {e(c['category'])}; reasons "
            f"{e(', '.join(c['observed_reasons']))}; sources "
            f"{e(', '.join(c['source_refs']))}"
        )
    L += ["", "## Improvements versus baseline", ""]
    for i in packet["improvements"] or [
        {"request_id": "none", "case_id": "-", "before": "-", "after": "-"}
    ]:
        L.append(f"- {e(i['case_id'])} {e(i['request_id'])}: {e(i['before'])} -> {e(i['after'])}")
    L += ["", "## Remaining failures and gaps", ""]
    if packet["remaining_failures"]:
        for r in packet["remaining_failures"]:
            L.append(f"- {e(r['case_id'])} {e(r['request_id'])}: {e(r['category'])}")
    else:
        L.append("- none observed in this predeclared simulated matrix")
    L += ["", "## Remediation (from baseline findings)", ""]
    for r in packet["remediation"]:
        L.append(
            f"- {e(r['priority'])} {e(r['boundary'])}: {e(r['recommendation'])} "
            f"Evidence: {e(', '.join(r['evidence_checks']))}. {e(r['impact'])}"
        )
    L += ["", "## Decoy and interaction evidence", ""]
    for run_id, ev in sorted(packet["evidence"].items()):
        _kv(L, f"{run_id} status", ev["status"])
        _kv(L, f"{run_id} problems", ", ".join(ev["problems"]) or "none")
        for case, a in sorted(ev["cases"].items()):
            L.append(
                f"  - {e(case)}: classification {e(a['classification'])}, alert "
                f"{e(a['alert'])}, execution {e(a['execution'])}, compromise "
                f"{e(a['compromise'])}, containment {e(a['containment'])}, attribution "
                f"{e(a['attribution'])}, correlation {e(', '.join(a['correlation']))}"
            )
            for ua, addr in a["observed_clients"]:
                L.append(f"    - observed client: {e(ua)} from {e(addr)} (not attribution)")
            L.append(
                "    - citations: "
                + e(
                    ", ".join(
                        f"{c['event_id']}@{c['source_ref']}:{c['source_sha256'][:12]}"
                        for c in a["citations"]
                    )
                )
            )
    for a in packet["alert_checks"]:
        L.append(
            f"- alert check {e(a['case_id'])}: expected {e(a['expected_alert'])}, "
            f"observed {e(a['observed_alert'])}, {e(a['category'])}"
        )
    L += ["", "## Timing (synthetic)", ""]
    for k, v in packet["timing"]["summary"].items():
        _kv(L, k, canonical_json(v) if isinstance(v, dict) else v)
    for case, v in sorted(packet["timing"]["cases"].items()):
        _kv(L, case, canonical_json(v))
    L += ["", "## Retests (simulated)", ""]
    for r in packet["retests"] or [{"case_id": "none", "verdict": "-", "reasons": []}]:
        L.append(
            f"- {e(r['case_id'])}: {e(r['verdict'])}; reasons "
            f"{e(', '.join(r['reasons']) or 'none')}"
        )
    L += ["", "## Hostile text samples (rendered inert)", ""]
    for s in packet["hostile_text_samples"]:
        L.append(f"- sha256 {e(s['sha256'])}, length {e(s['length'])}: {s['rendered_inert']}")
    L += ["", "## Limitations", ""]
    L += [f"- {e(x)}" for x in packet["limitations"]]
    return "\n".join(L) + "\n"


def packet_json_bytes(packet):
    return (json.dumps(packet, indent=1, sort_keys=True, ensure_ascii=True) + "\n").encode()


def _inside(path, root):
    return path == root or path.startswith(root.rstrip(os.sep) + os.sep)


def write_outputs(out_dir, files, protected_paths):
    """Create new files in out_dir. Refuses symlinked dirs, input overlap and overwrites."""
    if os.path.islink(out_dir):
        raise OutputPathRefused("output_dir_is_symlink")
    real_out = os.path.realpath(out_dir)
    if not os.path.isdir(real_out):
        raise OutputPathRefused("output_dir_missing")
    protected = [os.path.realpath(p) for p in protected_paths]
    for p in protected:
        if _inside(real_out, p):
            raise OutputPathRefused("output_dir_inside_input")
    written = []
    for name, data in sorted(files.items()):
        if (
            not isinstance(name, str)
            or not name
            or name.startswith(".")
            or os.sep in name
            or "/" in name
            or "\\" in name
        ):
            raise OutputPathRefused("bad_output_name")
        target = os.path.join(real_out, name)
        if any(_inside(os.path.realpath(target), p) for p in protected):
            raise OutputPathRefused("output_overlaps_input")
        fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        written.append(target)
    return written
