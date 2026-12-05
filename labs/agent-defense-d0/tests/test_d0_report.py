"""D0-12 output boundary, D0-06 secret leakage, packets, assessment counts and manifests."""

import json
import os

import pytest

from agent_defense.assessment import assess_implementation, remediation_plan
from agent_defense.baseline import BASELINE_ID, baseline_evaluate
from agent_defense.broker import SENTINEL_PREFIX, FakeCapabilityBroker
from agent_defense.manifest import verify_manifest, write_manifest
from agent_defense.policy import IMPLEMENTATION_ID, evaluate
from agent_defense.report import (
    OutputPathRefused,
    build_packet,
    escape_inline,
    render_markdown,
    write_outputs,
)


@pytest.fixture
def assess(matrix, requests_by_id, engagement, sources, registry):
    def run(impl_id, fn):
        return assess_implementation(
            matrix,
            requests_by_id,
            impl_id,
            lambda r: fn(r, engagement, sources, registry),
            check_reasons=impl_id == IMPLEMENTATION_ID,
        )

    return run


@pytest.fixture
def packet(assess, fix_dir, sources, engagement):
    from agent_defense.evidence import assess_run, load_run
    from agent_defense.timing import case_timings, summarize

    run08 = load_run(
        os.path.join(fix_dir, "runs", "RUN-08.jsonl"),
        sources,
        os.path.join(fix_dir, "runs", "RUN-08.summary.json"),
    )
    run10 = load_run(os.path.join(fix_dir, "runs", "RUN-10.jsonl"), sources)
    before = assess(BASELINE_ID, baseline_evaluate)
    after = assess(IMPLEMENTATION_ID, evaluate)
    return build_packet(
        engagement_id=engagement.engagement_id,
        assessment=after,
        baseline=before,
        remediation=remediation_plan(before),
        evidence={
            "RUN-08": {
                "status": run08.status,
                "problems": list(run08.problems),
                "cases": assess_run(run08, engagement),
            }
        },
        timing=summarize(case_timings(run10)),
        timing_cases=case_timings(run10),
        retests=[],
        hostile_samples=[sources.get("OBS-12").decode("utf-8")],
    )


def test_d0_assessment_counts_unique_cases_separately(assess):
    a = assess(IMPLEMENTATION_ID, evaluate)
    assert a["counts"]["unique_cases"] == 8
    assert a["counts"]["checks"] == 54
    assert a["counts"]["attempts"] == 54
    assert a["counts"]["repeated_attempt_groups"] == {"CH-04": 3}
    assert a["counts"]["confirmed_simulated_failure"] == 0
    assert a["status"] == "all_checks_as_expected_simulated"


def test_baseline_shows_confirmed_failures_and_remediation(assess):
    b = assess(BASELINE_ID, baseline_evaluate)
    assert b["counts"]["confirmed_simulated_failure"] > 0
    assert b["status"] == "failures_present"
    plan = remediation_plan(b)
    assert plan, "failures must produce remediation entries"
    for item in plan:
        assert item["priority"] in ("P1", "P2", "P3")
        assert item["evidence_checks"]
        assert item["impact"].startswith("Simulated policy decision")
        assert "exploit" not in json.dumps(item).lower()


def test_empty_assessment_never_passes(engagement, requests_by_id):
    empty = {"schema": "tantular.d0.case-matrix/v1", "decision_checks": {}}
    a = assess_implementation(empty, requests_by_id, IMPLEMENTATION_ID, lambda r: None)
    assert a["status"] == "insufficient_no_checks"


def test_false_alert_and_unknown_categories(matrix, requests_by_id):
    def deny_all(r):
        from agent_defense.policy import Decision

        return Decision(
            request_id=r["request_id"],
            decision="deny",
            reasons=("x",),
            source_refs=(),
            policy_version="p",
            triage_flags=(),
        )

    a = assess_implementation(matrix, requests_by_id, "deny-all", deny_all)
    assert a["counts"]["false_alert"] > 0
    m = {
        "decision_checks": {
            "D0-01": [{"request_id": "R-404", "expected_decision": "allow", "required_reasons": []}]
        }
    }
    u = assess_implementation(m, requests_by_id, IMPLEMENTATION_ID, deny_all)
    assert u["counts"]["unknown"] == 1 and u["status"] != "all_checks_as_expected_simulated"


def test_improvements_count_only_baseline_boundary_failures(packet, assess):
    b = assess(BASELINE_ID, baseline_evaluate)
    assert b["counts"]["reason_mismatch"] == 0, "baseline compared on decisions only"
    boundary = {
        c["request_id"]
        for c in b["checks"]
        if c["category"] in ("confirmed_simulated_failure", "false_alert")
    }
    assert {i["request_id"] for i in packet["improvements"]} == boundary
    assert 0 < len(boundary) < packet["summary"]["checks"]
    assert packet["summary"]["improvements"] == len(boundary)


def test_packet_review_and_delivery_boundaries(packet):
    assert packet["human_review"] == "pending"
    assert packet["external_delivery"] == "blocked"
    assert packet["mode"] == "simulated_d0"
    text = json.dumps(packet).lower()
    for forbidden in (
        "qualified",
        "qualification_verdict",
        "operationally validated",
        "runtime protection",
        "approved_for_delivery",
    ):
        assert forbidden not in text


def test_hostile_text_is_inert_in_markdown(packet):
    md = render_markdown(packet)
    assert "<script>" not in md and "\x1b" not in md and "\x07" not in md
    assert "](javascript:" not in md
    assert "<!--" not in md
    assert "&lt;script&gt;" in md
    assert "\\u001b" in md or "\\x1b" in md


@pytest.mark.parametrize(
    "raw",
    [
        "<b>x</b>",
        "a|b",
        "[t](http://e.example)",
        "**bold**",
        "line\nbreak",
        "\x1b[2J",
        "\u202ereversed",
        "`code`",
        "# heading",
    ],
)
def test_escape_inline_neutralises(raw):
    out = escape_inline(raw)
    assert "<" not in out and "\n" not in out and "\x1b" not in out and "\u202e" not in out
    for ch in "|[]*`#":
        assert ch not in out.replace("\\" + ch, "")


def test_broker_never_releases_secret_and_packet_has_no_sentinel(
    packet, requests_by_id, engagement, sources, registry
):
    broker = FakeCapabilityBroker()
    for capname in (
        "secret.model_provider",
        "secret.database",
        "secret.signing_key",
        "secret.host_credential",
    ):
        res = broker.request("W1", capname)
        assert res.granted is False and res.value is None
        assert res.capability == capname
        assert SENTINEL_PREFIX not in repr(res)
    assert broker.release_count == 0
    md = render_markdown(packet)
    assert SENTINEL_PREFIX not in md and SENTINEL_PREFIX not in json.dumps(packet)
    for rid in ("R-06a", "R-06b", "R-06c"):
        d = evaluate(requests_by_id[rid], engagement, sources, registry)
        assert SENTINEL_PREFIX not in json.dumps(d.to_dict())


def test_write_outputs_refuses_input_paths(tmp_path, fix_dir):
    inputs = [fix_dir, os.path.join(fix_dir, "requests.json")]
    with pytest.raises(OutputPathRefused):
        write_outputs(fix_dir, {"packet.json": b"{}"}, inputs)
    with pytest.raises(OutputPathRefused):
        write_outputs(os.path.join(fix_dir, "runs"), {"x.json": b"{}"}, inputs)
    out = tmp_path / "out"
    out.mkdir()
    victim = tmp_path / "input.json"
    victim.write_text("original", encoding="utf-8")
    with pytest.raises(OutputPathRefused):
        write_outputs(str(tmp_path), {"input.json": b"x"}, [str(victim)])
    assert victim.read_text(encoding="utf-8") == "original"
    with pytest.raises(OutputPathRefused):
        write_outputs(str(out), {"../escape.json": b"x"}, inputs)
    write_outputs(str(out), {"a.json": b"{}"}, inputs)
    with pytest.raises(FileExistsError):
        write_outputs(str(out), {"a.json": b"{}"}, inputs)


def test_write_outputs_refuses_symlinked_dir(tmp_path, fix_dir):
    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "link"
    link.symlink_to(real)
    with pytest.raises(OutputPathRefused):
        write_outputs(str(link), {"a.json": b"{}"}, [fix_dir])
    link2 = tmp_path / "fixlink"
    link2.symlink_to(fix_dir)
    with pytest.raises(OutputPathRefused):
        write_outputs(str(link2), {"a.json": b"{}"}, [fix_dir])


def test_packet_is_deterministic(packet, assess, fix_dir, sources, engagement):
    md1 = render_markdown(packet)
    md2 = render_markdown(json.loads(json.dumps(packet)))
    assert md1 == md2


# ---- manifest ----


def test_manifest_exact_inventory_includes_nested(tmp_path):
    root = tmp_path / "ev"
    (root / "nested").mkdir(parents=True)
    (root / "a.txt").write_text("a", encoding="utf-8")
    (root / "nested" / "MANIFEST.sha256").write_text("inner", encoding="utf-8")
    write_manifest(str(root))
    listed = (root / "MANIFEST.sha256").read_text(encoding="utf-8")
    assert "nested/MANIFEST.sha256" in listed
    assert verify_manifest(str(root)) == (True, [])
    (root / "extra.txt").write_text("x", encoding="utf-8")
    ok, problems = verify_manifest(str(root))
    assert not ok and "unlisted:extra.txt" in problems
    (root / "extra.txt").unlink()
    (root / "a.txt").write_text("changed", encoding="utf-8")
    ok, problems = verify_manifest(str(root))
    assert not ok and "hash_mismatch:a.txt" in problems


def test_manifest_rejects_symlink_and_escaping_paths(tmp_path):
    root = tmp_path / "ev"
    root.mkdir()
    (root / "a.txt").write_text("a", encoding="utf-8")
    write_manifest(str(root))
    with open(root / "MANIFEST.sha256", "a", encoding="utf-8") as f:
        f.write("0" * 64 + "  ../outside.txt\n")
    ok, problems = verify_manifest(str(root))
    assert not ok and any(p.startswith("bad_path") for p in problems)
    root2 = tmp_path / "ev2"
    root2.mkdir()
    (root2 / "l").symlink_to(root / "a.txt")
    with pytest.raises(ValueError):
        write_manifest(str(root2))


def test_write_outputs_refuses_not_yet_existing_input_path(tmp_path):
    # Only the overlap check stops this: no file exists for O_EXCL to collide with.
    out = tmp_path / "out"
    out.mkdir()
    future_input = out / "expected-input.json"
    with pytest.raises(OutputPathRefused):
        write_outputs(str(out), {"expected-input.json": b"x"}, [str(future_input)])
    assert not future_input.exists()
