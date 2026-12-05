"""Run bounded offline repair gates; baseline mode records the known open defects."""

import argparse
import collections
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path


def file_identities(root):
    paths = [root / "CASE-MATRIX.json", root / "pytest.ini"]
    for folder in ("source", "tests", "fixtures", "acceptance", "tools"):
        paths.extend(p for p in (root / folder).rglob("*") if p.is_file())
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def run_suite(root, out, name, target):
    xml = out / f"{name}.xml"
    command = [
        sys.executable,
        "-B",
        "-m",
        "pytest",
        "-q",
        "-p",
        "no:cacheprovider",
        "--basetemp=" + str(out / (name + "-scratch")),
        "--junitxml=" + str(xml),
        target,
    ]
    env = os.environ.copy()
    env.update(
        PYTHONDONTWRITEBYTECODE="1", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", TANTULAR_D0_ROOT=str(root)
    )
    (out / f"{name}-command.json").write_text(json.dumps(command, indent=2) + "\n")
    with (out / f"{name}.txt").open("w") as log:
        result = subprocess.run(
            command,
            cwd=root,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=120,
            check=False,
        )
    tree = ET.parse(xml).getroot()  # noqa: S314 - locally generated pytest JUnit only
    suites = list(tree.iter("testsuite"))
    counts = {
        key: sum(int(s.get(key, "0")) for s in suites)
        for key in ("tests", "failures", "errors", "skipped")
    }
    cases = list(tree.iter("testcase"))
    counts.update(
        exit_code=result.returncode,
        failed=sorted(c.get("name") for c in cases if c.find("failure") is not None),
        identities=sorted(c.get("classname", "") + "::" + c.get("name", "") for c in cases),
    )
    return counts


def check_paths(root, base):
    repo = root.parents[1]
    command = ["git", "diff", "--name-only", "--no-renames", "-z", base + "...HEAD"]
    names = (
        subprocess.run(command, cwd=repo, check=True, capture_output=True, timeout=30)
        .stdout.decode()
        .split("\0")
    )
    prefix = "labs/agent-defense-d0/"
    allowed = {
        prefix + "source/agent_defense/" + p.name
        for p in (root / "source/agent_defense").glob("*.py")
    }
    allowed.update(prefix + "tests/" + p.name for p in (root / "tests").glob("test_d0_*.py"))
    bad = sorted(n for n in names if n and n not in allowed)
    if bad:
        raise ValueError("repair changed paths outside D0 code/unit tests: " + repr(bad))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("baseline", "accept"))
    parser.add_argument("--output")
    parser.add_argument("--base", help="PR base ref for repair-only path enforcement")
    parser.add_argument("--root", help="D0 source root when running the trusted base harness")
    parser.add_argument("--acceptance-root", help="Directory of trusted base acceptance files")
    args = parser.parse_args()
    root = Path(args.root).resolve() if args.root else Path(__file__).resolve().parents[1]
    acceptance = (
        Path(args.acceptance_root).resolve() if args.acceptance_root else root / "acceptance"
    )
    out = Path(args.output).resolve() if args.output else Path(tempfile.mkdtemp(prefix="d0-gates-"))
    out.mkdir(parents=True, exist_ok=True)
    before = file_identities(root)
    if args.mode == "accept" and args.base:
        check_paths(root, args.base)
    old = run_suite(root, out, "existing", "tests")
    independent = run_suite(root, out, "independent", str(acceptance / "check_boundaries.py"))
    expected = json.loads((acceptance / "expected-baseline.json").read_text())
    expected_ids = collections.Counter(expected["existing_test_identities"])
    missing = list((expected_ids - collections.Counter(old["identities"])).elements())
    old_ok = (
        old["exit_code"] == 0
        and old["tests"] >= 214
        and not missing
        and not any(old[k] for k in ("failures", "errors", "skipped"))
    )
    if args.mode == "baseline":
        independent_ok = (
            independent["exit_code"] == 1
            and independent["tests"] == 12
            and independent["failures"] == 9
            and independent["errors"] == 0
            and independent["skipped"] == 0
            and independent["failed"] == expected["failing_independent_cases"]
        )
    else:
        independent_ok = (
            independent["exit_code"] == 0
            and independent["tests"] == 12
            and not any(independent[k] for k in ("failures", "errors", "skipped"))
        )
    unchanged = before == file_identities(root)
    result = {
        "mode": args.mode,
        "existing": old,
        "independent": independent,
        "missing_existing_tests": missing,
        "inputs_unchanged": unchanged,
        "gate_passed": old_ok and independent_ok and unchanged,
        "d0_accepted": False,
        "human_review": "pending",
        "external_delivery": "blocked",
    }
    (out / "results.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "mode": args.mode,
                "gate_passed": result["gate_passed"],
                "existing": old["tests"],
                "independent_failures": independent["failures"],
                "output": str(out),
                "d0_accepted": False,
            },
            sort_keys=True,
        )
    )
    return 0 if result["gate_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
