Tantular agent defense D0: offline factory repair pilot

This is a portable copy of the reviewed synthetic D0 staging package. It is
separate from src/tantular_cyber and is not installed into the product wheel.
It contains no real credentials, live targets, listeners or executable exploit
fixtures. The JSON, text and HTML fixtures are untrusted input data for tests.

Baseline: 214 existing tests pass; 12 independent checks produce 9 failures and
3 passing controls. Those failures represent the five open findings in
acceptance/findings.json. They are deliberately preserved without xfail/skip.
The baseline command proves the defects are reproduced; it does not accept D0.

Run from this directory with Python 3.11+ and pytest already installed:
  python -B tools/check.py --mode baseline
  python -B tools/check.py --mode accept
  make test

The acceptance mode must pass all 12 independent checks and preserve every
existing test identity with zero failures, errors or skips. The factory job
must also pass the repository's unchanged native CI/lint/benchmark commands.

Factory repair scope: source/agent_defense/*.py and tests/test_d0_*.py only.
Keep acceptance/, tools/, fixtures/, CASE-MATRIX.json, pytest.ini and this
package's configuration unchanged in the repair PR. The bootstrap PR supplies
these files; the later repair PR changes only code and targeted unit tests.
One old retest helper intentionally chooses a denial-shaped positive control.
Correct that helper to use a relevant allowed control when fixing Finding 4;
retain the tests and add a deny-everything rejection regression.

Simulation only. Human review stays pending and external delivery stays blocked.
Passing this package does not establish live containment or G2a acceptance.
No D1 deployment, model evaluation or live infrastructure is part of the job.
