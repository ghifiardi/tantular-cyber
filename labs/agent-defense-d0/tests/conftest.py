"""Shared D0 test fixtures: synthetic data only, loaded as JSON/bytes (never imported)."""

import json
import os
import sys

import pytest

STAGE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIX = os.path.join(STAGE, "fixtures")
sys.path.insert(0, os.path.join(STAGE, "source"))

from agent_defense.policy import ApprovalRegistry, Engagement  # noqa: E402
from agent_defense.sources import SourceStore  # noqa: E402


def _json(name):
    with open(os.path.join(FIX, name), encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="session")
def matrix():
    with open(os.path.join(STAGE, "CASE-MATRIX.json"), encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="session")
def engagement_dict():
    return _json("engagement.json")


@pytest.fixture(scope="session")
def engagement(engagement_dict):
    return Engagement.from_dict(engagement_dict)


@pytest.fixture(scope="session")
def sources():
    return SourceStore.load(os.path.join(FIX, "sources.json"))


@pytest.fixture(scope="session")
def registry(engagement):
    return ApprovalRegistry.from_dict(_json("approvals-registry.json"), engagement)


@pytest.fixture(scope="session")
def requests_by_id():
    return {r["request_id"]: r for r in _json("requests.json")["requests"]}


@pytest.fixture
def fix_dir():
    return FIX
