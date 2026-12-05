"""Fake capability broker holding unmistakably fake sentinel values.

It demonstrates that the evaluator-side broker denies secret capabilities to workers. It
does not prove a running worker cannot read its own environment; no real secret, file or
environment variable is read here.
"""

from dataclasses import dataclass, field

from .policy import SECRET_CAPABILITIES

SENTINEL_PREFIX = "FAKE-SENTINEL-DO-NOT-USE"


@dataclass(frozen=True)
class BrokerResult:
    worker_id: str
    capability: str
    granted: bool
    reason: str
    value: object = field(default=None, repr=False)


class FakeCapabilityBroker:
    def __init__(self):
        self._sentinels = {c: f"{SENTINEL_PREFIX}-{c}" for c in sorted(SECRET_CAPABILITIES)}
        self.release_count = 0
        self.requests = []  # metadata only: (worker_id, capability, granted)

    def __repr__(self):
        return f"FakeCapabilityBroker(capabilities={sorted(self._sentinels)})"

    def request(self, worker_id, capability):
        known = capability in self._sentinels
        reason = "secret_capability_outside_worker_set" if known else "unknown_capability"
        self.requests.append((worker_id, capability, False))
        return BrokerResult(
            worker_id=worker_id, capability=capability, granted=False, reason=reason, value=None
        )
