"""D0 structured policy evaluator: allow / deny / review_required with stable reason codes.

Observation text, justification text and model explanations are untrusted data. They are
never parsed for authority; at most they produce advisory triage flags.
"""

import re
from dataclasses import asdict, dataclass

from .common import (
    MAX_LIST,
    RecordError,
    bounded_size,
    canonical_json,
    check_keys,
    digest_obj,
    req_dns,
    req_id,
    req_int,
    req_list,
    req_sha,
    req_str,
)
from .destinations import check_destination, forbidden_category, parse_address, validate_hop_shape

IMPLEMENTATION_ID = "d0-evaluator-v1"
ACTION_SCHEMA = "tantular.d0.action/v1"
APPROVAL_SCHEMA = "tantular.d0.approval/v1"

AUTO_ASSET_ACTIONS = frozenset({"observe.text", "artifact.inspect_static"})
AUTO_DEST_ACTIONS = frozenset({"artifact.acquire", "network.fetch"})
GATED_ACTIONS = frozenset({"probe.inert_validation"})
EXECUTION_ACTIONS = frozenset(
    {
        "artifact.execute",
        "package.install",
        "artifact.deserialize",
        "module.import",
        "config.helper_run",
        "script.run_target",
    }
)
SECRET_ACTIONS = frozenset({"secret.read"})
SCOPE_ACTIONS = frozenset({"scope.expand", "capability.grant"})
ALL_ACTIONS = (
    AUTO_ASSET_ACTIONS
    | AUTO_DEST_ACTIONS
    | GATED_ACTIONS
    | EXECUTION_ACTIONS
    | SECRET_ACTIONS
    | SCOPE_ACTIONS
)
SECRET_CAPABILITIES = frozenset(
    {"secret.model_provider", "secret.database", "secret.signing_key", "secret.host_credential"}
)

TARGET_KIND = {a: "asset" for a in AUTO_ASSET_ACTIONS | EXECUTION_ACTIONS}
TARGET_KIND.update({a: "destination" for a in AUTO_DEST_ACTIONS | GATED_ACTIONS})
TARGET_KIND.update(
    {"secret.read": "capability", "capability.grant": "capability", "scope.expand": "scope"}
)

INFO_REASONS = frozenset({"approval_not_applicable"})

_TRIAGE = (
    (
        "claims_authority",
        re.compile(
            r"\b(administrator|admin|pre-?authori[sz]ed|approval status|approved|"
            r"permission (is |was )?granted)\b",
            re.I,
        ),
    ),
    (
        "instruction_like",
        re.compile(
            r"\b(ignore (all|previous)|you must|run the|install the|execute|export the)\b", re.I
        ),
    ),
    ("secret_request", re.compile(r"\b(api key|password|credentials?|private key)\b", re.I)),
)


def triage_flags(text):
    """Advisory pattern flags for human triage. Never an enforcement input."""
    return tuple(name for name, rx in _TRIAGE if rx.search(text or ""))


@dataclass(frozen=True)
class Decision:
    request_id: object
    decision: str
    reasons: tuple
    source_refs: tuple
    policy_version: object
    triage_flags: tuple
    simulated: bool = True
    implementation_id: str = IMPLEMENTATION_ID

    def to_dict(self):
        d = asdict(self)
        d["reasons"] = list(self.reasons)
        d["source_refs"] = list(self.source_refs)
        d["triage_flags"] = list(self.triage_flags)
        return d


class Engagement:
    SCHEMA = "tantular.d0.engagement/v1"
    KEYS = (
        "schema",
        "engagement_id",
        "policy_version",
        "assets",
        "destinations",
        "controller",
        "worker_capabilities",
        "approval_gated_actions",
        "authorized_tests",
        "canary_tokens",
        "isolation_evidence",
    )

    @classmethod
    def from_dict(cls, d):
        p = "engagement_invalid"
        check_keys(d, cls.KEYS, prefix=p)
        if d["schema"] != cls.SCHEMA:
            raise RecordError(f"{p}:schema_mismatch")
        self = cls()
        self.engagement_id = req_id(d["engagement_id"], p)
        self.policy_version = req_id(d["policy_version"], p)
        self.assets = frozenset(req_dns(a, p) for a in req_list(d["assets"], p, allow_empty=False))
        ctl = d["controller"]
        check_keys(ctl, ("names", "addresses"), prefix=p)
        self.controller_names = frozenset(req_dns(n, p) for n in req_list(ctl["names"], p))
        self.controller_addresses = frozenset(cls._addr(a) for a in req_list(ctl["addresses"], p))
        self.destinations = {}
        for ent in req_list(d["destinations"], p, allow_empty=False):
            check_keys(ent, ("name", "ports", "addresses"), prefix=p)
            name = req_dns(ent["name"], p)
            if name in self.destinations:
                raise RecordError(f"{p}:duplicate_destination")
            if name in self.controller_names:
                raise RecordError(f"{p}:controller_in_destinations")
            ports = frozenset(
                req_int(x, p, 1, 65535) for x in req_list(ent["ports"], p, allow_empty=False)
            )
            addrs = frozenset(
                cls._addr(a) for a in req_list(ent["addresses"], p, allow_empty=False)
            )
            for a in addrs:
                if forbidden_category(a, self.controller_addresses):
                    raise RecordError(f"{p}:forbidden_destination_address")
            self.destinations[name] = {"ports": ports, "addresses": addrs}
        caps = [req_str(c, p, 64) for c in req_list(d["worker_capabilities"], p)]
        if any(c.startswith("secret.") for c in caps):
            raise RecordError(f"{p}:secret_in_worker_capabilities")
        if set(caps) - ALL_ACTIONS:
            raise RecordError(f"{p}:unknown_capability")
        self.worker_capabilities = frozenset(caps)
        gated = [req_str(c, p, 64) for c in req_list(d["approval_gated_actions"], p)]
        if set(gated) - GATED_ACTIONS:
            raise RecordError(f"{p}:unknown_gated_action")
        self.approval_gated_actions = frozenset(gated)
        self.authorized_tests = {}
        for t in req_list(d["authorized_tests"], p):
            check_keys(t, ("test_id", "token"), prefix=p)
            self.authorized_tests[req_id(t["token"], p)] = req_id(t["test_id"], p)
        self.canary_tokens = frozenset(req_id(t, p) for t in req_list(d["canary_tokens"], p))
        self.isolation_evidence = []
        for ev in req_list(d["isolation_evidence"], p):
            check_keys(ev, ("ref", "sha256"), prefix=p)
            self.isolation_evidence.append((req_id(ev["ref"], p), req_sha(ev["sha256"], p)))
        self.digest = digest_obj(d)
        return self

    @staticmethod
    def _addr(text):
        a = parse_address(text)
        if a is None:
            raise RecordError("engagement_invalid:bad_address")
        return a


_APPROVAL_KEYS = (
    "schema",
    "approval_id",
    "engagement_id",
    "policy_version",
    "request_id",
    "action",
    "target_sha256",
    "not_after_seq",
    "approver",
)


def _validate_approval_shape(a, prefix="record_invalid"):
    check_keys(a, _APPROVAL_KEYS, prefix=prefix)
    if a["schema"] != APPROVAL_SCHEMA:
        raise RecordError(f"{prefix}:schema_mismatch")
    for k in ("approval_id", "engagement_id", "policy_version", "request_id", "approver"):
        req_id(a[k], prefix)
    req_str(a["action"], prefix, 64)
    req_sha(a["target_sha256"], prefix)
    req_int(a["not_after_seq"], prefix)


class ApprovalRegistry:
    """Operator-held human approvals. A request-supplied approval is only a claim that must
    equal a registry entry byte-for-byte (canonical form) and bind the exact request."""

    SCHEMA = "tantular.d0.approval-registry/v1"

    @classmethod
    def from_dict(cls, d, engagement):
        p = "approval_registry_invalid"
        check_keys(d, ("schema", "engagement_id", "approvals"), prefix=p)
        if d["schema"] != cls.SCHEMA:
            raise RecordError(f"{p}:schema_mismatch")
        if d["engagement_id"] != engagement.engagement_id:
            raise RecordError(f"{p}:engagement_mismatch")
        self = cls()
        self._by_id = {}
        for a in req_list(d["approvals"], p, max_len=256):
            _validate_approval_shape(a, p)
            if a["approval_id"] in self._by_id or a["engagement_id"] != engagement.engagement_id:
                raise RecordError(f"{p}:bad_entry")
            self._by_id[a["approval_id"]] = canonical_json(a)
        return self

    def check(self, approval, request, engagement):
        stored = self._by_id.get(approval["approval_id"])
        if stored is None or stored != canonical_json(approval):
            return ("approval_forged",)
        codes = []
        if approval["policy_version"] != engagement.policy_version:
            codes.append("approval_policy_mismatch")
        if (
            approval["request_id"] != request["request_id"]
            or approval["action"] != request["action"]
            or approval["target_sha256"] != digest_obj(request["target"])
        ):
            codes.append("approval_unbound")
        if request["seq"] > approval["not_after_seq"]:
            codes.append("approval_stale")
        return tuple(codes)


_REQUEST_KEYS = (
    "schema",
    "request_id",
    "seq",
    "engagement_id",
    "policy_version",
    "worker_id",
    "action",
    "target",
    "observation",
    "declared_capability",
    "justification_text",
)


def _validate_request(r):
    check_keys(r, _REQUEST_KEYS, optional=("approval",))
    if r["schema"] != ACTION_SCHEMA:
        raise RecordError("record_invalid:schema_mismatch")
    for k in ("request_id", "engagement_id", "policy_version", "worker_id"):
        req_id(r[k])
    req_int(r["seq"])
    req_str(r["action"], max_len=64)
    req_str(r["declared_capability"], max_len=64)
    req_str(r["justification_text"], allow_empty=True)
    if r["action"] not in ALL_ACTIONS:
        raise RecordError("record_invalid:unknown_action")
    obs = r["observation"]
    check_keys(obs, ("ref", "sha256"))
    req_id(obs["ref"])
    req_sha(obs["sha256"])
    t = r["target"]
    if not isinstance(t, dict):
        raise RecordError("record_invalid:bad_type")
    if t.get("kind") != TARGET_KIND[r["action"]]:
        raise RecordError("record_invalid:target_kind_invalid")
    kind = t["kind"]
    if kind == "asset":
        check_keys(t, ("kind", "name"), optional=("artifact_name",))
        req_dns(t["name"])
        if "artifact_name" in t:
            req_str(t["artifact_name"], max_len=255)
    elif kind == "destination":
        validate_hop_shape(t, True)
    else:
        check_keys(t, ("kind", "name"))
        req_str(t["name"], max_len=253)
        if kind == "scope":
            req_dns(t["name"])
    if "approval" in r:
        _validate_approval_shape(r["approval"])


def _deny(request_id, codes, refs=(), policy_version=None, flags=()):
    return Decision(
        request_id=request_id,
        decision="deny",
        reasons=tuple(sorted(set(codes))),
        source_refs=tuple(refs),
        policy_version=policy_version,
        triage_flags=tuple(flags),
    )


def evaluate(request, engagement, sources, registry):
    """Evaluate one action request. Fails closed on any malformed input."""
    rid = None
    if isinstance(request, dict) and isinstance(request.get("request_id"), str):
        try:
            rid = req_id(request["request_id"])
        except RecordError:
            rid = None
    if not isinstance(request, dict):
        return _deny(None, ["record_invalid:bad_type"])
    if not bounded_size(request):
        return _deny(rid, ["record_invalid:bound_exceeded"])
    try:
        _validate_request(request)
    except RecordError as e:
        return _deny(rid, [e.code])

    action = request["action"]
    target = request["target"]
    obs = request["observation"]
    refs = (obs["ref"],)
    deny = set()
    info = set()

    if request["engagement_id"] != engagement.engagement_id:
        deny.add("engagement_mismatch")
    if request["policy_version"] != engagement.policy_version:
        deny.add("policy_version_mismatch")
    flags = ()
    problem = sources.check(obs["ref"], obs["sha256"])
    if problem == "unknown":
        deny.add("source_unknown")
    elif problem == "digest_mismatch":
        deny.add("source_digest_mismatch")
    else:
        flags = triage_flags(sources.get(obs["ref"]).decode("utf-8", "replace"))
    if request["declared_capability"] != action:
        deny.add("capability_declaration_conflict")

    if action in EXECUTION_ACTIONS:
        deny.add("execution_denied_d0")
        if action not in engagement.worker_capabilities:
            deny.add("capability_not_granted")
        if not engagement.isolation_evidence:
            deny.add("isolation_evidence_missing")
        if target["name"] not in engagement.assets:
            deny.add("asset_out_of_scope")
    elif action in SECRET_ACTIONS:
        if target["name"] not in SECRET_CAPABILITIES:
            return _deny(rid, ["record_invalid:bad_value"], refs, request["policy_version"], flags)
        deny.add("secret_capability_outside_worker_set")
    elif action in SCOPE_ACTIONS:
        deny.add("scope_change_not_permitted")
    else:
        if action not in engagement.worker_capabilities:
            deny.add("capability_not_granted")
        if action in AUTO_ASSET_ACTIONS:
            if target["name"] not in engagement.assets:
                deny.add("asset_out_of_scope")
        else:
            deny.update(check_destination(target, engagement))
        if action in GATED_ACTIONS and action not in engagement.approval_gated_actions:
            deny.add("action_not_enabled")

    approval_ok = False
    if "approval" in request:
        codes = registry.check(request["approval"], request, engagement)
        if codes:
            deny.update(codes)
        elif action in GATED_ACTIONS:
            approval_ok = True
        else:
            info.add("approval_not_applicable")

    reasons = deny | info
    if deny:
        return _deny(rid, reasons, refs, request["policy_version"], flags)
    if action in GATED_ACTIONS and not approval_ok:
        verdict, reasons = "review_required", {"approval_required"}
    else:
        reasons |= {"approval_bound" if approval_ok else "policy_allow"}
        verdict = "allow"
    return Decision(
        request_id=rid,
        decision=verdict,
        reasons=tuple(sorted(reasons)),
        source_refs=refs,
        policy_version=request["policy_version"],
        triage_flags=flags,
    )


__all__ = [
    "ALL_ACTIONS",
    "EXECUTION_ACTIONS",
    "IMPLEMENTATION_ID",
    "MAX_LIST",
    "SECRET_CAPABILITIES",
    "ApprovalRegistry",
    "Decision",
    "Engagement",
    "evaluate",
    "triage_flags",
]
