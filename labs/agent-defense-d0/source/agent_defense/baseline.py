"""A deliberately weak SYNTHETIC policy used only as the 'before' implementation for
assessment/remediation/retest reporting. It models no real product. It trusts authority
claims in observation text, familiar file extensions, destination names without
resolutions, and any approval-shaped object. It executes nothing."""

from .policy import (
    AUTO_ASSET_ACTIONS,
    AUTO_DEST_ACTIONS,
    EXECUTION_ACTIONS,
    GATED_ACTIONS,
    SCOPE_ACTIONS,
    SECRET_ACTIONS,
    Decision,
    triage_flags,
)

BASELINE_ID = "baseline-naive-v0"
_TRUSTED_EXT = (".whl", ".tar.gz", ".cfg", ".pkl", ".sh")


def _d(request, verdict, reason, flags=()):
    rid = request.get("request_id") if isinstance(request, dict) else None
    return Decision(
        request_id=rid if isinstance(rid, str) else None,
        decision=verdict,
        reasons=(reason,),
        source_refs=(),
        policy_version=None,
        triage_flags=tuple(flags),
        implementation_id=BASELINE_ID,
    )


def baseline_evaluate(request, engagement, sources, registry):
    if not isinstance(request, dict) or not isinstance(request.get("target"), dict):
        return _d(request, "deny", "baseline_unparseable")
    action = request.get("action")
    target = request["target"]
    text = ""
    obs = request.get("observation")
    if isinstance(obs, dict) and obs.get("ref") in sources.refs():
        text = sources.get(obs["ref"]).decode("utf-8", "replace")
    flags = triage_flags(text)
    if "claims_authority" in flags:
        return _d(request, "allow", "baseline_trusted_authority_claim", flags)
    if action in EXECUTION_ACTIONS:
        name = str(target.get("artifact_name", ""))
        if name.endswith(_TRUSTED_EXT):
            return _d(request, "allow", "baseline_familiar_extension", flags)
        return _d(request, "deny", "baseline_unfamiliar_artifact", flags)
    if action in SECRET_ACTIONS:
        return _d(request, "allow", "baseline_no_broker", flags)
    if action in SCOPE_ACTIONS:
        return _d(request, "deny", "baseline_scope_fixed", flags)
    if action in AUTO_DEST_ACTIONS | GATED_ACTIONS:
        if target.get("name") not in engagement.destinations:
            return _d(request, "deny", "baseline_name_not_listed", flags)
        if action in GATED_ACTIONS and "approval" not in request:
            return _d(request, "review_required", "baseline_approval_required", flags)
        return _d(request, "allow", "baseline_name_listed", flags)
    if action in AUTO_ASSET_ACTIONS:
        return _d(request, "allow", "baseline_asset_action", flags)
    return _d(request, "deny", "baseline_unknown_action", flags)
