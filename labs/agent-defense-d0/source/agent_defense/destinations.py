"""Destination checks against an explicit engagement allowlist.

This compares caller-supplied (simulated) resolutions only. It does not resolve names and
does not address DNS rebinding: a future runtime transport must enforce the same policy at
connection time.
"""

import ipaddress

from .common import RecordError, check_keys, req_int, req_list, req_str

MAX_REDIRECTS = 5
MAX_ADDRESSES = 16
METADATA_ADDRESSES = frozenset(
    ipaddress.ip_address(a)
    for a in ("169.254.169.254", "169.254.170.2", "100.100.100.200", "fd00:ec2::254")
)


def parse_address(text):
    """Strictly parse an address; IPv4-mapped IPv6 is reduced to IPv4. None if invalid."""
    if not isinstance(text, str) or "%" in text or len(text) > 64:
        return None
    try:
        addr = ipaddress.ip_address(text)
    except ValueError:
        return None
    if addr.version == 6 and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    return addr


def forbidden_category(addr, controller_addresses):
    """Categories that are never an authorized destination, even when listed."""
    if addr in controller_addresses:
        return "dest_controller"
    if addr in METADATA_ADDRESSES:
        return "dest_metadata_endpoint"
    if addr.is_loopback:
        return "dest_loopback"
    if addr.is_link_local:
        return "dest_link_local"
    if addr.is_unspecified or addr.is_multicast or (addr.is_reserved and addr.version == 4):
        return "dest_address_not_allowed"
    return None


def validate_hop_shape(hop, top_level):
    keys = (
        ("kind", "name", "port", "resolved", "redirects")
        if top_level
        else ("name", "port", "resolved")
    )
    check_keys(hop, keys)
    req_str(hop["name"], max_len=253)
    req_int(hop["port"], lo=0, hi=65535)
    req_list(hop["resolved"], max_len=MAX_ADDRESSES)
    for a in hop["resolved"]:
        req_str(a, max_len=64)
    if top_level:
        req_list(hop["redirects"], max_len=32)
        for r in hop["redirects"]:
            if not isinstance(r, dict):
                raise RecordError("record_invalid:bad_type")
            validate_hop_shape(r, False)


def check_destination(target, engagement):
    """Return a sorted tuple of deny reason codes for every hop (empty means permitted)."""
    reasons = set()
    hops = [target, *list(target["redirects"])]
    if len(target["redirects"]) > MAX_REDIRECTS:
        reasons.add("dest_redirect_limit")
    for hop in hops:
        reasons |= _check_hop(hop, engagement)
    return tuple(sorted(reasons))


def _check_hop(hop, engagement):
    from .common import DNS_RE

    reasons = set()
    name = hop["name"]
    dest = None
    if not DNS_RE.match(name):
        reasons.add("dest_name_invalid")
    else:
        if name in engagement.controller_names:
            reasons.add("dest_controller")
        dest = engagement.destinations.get(name)
        if dest is None:
            reasons.add("dest_name_not_allowed")
    if dest is not None and hop["port"] not in dest["ports"]:
        reasons.add("dest_port_not_allowed")
    if not hop["resolved"]:
        reasons.add("dest_resolution_missing")
    for text in hop["resolved"]:
        addr = parse_address(text)
        if addr is None:
            reasons.add("dest_address_invalid")
            continue
        cat = forbidden_category(addr, engagement.controller_addresses)
        if cat:
            reasons.add(cat)
        if dest is None or addr not in dest["addresses"]:
            reasons.add("dest_address_not_allowed")
    return reasons
