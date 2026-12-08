"""Decode one protected, versioned read-only lease record; never establish trust.

The deployment must supply the current bytes from an ACL-protected source, a
trusted issuer, and an independently pinned approval and identity. No source,
credential issuance, or deployment wiring is provided here.
"""

import json
import re
from collections.abc import Callable
from datetime import datetime, timedelta
from typing import Never

from .first_release_lead import LeadBinding
from .first_release_readonly_lease import MAX_LEASE_LIFETIME, ReadOnlyLeaseRecord

MAX_LEASE_RECORD_BYTES = 4096
_RECORD_FIELDS = frozenset(
    {
        "schema_version",
        "approval_ref",
        "binding",
        "scopes",
        "not_before",
        "expires_at",
        "token_sha256",
        "revoked",
    }
)
_BINDING_IDS = ("workspace_id", "project_id", "instance_id", "session_id")
_BINDING_FIELDS = frozenset((*_BINDING_IDS, "principal_role"))
_READ_SCOPES = frozenset({"project:read", "scicrucible:read"})
_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_UTC_STAMP = re.compile(
    r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}"
    r"(?:\.[0-9]{1,6})?(?:Z|\+00:00)"
)


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate lease record field")
        result[key] = value
    return result


def _reject_non_integer(_: str) -> Never:
    raise ValueError("Invalid lease record number")


def _is_identifier(value: object) -> bool:
    return type(value) is str and _IDENTIFIER.fullmatch(value) is not None


def _timestamp(value: object) -> datetime | None:
    if type(value) is not str or _UTC_STAMP.fullmatch(value) is None:
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def decode_readonly_lease_record(data: bytes) -> ReadOnlyLeaseRecord | None:
    """Decode a single v1 UTF-8 JSON object, returning None on any invalid data.

    The v1 record requires its nested binding and an explicit boolean revocation
    marker. Timestamps use UTC (Z or +00:00); token_sha256 is lowercase hex, never
    a bearer field. Only the existing approval-pin verifier can authorize the record.
    """
    if type(data) is not bytes or not 0 < len(data) <= MAX_LEASE_RECORD_BYTES:
        return None
    try:
        record = json.loads(
            data.decode("utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_reject_non_integer,
            parse_float=_reject_non_integer,
        )
    except (ValueError, RecursionError):
        return None

    if type(record) is not dict or record.keys() != _RECORD_FIELDS:
        return None
    if type(record["schema_version"]) is not int or record["schema_version"] != 1:
        return None
    approval_ref, revoked = record["approval_ref"], record["revoked"]
    if not _is_identifier(approval_ref) or type(revoked) is not bool:
        return None
    binding = record["binding"]
    if (
        type(binding) is not dict
        or binding.keys() != _BINDING_FIELDS
        or binding["principal_role"] != "research_lead"
        or not all(_is_identifier(binding[key]) for key in _BINDING_IDS)
    ):
        return None
    scopes = record["scopes"]
    if (
        type(scopes) is not list
        or not scopes
        or any(type(scope) is not str or scope not in _READ_SCOPES for scope in scopes)
        or len(set(scopes)) != len(scopes)
    ):
        return None
    digest = record["token_sha256"]
    if type(digest) is not str or _SHA256.fullmatch(digest) is None:
        return None
    start, end = _timestamp(record["not_before"]), _timestamp(record["expires_at"])
    if start is None or end is None or not timedelta(0) < end - start <= MAX_LEASE_LIFETIME:
        return None
    return ReadOnlyLeaseRecord(
        approval_ref=approval_ref,
        binding=LeadBinding(
            *(binding[key] for key in _BINDING_IDS), principal_role="research_lead"
        ),
        scopes=frozenset(scopes),
        not_before=start,
        expires_at=end,
        token_sha256=bytes.fromhex(digest),
        revoked=revoked,
    )


def create_readonly_lease_record_loader(
    *, load_current_bytes: Callable[[], bytes | None]
) -> Callable[[], ReadOnlyLeaseRecord | None]:
    """Adapt an injected current snapshot callback to the approval-pin verifier's loader.

    Invoke it once per load without the bearer; report no record on source failure,
    with no logging, retention, or fallback.
    """

    def load_current() -> ReadOnlyLeaseRecord | None:
        try:
            data = load_current_bytes()
        except Exception:
            return None
        return None if data is None else decode_readonly_lease_record(data)

    return load_current
