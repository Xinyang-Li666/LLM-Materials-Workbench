"""Verify one short-lived, read-only lead lease through a trusted injected loader.

A deployment must supply a real issuer, an independently approved Host/session binder,
current revocation state, and ACLs protecting the loader's record. This module does not
issue or persist credentials, authenticate the sender process, or resolve project authority.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from hmac import compare_digest

from . import CallContext
from .first_release_lead import LeadBinding
from .server import CredentialVerifier

MAX_LEASE_LIFETIME = timedelta(minutes=15)
_READ_SCOPES = frozenset({"project:read", "scicrucible:read"})
_TOKEN = re.compile(r"[0-9a-f]{64}")
_APPROVAL = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}")


@dataclass(frozen=True, slots=True)
class ReadOnlyLeaseApproval:
    """An independent immutable pin, never reconstructed from the loaded lease."""

    approval_ref: str
    binding: LeadBinding
    scopes: frozenset[str]
    not_before: datetime
    expires_at: datetime


@dataclass(frozen=True, slots=True)
class ReadOnlyLeaseRecord:
    """Current protected record: SHA-256 of the canonical ASCII token, never the bearer."""

    approval_ref: str
    binding: LeadBinding
    scopes: frozenset[str]
    not_before: datetime
    expires_at: datetime
    token_sha256: bytes = field(repr=False)
    revoked: bool = False


def _is_utc(value: object) -> bool:
    return type(value) is datetime and value.utcoffset() == timedelta(0)


def _is_identifier(value: object) -> bool:
    return type(value) is str and bool(value.strip()) and value.isprintable()


def _valid_scopes(scopes: object) -> bool:
    return (
        type(scopes) is frozenset
        and bool(scopes)
        and all(type(scope) is str for scope in scopes)
        and scopes <= _READ_SCOPES
    )


def _valid_approval(approval: ReadOnlyLeaseApproval) -> bool:
    return (
        type(approval) is ReadOnlyLeaseApproval
        and type(approval.approval_ref) is str
        and _APPROVAL.fullmatch(approval.approval_ref) is not None
        and type(approval.binding) is LeadBinding
        and approval.binding.principal_role == "research_lead"
        and all(
            _is_identifier(value)
            for value in (
                approval.binding.workspace_id,
                approval.binding.project_id,
                approval.binding.instance_id,
                approval.binding.session_id,
            )
        )
        and _valid_scopes(approval.scopes)
        and _is_utc(approval.not_before)
        and _is_utc(approval.expires_at)
        and timedelta(0) < approval.expires_at - approval.not_before <= MAX_LEASE_LIFETIME
    )


def create_readonly_lease_verifier(
    *,
    approval: ReadOnlyLeaseApproval,
    load_current: Callable[[], ReadOnlyLeaseRecord | None],
    clock: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> CredentialVerifier:
    """Return a verifier for the existing HTTP seam, with no record or bearer cache.

    The issuer must supply 32 CSPRNG bytes encoded as 64 lowercase hex characters;
    syntax alone cannot attest entropy. Each well-formed presentation loads the single
    current record without passing the bearer to the loader. Validity is [start, expiry).
    Approval fixes the maximum window and scopes; a lease may narrow but not extend them.
    """
    if not callable(load_current) or not callable(clock) or not _valid_approval(approval):
        raise ValueError("An explicit short-lived read-only lead approval and loader are required.")

    def verify(token: str) -> CallContext | None:
        if type(token) is not str or _TOKEN.fullmatch(token) is None:
            return None
        try:
            record = load_current()
            if (
                type(record) is not ReadOnlyLeaseRecord
                or type(record.approval_ref) is not str
                or record.approval_ref != approval.approval_ref
                or type(record.binding) is not LeadBinding
                or record.binding != approval.binding
                or record.revoked is not False
                or not _valid_scopes(record.scopes)
                or not record.scopes <= approval.scopes
                or type(record.token_sha256) is not bytes
                or len(record.token_sha256) != 32
                or not _is_utc(record.not_before)
                or not _is_utc(record.expires_at)
                or not approval.not_before
                <= record.not_before
                < record.expires_at
                <= approval.expires_at
            ):
                return None
            if not compare_digest(sha256(token.encode("ascii")).digest(), record.token_sha256):
                return None
            now = clock()  # Sample after the loader; a slow load must not extend the lease.
            if not _is_utc(now) or not record.not_before <= now < record.expires_at:
                return None
        except Exception:
            # Loader/clock diagnostics and input values are not safe to disclose.
            return None
        lead = approval.binding
        return CallContext(
            workspace_id=lead.workspace_id,
            project_id=lead.project_id,
            instance_id=lead.instance_id,
            session_id=lead.session_id,
            principal_role=lead.principal_role,
            scopes=record.scopes,
            expires_at=record.expires_at,
        )

    return verify
