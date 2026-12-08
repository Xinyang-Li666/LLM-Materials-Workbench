"""Offline P0-05 adapter primitives. Transport and authentication are supplied by the host."""

import json
import os
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PureWindowsPath
from typing import Any

from llm_materials.knowledge.contracts import canonical_sha256

from ..ownership.service import SHA256, OwnershipService, ResolveReceipt
from ..ownership.store import OwnershipStore, StoreUnavailable

Json = dict[str, Any]


class Rejection(Exception):
    def __init__(self, code: str, field: str, *, status: str = "rejected") -> None:
        self.status = status
        self.error = {
            "code": code,
            "message": code.replace("_", " ").capitalize(),
            "evidence_refs": [field],
            "remediation": "Verify the referenced evidence and the authorized request.",
        }


@dataclass(frozen=True)
class Capability:
    group: str
    scope: str
    write: bool = False

    def visible(self, context: "CallContext") -> bool:
        return self.scope in context.scopes and (
            not self.write or context.principal_role == "research_lead"
        )


@dataclass(frozen=True)
class CallContext:
    """Verified credential/session facts from the host, separate from tool input."""

    workspace_id: str
    project_id: str
    instance_id: str
    session_id: str
    principal_role: str
    scopes: frozenset[str]
    expires_at: datetime
    revoked: bool = False


def receipt(
    request: Json,
    *,
    status: str = "succeeded",
    result: Json | None = None,
    native_ref: str | None = None,
    summary_ref: str | None = None,
    project_writes: int | None = 0,
    error: Json | None = None,
) -> Json:
    return {
        "schema_version": 1,
        "request_id": _echo_id(request.get("request_id")),
        "capability_id": _echo_id(request.get("capability_id")),
        "status": status,
        "native_receipt_ref": native_ref,
        "derived_summary_ref": summary_ref,
        "external_write_count": 0,
        "external_submit_count": 0,
        "project_write_count": project_writes,
        "result": result,
        "error": error,
    }


def _echo_id(value: object) -> str:
    try:
        return require_ref(value, "request:id")
    except Rejection:
        return "invalid"


def require_id(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip() or any(ord(c) < 32 for c in value):
        raise Rejection("INVALID_PARAMETER", field)
    return value


def require_ref(value: object, field: str) -> str:
    ref = require_id(value, field)
    if Path(ref).is_absolute() or PureWindowsPath(ref).drive or "\\" in ref:
        raise Rejection("INVALID_PARAMETER", field)
    return ref


def require_version(value: object, field: str, *, minimum: int = 1) -> int:
    if type(value) is not int or value < minimum:
        raise Rejection("INVALID_PARAMETER", field)
    return value


def require_digest(value: object, field: str) -> str:
    if not isinstance(value, str) or not SHA256.fullmatch(value):
        raise Rejection("INVALID_PARAMETER", field)
    return value


def require_fields(
    data: Json, required: set[str], optional: set[str] | frozenset[str] = frozenset()
) -> None:
    if not required <= data.keys() or data.keys() - required - optional:
        raise Rejection("INVALID_PARAMETER", "request:fields")


def _timestamp(value: Any) -> datetime:
    try:
        stamp = datetime.fromisoformat(value)
        if stamp.utcoffset() is not None:
            return stamp
    except (TypeError, ValueError):
        pass
    raise Rejection("INVALID_PARAMETER", "request:deadline_at")


class ProjectAccess:
    def __init__(
        self,
        ownership: OwnershipService,
        *,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self.ownership = ownership  # P0-02 project_read context configured by the host.
        self.clock = clock

    def authorize(
        self, request: Json, context: CallContext, capabilities: dict[str, Capability]
    ) -> tuple[ResolveReceipt, datetime]:
        if context.revoked or context.expires_at <= self.clock():
            raise Rejection("ACCESS_DENIED", "credential:expired-or-revoked")
        if type(request.get("schema_version")) is not int or request["schema_version"] != 1:
            raise Rejection("UNSUPPORTED_SCHEMA_VERSION", "contract:v1")
        identity = request.get("identity")
        if identity is None:
            raise Rejection("MISSING_IDENTITY", "request:identity")
        data = request.get("input")
        if not isinstance(identity, dict):
            raise Rejection("INVALID_IDENTITY", "request:identity")
        if not isinstance(data, dict):
            raise Rejection("INVALID_PARAMETER", "request:input")
        for obj in (request, identity, data, data.get("native_request")):
            if (
                isinstance(obj, dict)
                and {"actor", "role", "principal_role", "session_id"} & obj.keys()
            ):
                raise Rejection("ACCESS_DENIED", "credential:caller-asserted-identity")
        require_fields(
            request,
            {"schema_version", "request_id", "capability_id", "identity", "deadline_at", "input"},
        )
        require_ref(request.get("request_id"), "request:request_id")
        capability_id = require_id(request.get("capability_id"), "request:capability_id")
        capability = capabilities.get(capability_id)
        if capability is None:
            raise Rejection("CAPABILITY_UNAVAILABLE", "contract:capability")
        if not capability.visible(context):
            raise Rejection("ACCESS_DENIED", "credential:scope")
        if (
            isinstance(identity.get("workspace_id"), str)
            and identity["workspace_id"] != context.workspace_id
            or isinstance(identity.get("project_id"), str)
            and identity["project_id"] != context.project_id
        ):
            raise Rejection("ACCESS_DENIED", "credential:project")
        cutoff = min(_timestamp(request.get("deadline_at")), context.expires_at)
        self.check_deadline(cutoff)
        binding = self.ownership.resolve(identity)
        if binding["status"] != "resolved":
            error = binding["error"]
            problem = Rejection(error["code"], "identity:binding")
            problem.error["message"] = error["message"]
            problem.error["remediation"] = error["remediation"]
            if error["code"] != "ACCESS_DENIED":
                problem.error["evidence_refs"] = [
                    ref for ref in error["evidence_refs"] if _public_ref(ref)
                ]
            raise problem
        return binding, cutoff

    def check_deadline(self, cutoff: datetime) -> None:
        if cutoff <= self.clock():
            raise Rejection("DEADLINE_EXCEEDED", "request:deadline_at")


def _public_ref(ref: object) -> bool:
    try:
        require_ref(ref, "reference")
    except Rejection:
        return False
    return True


def scoped_path(path: Path, root: Path) -> Path:
    """Reject escapes and aliases, including symlinks and Windows junctions."""
    try:
        actual = path.resolve()
    except (OSError, ValueError, RuntimeError):
        raise Rejection("ACCESS_DENIED", "path:unresolvable") from None
    if actual != path or not actual.is_relative_to(root):
        raise Rejection("ACCESS_DENIED", "path:outside-binding")
    return actual


def atomic_write(path: Path, body: bytes) -> None:
    """Flush contents before replacing the destination from the same directory."""
    descriptor, name = tempfile.mkstemp(prefix=".mcp-", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(body)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def read_json(path: Path) -> Json | None:
    try:
        result = json.loads(path.read_bytes())
    except FileNotFoundError:
        return None
    if not isinstance(result, dict):
        raise ValueError("Expected a persisted object")
    return result


def atomic_json(path: Path, data: Json) -> None:
    atomic_write(path, json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8"))


ACTION_FIELDS = {"action_id", "input_digest", "decision_ref", "delegation_version", "pause_version"}


def action_digest(data: Json) -> str:
    """Offline canonical binding of frozen business fields; dispatch metadata is excluded."""
    try:
        return canonical_sha256(
            {key: value for key, value in data.items() if key not in ACTION_FIELDS}
        )
    except (TypeError, ValueError):
        raise Rejection("INVALID_PARAMETER", "action:business-input") from None


@dataclass(frozen=True)
class Action:
    action_id: str
    input_digest: str
    actual_digest: str

    @classmethod
    def read(cls, data: Json) -> "Action":
        if not data.get("action_id"):
            raise Rejection("MISSING_ACTION_ID", "action:action_id")
        action_id = require_ref(data["action_id"], "action:action_id")
        require_ref(data.get("decision_ref"), "action:decision_ref")
        for field in ("delegation_version", "pause_version"):
            require_version(data.get(field), f"action:{field}")
        return cls(
            action_id,
            require_digest(data.get("input_digest"), "action:input_digest"),
            action_digest(data),
        )

    def verify_digest(self) -> None:
        if self.input_digest != self.actual_digest:
            raise Rejection("DIGEST_MISMATCH", "action:input_digest")


# Production P0-06 event/claim reads and the digest binding are deployment work.
# The host supplies a verifier that checks committed evidence and current control versions.
DecisionVerifier = Callable[[Json, CallContext, ResolveReceipt], None]


class WriteAuthority:
    def __init__(self, registry: OwnershipStore, verify_decision: DecisionVerifier) -> None:
        self.registry = registry
        self.verify_decision = verify_decision

    @contextmanager
    def hold(self, binding: ResolveReceipt, context: CallContext) -> Iterator[None]:
        # P0-03 write_guard is batch-only. Reuse its public registry transaction
        # boundary for project writes and independently verify the progress session.
        try:
            with self.registry.transaction(write=True) as tx:
                record = tx.project(binding["workspace_id"], binding["project_id"])
                if record is None or record.binding_state != "active":
                    raise Rejection("BINDING_NOT_ACTIVE", "registry:binding-state")
                current = record.binding
                if current["binding_version"] != binding["binding_version"]:
                    raise Rejection("BINDING_VERSION_MISMATCH", "registry:binding-version")
                if any(
                    current[key] != binding[key]
                    for key in (
                        "binding_ref",
                        "authoritative_project_root",
                        "owner_kernel",
                        "instance_id",
                    )
                ):
                    raise Rejection("EVIDENCE_UNAVAILABLE", "registry:binding")
                if (
                    current["owner_kernel"] != "dsh"
                    or current["instance_id"] != context.instance_id
                    or current.get("progress_session_id") != context.session_id
                ):
                    raise Rejection("ACCESS_DENIED", "registry:progress-session")
                yield
        except StoreUnavailable:
            raise Rejection("EVIDENCE_UNAVAILABLE", "registry:database") from None
