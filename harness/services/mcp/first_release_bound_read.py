"""Read-only candidate with injected authority and source; no H5 or transport bootstrap."""

import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

from llm_materials.knowledge.scicrucible import SciCrucibleClient

from ..ownership.service import ResolveReceipt
from ..ownership.store import Kernel
from . import (
    CallContext,
    Capability,
    Json,
    ProjectAccess,
    Rejection,
    receipt,
    require_id,
    require_ref,
)
from .first_release_lead import LeadBinding
from .project_report_tools import READ, ProjectReportTools, ReadResource
from .scicrucible_tools import PREFIX, SciCrucibleTools, SourceScope
from .server import CredentialReader, CredentialVerifier, McpServer, _input_schema

_READ_SCOPES = frozenset({"project:read", "scicrucible:read"})
_READ_ROUTES = frozenset({READ, PREFIX + "capabilities", PREFIX + "query"})
# Keep the optional Workbench handoff interoperable with its JSON client.
_ARTIFACT_REF = re.compile(r"mcp:[A-Za-z0-9_-]+(?:/[A-Za-z0-9_-]+){1,7}")
_MAX_ARTIFACT_REF_LENGTH = 180
_MAX_ARTIFACT_VERSION = 2**53 - 1


@dataclass(frozen=True, slots=True)
class BoundReadBinding:
    """Trusted grant and exact current authority; lead and owner instances may differ."""

    lead: LeadBinding
    binding_ref: str
    binding_version: int
    authoritative_root: Path
    owner_kernel: Kernel
    owner_instance_id: str

    def selector(self) -> Json:
        return {
            "schema_version": 1,
            "workspace_id": self.lead.workspace_id,
            "project_id": self.lead.project_id,
            "expected_binding_version": self.binding_version,
        }

    def check_current(self, binding: Mapping[str, object]) -> None:
        if (
            binding.get("status") != "resolved"
            or type(binding.get("schema_version")) is not int
            or binding.get("schema_version") != 1
            or binding.get("workspace_id") != self.lead.workspace_id
            or binding.get("project_id") != self.lead.project_id
            or binding.get("binding_ref") != self.binding_ref
            or type(binding.get("binding_version")) is not int
            or binding.get("binding_version") != self.binding_version
            or binding.get("authoritative_project_root") != str(self.authoritative_root)
            or binding.get("owner_kernel") != self.owner_kernel
            or binding.get("instance_id") != self.owner_instance_id
            or binding.get("access_mode") != "read_only"
            or "batch_id" in binding
        ):
            raise Rejection("ACCESS_DENIED", "binding:current-authority")


@dataclass(frozen=True, slots=True)
class BoundArtifactMetadata:
    """First-party approval of exact opaque artifact refs/versions for one authority pin."""

    binding: BoundReadBinding
    approved_pairs: frozenset[tuple[str, int]]
    reader: ReadResource

    def __post_init__(self) -> None:
        if not isinstance(self.approved_pairs, frozenset) or not self.approved_pairs:
            raise ValueError("Explicit immutable artifact ref/version pairs required")
        if not callable(self.reader):
            raise ValueError("Explicit artifact metadata reader required")
        for pair in self.approved_pairs:
            if type(pair) is not tuple or len(pair) != 2:
                raise ValueError("Explicit artifact ref/version pairs required")
            ref, version = pair
            if (
                type(ref) is not str
                or len(ref) > _MAX_ARTIFACT_REF_LENGTH
                or _ARTIFACT_REF.fullmatch(ref) is None
                or type(version) is not int
                or not 1 <= version <= _MAX_ARTIFACT_VERSION
            ):
                raise ValueError(
                    "Artifact ref/version pairs require opaque mcp refs and safe integers"
                )

    def _read(
        self, binding: ResolveReceipt, view: str, scope: Json, version: int | None
    ) -> tuple[str, int] | None:
        if view != "artifact" or scope.keys() != {"artifact_ref"} or version is None:
            return None
        ref = require_ref(scope["artifact_ref"], "project:artifact-ref")
        if (ref, version) not in self.approved_pairs:
            return None
        self.binding.check_current(binding)
        try:
            found = self.reader(binding, view, {"artifact_ref": ref}, version)
        except Exception:
            raise Rejection(
                "EVIDENCE_UNAVAILABLE", "project:artifact-source", status="failed"
            ) from None
        if found is None:
            return None
        if (
            type(found) is not tuple
            or len(found) != 2
            or type(found[0]) is not str
            or type(found[1]) is not int
            or found != (ref, version)
        ):
            raise Rejection("EVIDENCE_UNAVAILABLE", "project:artifact-source", status="failed")
        return ref, version


class _BoundAccess(ProjectAccess):
    def __init__(self, access: ProjectAccess, expected: BoundReadBinding) -> None:
        super().__init__(access.ownership, clock=access.clock)
        self._access = access
        self.expected = expected

    def authorize(
        self, request: Json, context: CallContext, capabilities: dict[str, Capability]
    ) -> tuple[ResolveReceipt, datetime]:
        identity = request.get("identity")
        if isinstance(identity, dict) and (
            identity != self.expected.selector()
            or type(identity.get("schema_version")) is not int
            or type(identity.get("expected_binding_version")) is not int
        ):
            raise Rejection("ACCESS_DENIED", "binding:request-selector")
        binding, deadline = self._access.authorize(request, context, capabilities)
        self.expected.check_current(binding)
        self.check_deadline(deadline)
        return binding, deadline


class _BoundReadServer(McpServer):
    def __init__(
        self,
        access: _BoundAccess,
        client: SciCrucibleClient,
        source: SourceScope,
        *,
        read_credential: CredentialReader,
        verify_credential: CredentialVerifier,
        artifact_metadata: BoundArtifactMetadata | None,
    ) -> None:
        self._access = access
        lead = access.expected.lead
        super().__init__(
            SciCrucibleTools(
                access, client, sources={(lead.workspace_id, lead.project_id): source}
            ),
            ProjectReportTools(
                access, read_resource=artifact_metadata._read if artifact_metadata else None
            ),
            read_credential=read_credential,
            verify_credential=verify_credential,
            clock=access.clock,
        )
        self.routes = {
            name: route
            for name, route in self.routes.items()
            if name in _READ_ROUTES and not route[0].write
        }
        if artifact_metadata is not None:
            spec, call = self.routes[READ]

            def read_with_recheck(request: Json, context: CallContext) -> Json:
                answer = call(request, context)
                if answer["status"] != "succeeded" or request["input"]["view"] != "artifact":
                    return answer
                try:
                    # Re-resolve, rather than relying on the receipt given to the reader.
                    _, deadline = access.authorize(request, context, {READ: spec})
                    if self._context() != context:
                        raise Rejection("ACCESS_DENIED", "credential:artifact-read-grant")
                    access.check_deadline(deadline)
                except Rejection as exc:
                    return receipt(request, status=exc.status, error=exc.error)
                return answer

            self.routes[READ] = spec, read_with_recheck

    def list_tools(self) -> list[Json]:
        context = self._context()
        if context is None or not context.scopes:
            return []
        try:
            expected = self._access.expected
            expected.check_current(self._access.ownership.resolve(expected.selector()))
            if context.expires_at <= self.clock():
                return []
        except Exception:
            return []  # Neither disclose authority diagnostics nor advertise stale routes.
        return [
            {
                "name": name,
                "description": f"P0-05 v1 {spec.group} capability ({spec.scope}).",
                "inputSchema": _input_schema(name),
            }
            for name, (spec, _) in sorted(self.routes.items())
            if spec.visible(context)
        ]


def assemble_bound_read_candidate(
    *,
    access: ProjectAccess,
    binding: BoundReadBinding,
    client: SciCrucibleClient,
    source: SourceScope,
    read_credential: CredentialReader,
    verify_credential: CredentialVerifier | None = None,
    artifact_metadata: BoundArtifactMetadata | None = None,
) -> McpServer:
    """Bind one verified lead to an injected read-only resolver and approved read policy.

    No artifact reader is available unless explicitly bound to this exact authority.
    Construction opens no root, registry, credential or client. Checks are not a
    transaction held across native I/O.
    """
    if not isinstance(access, ProjectAccess) or not isinstance(client, SciCrucibleClient):
        raise TypeError("Explicit project access and SciCrucible client required")
    if not isinstance(source, SourceScope) or not callable(source.check_read_inputs):
        raise ValueError("Explicit SciCrucible read policy required")
    if artifact_metadata is not None and (
        not isinstance(artifact_metadata, BoundArtifactMetadata)
        or artifact_metadata.binding != binding
    ):
        raise ValueError("Artifact metadata must be approved for this exact authority pin")
    lead, root = binding.lead, binding.authoritative_root
    if (
        lead.principal_role != "research_lead"
        or binding.owner_kernel not in ("dsh", "llm_materials")
        or type(binding.binding_version) is not int
        or binding.binding_version < 1
        or not isinstance(root, Path)
        or not root.is_absolute()
        or root == root.parent
        or ".." in root.parts
    ):
        raise ValueError("Explicit lead and current authority pin required")
    try:
        for field in (
            lead.workspace_id,
            lead.project_id,
            lead.instance_id,
            lead.session_id,
            binding.owner_instance_id,
        ):
            require_id(field, "binding:identity")
        require_ref(binding.binding_ref, "binding:reference")
        require_ref(source.source_ref, "scicrucible:source-reference")
    except Rejection:
        raise ValueError("An explicit binding and source reference are required") from None

    def verify(value: str) -> CallContext | None:
        context = verify_credential(value) if verify_credential is not None else None
        if not isinstance(context, CallContext):
            return None
        if (
            context.workspace_id != lead.workspace_id
            or context.project_id != lead.project_id
            or context.instance_id != lead.instance_id
            or context.session_id != lead.session_id
            or context.principal_role != lead.principal_role
        ):
            return None
        return replace(context, scopes=context.scopes & _READ_SCOPES)

    return _BoundReadServer(
        _BoundAccess(access, binding),
        client,
        SourceScope(
            source.source_ref,
            frozenset(source.datasets),
            check_read_inputs=source.check_read_inputs,
        ),
        read_credential=read_credential if verify_credential is not None else lambda: None,
        verify_credential=verify,
        artifact_metadata=artifact_metadata,
    )
