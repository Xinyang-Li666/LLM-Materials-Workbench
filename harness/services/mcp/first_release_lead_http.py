"""Compose the first-release read-only HTTP candidate; does not start a listener."""

from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import partial
from typing import TYPE_CHECKING
from uuid import UUID

from llm_materials.config.models import KnowledgeConfig

from . import CallContext, Json, ProjectAccess
from .first_release_bound_read import (
    BoundArtifactMetadata,
    BoundReadBinding,
    assemble_bound_read_candidate,
)
from .first_release_http_auth import FirstReleaseHttpAuth
from .first_release_lead import LeadBinding, create_first_release_lead_server
from .project_report_tools import READ
from .scicrucible_tools import SourceScope
from .server import CredentialVerifier, McpServer

if TYPE_CHECKING:
    from collections.abc import Callable

    from llm_materials.knowledge.scicrucible import SciCrucibleClient

    from mcp.server.streamable_http_manager import StreamableHTTPSessionManager

# In-process adapter marker, not an HTTP credential. Authentication happened at
# the ingress, and only the active request's ContextVar can provide identity.
_CONTEXT_MARKER = "first-release-request-context"


@dataclass(frozen=True, kw_only=True)
class IssuedLeaseContext(CallContext):
    """Authenticated facts plus a non-secret Host-issued ID, never taken from tool input.

    The issuer must bind this ID to the verified credential. Each issuance, including
    rotations or changes to grant facts, must have a new ID; it must never be reused.
    """

    issuance_id: UUID = field(repr=False)


@dataclass(frozen=True, slots=True)
class FirstReleaseLeadHttp:
    """Use auth for HTTP only, inside the single lifespan of manager.run()."""

    auth: FirstReleaseHttpAuth
    manager: "StreamableHTTPSessionManager"


def assemble_first_release_lead_http(
    *,
    port: int,
    binding: LeadBinding,
    knowledge: KnowledgeConfig,
    verify_lease: CredentialVerifier,
    clock: "Callable[[], datetime]" = lambda: datetime.now(UTC),
) -> FirstReleaseLeadHttp:
    """Assemble the existing local H5 fixture path without changing its semantics."""
    return _assemble(
        port=port,
        lead=binding,
        verify_lease=verify_lease,
        clock=clock,
        factory=partial(create_first_release_lead_server, binding=binding, knowledge=knowledge),
    )


def assemble_first_release_bound_http(
    *,
    port: int,
    binding: BoundReadBinding,
    access: ProjectAccess,
    client: "SciCrucibleClient",
    source: SourceScope,
    verify_lease: CredentialVerifier,
    artifact_metadata: BoundArtifactMetadata | None = None,
    check_artifact_lease: "Callable[[UUID], bool] | None" = None,
) -> FirstReleaseLeadHttp:
    """Connect the verified request grant to the injected, read-only project authority.

    Opt-in metadata requires a Host verifier supplying IssuedLeaseContext and a
    separate check that freshly confirms that exact issuance is current, without
    the bearer. The ordinary ingress verifier must still enforce revocation on
    every request. Neither a real issuer nor its freshness source is configured here.
    """
    if artifact_metadata is not None and not callable(check_artifact_lease):
        raise ValueError("HTTP artifact metadata requires an explicit lease freshness check")
    return _assemble(
        port=port,
        lead=binding.lead,
        verify_lease=verify_lease,
        clock=access.clock,
        check_artifact_lease=check_artifact_lease if artifact_metadata is not None else None,
        factory=partial(
            assemble_bound_read_candidate,
            access=access,
            binding=binding,
            client=client,
            source=source,
            artifact_metadata=artifact_metadata,
        ),
    )


def _assemble(
    *,
    port: int,
    lead: LeadBinding,
    verify_lease: CredentialVerifier,
    clock: "Callable[[], datetime]",
    factory: "Callable[..., McpServer]",
    check_artifact_lease: "Callable[[UUID], bool] | None" = None,
) -> FirstReleaseLeadHttp:
    from mcp.server import Server
    from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
    from mcp.server.transport_security import TransportSecuritySettings
    from mcp.types import Tool

    artifact_call: ContextVar[bool] = ContextVar("first-release-artifact-call", default=False)

    def read_context() -> str | None:
        return _CONTEXT_MARKER if auth.current_context() is not None else None

    def verify_context(marker: str) -> CallContext | None:
        context = auth.current_context() if marker == _CONTEXT_MARKER else None
        if not artifact_call.get():
            return context
        # McpServer._context sanitizes provider failures on both checks.
        # Equality of ordinary context facts cannot distinguish identical rotations.
        if (
            not isinstance(context, IssuedLeaseContext)
            or type(context.issuance_id) is not UUID
            or check_artifact_lease is None
            or check_artifact_lease(context.issuance_id) is not True
        ):
            return None
        return context if auth.current_context() is context else None

    runtime = factory(read_credential=read_context, verify_credential=verify_context)
    runtime.clock = clock
    sdk = Server("materials-first-release-readonly")

    @sdk.list_tools()
    async def list_tools() -> list[Tool]:
        return [Tool(**tool) for tool in runtime.list_tools()]

    @sdk.call_tool(validate_input=False)
    async def call_tool(name: str, arguments: Json | None) -> Json:
        data = arguments.get("input") if isinstance(arguments, dict) else None
        if (
            check_artifact_lease is None
            or name != READ
            or not isinstance(data, dict)
            or data.get("view") != "artifact"
        ):
            return runtime.call(name, arguments)
        active = artifact_call.set(True)
        try:
            return runtime.call(name, arguments)
        finally:
            artifact_call.reset(active)

    manager = StreamableHTTPSessionManager(
        sdk,
        stateless=True,
        json_response=True,
        max_request_body_size=65536,
        security_settings=TransportSecuritySettings(
            enable_dns_rebinding_protection=True,
            allowed_hosts=[f"127.0.0.1:{port}"],
            allowed_origins=[],
        ),
    )
    auth = FirstReleaseHttpAuth(
        manager.handle_request,
        port=port,
        expected=lead,
        verify_lease=verify_lease,
        clock=clock,
    )
    return FirstReleaseLeadHttp(auth, manager)
