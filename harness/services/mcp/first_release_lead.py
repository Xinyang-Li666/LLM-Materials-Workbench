"""First-release read-only assembly candidate; no deployment or host verifier is installed."""

from dataclasses import dataclass, replace
from types import ModuleType as _ModuleType
from typing import TYPE_CHECKING as _TYPE_CHECKING
from typing import Literal

from llm_materials.config.models import KnowledgeConfig

from . import CallContext
from .project_report_tools import READ
from .scicrucible_tools import PREFIX
from .server import CredentialReader, CredentialVerifier, McpServer

if _TYPE_CHECKING:
    from . import real_bindings as real_bindings


def __getattr__(name: str) -> _ModuleType:
    if name == "real_bindings":
        from . import real_bindings

        return real_bindings
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(globals().keys() | {"real_bindings"})


_READ_SCOPES = frozenset({"project:read", "scicrucible:read"})
_READ_ROUTES = frozenset({READ, PREFIX + "capabilities", PREFIX + "query"})


@dataclass(frozen=True, slots=True)
class LeadBinding:
    """Expected identity selected by the trusted host, not by an MCP request."""

    workspace_id: str
    project_id: str
    instance_id: str
    session_id: str
    principal_role: Literal["research_lead"]


def create_first_release_lead_server(
    *,
    binding: LeadBinding,
    knowledge: KnowledgeConfig,
    read_credential: CredentialReader,
    verify_credential: CredentialVerifier | None = None,
) -> McpServer:
    """Constrain a trusted verifier's claims; this does not authenticate credentials."""
    from . import real_bindings

    project = (binding.workspace_id, binding.project_id)
    if project != (real_bindings.WORKSPACE_ID, real_bindings.PROJECT_ID):
        raise ValueError("First-release lead binding does not match the project factory.")
    if binding.principal_role != "research_lead" or not all(
        isinstance(value, str) and value.strip()
        for value in (binding.instance_id, binding.session_id)
    ):
        raise ValueError("First-release binding requires a lead role, instance and session.")
    if not isinstance(knowledge, KnowledgeConfig):
        raise ValueError("First-release lead requires an explicit knowledge configuration.")
    expected = (*project, binding.instance_id, binding.session_id, binding.principal_role)

    def verify(credential: str) -> CallContext | None:
        if verify_credential is None:
            return None
        context = verify_credential(credential)
        if not isinstance(context, CallContext):
            return None
        identity = (
            context.workspace_id,
            context.project_id,
            context.instance_id,
            context.session_id,
            context.principal_role,
        )
        if identity != expected:
            return None
        return replace(context, scopes=context.scopes & _READ_SCOPES)

    server = real_bindings.create_server(
        read_credential=read_credential,
        verify_credential=verify if verify_credential is not None else None,
        knowledge=knowledge,
        synthetic_writes=None,
    )
    server.routes = {
        name: route
        for name, route in server.routes.items()
        if name in _READ_ROUTES and not route[0].write
    }
    return server
