"""In-process candidate for first-release knowledge reads in an isolated workspace.

The trusted assembler supplies authentication, ownership, and read adapters. Backend
labels are admission declarations, not evidence of running Qdrant or PostgreSQL.
This module neither launches services nor supplies a stand-alone stdio factory.
"""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from types import MappingProxyType

from ..knowledge.memory import SQLiteMemory
from ..ownership.service import ResolveReceipt
from . import CallContext, Capability, Json, ProjectAccess, Rejection
from .knowledge_tools import CAPABILITIES, SEARCH, KnowledgeScope, KnowledgeTools
from .server import CredentialReader, CredentialVerifier, McpServer

ProjectKey = tuple[str, str]


@dataclass(frozen=True, slots=True)
class IsolatedKnowledgeBinding:
    """One assembler-approved project scope, pinned to a resolved binding version."""

    scope: KnowledgeScope
    binding_ref: str
    binding_version: int
    literature_backend: str
    memory_backend: str
    memory_fallback: bool
    remote: bool


class _PinnedAccess(ProjectAccess):
    def __init__(
        self, access: ProjectAccess, bindings: Mapping[ProjectKey, IsolatedKnowledgeBinding]
    ) -> None:
        super().__init__(access.ownership, clock=access.clock)
        self._access = access
        self._bindings = bindings

    def authorize(
        self, request: Json, context: CallContext, capabilities: dict[str, Capability]
    ) -> tuple[ResolveReceipt, datetime]:
        binding, deadline = self._access.authorize(request, context, capabilities)
        key = (context.workspace_id, context.project_id)
        approved = self._bindings.get(key)
        if (
            approved is None
            or (binding.get("workspace_id"), binding.get("project_id")) != key
            or binding.get("binding_ref") != approved.binding_ref
            or type(binding.get("binding_version")) is not int
            or binding.get("binding_version") != approved.binding_version
            or binding.get("authoritative_project_root") != str(approved.scope.artifact_root)
        ):
            raise Rejection("ACCESS_DENIED", "knowledge:isolated-binding")
        return binding, deadline


class _KnowledgeServer(McpServer):
    """Reuse the standard MCP schema and dispatcher without building other routes."""

    def __init__(
        self,
        tools: KnowledgeTools,
        access: ProjectAccess,
        read_credential: CredentialReader,
        verify_credential: CredentialVerifier,
    ) -> None:
        self.read_credential = read_credential
        self.verify_credential = verify_credential
        self._project_scope = None  # _PinnedAccess validates each project binding.
        self.clock = access.clock
        self.routes = MappingProxyType({SEARCH: (CAPABILITIES[SEARCH], tools.call)})


def _text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _check_binding(key: ProjectKey, binding: IsolatedKnowledgeBinding, scratch_root: Path) -> None:
    if (
        not isinstance(key, tuple)
        or len(key) != 2
        or not all(_text(part) for part in key)
        or not isinstance(binding, IsolatedKnowledgeBinding)
        or not _text(binding.binding_ref)
        or type(binding.binding_version) is not int
        or binding.binding_version < 1
        or not isinstance(binding.scope, KnowledgeScope)
    ):
        raise ValueError("Explicit project binding and version required")
    scope = binding.scope
    if (
        not isinstance(scope.artifact_root, Path)
        or not scope.artifact_root.is_absolute()
        or ".." in scope.artifact_root.parts
        or scope.artifact_root == scratch_root
        or not scope.artifact_root.is_relative_to(scratch_root)
    ):
        raise ValueError("Project artifact root must be inside the isolated scratch root")
    if (
        binding.literature_backend != "qdrant"
        or binding.memory_backend != "postgresql"
        or binding.memory_fallback is not False
        or binding.remote is not False
        or isinstance(scope.memory, SQLiteMemory)
    ):
        raise ValueError("Declare local Qdrant and PostgreSQL; SQLite and fallback are not allowed")
    if scope.confirmation is not None or not all(
        callable(reader)
        for reader in (
            scope.allow_reference,
            scope.allow_search,
            getattr(scope.literature, "search", None),
            getattr(scope.active_literature, "active_revision", None),
            getattr(scope.memory, "recall", None),
        )
    ):
        raise ValueError("Explicit literature, active revision, memory and read policies required")


def assemble_knowledge_candidate(
    *,
    access: ProjectAccess,
    scratch_root: Path,
    bindings: Mapping[ProjectKey, IsolatedKnowledgeBinding],
    read_credential: CredentialReader,
    verify_credential: CredentialVerifier,
) -> McpServer:
    """Assemble the exact knowledge read route; do not resolve a credential or backend here.

    The caller pins a dedicated scratch root already checked out-of-band. Request-time
    artifact containment/alias checks are still performed by existing KnowledgeTools.
    Confirmation is deliberately not attached: it must not mask the literature path.
    """
    if (
        not isinstance(access, ProjectAccess)
        or not callable(read_credential)
        or not callable(verify_credential)
    ):
        raise TypeError("Explicit trusted project access, credential reader and verifier required")
    if (
        not isinstance(scratch_root, Path)
        or not scratch_root.is_absolute()
        or ".." in scratch_root.parts
        or scratch_root == scratch_root.parent
    ):
        raise ValueError("Explicit absolute scratch root required")
    approved = dict(bindings)
    if not approved:
        raise ValueError("Explicit isolated project bindings required")
    roots: list[Path] = []
    refs: set[str] = set()
    for key, binding in approved.items():
        _check_binding(key, binding, scratch_root)
        root = binding.scope.artifact_root
        if binding.binding_ref in refs or any(
            root.is_relative_to(other) or other.is_relative_to(root) for other in roots
        ):
            raise ValueError("Isolated project bindings must not share roots or references")
        roots.append(root)
        refs.add(binding.binding_ref)

    def verify_bound_credential(value: str) -> CallContext | None:
        context = verify_credential(value)
        if (
            not isinstance(context, CallContext)
            or (context.workspace_id, context.project_id) not in approved
        ):
            return None
        return replace(context, scopes=context.scopes & {CAPABILITIES[SEARCH].scope})

    bound_access = _PinnedAccess(access, approved)
    tools = KnowledgeTools(bound_access, {key: binding.scope for key, binding in approved.items()})
    return _KnowledgeServer(tools, bound_access, read_credential, verify_bound_credential)
