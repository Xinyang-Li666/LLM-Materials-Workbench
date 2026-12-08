"""Stdio assemblies for the project-scoped reader and the original offline fixture."""

import os
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import cast

from llm_materials.config.models import KnowledgeConfig
from llm_materials.knowledge.scicrucible import (
    SciCrucibleBinding, SciCrucibleClient, resolve_scicrucible_binding,
)
from llm_materials.storage.event_store import EventStore
from llm_materials.storage.index import SCICRUCIBLE_CREDENTIAL_PREFIX
from llm_materials.storage.layout import StorageLayout
from llm_materials.workflow.states import WorkflowPhase, fold_events

from ..ownership.service import OwnershipService, ResolveReceipt
from . import CallContext, Json, ProjectAccess, Rejection, require_fields, require_version, scoped_path
from .project_report_tools import ProjectReportTools, ReadResource
from .scicrucible_tools import SciCrucibleTools, SourceScope
from .server import CredentialReader, McpServer
from .real_bindings import _check_read_inputs

_SYNTHETIC_CREDENTIAL = "synthetic-materials-mcp-reader"
_PILOT_PROJECT = "perovskite-low-kappa-high-cte-20261012"
_PILOT_WORKSPACE = "llm-materials"


def create_project_server(
    *,
    state_root: Path | None = None,
    read_entry: Callable[[str], str | None] = os.environ.get,
    project_id: str = _PILOT_PROJECT,
    binding_version: int = 1,
    knowledge: KnowledgeConfig | None = None,
    dataset: Path | None = None,
    read_resource: ReadResource | None = None,
) -> McpServer:
    """Pin the pilot in the trusted stdio process and resolve only its current entry.

    The offline launcher can inject the entry by its exact name in the service
    environment. A trusted host can instead supply a credential-store reader.
    """
    if state_root is None and os.environ.get("MATERIALS_MCP_READ_BINDINGS"):
        from .workbench_read import create_stdio_server

        return create_stdio_server(read_entry=read_entry)
    if state_root is None:
        default_root = Path(__file__).resolve().parents[3] / ".llm-materials"
        state_root = Path(os.environ.get("MATERIALS_MCP_STATE_ROOT", str(default_root)))
    layout = StorageLayout(state_root)
    events = EventStore(layout)
    context = CallContext(
        workspace_id=_PILOT_WORKSPACE,
        project_id=project_id,
        instance_id="materials-mcp-stdio",
        session_id="materials-mcp-stdio-pilot",
        principal_role="research_subagent",
        scopes=frozenset({"project:read", "scicrucible:read"}),
        expires_at=datetime.max.replace(tzinfo=UTC),
    )
    project_key = (context.workspace_id, context.project_id)

    def active() -> bool:
        # Read the authority directly so a stale or absent index cannot grant access.
        stream = events.read(context.project_id)
        return bool(stream) and fold_events(stream).phase is not WorkflowPhase.ARCHIVED

    def read_credential() -> str | None:
        if active():
            value = read_entry(f"{SCICRUCIBLE_CREDENTIAL_PREFIX}{context.project_id}")
            if isinstance(value, str) and value.strip():
                return value
        return None

    def resolve(identity: Json) -> Json:
        require_fields(
            identity, {"schema_version", "workspace_id", "project_id", "expected_binding_version"}
        )
        if type(identity["schema_version"]) is not int or identity["schema_version"] != 1:
            raise Rejection("INVALID_IDENTITY", "identity:schema_version")
        if (identity["workspace_id"], identity["project_id"]) != project_key:
            raise Rejection("ACCESS_DENIED", "identity:project")
        version = require_version(identity["expected_binding_version"], "identity:binding-version")
        if version != binding_version:
            raise Rejection("BINDING_VERSION_MISMATCH", "identity:binding-version")
        if not active():
            raise Rejection("CREDENTIAL_UNBOUND", "credential:project-binding")
        return {
            "schema_version": 1,
            "status": "resolved",
            "workspace_id": context.workspace_id,
            "project_id": context.project_id,
            "authoritative_project_root": str(layout.project_dir(context.project_id)),
            "binding_version": binding_version,
            "binding_ref": f"workflow:project/{context.project_id}/v{binding_version}",
            "access_mode": "read_only",
        }

    access = ProjectAccess(cast(OwnershipService, SimpleNamespace(resolve=resolve)))
    bound = (
        resolve_scicrucible_binding(knowledge) if knowledge is not None
        else SciCrucibleBinding(
            root=None, python=Path(sys.executable), source="offline", status="unavailable"
        )
    )
    datasets = frozenset()
    if dataset is not None and bound.root is not None:
        datasets = frozenset({scoped_path(dataset, bound.root)})
    client = SciCrucibleClient(bound)
    source = SourceScope(
        source_ref="workflow:source", datasets=datasets,
        check_read_inputs=_check_read_inputs if datasets else None,
    )
    return McpServer(
        SciCrucibleTools(access, client, sources={project_key: source}),
        ProjectReportTools(access, read_resource=read_resource),
        read_credential=read_credential,
        verify_credential=lambda value: context,
        project_scope=project_key,
    )


def create_server(*, read_credential: CredentialReader) -> McpServer:
    """Assemble the stdio server for a single synthetic, read-only project."""
    context = CallContext(
        workspace_id="fixture-research",
        project_id="fixture-dsh-project",
        instance_id="fixture-codex-instance",
        session_id="fixture-session-research_subagent",
        principal_role="research_subagent",
        scopes=frozenset({"project:read", "scicrucible:read", "report:save"}),
        expires_at=datetime(2100, 1, 1, tzinfo=UTC),
        revoked=False,
    )
    project_key = (context.workspace_id, context.project_id)
    binding_version = 2
    python = Path(sys.executable)
    drive_root = Path(python.anchor)
    # Match the synthetic P0-05 identity example. These paths are placeholders.
    project_root = drive_root / "P0-identity-fixture" / "research-state" / "projects"
    project_root = project_root / context.project_id

    def resolve(identity: Json) -> ResolveReceipt:
        require_fields(
            identity, {"schema_version", "workspace_id", "project_id", "expected_binding_version"}
        )
        if type(identity["schema_version"]) is not int or identity["schema_version"] != 1:
            raise Rejection("INVALID_IDENTITY", "identity:schema_version")
        if (identity["workspace_id"], identity["project_id"]) != project_key:
            raise Rejection("ACCESS_DENIED", "identity:project")
        version = require_version(identity["expected_binding_version"], "identity:binding-version")
        if version != binding_version:
            raise Rejection("BINDING_VERSION_MISMATCH", "identity:binding-version")
        return {
            "schema_version": 1,
            "status": "resolved",
            "workspace_id": context.workspace_id,
            "project_id": context.project_id,
            "authoritative_project_root": str(project_root),
            "execution_ledger": {
                "kind": "sqlite",
                "path": str(project_root / "fixture-ledger.sqlite3"),
            },
            "owner_kernel": "dsh",
            "instance_id": "fixture-dsh-instance",
            "binding_version": binding_version,
            "binding_ref": "fixture:registry/new-v2",
            "access_mode": "read_only",
        }

    def verify_credential(value: str) -> CallContext | None:
        return context if value == _SYNTHETIC_CREDENTIAL else None

    # ProjectAccess uses only resolve, supplied here without opening a registry.
    access = ProjectAccess(cast(OwnershipService, SimpleNamespace(resolve=resolve)))
    client = SciCrucibleClient(
        SciCrucibleBinding(root=None, python=python, source="synthetic", status="unavailable")
    )
    source = drive_root / "P0-mcp-fixture" / "source" / "registered" / "fixture-elastic"
    scope = SourceScope(
        source_ref="fixture:scicrucible/source",
        datasets=frozenset({source}),
        expand_sources=frozenset({"fixture-source-01"}),
        # Allow validated synthetic requests to reach the unavailable client.
        check_read_inputs=lambda native, context: None,
    )
    return McpServer(
        SciCrucibleTools(access, client, sources={project_key: scope}),
        ProjectReportTools(access),
        read_credential=read_credential,
        verify_credential=verify_credential,
    )
