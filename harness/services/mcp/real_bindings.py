"""H5 study reads and opt-in writes to host-bound synthetic targets."""

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import gettempdir
from threading import Lock
from types import SimpleNamespace
from typing import cast

from llm_materials.config.models import KnowledgeConfig
from llm_materials.knowledge.contracts import (
    PublishCalculationPayload,
    QueryPayload,
    SciCrucibleRequest,
)
from llm_materials.knowledge.scicrucible import SciCrucibleClient, resolve_scicrucible_binding

from ..ownership.service import OwnershipService, ResolveReceipt
from . import (
    ACTION_FIELDS,
    Action,
    CallContext,
    DecisionVerifier,
    Json,
    ProjectAccess,
    Rejection,
    WriteAuthority,
    read_json,
    receipt,
    require_digest,
    require_fields,
    require_ref,
    require_version,
    scoped_path,
)
from .project_report_tools import CAPABILITIES as REPORT_CAPABILITIES
from .project_report_tools import READ, SAVE, UPDATE, ProjectReportTools, ReportBinding
from .scicrucible_tools import CAPABILITIES as SCICRUCIBLE_CAPABILITIES
from .scicrucible_tools import PREFIX, PUBLISH, SciCrucibleTools, SourceScope
from .server import CredentialReader, CredentialVerifier, McpServer, _input_schema

WORKSPACE_ID = "llm-materials"
PROJECT_ID = "raw-knowledge-analysis-e2e-20261010"
BINDING_VERSION = 1
TOPIC = "钙钛矿热输运"
DATASET = Path("database/datasets/perovskite-thermal-transport-v1")
STABLE_REPORT = Path("reports/perovskite/REPORT.md")
READ_SCOPES = frozenset({"project:read", "scicrucible:read"})
_SYNTHETIC_WRITE_LOCK = Lock()


@dataclass(frozen=True)
class SyntheticPublication:
    """One host-frozen calculation batch and its temporary dataset."""

    batch_id: str
    publication_ref: str
    target_ref: str
    artifact_root: Path
    payload: PublishCalculationPayload


@dataclass(frozen=True)
class SyntheticWrites:
    """Trusted in-process fixture binding, scoped to one instance and session."""

    owner_session: tuple[str, str]
    candidate_directory: Path
    frozen_refs: Mapping[str, bytes]
    verify_decision: DecisionVerifier
    publication: SyntheticPublication | None = None


class _RealMcpServer(McpServer):
    def list_tools(self) -> list[Json]:
        # This factory supplies an allowlist with its own handler for C3.
        context = self._context()
        if context is None:
            return []
        return [
            {
                "name": name,
                "description": f"P0-05 v1 {spec.group} capability ({spec.scope}).",
                "inputSchema": _input_schema(name),
            }
            for name, (spec, _) in sorted(self.routes.items())
            if spec.visible(context)
        ]


def _reject_stable_update(*_args) -> None:
    raise Rejection("APPROVAL_REQUIRED", "report:stable-update-authorization")


@contextmanager
def _hold_synthetic_write(_binding: ResolveReceipt, _context: CallContext) -> Iterator[None]:
    with _SYNTHETIC_WRITE_LOCK:
        yield


def _publication_target(publication: SyntheticPublication, native_root: Path) -> Path:
    temp = Path(gettempdir()).resolve()
    root = scoped_path(publication.artifact_root, temp)
    dataset = scoped_path(publication.payload.dataset, root)
    if (
        root == temp
        or dataset.is_relative_to(native_root)
        or dataset == root
        or dataset.name.casefold() == DATASET.name
    ):
        raise Rejection("ACCESS_DENIED", "scicrucible:synthetic-dataset")
    for name in ("manifest.json", "manifest.pending.json", "batches", ".lock"):
        scoped_path(dataset / name, dataset)
    catalog = read_json(dataset / "manifest.json")
    if catalog is None or catalog.get("dataset_id") == DATASET.name:
        raise Rejection("ACCESS_DENIED", "scicrucible:synthetic-dataset")
    batch = scoped_path(root / publication.payload.batch_ref.relative_path, root)
    publication.payload.batch_ref.resolve(root)
    staged = read_json(batch) or {}
    if (
        batch.name != "batch.json"
        or staged.get("source_kind") != "llm_mc_calculation"
        or (staged.get("confirmation") or {}).get("test_only") is not True
        or (staged.get("profile") or {}).get("example_only") is not True
    ):
        raise Rejection("ACCESS_DENIED", "scicrucible:synthetic-batch")
    return root


def _publication_handler(
    access: ProjectAccess,
    client: SciCrucibleClient,
    publication: SyntheticPublication,
    verify_decision: DecisionVerifier,
) -> Callable[[Json, CallContext], Json]:
    # A synthetic deployment binds one exact publication. A lost outcome
    # retains its intent in this process for reconciliation by the host.
    previous: tuple[str, str, Json] | None = None

    def publish(request: Json, context: CallContext) -> Json:
        nonlocal previous
        try:
            binding, deadline = access.authorize(request, context, SCICRUCIBLE_CAPABILITIES)
            data = request["input"]
            action = Action.read(data)
            if not data.get("attempt_id"):
                raise Rejection("MISSING_ATTEMPT_ID", "publication:attempt_id")
            attempt = require_ref(data.get("attempt_id"), "publication:attempt_id")
            require_fields(
                data,
                ACTION_FIELDS
                | {"attempt_id", "budget_ref", "approval_ref", "exact_manifest", "parameters"},
            )
            require_ref(data["budget_ref"], "publication:budget")
            approval = require_ref(data["approval_ref"], "publication:approval")
            if data["parameters"] != {
                "publication_ref": publication.publication_ref,
                "target_ref": publication.target_ref,
            }:
                raise Rejection("ACCESS_DENIED", "scicrucible:publication-target")
            manifest = data["exact_manifest"]
            if not isinstance(manifest, dict):
                raise Rejection("INVALID_PARAMETER", "publication:exact-manifest")
            require_fields(
                manifest,
                {"artifact_type", "algorithm", "artifact_version", "artifact_ref", "content_hash"},
            )
            require_version(manifest["artifact_version"], "publication:manifest-version")
            require_ref(manifest["artifact_ref"], "publication:manifest-ref")
            if (
                manifest["artifact_type"] != "submission"
                or manifest["algorithm"] != "sha256"
                or manifest["content_hash"] != publication.payload.batch_ref.sha256
            ):
                raise Rejection("MANIFEST_MISMATCH", "publication:exact-manifest")
            action.verify_digest()

            with _SYNTHETIC_WRITE_LOCK:
                access.check_deadline(deadline)
                verify_decision(request, context, binding)
                if previous is not None:
                    past_action, past_digest, answer = previous
                    if (past_action, past_digest) != (action.action_id, action.input_digest):
                        raise Rejection("ACTION_CONFLICT", "publication:action-binding")
                    return deepcopy(answer) | {
                        "request_id": request["request_id"],
                        "status": "replayed"
                        if answer["status"] == "succeeded"
                        else answer["status"],
                        "external_write_count": 0,
                    }
                native_root = client.binding.root
                if client.binding.status != "available" or native_root is None:
                    raise Rejection("CAPABILITY_UNAVAILABLE", "scicrucible:publication-binding")
                root = _publication_target(publication, native_root)
                scoped_path(native_root / "scripts/material_dataset.py", native_root)
                interpreter = client.binding.python
                scoped_path(interpreter, interpreter.parent)
                native = SciCrucibleRequest(
                    action="publish_calculation",
                    artifact_root=root,
                    project_id=binding["project_id"],
                    payload=publication.payload,
                )
                remaining = (deadline - access.clock()).total_seconds()
                if remaining <= 0:
                    raise Rejection("DEADLINE_EXCEEDED", "request:deadline_at")
                result = {
                    "action_id": action.action_id,
                    "attempt_id": attempt,
                    "input_digest": action.input_digest,
                    "state": "pending_reconciliation",
                    "authority_ref": approval,
                    "reservation_ref": None,
                    "publication_ref": publication.publication_ref,
                }
                pending = receipt(
                    request,
                    status="unknown",
                    result=result,
                    error=Rejection("RECONCILIATION_REQUIRED", "scicrucible:publication").error,
                ) | {"external_write_count": None}
                previous = (action.action_id, action.input_digest, pending)
                try:
                    original = SciCrucibleClient(
                        client.binding, runner=client.runner, timeout=min(client.timeout, remaining)
                    ).execute(native, workspace=root)
                    native_status = original.payload.get("status")
                    if original.status != "ok" or native_status not in (
                        "committed",
                        "already_committed",
                    ):
                        if (original.error or {}).get("code") in {
                            "missing_entrypoint",
                            "launch_failed",
                            "invalid_artifact_or_output",
                        }:
                            previous = None
                            return receipt(
                                request,
                                status="failed",
                                error=Rejection(
                                    "EVIDENCE_UNAVAILABLE", "scicrucible:publication"
                                ).error,
                            )
                        return deepcopy(pending)
                    batch_id = require_digest(original.payload.get("batch_id"), "publication:batch")
                    catalog = require_digest(
                        original.payload.get("catalog_sha256"), "publication:catalog"
                    )
                except Exception:
                    # The native process may have committed before the error surfaced.
                    return deepcopy(pending)
                native_ref = f"mcp:scicrucible/synthetic/{catalog}/{batch_id}"
                answer = receipt(
                    request,
                    status="succeeded" if native_status == "committed" else "replayed",
                    native_ref=native_ref,
                    result={**result, "state": "published", "original_receipt_ref": native_ref},
                ) | {"external_write_count": int(native_status == "committed")}
                previous = (action.action_id, action.input_digest, answer)
                return deepcopy(answer)
        except Rejection as exc:
            return receipt(request, status=exc.status, error=exc.error)
        except (OSError, ValueError):
            return receipt(
                request,
                status="failed",
                error=Rejection("EVIDENCE_UNAVAILABLE", "scicrucible:publication").error,
            )

    return publish


def _check_read_inputs(native: SciCrucibleRequest, _context: CallContext) -> None:
    payload = native.payload
    if (
        not isinstance(payload, QueryPayload)
        or not payload.summary_only
        or payload.record_ids
        or payload.property_ids
        or payload.where
        or payload.columns
    ):
        raise Rejection("ACCESS_DENIED", "scicrucible:catalog-summary-scope")


def create_server(
    *,
    read_credential: CredentialReader,
    verify_credential: CredentialVerifier | None = None,
    knowledge: KnowledgeConfig | None = None,
    synthetic_writes: SyntheticWrites | None = None,
) -> McpServer:
    """Bind the local study; the host can inject one synthetic write session."""
    workspace = Path(__file__).resolve().parents[3]
    project_root = scoped_path(workspace / ".llm-materials" / "projects" / PROJECT_ID, workspace)
    project_key = (WORKSPACE_ID, PROJECT_ID)
    binding = resolve_scicrucible_binding(knowledge if knowledge is not None else KnowledgeConfig())
    datasets = frozenset()
    if binding.root is not None:
        topic = scoped_path(binding.root / "wiki" / TOPIC, binding.root)
        if topic.is_dir():
            datasets = frozenset({scoped_path(binding.root / DATASET, binding.root)})

    def resolve(identity: Json, *, publication: SyntheticPublication | None = None) -> Json:
        required = {"schema_version", "workspace_id", "project_id", "expected_binding_version"}
        if publication is not None:
            required.add("batch_id")
        require_fields(identity, required)
        if type(identity["schema_version"]) is not int or identity["schema_version"] != 1:
            raise Rejection("INVALID_IDENTITY", "identity:schema_version")
        if (identity["workspace_id"], identity["project_id"]) != project_key:
            raise Rejection("ACCESS_DENIED", "identity:project")
        if publication is not None and identity["batch_id"] != publication.batch_id:
            raise Rejection("ACCESS_DENIED", "identity:synthetic-batch")
        version = require_version(identity["expected_binding_version"], "identity:binding-version")
        if version != BINDING_VERSION:
            raise Rejection("BINDING_VERSION_MISMATCH", "identity:binding-version")
        if not scoped_path(project_root, workspace).is_dir():
            raise Rejection("EVIDENCE_UNAVAILABLE", "identity:project-root")
        # The project identity is still a local read mapping. The synthetic
        # session and decisions are authorized separately by the host.
        return {
            "schema_version": 1,
            "status": "resolved",
            "workspace_id": WORKSPACE_ID,
            "project_id": PROJECT_ID,
            "authoritative_project_root": str(project_root),
            "binding_version": BINDING_VERSION,
            "binding_ref": f"h5:local-project/{PROJECT_ID}/v{BINDING_VERSION}",
            "access_mode": "read_only",
            **({"batch_id": publication.batch_id} if publication is not None else {}),
        }

    def verify_session(value: str) -> CallContext | None:
        if verify_credential is None:
            return None
        context = verify_credential(value)
        if context is None or (context.workspace_id, context.project_id) != project_key:
            return None
        allowed = READ_SCOPES
        if (
            synthetic_writes is not None
            and context.principal_role == "research_lead"
            and (context.instance_id, context.session_id) == synthetic_writes.owner_session
        ):
            allowed |= frozenset(
                {REPORT_CAPABILITIES[SAVE].scope, REPORT_CAPABILITIES[UPDATE].scope}
            )
            if synthetic_writes.publication is not None:
                allowed |= {SCICRUCIBLE_CAPABILITIES[PUBLISH].scope}
        return replace(context, scopes=context.scopes & allowed)

    access = ProjectAccess(cast(OwnershipService, SimpleNamespace(resolve=resolve)))
    source = SourceScope(
        source_ref=f"wiki/{TOPIC}", datasets=datasets, check_read_inputs=_check_read_inputs
    )
    client = SciCrucibleClient(binding)
    reports = ProjectReportTools(access)
    enabled = {READ, PREFIX + "capabilities", PREFIX + "query"}
    if synthetic_writes is not None:
        stable = project_root / STABLE_REPORT
        candidates = scoped_path(synthetic_writes.candidate_directory, stable.parent)
        if candidates.parent != stable.parent or not candidates.name.startswith("p4-synthetic-"):
            raise Rejection("ACCESS_DENIED", "report:synthetic-directory")
        frozen_refs = dict(synthetic_writes.frozen_refs)

        report = ReportBinding(
            stable_path=stable,
            version_directory=candidates,
            stable_ref=f"h5:local-project/{PROJECT_ID}/report/perovskite",
            read_frozen=lambda _binding, ref: frozen_refs.get(ref),
            verify_acceptance=_reject_stable_update,
        )
        writes = cast(
            WriteAuthority,
            SimpleNamespace(
                hold=_hold_synthetic_write, verify_decision=synthetic_writes.verify_decision
            ),
        )
        reports = ProjectReportTools(access, writes=writes, reports={project_key: report})
        enabled.add(SAVE)
    server = _RealMcpServer(
        SciCrucibleTools(access, client, sources={project_key: source}),
        reports,
        read_credential=read_credential if verify_credential is not None else lambda: None,
        verify_credential=verify_session,
    )
    server.routes = {name: route for name, route in server.routes.items() if name in enabled}
    if synthetic_writes is not None:

        def reject_update(request: Json, context: CallContext) -> Json:
            try:
                access.authorize(request, context, REPORT_CAPABILITIES)
            except Rejection as exc:
                return receipt(request, status=exc.status, error=exc.error)
            return receipt(
                request,
                status="rejected",
                error=Rejection("APPROVAL_REQUIRED", "report:stable-update-authorization").error,
            )

        server.routes[UPDATE] = (REPORT_CAPABILITIES[UPDATE], reject_update)
        if (publication := synthetic_writes.publication) is not None:
            publication_access = ProjectAccess(
                cast(
                    OwnershipService,
                    SimpleNamespace(
                        resolve=lambda identity: resolve(identity, publication=publication)
                    ),
                )
            )
            server.routes[PUBLISH] = (
                SCICRUCIBLE_CAPABILITIES[PUBLISH],
                _publication_handler(
                    publication_access, client, publication, synthetic_writes.verify_decision
                ),
            )
    return server
