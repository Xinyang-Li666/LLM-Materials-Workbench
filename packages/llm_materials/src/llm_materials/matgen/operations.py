"""Approval-bound, idempotent structure operations using LLM-MatGen only."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterator
from importlib import import_module
from typing import Any, cast

from filelock import FileLock
from pydantic import JsonValue

from llm_materials.contracts.execution import ApprovalStage
from llm_materials.storage.layout import StorageLayout
from llm_materials.workflow.approval import ApprovalService, content_hash
from llm_materials.workflow.artifacts import (
    ResearchArtifact,
    ResearchArtifactStore,
    ResearchArtifactType,
)
from llm_materials.workflow.orchestration import ActionLedger
from llm_materials.workflow.ports import StepStatus, WorkflowStepResult
from llm_materials.workflow.service import WorkflowService

from .adapter import MatGenAdapter
from .lineage import resolve_workspace_ref
from .models import GeneratorKind, StructureArtifact
from .operation_models import validate_generation_parameters, StructureOperationRequest, StructureOperationResult, StructureStepKind
from .surface_gate import SurfaceAdsorptionGate, SurfaceCandidate

_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,80}$")


class StructureOperationService:
    """Thin scientific-workflow layer; all structural algorithms remain in MatGen."""

    def __init__(
        self,
        layout: StorageLayout,
        workflow: WorkflowService,
        artifacts: ResearchArtifactStore,
        component_identity: dict[str, JsonValue],
        *,
        external_binding: Any = None,
        mp_api_key: str | None = None,
    ) -> None:
        self.layout = layout
        self.workflow = workflow
        self.artifacts = artifacts
        self.component_identity = component_identity
        self.external_binding = external_binding
        self.mp_api_key = mp_api_key
        self.ledger = ActionLedger(layout)

    def prepare(self, project_id: str, raw_request: dict[str, Any], *, correction=None) -> dict[str, Any]:
        from llm_materials.workflow.rolling_trial import guard_local

        guard_local(self.workflow, project_id)
        request = StructureOperationRequest.model_validate(raw_request)
        validate_generation_parameters(request)
        if not _SAFE_ID.fullmatch(request.operation_id):
            raise ValueError("operation_id must be a safe short identifier")
        if any(not _SAFE_ID.fullmatch(step.step_id) for step in request.steps):
            raise ValueError("step_id must be a safe short identifier")
        self.workflow.status(project_id)
        approvals = self._approvals(project_id)
        root = self.layout.project_dir(project_id)
        inputs: dict[str, str] = {}
        for step in request.steps:
            for ref in step.source_refs:
                path = resolve_workspace_ref(root, ref)
                inputs[ref] = hashlib.sha256(path.read_bytes()).hexdigest()
            if step.request is None:
                continue
            for ref in step.request.input_refs:
                if ref.startswith("@step:"):
                    continue
                path = resolve_workspace_ref(root, ref)
                inputs[ref] = hashlib.sha256(path.read_bytes()).hexdigest()
        content: dict[str, Any] = {
            "operation_id": request.operation_id,
            "request": request.model_dump(mode="json"),
            "source_hashes": inputs,
            "approvals": approvals,
            "component_identity": self.component_identity,
            "expected_revision": self.workflow.status(project_id).revision,
        }
        if correction is not None or request.operation_id.endswith("-bfix"):
            from llm_materials.workflow.prepared_package import correction_set
            revisions = correction_set(self, project_id, correction)
            if request.operation_id not in revisions:
                raise ValueError("unknown correction")
            op, proof = revisions[request.operation_id]
            if (op != content["request"] or content["expected_revision"] != proof["review"]["expected_revision"]):
                raise ValueError("correction request or project revision changed")
            content["modeling_correction"] = proof
        existing = self._find_operation(project_id, request.operation_id)
        if existing is not None:
            comparable = dict(existing.content)
            comparable["request"] = StructureOperationRequest.model_validate(
                existing.content["request"]
            ).model_dump(mode="json")
            comparable["expected_revision"] = content["expected_revision"]
            if comparable != content:
                raise ValueError("operation_id already belongs to a different frozen request")
            artifact = existing
        else:
            artifact = self.artifacts.write_next(
                project_id, ResearchArtifactType.STRUCTURE_OPERATION, content
            )
        authorized = self._is_authorized(project_id, request, artifact)
        return {
            "operation_id": request.operation_id,
            "manifest_version": artifact.version,
            "manifest_hash": artifact.content_hash,
            "state": "prepared" if authorized else "needs_action_approval",
            "authorized_by_existing_plan": authorized,
            **({"modeling_correction": content["modeling_correction"]} if correction else {}),
            "next_actions": [
                "execute_structures using the frozen manifest version and hash"
                if authorized
                else "approve ACTION using this frozen manifest version and hash"
            ],
        }

    def execute(self, project_id: str, version: int, digest: str) -> dict[str, Any]:
        from llm_materials.workflow.rolling_trial import guard_local

        guard_local(self.workflow, project_id)
        artifact = self.artifacts.read(
            project_id, ResearchArtifactType.STRUCTURE_OPERATION, version
        )
        if artifact is None or artifact.content_hash != digest:
            raise ValueError("frozen structure manifest version/hash mismatch")
        request = StructureOperationRequest.model_validate(artifact.content["request"])
        operation_id = request.operation_id
        if not self._is_authorized(project_id, request, artifact):
            raise RuntimeError("structure operation is outside the current approved plan")
        self._verify_approval_identity(project_id, artifact)
        lock_dir = self.layout.project_dir(project_id) / "structures"
        lock_dir.mkdir(parents=True, exist_ok=True)
        with FileLock(lock_dir / f".{operation_id}.lock", timeout=10):
            action_id = f"structure:{operation_id}"
            old = self.ledger.get(project_id, action_id)
            if old is not None:
                if old.input_hash != content_hash({"manifest_hash": digest}):
                    raise ValueError("operation_id reused with a different structure manifest")
                saved_result = self._find_result(project_id, digest)
                if saved_result is not None and self._result_files_intact(project_id, saved_result):
                    return saved_result.content
                return StructureOperationResult(
                    operation_id=operation_id,
                    manifest_hash=digest,
                    state="needs_reconciliation",
                    errors=["previous execution started but has no verifiable complete result"],
                    next_actions=["inspect existing artifacts before deciding on a new attempt"],
                ).model_dump(mode="json")
            validate_generation_parameters(request)
            if operation_id.endswith("-bfix"):
                from llm_materials.workflow.prepared_package import verify_correction, _approved_supplement
                verify_correction(self, project_id, artifact)
                _approved_supplement(self, project_id, artifact)
            self._verify_frozen_sources(project_id, artifact)
            intent = self.ledger.begin(
                project_id,
                action_id,
                "structure_generation",
                {"manifest_hash": digest},
                cast(int, artifact.content["expected_revision"]),
            )
            result = self._run(project_id, request, digest)
            saved = self.artifacts.write_next(
                project_id,
                ResearchArtifactType.STRUCTURE_RESULT,
                result.model_dump(mode="json"),
            )
            status = StepStatus.COMPLETED if result.state == "completed" else StepStatus.FAILED
            self.ledger.complete(
                project_id,
                intent,
                WorkflowStepResult(
                    status=status,
                    output_refs=tuple(item.structure_ref for item in result.outputs),
                    payload={
                        "result_artifact_version": saved.version,
                        "result_hash": saved.content_hash,
                    },
                    error_code=None
                    if status is StepStatus.COMPLETED
                    else "STRUCTURE_OPERATION_INCOMPLETE",
                ),
            )
            return result.model_dump(mode="json")

    def _manifests(self, project_id: str) -> Iterator[ResearchArtifact]:
        kind = ResearchArtifactType.STRUCTURE_OPERATION
        directory = self.layout.project_dir(project_id) / "artifacts" / kind.value
        for path in sorted(directory.glob("v*.json")):
            manifest = self.artifacts.read(project_id, kind, int(path.stem[1:]))
            assert manifest is not None
            yield manifest

    def next_approved_operation(self, project_id: str) -> ResearchArtifact | None:
        """Select work belonging to the current design, plan and start approval."""
        approvals = self._approvals(project_id)
        for manifest in self._manifests(project_id):
            if (
                manifest.content["approvals"] != approvals
                or manifest.content["component_identity"] != self.component_identity
                or self._find_result(project_id, manifest.content_hash) is not None
            ):
                continue
            request = StructureOperationRequest.model_validate(manifest.content["request"])
            if self._is_authorized(project_id, request, manifest):
                validate_generation_parameters(request)
                return manifest
        return None

    def status(self, project_id: str) -> dict[str, Any]:
        self.workflow.status(project_id)
        items: list[dict[str, Any]] = []
        for manifest in self._manifests(project_id):
            result = self._find_result(project_id, manifest.content_hash)
            items.append(
                {
                    "operation_id": manifest.content["operation_id"],
                    "manifest_version": manifest.version,
                    "manifest_hash": manifest.content_hash,
                    "state": result.content["state"] if result else "prepared",
                    "result": result.content if result else None,
                }
            )
        return {"structure_operations": items}

    def approve_action(
        self, project_id: str, version: int, digest: str, actor: str
    ) -> dict[str, JsonValue]:
        """Record one explicit user approval for a frozen out-of-plan action."""
        artifact = self.artifacts.read(
            project_id, ResearchArtifactType.STRUCTURE_OPERATION, version
        )
        if artifact is None or artifact.content_hash != digest:
            raise ValueError("structure action contract version/hash mismatch")
        self._verify_approval_identity(project_id, artifact)
        if artifact.content["operation_id"].endswith("-bfix"):
            from llm_materials.workflow.prepared_package import verify_correction
            verify_correction(self, project_id, artifact)
        existing = self._find_action_approval(project_id, digest)
        if existing is None:
            approval_record = ApprovalService().approve_action(
                project_id, digest, actor, artifact_version=version
            )
            existing = self.artifacts.write_next(
                project_id,
                ResearchArtifactType.STRUCTURE_ACTION_APPROVAL,
                {
                    "manifest_hash": digest,
                    "manifest_version": version,
                    "operation_id": artifact.content["operation_id"],
                    "actor": actor,
                    "approvals": artifact.content["approvals"],
                    "approval_record": approval_record.model_dump(mode="json"),
                },
            )
        return {
            "stage": "action",
            "manifest_hash": digest,
            "approval_version": existing.version,
            "actor": existing.content["actor"],
        }

    def _run(
        self, project_id: str, request: StructureOperationRequest, digest: str
    ) -> StructureOperationResult:
        root = self.layout.project_dir(project_id)
        surface_gate = SurfaceAdsorptionGate()
        adapter = MatGenAdapter(
            root, external_binding=self.external_binding, surface_gate=surface_gate
        )
        outputs: list[StructureArtifact] = []
        generated_count = 0
        sources: dict[str, list[str]] = {}
        surface_candidates: dict[str, list[SurfaceCandidate]] = {}
        checks: list[dict[str, JsonValue]] = []
        exports: list[dict[str, JsonValue]] = []
        exported_structures: dict[str, StructureArtifact] = {}
        errors: list[str] = []
        state = "completed"
        for step in request.steps:
            if step.kind is StructureStepKind.IMPORT:
                sources[step.step_id] = list(step.source_refs)
            elif step.kind is StructureStepKind.COLLECT_MP:
                mp_module = import_module("llm_matgen.sources.mp")
                destination = root / "structures" / request.operation_id / step.step_id
                downloaded = mp_module.MPCollector(api_key=self.mp_api_key).download(
                    step.material_ids, destination
                )
                sources[step.step_id] = [
                    item.local_path.resolve().relative_to(root).as_posix()
                    for item in downloaded.successes
                    if item.local_path is not None
                ]
                errors.extend(
                    f"{item.material_id}: {item.error_type}: {item.message}"
                    for item in downloaded.failures
                )
                if errors or len(sources[step.step_id]) != len(step.material_ids):
                    state = "partial" if sources[step.step_id] else "failed"
                    break
            elif step.kind is StructureStepKind.GENERATE:
                assert step.request is not None
                output_root = root / "structures" / request.operation_id / step.step_id
                resolved_refs: list[str] = []
                for ref in step.request.input_refs:
                    if ref.startswith("@step:"):
                        _, source_step, raw_index = ref.split(":")
                        candidates = sources.get(source_step, [])
                        index = int(raw_index)
                        if index >= len(candidates):
                            raise ValueError(f"missing output for dynamic input {ref}")
                        resolved_refs.append(candidates[index])
                    else:
                        resolved_refs.append(ref)
                generation = step.request.model_copy(update={"input_refs": resolved_refs})
                selection = None
                if generation.generator is GeneratorKind.ADSORPTION:
                    assert step.surface_source_step is not None
                    assert step.surface_candidate_index is not None
                    surface_options = surface_candidates.get(step.surface_source_step, [])
                    if step.surface_candidate_index >= len(surface_options):
                        raise ValueError("selected surface candidate index is unavailable")
                    candidate = surface_options[step.surface_candidate_index]
                    plan_approval = self.workflow.current_approval(project_id, ApprovalStage.PLAN)
                    assert plan_approval is not None
                    selection = surface_gate.select(
                        candidate.candidate_id,
                        expected_structure_hash=candidate.structure_hash,
                        actor=plan_approval.actor,
                    )
                    checks.append(
                        {
                            "step_id": step.step_id,
                            "surface_selection": selection.model_dump(mode="json"),
                        }
                    )
                    resolved_refs[0] = selection.structure_ref
                    generation = step.request.model_copy(update={"input_refs": resolved_refs})
                try:
                    outcome = adapter.generate_detailed(
                        generation, output_root=output_root, surface_selection=selection
                    )
                except ValueError as exc:
                    errors.append(f"generation rejected request: {exc}")
                    state = "partial" if outputs else "failed"
                    break
                outputs = outcome.artifacts
                generated_count += len(outcome.artifacts)
                sources[step.step_id] = [item.structure_ref for item in outcome.artifacts]
                if generation.generator is GeneratorKind.SURFACE and outcome.status == "completed":
                    surface_candidates[step.step_id] = surface_gate.register_candidates(
                        outcome.artifacts
                    )
                errors.extend(outcome.errors)
                if generated_count > request.max_total_structures:
                    errors.append("operation exceeded approved output budget")
                    state = "partial"
                    break
                if outcome.status != "completed":
                    state = outcome.status
                    break
            elif step.kind is StructureStepKind.CHECK:
                for item in outputs:
                    report = adapter.check(item)
                    checks.append(
                        {
                            "step_id": step.step_id,
                            "structure_ref": item.structure_ref,
                            "report": report.model_dump(mode="json"),
                        }
                    )
                    if not report.can_export:
                        errors.append(f"structure check failed: {item.structure_ref}")
                if errors:
                    state = "partial" if outputs else "failed"
                    break
            else:
                for item in outputs:
                    exported_items = adapter.export(
                        item,
                        step.formats,
                        lammps_type_map=step.lammps_type_map,
                        output_root=(
                            root
                            / "structures"
                            / request.operation_id
                            / step.step_id
                            / item.structure_hash[:16]
                        ),
                    )
                    if {exported.format for exported in exported_items} != step.formats:
                        errors.append(
                            f"export did not produce every requested format: {item.structure_ref}"
                        )
                        state = "partial"
                        break
                    exported_structures[item.structure_ref] = item
                    for exported in exported_items:
                        exports.append(
                            {"step_id": step.step_id, **exported.model_dump(mode="json")}
                        )
                if state != "completed":
                    break
        if not outputs and not errors:
            errors.append("no accepted structure was generated")
            state = "failed"
        if request.required_elements:
            to_validate = {**exported_structures, **{item.structure_ref: item for item in outputs}}
            for item in to_validate.values():
                species = {str(element) for element in adapter.read_structure(item).symbol_set}
                if not species.issubset(request.required_elements):
                    errors.append(
                        f"output contains elements outside approved set: {item.structure_ref}"
                    )
            if errors and state == "completed":
                state = "partial"
        return StructureOperationResult(
            operation_id=request.operation_id,
            manifest_hash=digest,
            state=state,
            outputs=outputs,
            sources=sources,
            checks=checks,
            exports=exports,
            errors=errors,
            next_actions=["consume verified structure artifacts in preparation"]
            if state == "completed"
            else [
                "review the incomplete result; a new operation ID is required "
                "for a deliberate retry"
            ],
        )

    def _approvals(self, project_id: str) -> dict[str, JsonValue]:
        result: dict[str, JsonValue] = {}
        for stage in (ApprovalStage.DESIGN, ApprovalStage.PLAN, ApprovalStage.START):
            record = self.workflow.current_approval(project_id, stage)
            if record is None:
                raise RuntimeError(
                    f"{stage.value} approval is required before structure preparation"
                )
            result[stage.value] = {"version": record.artifact_version, "hash": record.artifact_hash}
        return result

    def _verify_approval_identity(self, project_id: str, artifact: ResearchArtifact) -> None:
        if artifact.content["approvals"] != self._approvals(project_id):
            raise RuntimeError("approved design/plan/start changed after structure preparation")
        if artifact.content["component_identity"] != self.component_identity:
            raise RuntimeError("LLM-MatGen binding changed after structure preparation")

    def _verify_frozen_sources(self, project_id: str, artifact: ResearchArtifact) -> None:
        for ref, digest in cast(dict[str, str], artifact.content["source_hashes"]).items():
            actual = hashlib.sha256(
                resolve_workspace_ref(self.layout.project_dir(project_id), ref).read_bytes()
            ).hexdigest()
            if actual != digest:
                raise RuntimeError(f"source structure changed after preparation: {ref}")

    def _plan_covers(
        self, project_id: str, request: StructureOperationRequest, manifest: ResearchArtifact
    ) -> bool:
        plan_approval = self.workflow.current_approval(project_id, ApprovalStage.PLAN)
        if plan_approval is None:
            return False
        plan = self.artifacts.read(
            project_id, ResearchArtifactType.PLAN, plan_approval.artifact_version
        )
        if plan is None or plan.content_hash != plan_approval.artifact_hash:
            return False
        entries = plan.content.get("structure_operations", [])
        # Older manifests retain the exact JSON array order bound by their approved plan.
        approved_candidates = (
            content_hash(request.model_dump(mode="json")),
            content_hash(manifest.content["request"]),
        )
        if not isinstance(entries, list):
            return False
        return (
            any(
                isinstance(entry, dict)
                and entry.get("operation_id") == request.operation_id
                and entry.get("request_hash") in approved_candidates
                for entry in entries
            )
            or manifest.content_hash in entries
        )

    def _is_authorized(
        self, project_id: str, request: StructureOperationRequest, manifest: ResearchArtifact
    ) -> bool:
        return (
            self._plan_covers(project_id, request, manifest)
            or self._find_action_approval(project_id, manifest.content_hash) is not None
        )

    def _find_action_approval(self, project_id: str, digest: str) -> ResearchArtifact | None:
        version = 1
        while (
            artifact := self.artifacts.read(
                project_id, ResearchArtifactType.STRUCTURE_ACTION_APPROVAL, version
            )
        ) is not None:
            if artifact.content.get("manifest_hash") == digest:
                return artifact
            version += 1
        return None

    def _find_operation(self, project_id: str, operation_id: str) -> ResearchArtifact | None:
        version = 1
        while (
            artifact := self.artifacts.read(
                project_id, ResearchArtifactType.STRUCTURE_OPERATION, version
            )
        ) is not None:
            if artifact.content.get("operation_id") == operation_id:
                return artifact
            version += 1
        return None

    def _find_result(self, project_id: str, digest: str) -> ResearchArtifact | None:
        version = 1
        while (
            artifact := self.artifacts.read(
                project_id, ResearchArtifactType.STRUCTURE_RESULT, version
            )
        ) is not None:
            if artifact.content.get("manifest_hash") == digest:
                return artifact
            version += 1
        return None

    def _result_files_intact(self, project_id: str, artifact: ResearchArtifact) -> bool:
        root = self.layout.project_dir(project_id)
        try:
            result = StructureOperationResult.model_validate(artifact.content)
        except ValueError:
            return False
        for raw in result.outputs:
            try:
                path = resolve_workspace_ref(root, raw.structure_ref)
                if hashlib.sha256(path.read_bytes()).hexdigest() != raw.artifact_id:
                    return False
            except (OSError, ValueError):
                return False
        for exported in result.exports:
            try:
                ref, digest = exported["ref"], exported["sha256"]
                if not isinstance(ref, str) or not isinstance(digest, str):
                    return False
                path = resolve_workspace_ref(root, ref)
                if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                    return False
            except (KeyError, OSError, ValueError):
                return False
        return True
