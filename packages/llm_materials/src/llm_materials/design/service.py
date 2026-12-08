"""Project design orchestration and immutable execution receipts."""

from __future__ import annotations

import json
from pathlib import Path

from llm_materials.design.capabilities import inspect_design_capabilities
from llm_materials.design.contracts import DesignRequest, DesignResponse, parse_task
from llm_materials.design.data import artifact_ref, prepare_dataset, read_ref
from llm_materials.knowledge.contracts import ArtifactRef, canonical_sha256
from llm_materials.storage.layout import StorageLayout
from llm_materials.workflow.artifacts import ResearchArtifactStore, ResearchArtifactType


class DesignService:
    def __init__(self, layout: StorageLayout, artifacts=None, learning=None, *, program_root=None):
        self.layout = layout
        self.artifacts = artifacts or ResearchArtifactStore(layout)
        self.learning = learning
        self.program_root = program_root

    def receipts(self, project_id):
        for version in range(
            1, self.artifacts.next_version(project_id, ResearchArtifactType.MATERIAL_DESIGN)
        ):
            item = self.artifacts.read(project_id, ResearchArtifactType.MATERIAL_DESIGN, version)
            if item and item.content.get("schema_version") == "material-design-receipt/1.0":
                yield item

    def dispatch(
        self, project_id: str, request: DesignRequest, actor: str | None
    ) -> DesignResponse:
        root = self.layout.project_dir(project_id)
        if request.action == "capabilities":
            task = None
            if request.task_ref is not None:
                task = parse_task(read_ref(request.task_ref, root))
                if task.project_id != project_id or not any(
                    request.task_ref.model_dump(mode="json") in r.content.get("artifact_refs", [])
                    and r.content["action"] == "bind_task"
                    for r in self.receipts(project_id)
                ):
                    raise ValueError("task is not bound in this project")
            return DesignResponse(
                action_id=request.action_id,
                status="ok",
                payload=inspect_design_capabilities(
                    self.learning, task=task, project_root=root, program_root=self.program_root
                ),
            )
        if request.action not in ("resume",) and not actor:
            raise ValueError(
                "material design write requires actor; actor is not execution approval"
            )
        if request.action == "bind_task":
            if request.task.project_id != project_id:
                raise ValueError("task belongs to another project")
        else:
            task = parse_task(read_ref(request.task_ref, root))
            if task.project_id != project_id:
                raise ValueError("task belongs to another project")
            if not any(
                request.task_ref.model_dump(mode="json") in r.content.get("artifact_refs", [])
                and r.content["action"] == "bind_task"
                for r in self.receipts(project_id)
            ):
                raise ValueError("task is not bound in this project")
        if request.action == "resume":
            from .rounds import resume_design

            refs = [
                f"material-design-result://{project_id}/{r.content_hash}"
                for r in self.receipts(project_id)
                if r.content.get("task_id") == task.task_id
            ]
            from llm_materials.workflow.research_context import verify_design_ref

            for ref in refs:
                verify_design_ref(ref, project_id, self.layout, self.artifacts)
            return DesignResponse(
                action_id=request.action_id,
                status="ok",
                payload={
                    "design_refs": refs,
                    **resume_design(request.task_ref, project_root=root),
                    "execution_authorized": False,
                },
            )
        for old in self.receipts(project_id):
            if old.content["action_id"] == request.action_id:
                if (
                    old.content["request_sha256"]
                    != canonical_sha256(request.model_dump(mode="json"))
                    or old.content["actor"] != actor
                ):
                    raise ValueError("action_id conflict")
                return self._response(old)
        if request.action == "record_round":
            from .rounds import record_round

            if request.record.task_ref != request.task_ref:
                raise ValueError("round task identity differs")
            ref = record_round(request.record, project_root=root)
            return self._record_result(project_id, request, actor, task, (ref,), "ok", {})
        if request.action == "compare":
            from .rounds import compare_evaluations

            value = compare_evaluations(
                request.evaluation_refs, request.protocol_ref, project_root=root
            )
            return self._record_result(
                project_id, request, actor, task, (self._write_json(root, value),), "ok", {}
            )
        if request.action == "receive_observations":
            from .observations import receive_observations

            if request.batch.task_ref != request.task_ref:
                raise ValueError("observation task identity differs")
            ref = receive_observations(request.batch, project_root=root)
            return self._record_result(project_id, request, actor, task, (ref,), "ok", {})
        if request.action == "select":
            from .candidates import select_batch
            from .tabular_candidates import parse_candidate_batch

            batch = parse_candidate_batch(read_ref(request.candidate_ref, root))
            if batch.task_ref != request.task_ref:
                raise ValueError("candidate task identity differs")
            ref = select_batch(request.candidate_ref, request.selection, project_root=root)
            return self._record_result(project_id, request, actor, task, (ref,), "ok", {})
        if request.action in ("prepare_training", "prepare_prediction", "prepare_candidates"):
            from .learning import prepare_training

            authority = getattr(self, "execution_scopes", None)
            active = authority.active(project_id) if authority else None
            if active is None:
                return DesignResponse(
                    action_id=request.action_id,
                    status="unavailable",
                    error_code="DESIGN_AUTHORIZATION_REQUIRED",
                    remaining_gaps=(
                        "需要已批准且绑定数据、环境、实现和预算的设计研究范围；本次没有执行。",
                    ),
                )
            if (
                task.schema_version == "material-design-task/2.0"
                and request.action == "prepare_training"
                and not any(
                    request.dataset_ref.model_dump(mode="json") in receipt.content["artifact_refs"]
                    and receipt.content["action"] == "prepare_dataset"
                    and receipt.content["task_id"] == task.task_id
                    and receipt.content["task_version"] == task.version
                    for receipt in self.receipts(project_id)
                )
            ):
                raise ValueError("dataset was not prepared through the bound task")
            result = prepare_training(
                request,
                project_root=root,
                scope=active[1],
                service=authority,
                artifacts=self.artifacts,
            )
            descriptor = self._write_json(
                root,
                dict(
                    schema_version="material-design-execution-ref/1.0",
                    project_id=project_id,
                    manifest_version=result["manifest_version"],
                    manifest_hash=result["manifest_hash"],
                ),
            )
            return self._record_result(
                project_id, request, actor, task, (descriptor,), "prepared", {"execution": result}
            )
        if request.action == "collect":
            from .learning import collect_learning_models

            authority = getattr(self, "execution_scopes", None)
            if authority is None:
                raise ValueError("execution context required")
            entries = [read_ref(ref, root) for ref in request.execution_refs]
            if any(x["project_id"] != project_id for x in entries):
                raise ValueError("cross-project execution")
            result, models = collect_learning_models(
                entries, project_root=root, service=authority, artifacts=self.artifacts
            )
            from .candidates import collect_candidate_results

            candidates = collect_candidate_results(
                entries, result, project_root=root, service=authority, artifacts=self.artifacts
            )
            output_refs = [
                ArtifactRef.model_validate(x)
                for x in result.payload.get("collected_output_refs", [])
                if x["relative_path"].endswith(
                    ("execution-receipt.json", "predictions-collected.json")
                )
            ]
            refs = tuple([*models, *candidates, *output_refs])
            if not refs:
                raise ValueError("collection produced no traceable output")
            return self._record_result(project_id, request, actor, task, refs, "ok", result.payload)
        if request.action not in ("bind_task", "prepare_dataset"):
            return DesignResponse(
                action_id=request.action_id,
                status="unavailable",
                error_code="ACTION_NOT_IMPLEMENTED",
                remaining_gaps=("当前阶段尚未接通此动作，未训练、预测或提交计算。",),
            )
        request_hash = canonical_sha256(request.model_dump(mode="json"))
        for old in self.receipts(project_id):
            if old.content["action_id"] == request.action_id:
                if old.content["request_sha256"] != request_hash or old.content["actor"] != actor:
                    raise ValueError("action_id conflict")
                return self._response(old)
        if request.action == "bind_task":
            task = request.task
            versions = [
                r.content["task_version"]
                for r in self.receipts(project_id)
                if r.content["action"] == "bind_task" and r.content["task_id"] == task.task_id
            ]
            current = max(versions, default=0)
            if request.expected_version != current or task.version != current + 1:
                raise ValueError("stale task version")
            for ref in (
                *task.source_refs,
                task.constraints_ref,
                task.budget_scope_ref,
                task.stop.success_rule_ref,
            ):
                if ref is not None:
                    ref.resolve(root)
            raw = task.model_dump(mode="json")
            refs = (self._write_json(root, raw),)
        else:
            if request.dataset_request.task_ref != request.task_ref:
                raise ValueError("dataset task identity differs from request")
            snapshot = prepare_dataset(request.dataset_request, project_root=root)
            refs = (self._write_json(root, snapshot.model_dump(mode="json")),)
        content = dict(
            schema_version="material-design-receipt/1.0",
            project_id=project_id,
            action=request.action,
            action_id=request.action_id,
            request_sha256=request_hash,
            actor=actor,
            task_id=task.task_id,
            task_version=task.version,
            status="ok",
            artifact_refs=[r.model_dump(mode="json") for r in refs],
            execution_authorized=False,
        )
        receipt = self.artifacts.write_next(
            project_id, ResearchArtifactType.MATERIAL_DESIGN, content
        )
        return self._response(receipt)

    def _record_result(self, project_id, request, actor, task, refs, status, payload):
        content = dict(
            schema_version="material-design-receipt/1.0",
            project_id=project_id,
            action=request.action,
            action_id=request.action_id,
            request_sha256=canonical_sha256(request.model_dump(mode="json")),
            actor=actor,
            task_id=task.task_id,
            task_version=task.version,
            status=status,
            artifact_refs=[r.model_dump(mode="json") for r in refs],
            execution_authorized=False,
            result_payload=payload,
        )
        return self._response(
            self.artifacts.write_next(project_id, ResearchArtifactType.MATERIAL_DESIGN, content)
        )

    def _write_json(self, root: Path, raw: dict) -> ArtifactRef:
        path = (root / "design" / (canonical_sha256(raw) + ".json")).resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError("design directory escapes project")
        path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(raw, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
        if path.exists() and path.read_text(encoding="utf-8") != text:
            raise ValueError("immutable design output conflict")
        if not path.exists():
            path.write_text(text, encoding="utf-8")
        return artifact_ref(path, root)

    def _response(self, receipt):
        from llm_materials.workflow.research_context import verify_design_ref

        verify_design_ref(
            f"material-design-result://{receipt.project_id}/{receipt.content_hash}",
            receipt.project_id,
            self.layout,
            self.artifacts,
        )
        return DesignResponse(
            action_id=receipt.content["action_id"],
            status=receipt.content["status"],
            artifact_refs=tuple(
                ArtifactRef.model_validate(r) for r in receipt.content["artifact_refs"]
            ),
            payload={
                **receipt.content.get("result_payload", {}),
                "receipt_ref": f"material-design-result://{receipt.project_id}/{receipt.content_hash}",
                "execution_authorized": False,
            },
        )
