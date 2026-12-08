"""Versioned, human-readable research progress stored with project artifacts."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Literal

from pydantic import model_validator

from llm_materials.config.models import ResearchCollaborationMode
from llm_materials.contracts.common import NonEmptyStr, StrictContract
from llm_materials.knowledge.contracts import SciCrucibleResult, canonical_sha256
from llm_materials.storage.layout import StorageLayout
from llm_materials.workflow.artifacts import (
    ResearchArtifact,
    ResearchArtifactStore,
    ResearchArtifactType,
)


class ToolUseSummary(StrictContract):
    need: NonEmptyStr
    tool_id: NonEmptyStr
    outcome: Literal["used", "reused", "no_match", "failed", "unavailable"]
    result_refs: tuple[NonEmptyStr, ...] = ()
    effect: NonEmptyStr
    remaining_gap: str = ""

    @model_validator(mode="after")
    def success_requires_refs(self):
        if self.outcome in ("used", "reused") and not self.result_refs:
            raise ValueError("used/reused requires actual receipt references")
        return self


def verify_tool_use(summary: ToolUseSummary, project_id: str, project_dir: Path) -> None:
    """Verify local receipt identity; explanatory scientific claims remain human judgments."""
    if summary.outcome not in ("used", "reused"):
        return
    for ref in summary.result_refs:
        prefix = f"scicrucible-result://{project_id}/"
        digest = ref.removeprefix(prefix)
        if not ref.startswith(prefix) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("unknown or cross-project tool receipt reference")
        base = (project_dir / "knowledge-results").resolve()
        if not base.is_relative_to(project_dir.resolve()):
            raise ValueError("tool receipt directory escapes project")
        path = (base / f"{digest}.json").resolve()
        if not path.is_relative_to(base):
            raise ValueError("tool receipt escapes project")
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError("tool receipt missing or unreadable") from exc
        if canonical_sha256(raw) != digest:
            raise ValueError("tool receipt fingerprint mismatch")
        result = SciCrucibleResult.model_validate(raw)
        if (
            result.status != "ok"
            or result.action not in ("expand", "query", "export")
            or summary.tool_id != result.capability_id
        ):
            raise ValueError("tool receipt is not successful formal evidence for this tool")


def verify_design_ref(
    ref: str, project_id: str, layout: StorageLayout, artifacts: ResearchArtifactStore
) -> dict:
    """Resolve a design receipt, preserving its actual outcome and file identities."""
    from llm_materials.knowledge.contracts import ArtifactRef

    prefix = f"material-design-result://{project_id}/"
    digest = ref.removeprefix(prefix)
    if not ref.startswith(prefix) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("unknown or cross-project design receipt")
    root = layout.project_dir(project_id)
    directory = (root / "artifacts" / "material_design").resolve()
    if not directory.is_relative_to(root.resolve()):
        raise ValueError("design receipt directory escapes project")
    for version in range(
        1, artifacts.next_version(project_id, ResearchArtifactType.MATERIAL_DESIGN)
    ):
        receipt = artifacts.read(project_id, ResearchArtifactType.MATERIAL_DESIGN, version)
        if receipt is None or receipt.content_hash != digest:
            continue
        raw = receipt.content
        if (
            raw.get("schema_version") != "material-design-receipt/1.0"
            or raw.get("project_id") != project_id
            or raw.get("status")
            not in ("ok", "prepared", "failed", "unavailable", "pending", "no_match")
        ):
            raise ValueError("invalid design receipt identity or outcome")
        if raw["status"] in ("ok", "prepared") and not raw.get("artifact_refs"):
            raise ValueError("successful design receipt lacks artifacts")
        for value in raw.get("artifact_refs", []):
            artifact_ref = ArtifactRef.model_validate(value)
            path = artifact_ref.resolve(root)
            content = json.loads(path.read_text(encoding="utf-8"))
            if content.get("schema_version") in (
                "material-design-dataset/1.0",
                "material-design-dataset/2.0",
            ):
                from llm_materials.design.contracts import parse_snapshot

                snapshot = parse_snapshot(content)
                for child in (
                    snapshot.task_ref,
                    *snapshot.source_refs,
                    snapshot.mapping_ref,
                    snapshot.rows_ref,
                    snapshot.split_ref,
                    snapshot.coverage_ref,
                    snapshot.transform_ref,
                    snapshot.excluded_ref,
                    getattr(snapshot, "split_spec_ref", None),
                    getattr(snapshot, "training_coverage_ref", None),
                    getattr(snapshot, "search_constraints_ref", None),
                ):
                    if child is not None:
                        child.resolve(root)
            elif content.get("schema_version") in (
                "material-design-task/1.0",
                "material-design-task/2.0",
            ):
                from llm_materials.design.contracts import parse_task

                task = parse_task(content)
                if task.project_id != project_id:
                    raise ValueError("design task belongs to another project")
                for child in (
                    *task.source_refs,
                    task.constraints_ref,
                    task.budget_scope_ref,
                    task.stop.success_rule_ref,
                ):
                    if child is not None:
                        child.resolve(root)
            elif content.get("schema_version") in (
                "material-design-execution-ref/1.0",
                "material-design-collected-execution/1.0",
                "material-design-model/1.0",
                "material-design-predictions/2.0",
                "material-design-worker-model/1.0",
            ):
                from llm_materials.design.learning import verify_learning_artifact

                verify_learning_artifact(
                    content, project_id=project_id, layout=layout, artifacts=artifacts
                )
            elif content.get("schema_version") in (
                "material-design-candidates/1.0",
                "material-design-candidates/2.0",
            ):
                from llm_materials.design.tabular_candidates import (
                    parse_candidate,
                    parse_candidate_batch,
                )

                batch = parse_candidate_batch(content)
                for child in (
                    batch.task_ref,
                    batch.dataset_ref,
                    *batch.model_refs,
                    batch.candidates_ref,
                    batch.feasibility_ref,
                    batch.generator_ref,
                    batch.selection_ref,
                    getattr(batch, "generation_ref", None),
                    getattr(batch, "raw_proposals_ref", None),
                    getattr(batch, "execution_receipt_ref", None),
                ):
                    if child is not None:
                        child.resolve(root)
                for row in json.loads(
                    batch.candidates_ref.resolve(root).read_text(encoding="utf8")
                ):
                    parse_candidate(row)
            elif content.get("schema_version") == "material-design-observations/1.0":
                from llm_materials.design.contracts import ObservationBatch
                from llm_materials.design.observations import receive_observations

                receive_observations(ObservationBatch.model_validate(content), project_root=root)
            elif content.get("schema_version") == "material-design-round/1.0":
                from llm_materials.design.contracts import RoundRecord
                from llm_materials.design.rounds import validate_round

                validate_round(RoundRecord.model_validate(content), project_root=root)
            elif content.get("schema_version") == "material-design-comparison/1.0":
                ArtifactRef.model_validate(content["protocol_ref"]).resolve(root)
                for row in content["evaluations"]:
                    ArtifactRef.model_validate(row["evaluation_ref"]).resolve(root)
            elif content.get("schema_version") == "material-design-selection/1.0":
                for name in ("batch_ref", "objective_ref", "cost_ref", "task_ref"):
                    ArtifactRef.model_validate(content[name]).resolve(root)
            else:
                raise ValueError("unsupported design artifact type")
        return raw
    raise ValueError("design receipt missing or fingerprint mismatch")


class ResearchContext(StrictContract):
    objective: NonEmptyStr
    collaboration_mode: ResearchCollaborationMode | None = None
    progress_markdown: NonEmptyStr
    report_refs: tuple[NonEmptyStr, ...] = ()
    tool_uses: tuple[ToolUseSummary, ...] = ()
    design_refs: tuple[NonEmptyStr, ...] = ()


class ResearchContextUpdate(StrictContract):
    artifact: ResearchArtifact
    mirror_status: Literal["updated", "preserved_user_file", "failed"]


class ResearchContextService:
    def __init__(
        self, layout: StorageLayout, artifacts: ResearchArtifactStore | None = None
    ) -> None:
        self._layout = layout
        self._artifacts = artifacts or ResearchArtifactStore(layout)

    def read(self, project_id: str, version: int | None = None) -> ResearchArtifact | None:
        self._layout.project_dir(project_id)
        if version is not None and version < 1:
            raise ValueError("version must be positive")
        selected = (
            version
            if version is not None
            else self._artifacts.next_version(project_id, ResearchArtifactType.RESEARCH_CONTEXT) - 1
        )
        if selected == 0:
            return None
        artifact = self._artifacts.read(project_id, ResearchArtifactType.RESEARCH_CONTEXT, selected)
        if artifact is not None:
            restored = ResearchContext.model_validate(artifact.content)
            for ref in restored.design_refs:
                verify_design_ref(ref, project_id, self._layout, self._artifacts)
            for summary in restored.tool_uses:
                verify_tool_use(summary, project_id, self._layout.project_dir(project_id))
        return artifact

    def update(
        self, project_id: str, context: ResearchContext, *, expected_version: int
    ) -> ResearchContextUpdate:
        if expected_version < 0:
            raise ValueError("expected_version must be nonnegative")
        for ref in context.design_refs:
            verify_design_ref(ref, project_id, self._layout, self._artifacts)
        for summary in context.tool_uses:
            verify_tool_use(summary, project_id, self._layout.project_dir(project_id))
        current = self.read(project_id)
        current_version = current.version if current is not None else 0
        if expected_version != current_version:
            raise ValueError("stale research context version")
        if current is not None:
            previous = ResearchContext.model_validate(current.content)
            context = context.model_copy(
                update={
                    field: getattr(previous, field)
                    for field in ("collaboration_mode", "tool_uses", "design_refs")
                    if field not in context.model_fields_set
                }
            )
        content = context.model_dump(mode="json")
        if (
            current is not None
            and ResearchContext.model_validate(current.content).model_dump(mode="json") == content
        ):
            return ResearchContextUpdate(
                artifact=current, mirror_status=self._write_mirror(current)
            )
        artifact = self._artifacts.write(
            project_id,
            ResearchArtifactType.RESEARCH_CONTEXT,
            current_version + 1,
            content,
        )
        return ResearchContextUpdate(artifact=artifact, mirror_status=self._write_mirror(artifact))

    def _write_mirror(
        self, artifact: ResearchArtifact
    ) -> Literal["updated", "preserved_user_file", "failed"]:
        project_dir = artifact.path.parents[2]
        mirror = project_dir / "research-progress.md"
        marker = f"<!-- llm-materials-research-context-version: {artifact.version} -->"
        if mirror.exists():
            try:
                existing = mirror.read_text(encoding="utf-8")
            except OSError:
                return "failed"
            if "<!-- llm-materials-research-context-version:" not in existing:
                return "preserved_user_file"
        context = ResearchContext.model_validate(artifact.content)
        collaboration = (
            context.collaboration_mode.value if context.collaboration_mode else "继承默认配置"
        )
        text = (
            f"# 研究进展：{context.objective}\n\n{marker}\n\n"
            f"协作模式：`{collaboration}`\n\n"
            f"{context.progress_markdown.strip()}\n"
        )
        if context.report_refs:
            text += (
                "\n## 阶段报告\n\n"
                + "\n".join(f"- [{ref}]({ref})" for ref in context.report_refs)
                + "\n"
            )
        temporary = mirror.with_name(f".{mirror.name}.v{artifact.version}.tmp")
        try:
            temporary.write_text(text, encoding="utf-8", newline="\n")
            temporary.replace(mirror)
        except OSError:
            return "failed"
        finally:
            temporary.unlink(missing_ok=True)
        return "updated"
