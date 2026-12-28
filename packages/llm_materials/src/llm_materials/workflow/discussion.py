"""Persistent research-alignment discussion contracts."""

from __future__ import annotations

import os
from collections.abc import Callable
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Literal, cast
from uuid import uuid4

from pydantic import BaseModel, Field, JsonValue
from scientific_reasoning.models import PermissionLevel
from scientific_reasoning.routing import (
    ModelRouter,
    RoutingRequest,
    RoutingResult,
    RoutingStatus,
    ScientificTask,
)

from llm_materials.contracts.common import NonEmptyStr, Sha256Hex, StrictContract
from llm_materials.storage.layout import StorageLayout

from .approval import canonical_json
from .artifacts import ResearchArtifact, ResearchArtifactStore, ResearchArtifactType
from .views import ModelSourceSummary

if TYPE_CHECKING:
    from llm_materials.knowledge.tool_context import ToolDecisionContext


class ResearchDimension(StrEnum):
    TARGET = "target"
    SYSTEM = "system"
    PROPERTY = "property"
    METHOD = "method"
    BOUNDARIES = "boundaries"
    RESOURCES = "resources"
    STOP_CONDITIONS = "stop_conditions"


class ClarificationQuestion(StrictContract):
    dimension: ResearchDimension
    question: NonEmptyStr


class DiscussionState(StrictContract):
    project_id: NonEmptyStr
    user_messages: tuple[NonEmptyStr, ...]
    confirmed_facts: dict[ResearchDimension, NonEmptyStr]
    assumptions: tuple[NonEmptyStr, ...]
    open_questions: tuple[NonEmptyStr, ...]
    evidence_requests: tuple[NonEmptyStr, ...]
    asked_dimensions: tuple[ResearchDimension, ...]


class DiscussionAssessment(StrictContract):
    ready_for_design: bool
    missing_dimensions: tuple[ResearchDimension, ...]
    questions: tuple[ClarificationQuestion, ...] = Field(max_length=1)


class UserInputRequired(RuntimeError):
    def __init__(self, message: str, questions: tuple[ClarificationQuestion, ...] = ()) -> None:
        super().__init__(message)
        self.questions = questions


NonEmptyStrings = Annotated[tuple[NonEmptyStr, ...], Field(min_length=1)]


class StatusExplanation(StrictContract):
    summary: NonEmptyStr


class ResearchDesignDraft(StrictContract):
    execution_route: Literal["prepared_package"] | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    objective: NonEmptyStr
    system: NonEmptyStr
    property: NonEmptyStr
    method: NonEmptyStr
    boundaries: NonEmptyStrings
    resources: NonEmptyStrings
    stop_conditions: NonEmptyStrings
    evidence_refs: NonEmptyStrings


class PendingDesignRef(StrictContract):
    artifact_version: int = Field(ge=1, strict=True)
    artifact_hash: Sha256Hex


class DesignReviewSubmission(StrictContract):
    replaces: PendingDesignRef | None = None
    reopen_approved: PendingDesignRef | None = None
    expected_revision: int = Field(ge=1)
    draft: ResearchDesignDraft


class PlannedStructureOperation(StrictContract):
    operation_id: NonEmptyStr
    request_hash: Sha256Hex


class ImplementationPlanDraft(StrictContract):
    steps: NonEmptyStrings
    approval_gates: NonEmptyStrings
    evidence_refs: NonEmptyStrings
    prepared_execution_package_hash: Sha256Hex | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    structure_operations: tuple[PlannedStructureOperation, ...] = ()


class PlannedArtifact(StrictContract):
    artifact: ResearchArtifact
    model_sources: tuple[ModelSourceSummary, ...]
    evidence_refs: NonEmptyStrings


class RoutedPlanningSteps:
    def __init__(
        self,
        router: ModelRouter,
        artifacts: ResearchArtifactStore,
        tool_context_provider: Callable[[str], ToolDecisionContext] | None = None,
    ) -> None:
        self._router = router
        self._artifacts = artifacts
        self._tool_context_provider = tool_context_provider

    def explain_status(
        self,
        project_id: str,
        question: str,
        permission_level: PermissionLevel,
    ) -> StatusExplanation:
        result = self._route(
            ScientificTask.STATUS_EXPLANATION,
            question,
            StatusExplanation,
            (f"artifact://projects/{project_id}/state",),
            permission_level,
        )
        assert result.primary_output is not None
        return StatusExplanation.model_validate_json(result.primary_output)

    def generate_design(
        self,
        state: DiscussionState,
        permission_level: PermissionLevel,
    ) -> PlannedArtifact:
        assessment = assess_discussion(state)
        if not assessment.ready_for_design:
            raise UserInputRequired(
                "research discussion is incomplete",
                assessment.questions,
            )
        prompt = (
            "Develop a research design from the confirmed facts below. Choose and justify "
            "methods that answer the scientific question; identify consequential assumptions "
            "and useful validation. Return JSON matching the requested schema.\n"
            + state.model_dump_json()
        )
        prompt = self._with_tools(state.project_id, prompt)
        routed = self._route(
            ScientificTask.PLANNING,
            prompt,
            ResearchDesignDraft,
            (f"artifact://projects/{state.project_id}/discussion",),
            permission_level,
        )
        assert routed.primary_output is not None
        draft = ResearchDesignDraft.model_validate_json(routed.primary_output)
        artifact = self._artifacts.write_next(
            state.project_id,
            ResearchArtifactType.DESIGN,
            cast("dict[str, JsonValue]", draft.model_dump(mode="json")),
        )
        return PlannedArtifact(
            artifact=artifact,
            model_sources=_model_sources(routed),
            evidence_refs=draft.evidence_refs,
        )

    def generate_plan(
        self,
        design: ResearchArtifact,
        *,
        design_approved: bool,
        permission_level: PermissionLevel,
    ) -> PlannedArtifact:
        if not design_approved:
            raise UserInputRequired("design approval is required before plan generation")
        routed = self._route(
            ScientificTask.PLANNING,
            self._with_tools(
                design.project_id,
                "Turn this approved design into an executable plan. Choose efficient steps and "
                "checks that resolve the main uncertainties within the agreed scope. "
                "Return JSON matching the requested schema.\n" + canonical_json(design.content),
            ),
            ImplementationPlanDraft,
            (f"artifact://design/{design.content_hash}",),
            permission_level,
        )
        assert routed.primary_output is not None
        draft = ImplementationPlanDraft.model_validate_json(routed.primary_output)
        artifact = self._artifacts.write_next(
            design.project_id,
            ResearchArtifactType.PLAN,
            cast("dict[str, JsonValue]", draft.model_dump(mode="json")),
        )
        return PlannedArtifact(
            artifact=artifact,
            model_sources=_model_sources(routed),
            evidence_refs=draft.evidence_refs,
        )

    def _with_tools(self, project_id: str, prompt: str) -> str:
        if self._tool_context_provider is None:
            return prompt
        return (
            prompt
            + "\nTool decision context:\n"
            + self._tool_context_provider(project_id).model_dump_json()
        )

    def _route(
        self,
        task: ScientificTask,
        prompt: str,
        contract: type[BaseModel],
        evidence_refs: tuple[str, ...],
        permission_level: PermissionLevel,
    ) -> RoutingResult:
        result = self._router.run(
            RoutingRequest(
                request_id=str(uuid4()),
                task=task,
                role="planning",
                prompt=prompt,
                contract_ref=f"contract://planning/{contract.__name__}/v1",
                evidence_refs=evidence_refs,
                permission_level=permission_level,
                output_schema=cast("dict[str, JsonValue]", contract.model_json_schema()),
            )
        )
        if result.status is not RoutingStatus.COMPLETED or result.primary_output is None:
            raise UserInputRequired(result.pause_reason or "model routing paused")
        return result


def _model_sources(result: RoutingResult) -> tuple[ModelSourceSummary, ...]:
    return tuple(
        ModelSourceSummary(
            model_id=record.model_id,
            reported_model_id=record.reported_model_id,
            role=record.role,
            route_reason=record.route_reason,
            review_independence=result.review_independence.value,
        )
        for record in result.records
    )


class DiscussionStore:
    def __init__(
        self,
        layout: StorageLayout,
        *,
        replacer: Callable[[Path, Path], None] = os.replace,
    ) -> None:
        self._layout = layout
        self._replace = replacer

    def write(self, state: DiscussionState) -> Path:
        path = self._layout.discussion_file(state.project_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        try:
            temporary.write_text(
                state.model_dump_json(indent=2) + "\n",
                encoding="utf-8",
                newline="\n",
            )
            self._replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
        return path

    def read(self, project_id: str) -> DiscussionState | None:
        path = self._layout.discussion_file(project_id)
        if not path.exists():
            return None
        return DiscussionState.model_validate_json(path.read_text(encoding="utf-8"))


_QUESTIONS = {
    ResearchDimension.TARGET: "本项目希望回答的核心科研问题是什么？",
    ResearchDimension.SYSTEM: "请明确材料体系、结构/组成以及模型来源。",
    ResearchDimension.PROPERTY: "需要计算和分析的首要性质是什么？",
    ResearchDimension.METHOD: "希望采用哪种计算方法与模拟流程？",
    ResearchDimension.BOUNDARIES: "温度、压力、尺寸、势函数适用范围等边界是什么？",
    ResearchDimension.RESOURCES: "可用服务器、调度器、软件环境和预算是什么？",
    ResearchDimension.STOP_CONDITIONS: "何时认为本轮研究完成或应停止并请求判断？",
}


def assess_discussion(state: DiscussionState) -> DiscussionAssessment:
    missing = tuple(
        dimension for dimension in ResearchDimension if dimension not in state.confirmed_facts
    )
    next_dimension = next(
        (item for item in missing if item not in state.asked_dimensions),
        None,
    )
    questions = (
        (
            ClarificationQuestion(
                dimension=next_dimension,
                question=_QUESTIONS[next_dimension],
            ),
        )
        if next_dimension is not None
        else ()
    )
    return DiscussionAssessment(
        ready_for_design=not missing,
        missing_dimensions=missing,
        questions=questions,
    )
