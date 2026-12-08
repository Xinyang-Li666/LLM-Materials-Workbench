"""Vendor-neutral ports used by the unified research orchestrator."""

from __future__ import annotations

from enum import StrEnum
from typing import Protocol, runtime_checkable

from pydantic import JsonValue

from llm_materials.contracts.common import NonEmptyStr, StrictContract


class StepStatus(StrEnum):
    COMPLETED = "completed"
    WAITING = "waiting"
    FAILED = "failed"


class WorkflowStepRequest(StrictContract):
    project_id: NonEmptyStr
    action_id: NonEmptyStr
    inputs: dict[str, JsonValue]


class WorkflowStepResult(StrictContract):
    status: StepStatus
    output_refs: tuple[NonEmptyStr, ...] = ()
    payload: dict[str, JsonValue] = {}
    error_code: NonEmptyStr | None = None


@runtime_checkable
class PlanningPort(Protocol):
    def assess_discussion(self, request: WorkflowStepRequest) -> WorkflowStepResult: ...
    def generate_design(self, request: WorkflowStepRequest) -> WorkflowStepResult: ...
    def generate_plan(self, request: WorkflowStepRequest) -> WorkflowStepResult: ...


@runtime_checkable
class KnowledgePort(Protocol):
    def search(self, request: WorkflowStepRequest) -> WorkflowStepResult: ...


@runtime_checkable
class ModelingPort(Protocol):
    def build(self, request: WorkflowStepRequest) -> WorkflowStepResult: ...


@runtime_checkable
class PreparationPort(Protocol):
    def prepare(self, request: WorkflowStepRequest) -> WorkflowStepResult: ...


@runtime_checkable
class SubmissionPort(Protocol):
    def submit(self, request: WorkflowStepRequest) -> WorkflowStepResult: ...


@runtime_checkable
class MonitoringPort(Protocol):
    def monitor(self, request: WorkflowStepRequest) -> WorkflowStepResult: ...


@runtime_checkable
class CollectionPort(Protocol):
    def collect(self, request: WorkflowStepRequest) -> WorkflowStepResult: ...


@runtime_checkable
class AnalysisPort(Protocol):
    def analyze(self, request: WorkflowStepRequest) -> WorkflowStepResult: ...


@runtime_checkable
class ReasoningPort(Protocol):
    def reason(self, request: WorkflowStepRequest) -> WorkflowStepResult: ...


@runtime_checkable
class ReportingPort(Protocol):
    def report(self, request: WorkflowStepRequest) -> WorkflowStepResult: ...
