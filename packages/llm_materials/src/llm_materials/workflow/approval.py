"""Hash-bound staged approval service."""

import hashlib
import json
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from uuid import uuid4

from pydantic import BaseModel

from llm_materials.contracts.execution import ApprovalRecord, ApprovalStage


class ApprovalError(RuntimeError):
    """Raised when an approval attempts to bypass or rewrite a gate."""


def _json_value(value: object) -> object:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    return value


def _without_fields(value: object, ignored_fields: frozenset[str]) -> object:
    value = _json_value(value)
    if isinstance(value, Mapping):
        return {
            str(key): _without_fields(item, ignored_fields)
            for key, item in value.items()
            if str(key) not in ignored_fields
        }
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_without_fields(item, ignored_fields) for item in value]
    return value


def canonical_json(value: object, *, ignored_fields: set[str] | None = None) -> str:
    """Return deterministic JSON, optionally excluding configured descriptive fields."""
    normalized = _without_fields(value, frozenset(ignored_fields or set()))
    return json.dumps(
        normalized,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def content_hash(value: object, *, ignored_fields: set[str] | None = None) -> str:
    """Return a SHA256 digest over canonical JSON."""
    payload = canonical_json(value, ignored_fields=ignored_fields).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


class ApprovalService:
    """In-memory approval policy; persistence is supplied by the workflow event store."""

    def __init__(self) -> None:
        self._records: dict[str, dict[ApprovalStage, ApprovalRecord]] = {}
        self._action_records: dict[tuple[str, str], ApprovalRecord] = {}

    def get(self, project_id: str, stage: ApprovalStage) -> ApprovalRecord | None:
        return self._records.get(project_id, {}).get(stage)

    def approve_design(
        self,
        project_id: str,
        artifact_version: int,
        artifact_hash: str,
        actor: str,
        *,
        accepted_defaults: list[str] | None = None,
        warnings: list[str] | None = None,
    ) -> ApprovalRecord:
        previous = self.get(project_id, ApprovalStage.DESIGN)
        record = self._approve(
            project_id,
            ApprovalStage.DESIGN,
            artifact_version,
            artifact_hash,
            actor,
            accepted_defaults=accepted_defaults,
            warnings=warnings,
        )
        project = self._records[project_id]
        if previous is not None and record is not previous:
            for stage in (
                ApprovalStage.PLAN,
                ApprovalStage.START,
                ApprovalStage.SUBMISSION,
            ):
                project.pop(stage, None)
        return record

    def approve_plan(
        self,
        project_id: str,
        artifact_version: int,
        artifact_hash: str,
        actor: str,
        *,
        accepted_defaults: list[str] | None = None,
        warnings: list[str] | None = None,
    ) -> ApprovalRecord:
        if self.get(project_id, ApprovalStage.DESIGN) is None:
            raise ApprovalError("design approval is required before plan approval")
        previous = self.get(project_id, ApprovalStage.PLAN)
        record = self._approve(
            project_id,
            ApprovalStage.PLAN,
            artifact_version,
            artifact_hash,
            actor,
            accepted_defaults=accepted_defaults,
            warnings=warnings,
        )
        project = self._records[project_id]
        if previous is not None and record is not previous:
            project.pop(ApprovalStage.START, None)
            project.pop(ApprovalStage.SUBMISSION, None)
        return record

    def authorize_start(self, project_id: str, actor: str) -> ApprovalRecord:
        plan = self.get(project_id, ApprovalStage.PLAN)
        if plan is None:
            raise ApprovalError("plan approval is required before start authorization")
        return self._approve(
            project_id,
            ApprovalStage.START,
            plan.artifact_version,
            plan.artifact_hash,
            actor,
        )

    def is_started(self, project_id: str) -> bool:
        return self.get(project_id, ApprovalStage.START) is not None

    def approve_submission(
        self,
        project_id: str,
        manifest_version: int,
        manifest_hash: str,
        actor: str,
    ) -> ApprovalRecord:
        if self.get(project_id, ApprovalStage.START) is None:
            raise ApprovalError("start authorization is required before submission approval")
        return self._approve(
            project_id,
            ApprovalStage.SUBMISSION,
            manifest_version,
            manifest_hash,
            actor,
        )

    def is_submission_approved(
        self,
        project_id: str,
        manifest_version: int,
        manifest_hash: str,
    ) -> bool:
        approval = self.get(project_id, ApprovalStage.SUBMISSION)
        return bool(
            approval is not None
            and approval.artifact_version == manifest_version
            and approval.artifact_hash == manifest_hash
        )

    def approve_action(
        self,
        project_id: str,
        artifact_hash: str,
        actor: str,
        *,
        artifact_version: int,
    ) -> ApprovalRecord:
        key = (project_id, artifact_hash)
        existing = self._action_records.get(key)
        if existing is not None:
            return existing
        record = ApprovalRecord(
            approval_id=str(uuid4()),
            project_id=project_id,
            stage=ApprovalStage.ACTION,
            artifact_version=artifact_version,
            artifact_hash=artifact_hash,
            actor=actor,
            approved_at=datetime.now(UTC),
        )
        self._action_records[key] = record
        return record

    def get_action(self, project_id: str, artifact_hash: str) -> ApprovalRecord | None:
        return self._action_records.get((project_id, artifact_hash))

    def _approve(
        self,
        project_id: str,
        stage: ApprovalStage,
        artifact_version: int,
        artifact_hash: str,
        actor: str,
        *,
        accepted_defaults: list[str] | None = None,
        warnings: list[str] | None = None,
    ) -> ApprovalRecord:
        project = self._records.setdefault(project_id, {})
        existing = project.get(stage)
        if existing is not None:
            if existing.artifact_version == artifact_version:
                if existing.artifact_hash != artifact_hash:
                    raise ApprovalError("same version cannot reuse approval with a different hash")
                return existing
            if artifact_version < existing.artifact_version:
                raise ApprovalError("approval version must increase monotonically")

        record = ApprovalRecord(
            approval_id=str(uuid4()),
            project_id=project_id,
            stage=stage,
            artifact_version=artifact_version,
            artifact_hash=artifact_hash,
            actor=actor,
            approved_at=datetime.now(UTC),
            accepted_defaults=accepted_defaults or [],
            warnings=warnings or [],
        )
        project[stage] = record
        return record
