"""Execution-stage approvals and audit records."""

import hashlib
import json
from datetime import datetime
from enum import StrEnum
from typing import Annotated

from pydantic import AwareDatetime, Field, model_validator

from .common import NonEmptyStr, Sha256Hex, StrictContract


def _binding_hash(payload: dict[str, str]) -> str:
    encoded = json.dumps(
        payload,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class ApprovalStage(StrEnum):
    DESIGN = "design"
    PLAN = "plan"
    START = "start"
    SUBMISSION = "submission"
    ACTION = "action"


class ApprovalRecord(StrictContract):
    approval_id: NonEmptyStr
    project_id: NonEmptyStr
    stage: ApprovalStage
    artifact_version: Annotated[int, Field(ge=1)]
    artifact_hash: Sha256Hex
    actor: NonEmptyStr
    approved_at: AwareDatetime
    accepted_defaults: list[NonEmptyStr] = Field(default_factory=list)
    warnings: list[NonEmptyStr] = Field(default_factory=list)

    @property
    def timestamp(self) -> datetime:
        """Typed alias useful to event adapters."""
        return self.approved_at


class SubmissionBinding(StrictContract):
    """Exact immutable inputs covered by one submission approval."""

    task_hash: Sha256Hex
    resources_hash: Sha256Hex
    profile_hash: Sha256Hex
    input_hash: Sha256Hex
    preflight_hash: Sha256Hex
    approval_hash: Sha256Hex
    binding_hash: Sha256Hex

    @model_validator(mode="after")
    def verify_binding_hash(self) -> "SubmissionBinding":
        expected = _binding_hash(
            self.model_dump(mode="json", exclude={"binding_hash"})
        )
        if self.binding_hash != expected:
            raise ValueError("submission binding hash mismatch")
        return self

    @classmethod
    def create(
        cls,
        *,
        task_hash: str,
        resources_hash: str,
        profile_hash: str,
        input_hash: str,
        preflight_hash: str,
        approval_hash: str,
    ) -> "SubmissionBinding":
        payload = {
            "task_hash": task_hash,
            "resources_hash": resources_hash,
            "profile_hash": profile_hash,
            "input_hash": input_hash,
            "preflight_hash": preflight_hash,
            "approval_hash": approval_hash,
        }
        return cls.model_validate({**payload, "binding_hash": _binding_hash(payload)})
