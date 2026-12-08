"""Hash-bound approval for any model or reasoning-effort deviation."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from typing import Literal

from pydantic import AwareDatetime, JsonValue, model_validator

from ..contracts.common import NonEmptyStr, Sha256Hex, StrictContract
from ..workflow.artifacts import ResearchArtifact, ResearchArtifactStore, ResearchArtifactType
from .codex_policy import ResolvedModelRoute


class ModelOverrideProposal(StrictContract):
    project_id: NonEmptyStr
    task_id: NonEmptyStr
    phase: NonEmptyStr
    config_hash: Sha256Hex
    original_route: ResolvedModelRoute
    proposed_route: ResolvedModelRoute
    reason: NonEmptyStr
    impact: NonEmptyStr
    scope: Literal["task", "phase"]
    expires_at: AwareDatetime
    proposal_hash: Sha256Hex

    @model_validator(mode="after")
    def verify_hash(self) -> ModelOverrideProposal:
        if self.proposal_hash != _proposal_hash(self):
            raise ValueError("proposal hash mismatch")
        if not self.proposed_route.approval_required:
            raise ValueError("policy route does not require an override")
        return self

    @classmethod
    def create(
        cls,
        *,
        project_id: str,
        task_id: str,
        phase: str,
        config_hash: str,
        original_route: ResolvedModelRoute,
        proposed_route: ResolvedModelRoute,
        reason: str,
        impact: str,
        scope: Literal["task", "phase"],
        expires_at: datetime,
    ) -> ModelOverrideProposal:
        values = {
            "project_id": project_id,
            "task_id": task_id,
            "phase": phase,
            "config_hash": config_hash,
            "original_route": original_route,
            "proposed_route": proposed_route,
            "reason": reason,
            "impact": impact,
            "scope": scope,
            "expires_at": expires_at,
        }
        draft = cls.model_construct(
            project_id=project_id,
            task_id=task_id,
            phase=phase,
            config_hash=config_hash,
            original_route=original_route,
            proposed_route=proposed_route,
            reason=reason,
            impact=impact,
            scope=scope,
            expires_at=expires_at,
            proposal_hash="0" * 64,
        )
        return cls.model_validate({**values, "proposal_hash": _proposal_hash(draft)})


class ModelOverrideApproval(StrictContract):
    proposal_hash: Sha256Hex
    project_id: NonEmptyStr
    task_id: NonEmptyStr
    config_hash: Sha256Hex
    actor: NonEmptyStr
    approved_at: AwareDatetime


class OverrideApprovalError(RuntimeError):
    pass


def authorize_override(
    proposal: ModelOverrideProposal,
    approval: ModelOverrideApproval | None,
    *,
    config_hash: str,
    task_id: str,
    now: datetime | None = None,
) -> ResolvedModelRoute:
    current = now or datetime.now(UTC)
    if approval is None:
        raise OverrideApprovalError("MODEL_OVERRIDE_APPROVAL_REQUIRED")
    if current > proposal.expires_at:
        raise OverrideApprovalError("MODEL_OVERRIDE_APPROVAL_EXPIRED")
    expected = (
        proposal.proposal_hash,
        proposal.project_id,
        task_id,
        config_hash,
    )
    actual = (
        approval.proposal_hash,
        approval.project_id,
        approval.task_id,
        approval.config_hash,
    )
    if actual != expected or proposal.task_id != task_id or proposal.config_hash != config_hash:
        raise OverrideApprovalError("MODEL_OVERRIDE_APPROVAL_MISMATCH")
    return proposal.proposed_route.model_copy(
        update={"approved_by_policy": False, "approval_required": False}
    )


class ModelOverrideStore:
    def __init__(self, artifacts: ResearchArtifactStore) -> None:
        self._artifacts = artifacts

    def persist(
        self,
        proposal: ModelOverrideProposal,
        approval: ModelOverrideApproval,
    ) -> ResearchArtifact:
        artifact_type = ResearchArtifactType.MODEL_ROUTE_OVERRIDE
        version = self._artifacts.next_version(proposal.project_id, artifact_type)
        content: dict[str, JsonValue] = {
            "proposal": proposal.model_dump(mode="json"),
            "approval": approval.model_dump(mode="json"),
        }
        previous = self._find(proposal.project_id, proposal.proposal_hash)
        if previous is not None:
            if previous.content != content:
                raise OverrideApprovalError("MODEL_OVERRIDE_ARTIFACT_CONFLICT")
            return previous
        return self._artifacts.write(proposal.project_id, artifact_type, version, content)

    def _find(self, project_id: str, proposal_hash: str) -> ResearchArtifact | None:
        artifact_type = ResearchArtifactType.MODEL_ROUTE_OVERRIDE
        version = 1
        while artifact := self._artifacts.read(project_id, artifact_type, version):
            proposal = artifact.content.get("proposal")
            if isinstance(proposal, dict) and proposal.get("proposal_hash") == proposal_hash:
                return artifact
            version += 1
        return None


def _proposal_hash(proposal: ModelOverrideProposal) -> str:
    payload = proposal.model_dump(mode="json", exclude={"proposal_hash"})
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()
