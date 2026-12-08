"""Codex supplies planning artifacts; Python retains the existing schemas and gates."""

import json
from collections.abc import Callable
from typing import Any, cast

from scientific_reasoning.models import PermissionLevel

from ..knowledge.tool_context import ToolDecisionContext
from ..workflow.approval import content_hash
from ..workflow.artifacts import ResearchArtifact, ResearchArtifactStore, ResearchArtifactType
from ..workflow.discussion import (
    DiscussionState,
    ImplementationPlanDraft,
    PlannedArtifact,
    ResearchDesignDraft,
)
from .co_research import HostInvocationEvidence
from .dispatch import _atomic_json
from .host_bridge import CoResearchHostBridge
from .provenance import model_source_from_verified_host


class HostPlanningRequired(RuntimeError):
    code = "CODEX_HOST_ACTION_REQUIRED"

    def __init__(self, packet: dict[str, Any]):
        super().__init__("Codex host must perform the recorded research handoff")
        self.handoff = packet


class CodexArtifactPlanningSteps:
    def __init__(
        self,
        artifacts: ResearchArtifactStore,
        host: CoResearchHostBridge,
        tool_context_provider: Callable[[str], ToolDecisionContext] | None = None,
    ):
        self.artifacts, self.host = artifacts, host
        self._tool_context_provider = tool_context_provider

    def _generate(self, project: str, stage: str, payload: dict[str, Any]) -> PlannedArtifact:
        if self._tool_context_provider is not None:
            payload = {
                **payload,
                "tool_context": self._tool_context_provider(project).model_dump(mode="json"),
            }
        digest = content_hash(payload)
        question = f"Prepare {stage} from confirmed research input {digest}"
        policy = self.host._policy(project)
        choices = [
            (
                model,
                "medium" if "medium" in policy.role_models[model] else policy.role_models[model][0],
            )
            for model in policy.suggested_pair
        ]
        packet = self.host.prepare(
            project,
            question=question,
            trigger="research_plan",
            evidence={"planning_input": digest},
            choices=choices,
        )
        path = self.host._directory(project) / "planning" / f"{digest}-{stage}.json"
        with self.host._lock(project):
            if not path.exists():
                model = ResearchDesignDraft if stage == "design" else ImplementationPlanDraft
                _atomic_json(
                    path,
                    dict(
                        project_id=project,
                        stage=stage,
                        input_hash=digest,
                        discussion_id=packet["discussion_id"],
                        input=payload,
                        schema=model.model_json_schema(),
                        publication=None,
                    ),
                )
            pending = json.loads(path.read_text(encoding="utf-8"))
        if pending["publication"] is None:
            raise HostPlanningRequired(
                {
                    **packet,
                    "planning_input": payload,
                    "expected_planning_schema": pending["schema"],
                    "planning_key": path.stem,
                    "next_action": "perform host calls; synthesize; submit_codex_planning",
                }
            )
        publication = pending["publication"]
        artifact = self.artifacts.read(project, ResearchArtifactType(stage), publication["version"])
        if artifact is None or artifact.content_hash != publication["hash"]:
            raise ValueError("published planning artifact identity changed")
        if not packet["synthesis"] or not packet["synthesis"]["production_verified"]:
            raise ValueError("published planning discussion lost verified synthesis")
        return PlannedArtifact(
            artifact=artifact,
            model_sources=tuple(
                model_source_from_verified_host(
                    HostInvocationEvidence.model_validate(entry["host_evidence"])
                )
                for entry in packet["dispatches"]
                if entry["status"] == "verified"
            ),
            evidence_refs=tuple(cast(list[str], artifact.content["evidence_refs"])),
        )

    def generate_design(
        self, state: DiscussionState, permission_level: PermissionLevel
    ) -> PlannedArtifact:
        return self._generate(
            state.project_id,
            "design",
            dict(
                confirmed_facts=state.model_dump(mode="json")["confirmed_facts"],
                assumptions=list(state.assumptions),
                evidence_requests=list(state.evidence_requests),
            ),
        )

    def generate_plan(
        self, design: ResearchArtifact, *, design_approved: bool, permission_level: PermissionLevel
    ) -> PlannedArtifact:
        if not design_approved:
            raise ValueError("design approval required")
        return self._generate(
            design.project_id, "plan", dict(design_hash=design.content_hash, design=design.content)
        )

    def publish(self, project: str, *, planning_key: str, draft: dict[str, Any]) -> dict[str, Any]:
        import re

        if not re.fullmatch(r"[a-f0-9]{64}-(design|plan)", planning_key):
            raise ValueError("invalid planning key")
        with self.host._lock(project):
            path = self.host._directory(project) / "planning" / f"{planning_key}.json"
            pending = json.loads(path.read_text(encoding="utf-8"))
            packet = json.loads(
                self.host._path(project, pending["discussion_id"]).read_text(encoding="utf-8")
            )
            if not packet["synthesis"] or not packet["synthesis"]["production_verified"]:
                raise ValueError(
                    "verified production co-research required before planning publication"
                )
            if packet["evidence"] != {"planning_input": pending["input_hash"]}:
                raise ValueError("planning parent evidence changed")
            model = ResearchDesignDraft if pending["stage"] == "design" else ImplementationPlanDraft
            normalized = model.model_validate(draft).model_dump(mode="json")
            if pending["publication"] is not None:
                if pending["publication"]["draft_hash"] != content_hash(normalized):
                    raise ValueError("planning publication conflict")
                return cast(dict[str, Any], pending["publication"])
            kind = ResearchArtifactType(pending["stage"])
            if "publication_intent" not in pending:
                pending["publication_intent"] = dict(
                    version=self.artifacts.next_version(project, kind),
                    draft_hash=content_hash(normalized),
                )
                _atomic_json(path, pending)
            intent = pending["publication_intent"]
            if intent["draft_hash"] != content_hash(normalized):
                raise ValueError("planning publication intent conflict")
            artifact = self.artifacts.write(project, kind, intent["version"], normalized)
            publication = dict(
                version=artifact.version,
                hash=artifact.content_hash,
                draft_hash=content_hash(normalized),
                discussion_id=packet["discussion_id"],
            )
            pending["publication"] = publication
            _atomic_json(path, pending)
            return publication
