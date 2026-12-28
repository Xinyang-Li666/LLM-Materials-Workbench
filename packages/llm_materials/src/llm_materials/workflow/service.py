"""Persistent high-level workflow operations."""

from filelock import FileLock

from llm_materials.contracts.decision import DecisionRecord
from llm_materials.contracts.execution import ApprovalRecord, ApprovalStage
from llm_materials.storage.event_store import EventStore
from llm_materials.storage.index import StateIndex

from .approval import ApprovalError, ApprovalService, content_hash
from .approval_bundle import ApprovalBundleItem
from .artifacts import ResearchArtifactStore, ResearchArtifactType
from .authorization import ActionAuthorizer
from .events import EventType, WorkflowEvent, make_event
from .states import ProjectState, WorkflowPhase, fold_events


class WorkflowError(RuntimeError):
    """Raised for a missing project or illegal user-visible workflow step."""


APPROVAL_EVENTS = {
    ApprovalStage.DESIGN: EventType.DESIGN_APPROVED,
    ApprovalStage.PLAN: EventType.PLAN_APPROVED,
    ApprovalStage.START: EventType.START_AUTHORIZED,
    ApprovalStage.SUBMISSION: EventType.SUBMISSION_APPROVED,
}


class WorkflowService:
    def __init__(
        self,
        event_store: EventStore,
        *,
        action_authorizers: dict[str, ActionAuthorizer] | None = None,
        artifacts: ResearchArtifactStore | None = None,
    ) -> None:
        self.event_store = event_store
        self.index = StateIndex(event_store.layout)
        self.action_authorizers = action_authorizers or {}
        self.artifacts = artifacts or ResearchArtifactStore(event_store.layout)

    def create_project(self, project_id: str, actor: str) -> ProjectState:
        events = self.event_store.read(project_id)
        if events:
            return fold_events(events)
        event = make_event(project_id, 1, EventType.PROJECT_CREATED, actor, {})
        self.event_store.append(event, expected_revision=0)
        return self._refresh_index(project_id)

    def archive_project(self, project_id: str, actor: str) -> ProjectState:
        """Freeze the project's workflow by appending an archive event."""
        state = self.status(project_id)
        if state.phase is not WorkflowPhase.ARCHIVED:
            event = make_event(
                project_id,
                state.revision + 1,
                EventType.PROJECT_ARCHIVED,
                actor,
                {},
                previous_hash=state.last_event_hash,
            )
            self.event_store.append(event, expected_revision=state.revision)
        return self._refresh_index(project_id)

    def approve_bundle(
        self, project_id: str, items: list[ApprovalBundleItem], actor: str
    ) -> list[ApprovalRecord]:
        """Prevalidate every gate before recording this explicit user confirmation.

        A concurrent writer is detected by event revisions. An interrupted append
        can be resumed with the same bundle: the existing approvals are reused.
        """
        order = list(APPROVAL_EVENTS)
        stages = [item.stage for item in items]
        if not items or len(stages) != len(set(stages)):
            raise ApprovalError("approval bundle requires nonempty unique stages")
        if stages != sorted(stages, key=order.index):
            raise ApprovalError("approval bundle stages must follow dependency order")
        # Unlike legacy single-gate calls, a combined confirmation must refer to
        # artifacts that the user could inspect before confirming the bundle.
        for item in items:
            artifact_type = ResearchArtifactType(
                "plan" if item.stage is ApprovalStage.START else item.stage.value
            )
            artifact = self.artifacts.read(project_id, artifact_type, item.artifact_version)
            if artifact is None or artifact.content_hash != item.artifact_hash:
                raise ApprovalError("bundle approval requires a matching persisted artifact")
        snapshot = self.event_store.read(project_id)
        memory = _PreviewEventStore(self.event_store, snapshot)
        preview = _PreviewWorkflowService(memory, artifacts=self.artifacts)
        records = []
        for item in items:
            if item.stage is ApprovalStage.DESIGN:
                record = preview.approve_design(
                    project_id, item.artifact_hash, actor, artifact_version=item.artifact_version
                )
            elif item.stage is ApprovalStage.PLAN:
                record = preview.approve_plan(
                    project_id, item.artifact_hash, actor, artifact_version=item.artifact_version
                )
            elif item.stage is ApprovalStage.START:
                record = preview.authorize_start(
                    project_id, actor, plan_version=item.artifact_version,
                    plan_hash=item.artifact_hash,
                )
            else:
                existing = preview.current_approval(project_id, ApprovalStage.SUBMISSION)
                if existing is None or existing.artifact_version != item.artifact_version:
                    preview._require_pending_artifact(
                        project_id, ResearchArtifactType.SUBMISSION,
                        item.artifact_version, item.artifact_hash,
                    )
                record = preview.approve_submission(
                    project_id, item.artifact_version, item.artifact_hash, actor
                )
            records.append(record)
        for event in memory.events[len(snapshot):]:
            self.event_store.append(event, expected_revision=event.revision - 1)
        self._refresh_index(project_id)
        return records

    def status(self, project_id: str) -> ProjectState:
        events = self.event_store.read(project_id)
        if not events:
            raise WorkflowError(f"project does not exist: {project_id}")
        return fold_events(events)

    def submit_next_design(self, project_id, actor, expected_revision, draft, *, replaces=None, reopen_approved=None):
        """Open a new review or explicitly supersede one pending design."""
        project = self.event_store.layout.project_dir(project_id)
        if replaces is not None and reopen_approved is not None:
            raise WorkflowError("choose one design revision source")
        digest = content_hash(draft)
        with FileLock(project / ".design-review.lock", timeout=10):
            events = self.event_store.read(project_id)
            if not events:
                raise WorkflowError(f"project does not exist: {project_id}")
            state = fold_events(events)
            kind = ResearchArtifactType.DESIGN
            last = events[-1]
            if (
                state.phase is WorkflowPhase.DESIGN_REVIEW
                and last.revision == expected_revision + 1
                and last.event_type is EventType.DESIGN_DRAFTED
                and last.actor == actor
                and last.payload.get("artifact_hash") == digest
                and last.payload.get("replaces") == replaces
                and last.payload.get("reopen_approved") == reopen_approved
            ):
                version = last.payload["artifact_version"]
                artifact = self.artifacts.read(project_id, kind, version)
                if artifact is None or artifact.content_hash != digest:
                    raise WorkflowError("pending design artifact is unavailable")
            else:
                if state.revision != expected_revision:
                    raise WorkflowError("design review revision changed")
                if replaces is not None:
                    if state.phase is not WorkflowPhase.DESIGN_REVIEW or last.event_type is not EventType.DESIGN_DRAFTED:
                        raise WorkflowError("revision requires a pending design")
                    self._require_pending_artifact(project_id, kind, replaces["artifact_version"],
                                                   replaces["artifact_hash"])
                    if digest == replaces["artifact_hash"]:
                        raise WorkflowError("pending design is unchanged")
                elif reopen_approved is not None:
                    if state.phase is not WorkflowPhase.DESIGN_APPROVED:
                        raise WorkflowError("design is not at the approved design gate")
                    prior = self.current_approval(project_id, ApprovalStage.DESIGN)
                    if not prior or reopen_approved != dict(artifact_version=prior.artifact_version,
                                                           artifact_hash=prior.artifact_hash):
                        raise WorkflowError("approved design changed")
                    old = self.artifacts.read(project_id, kind, prior.artifact_version)
                    if not old or old.content_hash != prior.artifact_hash:
                        raise WorkflowError("approved design unavailable")
                    refs = draft["evidence_refs"]
                    original = old.content["evidence_refs"]
                    if (len(refs) <= len(original) or refs[:len(original)] != original
                            or len(set(refs)) != len(refs)
                            or dict(draft, evidence_refs=original) != old.content):
                        raise WorkflowError("approved design re-review only allows appended evidence")
                elif state.phase is not WorkflowPhase.EXECUTION_COMPLETED:
                    raise WorkflowError("next design requires the expected completed execution revision")
                artifact = self.artifacts.write_next(project_id, kind, draft)
                event = make_event(
                    project_id, state.revision + 1, EventType.DESIGN_DRAFTED, actor,
                    {"artifact_type": kind.value, "artifact_version": artifact.version,
                     "artifact_hash": artifact.content_hash,
                     **({"replaces": replaces} if replaces is not None else {}),
                     **({"reopen_approved": reopen_approved} if reopen_approved is not None else {})},
                    previous_hash=state.last_event_hash,
                )
                self.event_store.append(event, expected_revision=state.revision)
                state = self._refresh_index(project_id)
            return {"phase": state.phase.value, "revision": state.revision,
                    "artifact_version": artifact.version, "artifact_hash": artifact.content_hash}

    def approve_design(
        self,
        project_id: str,
        artifact_hash: str,
        actor: str,
        *,
        artifact_version: int = 1,
    ) -> ApprovalRecord:
        phase = self.status(project_id).phase
        existing = self._find_approval(project_id, ApprovalStage.DESIGN)
        if existing is not None:
            if existing.artifact_version == artifact_version:
                if existing.artifact_hash != artifact_hash:
                    raise ApprovalError(
                        "same version cannot reuse approval with a different hash"
                    )
                return existing
            if artifact_version < existing.artifact_version:
                raise ApprovalError("approval version must increase monotonically")
            if phase is not WorkflowPhase.DESIGN_REVIEW:
                raise ApprovalError("new design approval requires a pending artifact")
        if phase is WorkflowPhase.DESIGN_REVIEW:
            self._require_pending_artifact(
                project_id,
                ResearchArtifactType.DESIGN,
                artifact_version,
                artifact_hash,
            )
        elif phase is not WorkflowPhase.DRAFT:
            self._require_phase(project_id, WorkflowPhase.DESIGN_REVIEW, "design")
        approvals = ApprovalService()
        record = approvals.approve_design(
            project_id, artifact_version, artifact_hash, actor
        )
        self._append_approval(record, EventType.DESIGN_APPROVED)
        return record

    def approve_plan(
        self,
        project_id: str,
        artifact_hash: str,
        actor: str,
        *,
        artifact_version: int = 1,
    ) -> ApprovalRecord:
        design = self._find_approval(project_id, ApprovalStage.DESIGN)
        if design is None:
            raise ApprovalError("design approval is required before plan approval")
        phase = self.status(project_id).phase
        existing = self._find_approval(project_id, ApprovalStage.PLAN)
        if existing is not None:
            if existing.artifact_version == artifact_version:
                if existing.artifact_hash != artifact_hash:
                    raise ApprovalError(
                        "same version cannot reuse approval with a different hash"
                    )
                return existing
            if artifact_version < existing.artifact_version:
                raise ApprovalError("approval version must increase monotonically")
            if phase is not WorkflowPhase.PLAN_REVIEW:
                raise ApprovalError("new plan approval requires a pending artifact")
        if phase is WorkflowPhase.PLAN_REVIEW:
            self._require_pending_artifact(
                project_id,
                ResearchArtifactType.PLAN,
                artifact_version,
                artifact_hash,
            )
        elif phase is not WorkflowPhase.DESIGN_APPROVED:
            self._require_phase(project_id, WorkflowPhase.PLAN_REVIEW, "plan")
        approvals = ApprovalService()
        approvals.approve_design(
            project_id,
            design.artifact_version,
            design.artifact_hash,
            design.actor,
        )
        record = approvals.approve_plan(
            project_id, artifact_version, artifact_hash, actor
        )
        self._append_approval(record, EventType.PLAN_APPROVED)
        return record

    def authorize_start(
        self,
        project_id: str,
        actor: str,
        *,
        plan_version: int | None = None,
        plan_hash: str | None = None,
    ) -> ApprovalRecord:
        design = self._find_approval(project_id, ApprovalStage.DESIGN)
        plan = self._find_approval(project_id, ApprovalStage.PLAN)
        assert design is not None
        assert plan is not None
        if (
            plan_version is not None
            and plan_version != plan.artifact_version
            or plan_hash is not None
            and plan_hash != plan.artifact_hash
        ):
            raise ApprovalError("start authorization does not match the approved plan")
        existing = self._find_approval(project_id, ApprovalStage.START)
        if existing is not None:
            return existing
        self._require_phase(project_id, WorkflowPhase.PLAN_APPROVED, "start")
        approvals = ApprovalService()
        approvals.approve_design(
            project_id, design.artifact_version, design.artifact_hash, design.actor
        )
        approvals.approve_plan(project_id, plan.artifact_version, plan.artifact_hash, plan.actor)
        record = approvals.authorize_start(project_id, actor)
        self._append_approval(record, EventType.START_AUTHORIZED)
        return record

    def approve_submission(
        self,
        project_id: str,
        manifest_version: int,
        manifest_hash: str,
        actor: str,
    ) -> ApprovalRecord:
        existing = self._find_approval(project_id, ApprovalStage.SUBMISSION)
        if existing is not None:
            if existing.artifact_version == manifest_version:
                if existing.artifact_hash != manifest_hash:
                    raise ApprovalError(
                        "same version cannot reuse approval with a different hash"
                    )
                return existing
            if manifest_version < existing.artifact_version:
                raise ApprovalError("approval version must increase monotonically")
        self._require_phase(project_id, WorkflowPhase.SUBMISSION_REVIEW, "submission")
        start = self._find_approval(project_id, ApprovalStage.START)
        assert start is not None
        approvals = ApprovalService()
        design = self._find_approval(project_id, ApprovalStage.DESIGN)
        plan = self._find_approval(project_id, ApprovalStage.PLAN)
        assert design is not None and plan is not None
        approvals.approve_design(
            project_id, design.artifact_version, design.artifact_hash, design.actor
        )
        approvals.approve_plan(
            project_id, plan.artifact_version, plan.artifact_hash, plan.actor
        )
        approvals.authorize_start(project_id, start.actor)
        record = approvals.approve_submission(
            project_id, manifest_version, manifest_hash, actor
        )
        self._append_approval(record, EventType.SUBMISSION_APPROVED)
        return record

    def begin_next_submission_stage(self, project_id: str, actor: str) -> ProjectState:
        """Enter preparation for a later, independently approved submission stage."""
        self._require_phase(
            project_id,
            WorkflowPhase.EXECUTION_COMPLETED,
            "next submission stage",
        )
        state = self.status(project_id)
        event = make_event(
            project_id,
            state.revision + 1,
            EventType.NEXT_STAGE_PREPARATION_STARTED,
            actor,
            {},
            previous_hash=state.last_event_hash,
        )
        self.event_store.append(event, expected_revision=state.revision)
        return self._refresh_index(project_id)

    def authorize_action(self, project_id: str, action: DecisionRecord) -> bool:
        try:
            authorizer = self.action_authorizers[project_id]
        except KeyError as exc:
            raise WorkflowError("project has no loaded autonomy and budget contract") from exc
        return authorizer.authorize(
            project_id,
            action,
            expected_budget_revision=authorizer.budget.revision,
        )

    def _require_phase(
        self, project_id: str, required: WorkflowPhase, requested_stage: str
    ) -> None:
        state = self.status(project_id)
        if state.phase is not required:
            raise WorkflowError(
                f"{requested_stage} requires phase {required.value}; "
                f"current phase is {state.phase.value}"
            )

    def _find_approval(
        self, project_id: str, stage: ApprovalStage
    ) -> ApprovalRecord | None:
        record = self._approval_lineage(project_id).get(stage)
        if (record is not None and stage is ApprovalStage.SUBMISSION
                and record.actor.startswith("research-authorization:")):
            kind = ResearchArtifactType.RESEARCH_AUTHORIZATION_DECISION
            version = self.artifacts.next_version(project_id, kind) - 1
            decision = self.artifacts.read(project_id, kind, version) if version else None
            active_actor = (
                f"research-authorization:{decision.content.get('scope_hash')}"
                if decision is not None else None
            )
            if (decision is None or decision.content.get("status") != "approved"
                    or record.actor != active_actor):
                return None
        return record

    def current_approval(
        self, project_id: str, stage: ApprovalStage
    ) -> ApprovalRecord | None:
        return self._find_approval(project_id, stage)

    def _approval_lineage(
        self, project_id: str
    ) -> dict[ApprovalStage, ApprovalRecord]:
        lineage: dict[ApprovalStage, ApprovalRecord] = {}
        event_stages = {event_type: stage for stage, event_type in APPROVAL_EVENTS.items()}
        for event in self.event_store.read(project_id):
            if event.event_type is EventType.SUBMISSION_AUTHORIZATION_REVOKED:
                lineage.pop(ApprovalStage.SUBMISSION, None)
                continue
            stage = event_stages.get(event.event_type)
            if stage is None:
                continue
            value = event.payload.get("approval")
            if not isinstance(value, dict):
                raise WorkflowError("approval event has an invalid payload")
            record = ApprovalRecord.model_validate(value)
            lineage[stage] = record
            if stage is ApprovalStage.DESIGN:
                for downstream in (
                    ApprovalStage.PLAN,
                    ApprovalStage.START,
                    ApprovalStage.SUBMISSION,
                ):
                    lineage.pop(downstream, None)
            elif stage is ApprovalStage.PLAN:
                lineage.pop(ApprovalStage.START, None)
                lineage.pop(ApprovalStage.SUBMISSION, None)
            elif stage is ApprovalStage.START:
                lineage.pop(ApprovalStage.SUBMISSION, None)
        return lineage

    def _require_pending_artifact(
        self,
        project_id: str,
        artifact_type: ResearchArtifactType,
        version: int,
        digest: str,
    ) -> None:
        events = self.event_store.read(project_id)
        event = events[-1]
        pending = event.payload.get("pending_approval")
        binding = pending if isinstance(pending, dict) else event.payload
        if (
            binding.get("artifact_type") != artifact_type.value
            or binding.get("artifact_version") != version
            or binding.get("artifact_hash") != digest
        ):
            raise ApprovalError("approval does not match the pending artifact")
        persisted = self.artifacts.read(project_id, artifact_type, version)
        if persisted is None:
            raise ApprovalError("pending artifact is not persisted")
        if persisted.content_hash != digest:
            raise ApprovalError("approval does not match the persisted artifact")

    def _append_approval(self, approval: ApprovalRecord, event_type: EventType) -> WorkflowEvent:
        events = self.event_store.read(approval.project_id)
        current = events[-1]
        # Compare with the tip used for the append CAS, even if the review changed
        # after approve_design first validated the artifact.
        if event_type is EventType.DESIGN_APPROVED and current.event_type is EventType.DESIGN_DRAFTED:
            self._require_pending_artifact(approval.project_id, ResearchArtifactType.DESIGN,
                                           approval.artifact_version, approval.artifact_hash)
        event = make_event(
            approval.project_id,
            current.revision + 1,
            event_type,
            approval.actor,
            {"approval": approval.model_dump(mode="json")},
            previous_hash=current.event_hash,
        )
        self.event_store.append(event, expected_revision=current.revision)
        self._refresh_index(approval.project_id)
        return event

    def _refresh_index(self, project_id: str) -> ProjectState:
        return self.index.rebuild(project_id, self.event_store.read(project_id))


class _PreviewEventStore(EventStore):
    def __init__(self, source: EventStore, events: list[WorkflowEvent]) -> None:
        super().__init__(source.layout)
        self.events = list(events)

    def read(self, project_id: str, after_revision: int = 0) -> list[WorkflowEvent]:
        return [event for event in self.events if event.revision > after_revision]

    def append(self, event: WorkflowEvent, expected_revision: int) -> int:
        if len(self.events) != expected_revision:
            raise ApprovalError("approval preview revision changed")
        self.events.append(event)
        return event.revision


class _PreviewWorkflowService(WorkflowService):
    def _refresh_index(self, project_id: str) -> ProjectState:
        return self.status(project_id)
