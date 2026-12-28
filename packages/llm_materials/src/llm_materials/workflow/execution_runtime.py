"""Connect a frozen approved batch to the existing worker and scheduling policies."""

from __future__ import annotations

import copy
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from filelock import FileLock

from llm_materials.contracts.execution import ApprovalStage
from llm_materials.execution.array_backend import DPDispatcherArrayBackend, FixedArrayController
from llm_materials.execution.collection import (
    ExecutionArtifactManifest,
    ResultCollector,
    collection_request_for_task,
)
from llm_materials.execution.dispatcher import execution_input_hash
from llm_materials.execution.dpdispatcher_backend import DPDispatcherExecutionBackend
from llm_materials.execution.environment_cache import declared_md_environment_key
from llm_materials.execution.models import NormalizedExecutionState
from llm_materials.execution.strategy import ExecutionStrategyRequest, resolve_execution_strategy
from llm_materials.execution.window import SlidingWindowController
from llm_materials.execution.worker import ExecutionBackend, ExecutionWorker
from llm_materials.validation.preflight import PreflightDiagnosticRule

from . import additional_batches
from .approval import ApprovalError
from .artifacts import ResearchArtifactType
from .events import EventType, make_event
from .research_authorization import ResearchAuthorizationService
from .service import WorkflowService
from .states import WorkflowPhase


class ApprovedExecutionRuntime:
    def __init__(self, workflow: WorkflowService, scopes: ResearchAuthorizationService) -> None:
        self.workflow, self.scopes = workflow, scopes

    def run_cycle(
        self,
        project_id: str,
        *,
        collect_outputs: bool = False,
        reviewed_diagnostic_rules: tuple[PreflightDiagnosticRule, ...] | None = None,
    ) -> dict[str, Any] | None:
        if reviewed_diagnostic_rules is not None and not collect_outputs:
            raise ValueError("diagnostic review requires collect_outputs=True")
        directory = self.workflow.event_store.layout.project_dir(project_id)
        with FileLock(directory / ".execution-runtime.lock", timeout=10):
            approval = self.workflow._approval_lineage(project_id).get(ApprovalStage.SUBMISSION)
            children = (
                additional_batches.members(self.workflow, project_id, approval) if approval else []
            )
            if children and self.workflow.status(project_id).phase in {
                WorkflowPhase.EXECUTING,
                WorkflowPhase.EXECUTION_COMPLETED,
            }:
                return self._batch_group(
                    project_id, approval, children, collect_outputs, reviewed_diagnostic_rules
                )
            return self._run_cycle(
                project_id,
                collect_outputs=collect_outputs,
                reviewed_diagnostic_rules=reviewed_diagnostic_rules,
                project_limit=additional_batches.project_limit(self.workflow, project_id)
                if approval
                else None,
            )

    def _batch_group(self, project, approval, children, collect, rules):
        parent = self.workflow.artifacts.read(
            project, ResearchArtifactType.SUBMISSION, approval.artifact_version
        )
        if parent is None or parent.content_hash != approval.artifact_hash:
            raise ApprovalError("active batch parent changed")
        states = additional_batches.decisions(self.workflow, project)
        decision = additional_batches.slot_limit_decision(self.workflow, project)
        limit = (decision.content["max_unfinished"] if decision is not None
                 else children[0].content["additional_batch"]["project_max_unfinished"])
        context = self.scopes.execution_context(project)
        manifests = [parent, *children]
        # An incomplete ledger cannot prove free capacity, even when an individual
        # child is present and approved. Continue reconciling the known members.
        try:
            ledger_complete = all(
                context.ledger.get_attempt(ref["attempt_id"]).task_id == ref["task_id"]
                for manifest in manifests
                for ref in manifest.content["attempts"]
            )
        except KeyError:
            ledger_complete = False
        results = []
        pending = not ledger_complete
        from .gk_fill import grant
        fill = grant(self.workflow,project)
        filling = fill and fill["scope"]["manifest"] == parent.content_hash
        suspended = False
        if filling:
            expected = [x["manifest_hash"] for x in fill["children"]]
            suspended = (expected != [m.content_hash for m in children] or
                         any(states.get(key,{}).get("state")!="approved" for key in expected))
            if ledger_complete:
                suspended |= any(context.ledger.get_attempt(ref["attempt_id"]).normalized_state.value
                                 in {"SUBMISSION_UNCERTAIN","NEEDS_ATTENTION","FAILED","TERMINATED"}
                                 for m in manifests for ref in m.content["attempts"])
            limit = min(limit,15)
        from .autonomous import approvals
        delegated=approvals(self.workflow,project)
        auto=any(m.content_hash in delegated for m in children)
        if auto:
            suspended |= any(states.get(m.content_hash,{}).get("state")!="approved" for m in children)
        for manifest in manifests:
            decision = (
                "approved"
                if manifest == parent
                else states.get(manifest.content_hash, {}).get("state", "pending")
            )
            row = {
                "manifest_version": manifest.version,
                "manifest_hash": manifest.content_hash,
                "approval_state": decision,
            }
            try:
                result = self._run_cycle(
                    project,
                    collect_outputs=collect,
                    reviewed_diagnostic_rules=rules,
                    group_manifest=manifest,
                    permit_refill=ledger_complete and decision == "approved" and not suspended
                    and not (filling and manifest == parent and "completed_parent" in fill["scope"]),
                    project_limit=limit,
                )
                if result is None:
                    raise ApprovalError("batch no longer available for reconciliation")
                status = result["execution_status"]
                if auto and status["needs_attention_count"]:
                    suspended = True
                if filling and (status["needs_attention_count"] or status["scheduler_failure_count"]
                                or status["refill_paused"] or status["unsubmitted_count"]):
                    suspended = True
                row["execution_status"] = status
                row["environment_finalization"] = result["environment_finalization"]
                pending |= bool(
                    status["active_count"]
                    or decision == "pending"
                    or (status["unsubmitted_count"] and decision == "approved")
                )
            except (ValueError, RuntimeError, OSError, KeyError) as exc:
                if filling or auto:
                    suspended = True
                row["error"] = str(exc)
                pending = True
            results.append(row)
        receipts = additional_batches.recovery_rows(self.workflow, project, approval, children)
        for row, summary in zip(results, receipts, strict=True):
            row["collection_receipts"] = summary["collection_receipts"]
        occupied = context.ledger.occupied_slots(project)
        if (
            not pending
            and not occupied
            and self.workflow.status(project).phase is WorkflowPhase.EXECUTING
        ):
            self._event(project, EventType.EXECUTION_COMPLETED)
        return {
            "phase": self.workflow.status(project).phase.value,
            "batches": results,
            **({"fill_pending": pending or bool(occupied)} if filling else {}),
            "occupied_slots": occupied if ledger_complete else None,
            **({} if ledger_complete else {"pause_code": "PROJECT_EXECUTION_LEDGER_INCOMPLETE"}),
            "project_max_unfinished": limit,
            "paused": not ledger_complete or bool(filling and suspended and not occupied)
            or any(
                "error" in row
                or row["approval_state"] == "pending"
                or row.get("execution_status", {}).get("refill_paused")
                for row in results
            ),
        }

    def _run_cycle(
        self,
        project_id: str,
        *,
        collect_outputs: bool,
        group_manifest=None,
        permit_refill: bool = True,
        project_limit: int | None = None,
        reviewed_diagnostic_rules: tuple[PreflightDiagnosticRule, ...] | None = None,
    ) -> dict[str, Any] | None:
        state = self.workflow.status(project_id)
        allowed = {WorkflowPhase.READY_TO_SUBMIT, WorkflowPhase.EXECUTING}
        if collect_outputs or group_manifest is not None:
            allowed.add(WorkflowPhase.EXECUTION_COMPLETED)
        if state.phase not in allowed:
            return None
        approval = (
            self.workflow._approval_lineage(project_id).get(ApprovalStage.SUBMISSION)
            if collect_outputs
            else self.workflow.current_approval(project_id, ApprovalStage.SUBMISSION)
        )
        if approval is None:
            raise ApprovalError("exact submission approval is absent or revoked")
        artifact = self.workflow.artifacts.read(
            project_id, ResearchArtifactType.SUBMISSION, approval.artifact_version
        )
        if artifact is None or artifact.content_hash != approval.artifact_hash:
            raise ApprovalError("approved submission manifest is unavailable")
        if group_manifest is not None:
            artifact = group_manifest
        raw_strategy = artifact.content.get("execution_strategy")
        if raw_strategy is None:
            return None  # Legacy adapters keep their existing entry points.
        context = self.scopes.execution_context(project_id)
        strategy = resolve_execution_strategy(
            context.adapter.profile, ExecutionStrategyRequest.model_validate(raw_strategy)
        )
        raw_attempts, raw_tasks = artifact.content.get("attempts"), artifact.content.get("tasks")
        if (
            not isinstance(raw_attempts, list)
            or not raw_attempts
            or not isinstance(raw_tasks, list)
        ):
            raise ApprovalError("batch manifest requires its actual tasks and prepared attempts")
        attempts = []
        for item in raw_attempts:
            if not isinstance(item, dict):
                raise ApprovalError("invalid prepared attempt reference")
            attempt_id = item.get("attempt_id")
            if not isinstance(attempt_id, str):
                raise ApprovalError("invalid prepared attempt reference")
            attempt = context.ledger.get_attempt(attempt_id)
            if attempt.task_id != item.get("task_id"):
                raise ApprovalError("prepared attempt belongs to another task")
            attempts.append(attempt)
        identifiers = [item.attempt_id for item in attempts]
        task_hashes = {
            item["task_id"]: item.get("execution_input_hash") or item["input_hash"]
            for item in raw_tasks
            if isinstance(item, dict) and isinstance(item.get("task_id"), str)
        }
        if (
            len(set(identifiers)) != len(identifiers)
            or len(task_hashes) != len(raw_tasks)
            or set(task_hashes) != {item.task_id for item in attempts}
        ):
            raise ApprovalError("fixed batch tasks and attempts are inconsistent")
        for attempt in attempts:
            task = context.ledger.get_task(attempt.task_id)
            prepared = context.adapter.prepared(attempt.attempt_id)
            if (
                task.input_hash != task_hashes[task.task_id]
                or prepared.binding.input_hash != task.input_hash
                or prepared.binding.profile_hash != context.adapter.profile.config_hash
                or attempt.retry_index != 0
            ):
                raise ApprovalError("batch input, profile or attempt identity changed")

        def require_approval(_contract: dict[str, Any] | None = None) -> None:
            current = self.workflow.current_approval(project_id, ApprovalStage.SUBMISSION)
            if current is None or current.approval_id != approval.approval_id:
                raise ApprovalError("batch approval changed before submission")
            if _contract is not None and (
                _contract.get("max_running") != strategy.max_running
                or set(_contract["members"]) != set(identifiers)
            ):
                raise ApprovalError("array strategy differs from the approved manifest")

        directory = self.workflow.event_store.layout.project_dir(project_id)
        backend: ExecutionBackend
        controller: SlidingWindowController
        if strategy.mode == "scheduler_array":
            assert strategy.max_running is not None
            backend = DPDispatcherArrayBackend(
                context.adapter,
                tuple(attempts),
                max_running=strategy.max_running,
                ledger=context.ledger,
                strategy_authorizer=require_approval,
            )
        else:
            import os

            if (
                os.name == "nt"
                and context.adapter.profile.batch_type.value == "Shell"
                and artifact.content.get("design_bindings")
            ):
                from llm_materials.execution.windows_local import WindowsLocalExecutionBackend

                backend = WindowsLocalExecutionBackend(context.adapter)
            else:
                backend = DPDispatcherExecutionBackend(context.adapter)
        collected_ids: set[str] = set()
        archives: dict[str, ExecutionArtifactManifest] = {}
        environment_finalization: list[dict[str, str]] = []
        collection_kind = ResearchArtifactType.EXECUTION_COLLECTION
        for version in range(1, self.workflow.artifacts.next_version(project_id, collection_kind)):
            receipt = self.workflow.artifacts.read(project_id, collection_kind, version)
            if (
                receipt is not None
                and receipt.content.get("submission_hash") == artifact.content_hash
            ):
                archived = ExecutionArtifactManifest.model_validate(receipt.content["archive"])
                root = Path(archived.server_root)
                if not (root / "archive-completed.json").is_file() or any(
                    not (root / item.relative_path).is_file()
                    or ResultCollector._file_hash(root / item.relative_path) != item.sha256
                    for item in archived.artifacts
                ):
                    raise ApprovalError("collected outputs are missing; inspect affected archive")
                archives[archived.attempt_id] = archived
                if not receipt.content.get("diagnostics_only", False):
                    collected_ids.add(archived.attempt_id)
        if collect_outputs:
            for attempt in attempts:
                if attempt.attempt_id in archives or attempt.normalized_state not in {
                    NormalizedExecutionState.FINISHED,
                    NormalizedExecutionState.FAILED,
                    NormalizedExecutionState.TERMINATED,
                }:
                    continue
                task = context.ledger.get_task(attempt.task_id)
                diagnostics_only = attempt.normalized_state is not NormalizedExecutionState.FINISHED
                if isinstance(backend, DPDispatcherArrayBackend):
                    if diagnostics_only:
                        backend.download_outputs(attempt.attempt_id, diagnostics_only=True)
                    else:
                        backend.download_outputs(attempt.attempt_id)
                elif backend.__class__.__name__ != "WindowsLocalExecutionBackend":
                    prepared = context.adapter.prepared(attempt.attempt_id)
                    subset = copy.copy(prepared.submission)
                    subset.belonging_tasks = [prepared.task]
                    subset.backward_common_files = []
                    if diagnostics_only:
                        prepared.machine.context.download(
                            subset, check_exists=True, mark_failure=False
                        )
                    else:
                        prepared.machine.context.download(subset)
                request = collection_request_for_task(
                    task,
                    attempt_id=attempt.attempt_id,
                    scratch_base=context.adapter.workspace_root,
                    persistent_root=directory / "outputs",
                    diagnostic_files=[
                        item for item in task.backward_files if item not in task.expected_outputs
                    ],
                )
                if artifact.content.get("design_bindings") and not diagnostics_only:
                    from llm_materials.design.execution import validated_design_response

                    _, output_names = validated_design_response(request.scratch_root)
                    request = request.model_copy(
                        update={"expected_files": output_names, "diagnostic_files": []}
                    )
                archived = ResultCollector().archive_server(
                    request, diagnostics_only=diagnostics_only
                )
                self.workflow.artifacts.write_next(
                    project_id,
                    collection_kind,
                    {
                        "submission_hash": artifact.content_hash,
                        "archive": archived.model_dump(mode="json"),
                        "diagnostics_only": diagnostics_only,
                        "scheduler_state": attempt.normalized_state.value,
                        "missing_files": sorted(
                            set(task.backward_files)
                            - {item.relative_path for item in archived.artifacts}
                        ),
                    },
                )
                archives[attempt.attempt_id] = archived
                if not diagnostics_only:
                    collected_ids.add(attempt.attempt_id)
            for attempt in attempts:
                archived = archives.get(attempt.attempt_id)
                if (
                    archived is not None
                    and artifact.content.get("campaign_kind") == "md_environment_preflight"
                ):
                    from llm_materials.validation.preflight import PreflightPackage

                    from .environment_preflight import finalize_md_environment_preflight

                    preflight_state = artifact.content.get("environment_preflight")
                    if not isinstance(preflight_state, dict):
                        raise ApprovalError("environment preflight package is missing")
                    preflight_package = PreflightPackage.model_validate(
                        preflight_state.get("package")
                    )
                    required = {
                        "log.lammps",
                        "preflight.dump",
                        "stdout.log",
                        "stderr.log",
                        "runtime-observation.json",
                    }
                    if not required.issubset({item.relative_path for item in archived.artifacts}):
                        environment_finalization.append(
                            {
                                "attempt_id": attempt.attempt_id,
                                "status": "evidence_incomplete",
                            }
                        )
                        continue
                    source = self.workflow.artifacts.read_environment_check_for_declared_source(
                        declared_md_environment_key(
                            context.adapter.profile, preflight_package.resources
                        )
                    )
                    if (
                        reviewed_diagnostic_rules is None
                        and source is not None
                        and any(
                            ref.startswith(f"artifact://{attempt.attempt_id}/")
                            for ref in source[1].evidence_refs
                        )
                    ):
                        environment_finalization.append(
                            {
                                "attempt_id": attempt.attempt_id,
                                "status": source[1].status,
                            }
                        )
                        continue
                    _, receipt = finalize_md_environment_preflight(
                        package=preflight_package,
                        attempt_id=attempt.attempt_id,
                        collected_manifest=archived,
                        artifacts=self.workflow.artifacts,
                        project_id=project_id,
                        execution_profile=context.adapter.profile,
                        scheduler_succeeded=(
                            attempt.normalized_state is NormalizedExecutionState.FINISHED
                        ),
                        reviewed_diagnostic_rules=reviewed_diagnostic_rules or (),
                    )
                    environment_finalization.append(
                        {
                            "attempt_id": attempt.attempt_id,
                            "status": receipt.status,
                        }
                    )
        worker = ExecutionWorker(f"batch-{artifact.content_hash[:16]}", context.ledger, backend)
        options = {
            "lock_path": directory / "execution-cycle.lock",
            "status_path": directory / "execution-status.json",
        }
        if group_manifest is not None:
            options["status_path"] = directory / f"execution-status-{artifact.version}.json"

        def verify_bytes(attempt):
            task = context.ledger.get_task(attempt.task_id)
            actual = execution_input_hash(
                context.adapter.workspace_root / task.work_path, task.forward_files
            )
            if actual != task.input_hash:
                raise ApprovalError(f"staged input differs from the approved batch: {task.task_id}")

        trial_block = None
        try:
            trial_check = self.scopes.trial_submission_check(project_id, approval, artifact, context)
        except ApprovalError:
            trial_check = None
            trial_block = "approval_rejected"
            permit_refill = False
        remaining_checked = False

        replaced=set()
        if trial_check is not None and getattr(trial_check,"autonomy",None) and group_manifest is not None:
            from .autonomous import replacements
            try:
                replaced=set(replacements(self.scopes,project_id,trial_check.parent,context))
            except (ValueError,RuntimeError,KeyError,OSError):
                permit_refill=False
                trial_block="approval_rejected"

        def can_submit(attempt_id):
            nonlocal remaining_checked, trial_block
            try:
                require_approval()
            except ApprovalError:
                trial_block = "approval_rejected"
                return False
            if (
                project_limit is not None
                and context.ledger.occupied_slots(project_id) >= project_limit
            ):
                trial_block = "project_slots"
                return False
            if not remaining_checked:
                for attempt in attempts:
                    if (
                        attempt.normalized_state is NormalizedExecutionState.UNSUBMITTED
                        and not worker.has_submission_intent(attempt.attempt_id)
                    ):
                        verify_bytes(attempt)
                remaining_checked = True
            else:
                verify_bytes(context.ledger.get_attempt(attempt_id))
            if trial_check is not None:
                try:
                    allowed = trial_check()
                    if not allowed:
                        trial_block = "trial_slots"
                    return allowed
                except ApprovalError as exc:
                    trial_block = {
                        "trial clock unavailable": "clock_unavailable",
                        "invalid SSH trial clock": "clock_unavailable",
                        "trial inactive or expired; reconcile only": "trial_inactive",
                        "cumulative trial task limit exceeded": "task_limit",
                    }.get(str(exc), "approval_rejected")
                    return False
                except Exception:
                    trial_block = "validation_unavailable"
                    return False
            return True

        if strategy.mode == "scheduler_array":
            if trial_check is not None:
                permit_refill = False
            controller = FixedArrayController(worker, attempt_ids=identifiers, **options)
        else:
            assert strategy.max_unfinished is not None
            controller = SlidingWindowController(
                worker,
                max_unfinished=strategy.max_unfinished,
                can_submit=can_submit
                if project_limit is not None or trial_check is not None
                else None,
                **options,
            )
        if not collect_outputs and permit_refill:
            try:
                require_approval()
            except ApprovalError:
                trial_block = "approval_rejected"
                permit_refill = False
        # A failure pauses replenishment; monitoring existing jobs remains useful.
        failed = any(
            item.task_id not in replaced and item.normalized_state
            in {NormalizedExecutionState.FAILED, NormalizedExecutionState.TERMINATED}
            for item in attempts
        )
        if strategy.mode == "scheduler_array" and project_limit is not None:
            # A previously and separately approved array schedules its full membership at once.
            unsent = sum(
                a.normalized_state is NormalizedExecutionState.UNSUBMITTED
                and not worker.has_submission_intent(a.attempt_id)
                for a in attempts
            )
            if context.ledger.occupied_slots(project_id) + unsent > project_limit:
                permit_refill = False
        def describe(status):
            # Finalize the observation under the cycle lock, before its single atomic write.
            phase = status.phase
            reason = trial_block if status.unsubmitted_count else None
            slots = None
            if strategy.mode == "sliding_window" and (project_limit is not None or trial_check is not None):
                decision = additional_batches.slot_limit_decision(self.workflow, project_id)
                slots = additional_batches.capacity(
                    project_limit, getattr(trial_check, "slot_limit", None), strategy.max_unfinished,
                    context.ledger.occupied_slots(project_id), status.active_count,
                    decision.version if decision else None)
                if (not reason and status.unsubmitted_count and not status.reconcile_only
                        and not status.refill_paused and status.active_count >= strategy.max_unfinished):
                    reason = "batch_window"
            if slots is not None and reason in ("batch_window","project_slots","trial_slots"):
                slots["waiting_for"] = reason
                reason = None
            if phase == "executing" and not status.active_count and status.unsubmitted_count:
                if any(worker.has_submission_intent(a) for a in identifiers
                       if worker.status(a).normalized_state is NormalizedExecutionState.UNSUBMITTED):
                    phase = "needs_attention"
                else:
                    phase = "submission_blocked" if reason else "pending_submission"
            return replace(
                status, phase=phase, submission_hash=artifact.content_hash,
                slot_status=slots, trial_block=reason, observed_at=datetime.now(UTC).isoformat(),
                refill_paused=status.refill_paused or bool(reason) or failed or phase=="needs_attention",
            )

        if replaced and isinstance(controller, SlidingWindowController):
            controller.replaced_failures = {a.attempt_id for a in attempts if a.task_id in replaced}
        status = controller.run_cycle(
            identifiers,
            describe=describe,
            reconcile_only=failed or collect_outputs or not permit_refill,
            output_complete_ids=collected_ids,
        )
        state = self.workflow.status(project_id)
        if state.phase is WorkflowPhase.READY_TO_SUBMIT and any(
            worker.has_submission_intent(item) for item in identifiers
        ):
            self._event(project_id, EventType.EXECUTION_STARTED)
        if (
            group_manifest is None
            and not (status.scheduler_failure_count and getattr(getattr(trial_check,"autonomy",None),"max_engineering_retries",0))
            and status.active_count == 0
            and status.unsubmitted_count == 0
            and self.workflow.status(project_id).phase is WorkflowPhase.EXECUTING
        ):
            self._event(project_id, EventType.EXECUTION_COMPLETED)
        result = asdict(status)
        return {
            "phase": self.workflow.status(project_id).phase.value,
            "execution_status": result,
            "submission_hash": artifact.content_hash,
            "execution_strategy": strategy.model_dump(mode="json"),
            "paused": status.refill_paused or status.needs_attention_count > 0,
            "environment_finalization": environment_finalization,
        }

    def _event(self, project_id: str, kind: EventType) -> None:
        state = self.workflow.status(project_id)
        self.workflow.event_store.append(
            make_event(
                project_id,
                state.revision + 1,
                kind,
                "approved-execution-runtime",
                {},
                previous_hash=state.last_event_hash,
            ),
            expected_revision=state.revision,
        )
