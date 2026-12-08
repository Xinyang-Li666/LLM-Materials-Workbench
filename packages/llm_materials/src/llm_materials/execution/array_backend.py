"""Fixed Slurm arrays using DPDispatcher's script, transfer and status machinery."""

from __future__ import annotations

import copy
import json
import os
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast
from uuid import uuid4

from filelock import FileLock

from .dispatcher import readable_job_name, validate_site_script
from .models import ExecutionAttempt, NormalizedExecutionState
from .window import SlidingWindowController
from .worker import BackendObservation, BackendStatusUnavailableError, SubmissionUncertainError


class FixedArrayController(SlidingWindowController):
    """Reconcile every member; running concurrency is enforced by the array backend."""

    def __init__(
        self,
        worker: Any,
        *,
        attempt_ids: list[str],
        lock_path: Path,
        status_path: Path | None = None,
    ) -> None:
        self.fixed_ids = tuple(attempt_ids)
        super().__init__(
            worker, max_unfinished=len(attempt_ids), lock_path=lock_path, status_path=status_path
        )

    def run_cycle(self, attempt_ids: list[str], **kwargs: Any) -> Any:
        if tuple(attempt_ids) != self.fixed_ids:
            raise ValueError("fixed array membership changed")
        return super().run_cycle(attempt_ids, **kwargs)

    def _run_locked(
        self,
        attempt_ids: list[str],
        *,
        output_complete_ids: set[str],
        scientifically_accepted_ids: set[str],
        reconcile_only: bool,
    ) -> Any:
        # All members are already scheduled after the first parent receipt.
        # Record their identities even if one element failed immediately.
        backend = cast(Any, self.worker).backend
        for attempt_id in attempt_ids:
            state = self.worker.status(attempt_id).normalized_state
            if state in {
                NormalizedExecutionState.FINISHED,
                NormalizedExecutionState.FAILED,
                NormalizedExecutionState.TERMINATED,
            }:
                continue
            receipt_known = backend.element_job_id(attempt_id) is not None
            if (
                state is NormalizedExecutionState.UNSUBMITTED
                and reconcile_only
                and not receipt_known
            ):
                continue
            self.worker.run_once(attempt_id)
            if backend.element_job_id(attempt_id) is None:
                break
        states = self._states(attempt_ids)
        paused = any(
            state
            in {
                NormalizedExecutionState.SUBMISSION_UNCERTAIN,
                NormalizedExecutionState.NEEDS_ATTENTION,
                NormalizedExecutionState.FAILED,
                NormalizedExecutionState.TERMINATED,
            }
            for state in states.values()
        )
        return self._summarize(
            attempt_ids,
            states,
            output_complete_ids=output_complete_ids,
            scientifically_accepted_ids=scientifically_accepted_ids,
            refill_paused=paused,
            reconcile_only=reconcile_only,
        )


def bounded_array_machine_class() -> type:
    from dargs import Argument
    from dpdispatcher.machines.slurm import SlurmJobArray  # type: ignore[import-untyped]

    class MaterialsBoundedSlurmArray(SlurmJobArray):  # type: ignore[misc]
        alias: list[str] = []

        def gen_script_header(self, job: Any) -> str:
            header = super().gen_script_header(job)
            limit = job.resources.kwargs.get("materials_max_running")
            if type(limit) is not int or limit < 1 or job.fail_count:
                raise ValueError("array limit missing or retry requires a new approved attempt")
            pattern = r"(?m)^#SBATCH --array=0-[0-9]+$"
            if len(re.findall(pattern, header)) != 1:
                raise ValueError("unsupported DPDispatcher array header")
            return re.sub(pattern, lambda match: match[0] + f"%{limit}", header)

        @classmethod
        def resources_subfields(cls) -> list[Any]:
            fields: list[Any] = super().resources_subfields()
            fields[0].extend_subfields([Argument("materials_max_running", int, optional=False)])
            return fields

    return MaterialsBoundedSlurmArray


def _save(path: Path, payload: Any) -> None:
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, default=str)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


class DPDispatcherArrayBackend:
    """One immutable batch, one submission intent, one scheduler receipt per element.

    Existing per-task worker leases, budget reservations and receipts remain in
    use. A durable batch intent prevents any member from resubmitting an array
    whose scheduler response was lost. No failed member is retried implicitly.
    """

    def __init__(
        self,
        prepared_store: Any,
        attempts: tuple[ExecutionAttempt, ...],
        *,
        max_running: int,
        ledger: Any,
        strategy_authorizer: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        from dpdispatcher import Machine, Resources, Submission  # type: ignore[import-untyped]

        from llm_materials.workflow.approval import content_hash

        if type(max_running) is not int or max_running < 1 or not attempts:
            raise ValueError("array requires members and a positive max_running")
        if len({item.attempt_id for item in attempts}) != len(attempts):
            raise ValueError("duplicate array members")
        self.store, self.ledger = prepared_store, ledger
        self.strategy_authorizer = strategy_authorizer
        self.attempts = {item.attempt_id: item for item in attempts}
        prepared = [prepared_store.prepared(item.attempt_id) for item in attempts]
        for attempt, item in zip(attempts, prepared, strict=True):
            if (
                attempt.submission_hash != item.submission.submission_hash
                or len(item.submission.belonging_jobs) != 1
                or attempt.job_hash != item.submission.belonging_jobs[0].job_hash
            ):
                raise ValueError("prepared attempt identity differs from execution ledger")
        if len({item.binding.resources_hash for item in prepared}) != 1:
            raise ValueError("array members must use identical resources")
        if len({item.task.task_hash for item in prepared}) != len(prepared):
            raise ValueError("array task identities must be unique")
        if any(ledger.get_task(item.task_id).dependencies for item in attempts):
            raise ValueError("fixed array supports independent tasks only")
        self.contract: dict[str, Any] = {
            "mode": "scheduler_array",
            "max_running": max_running,
            "members": {
                a.attempt_id: p.binding.model_dump(mode="json")
                for a, p in zip(attempts, prepared, strict=True)
            },
        }
        self.identity = content_hash(self.contract)
        self.directory = (
            prepared_store.workspace_root / "artifacts" / "execution-arrays" / self.identity
        )
        self.directory.mkdir(parents=True, exist_ok=True)
        self.lock = FileLock(prepared_store.workspace_root / "artifacts" / "execution-arrays.lock")
        bounded_array_machine_class()
        with self.lock:
            path = self.directory / "submission.json"
            if path.exists():
                if (
                    json.loads((self.directory / "contract.json").read_text(encoding="utf-8"))
                    != self.contract
                ):
                    raise ValueError("array contract changed")
                self.submission = Submission.deserialize(
                    json.loads(path.read_text(encoding="utf-8"))
                )
                self.submission.belonging_tasks = list(self._job.job_task_list)
                self.submission.submission_hash = self.submission.get_hash()
                self.submission.bind_machine(self.submission.machine)
            else:
                if any(
                    item.normalized_state is not NormalizedExecutionState.UNSUBMITTED
                    or item.scheduler_job_id
                    for item in attempts
                ):
                    raise ValueError("array may only be prepared from unsubmitted attempts")
                for item in attempts:
                    try:
                        ledger.get_submission_intent(item.attempt_id)
                    except KeyError:
                        pass
                    else:
                        raise ValueError("task already has a submission intent")
                machine_data = prepared[0].machine.serialize()
                machine_data["batch_type"] = "MaterialsBoundedSlurmArray"
                machine = Machine.load_from_dict(machine_data)
                resource_data = copy.deepcopy(prepared[0].resources.serialize())
                if any(
                    "--array" in flag or re.search(r"(^|\s)-a(\s|=)", flag)
                    for flag in resource_data["custom_flags"]
                ):
                    raise ValueError("custom array directives conflict with bounded strategy")
                resource_data.update(group_size=len(attempts), para_deg=1)
                # Name the batch, not its first scientific state point.
                flags = [
                    flag
                    for flag in resource_data["custom_flags"]
                    if not flag.startswith("#SBATCH --job-name=")
                ]
                label = prepared_store.profile.backend_options.get("job_name") or (
                    f"{prepared_store.project_id or 'materials'}-array-{len(attempts)}"
                )
                flags.append(f"#SBATCH --job-name={readable_job_name(label, self.identity)}")
                resource_data["custom_flags"] = flags
                resource_data["kwargs"].update(slurm_job_size=1, materials_max_running=max_running)
                self.submission = Submission(
                    work_base=str(prepared_store.workspace_root),
                    machine=machine,
                    resources=Resources.deserialize(resource_data),
                    task_list=[item.task for item in prepared],
                )
                self.submission.generate_jobs()
                script = machine.gen_script(self._job)
                validate_site_script(
                    prepared_store.profile,
                    script,
                    machine.gen_script_command(self._job),
                    allow_array=True,
                )
                _save(self.directory / "contract.json", self.contract)
                _save(path, self.submission.serialize())
            self._verify_members(prepared)
            for item in attempts:
                membership = (
                    prepared_store.workspace_root
                    / "artifacts"
                    / "execution"
                    / item.attempt_id
                    / "array-membership.json"
                )
                payload = {
                    "array_identity": self.identity,
                    "index": self.indices[item.attempt_id],
                    "submission_hash": self.submission.submission_hash,
                    "remote_root": self.remote_root,
                    "max_running": max_running,
                }
                if (
                    membership.exists()
                    and json.loads(membership.read_text(encoding="utf-8")) != payload
                ):
                    raise ValueError("attempt already belongs to another array")
                _save(membership, payload)

    @property
    def _job(self) -> Any:
        if len(self.submission.belonging_jobs) != 1:
            raise ValueError("array must contain exactly one DPDispatcher job")
        return self.submission.belonging_jobs[0]

    @property
    def remote_root(self) -> str:
        return str(self.submission.machine.context.remote_root)

    def _verify_members(self, prepared: list[Any]) -> None:
        hashes = [item.task_hash for item in self._job.job_task_list]
        if sorted(hashes) != sorted(item.task.task_hash for item in prepared):
            raise ValueError("array member identities changed")
        if (
            self.submission.resources.kwargs.get("materials_max_running")
            != self.contract["max_running"]
        ):
            raise ValueError("array concurrency changed")
        self.indices = {
            attempt_id: hashes.index(item.task.task_hash)
            for attempt_id, item in zip(self.attempts, prepared, strict=True)
        }

    def _checkpoint(self) -> None:
        _save(self.directory / "submission.json", self.submission.serialize())

    def _refresh(self) -> None:
        payload = json.loads((self.directory / "submission.json").read_text(encoding="utf-8"))
        job_id = next(iter(payload["belonging_jobs"][0].values()))["job_id"]
        if job_id:
            self._job.job_id = job_id

    def element_job_id(self, attempt_id: str) -> str | None:
        index = self.indices[attempt_id]
        if not self._job.job_id:
            return None
        if not re.fullmatch(r"[0-9]+", str(self._job.job_id)):
            raise BackendStatusUnavailableError("invalid Slurm array receipt")
        return f"{self._job.job_id}_{index}"

    def submit(self, attempt: Any) -> BackendObservation:
        if attempt.attempt_id not in self.indices:
            raise ValueError("attempt is outside the fixed array")
        with self.lock:
            self._refresh()
            if self._job.job_id:
                return self._observe(attempt)
            intent = self.directory / "intent.json"
            if intent.exists():
                raise SubmissionUncertainError("array has a prior intent; recovery only")
            if self.strategy_authorizer is None:
                raise ValueError("fixed array submission requires strategy approval verification")
            self.strategy_authorizer(self.contract)
            for member in self.attempts.values():
                self.store.validate_prepared(member.attempt_id)
            _save(intent, {"array_identity": self.identity})
            try:
                self.submission.run_submission(exit_on_submit=True, clean=False)
            except Exception as exc:
                self._checkpoint()
                raise SubmissionUncertainError(
                    "array submission requires receipt reconciliation"
                ) from exc
            self._checkpoint()
            if self._job.job_id is None:
                raise SubmissionUncertainError("array submission returned no receipt")
            return self._observe(attempt)

    def reconcile_intent(self, attempt: Any, _intent: Any) -> BackendObservation | None:
        with self.lock:
            self._refresh()
            if not self._job.job_id:
                try:
                    self.submission.try_recover_from_json()
                except Exception as exc:
                    raise BackendStatusUnavailableError(
                        "array receipt recovery unavailable"
                    ) from exc
                self._checkpoint()
            if not self._job.job_id:
                return None
            return self._observe(attempt)

    def reconcile(self, attempt: Any) -> BackendObservation:
        with self.lock:
            self._refresh()
            return self._observe(attempt)

    def _observe(self, attempt: Any) -> BackendObservation:
        receipt = self.element_job_id(attempt.attempt_id)
        if receipt is None:
            raise BackendStatusUnavailableError("array parent receipt is absent")
        if attempt.scheduler_job_id and attempt.scheduler_job_id != receipt:
            raise BackendStatusUnavailableError("array element receipt differs from ledger")
        job = copy.copy(self._job)
        job.job_id = receipt
        job.job_task_list = [self._job.job_task_list[self.indices[attempt.attempt_id]]]
        try:
            state = self.submission.machine.check_status(job)
        except Exception as exc:
            raise BackendStatusUnavailableError("array element status unavailable") from exc
        return BackendObservation(scheduler_job_id=receipt, raw_state=state.name.lower())

    def cancel(self, attempt: Any) -> BackendObservation:
        with self.lock:
            self._refresh()
            job = copy.copy(self._job)
            job.job_id = self.element_job_id(attempt.attempt_id)
            if job.job_id is None:
                raise BackendStatusUnavailableError("array element receipt is absent")
            self.submission.machine.kill(job)
            return self._observe(attempt)

    def download_outputs(self, attempt_id: str, *, diagnostics_only: bool = False) -> Path:
        """Download a terminal member, optionally retaining only available failure evidence."""
        attempt = self.ledger.get_attempt(attempt_id)
        with self.lock:
            self._refresh()
            observation = self._observe(attempt)
            allowed = {"finished", "failed", "terminated"} if diagnostics_only else {"finished"}
            if observation.raw_state not in allowed:
                raise ValueError("array element has not finished; output collection is premature")
            task = self._job.job_task_list[self.indices[attempt_id]]
            subset = copy.copy(self.submission)
            subset.belonging_tasks = [task]
            subset.backward_common_files = []
            if diagnostics_only:
                self.submission.machine.context.download(
                    subset, check_exists=True, mark_failure=False
                )
            else:
                self.submission.machine.context.download(subset)
            return cast(Path, self.store.workspace_root / task.task_work_path)
