"""Read an ordinary SSH preview without entering execution or recovery.

Only call this explicitly with independent, trusted synthetic inputs, a local
workspace and registry at rest, and DPDispatcher 1.0.3 already initialized.
"""

import hashlib
import json
import math
import os
import stat
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from types import ModuleType
from uuid import UUID

from llm_materials.contracts.execution import SubmissionBinding
from llm_materials.storage.layout import PROJECT_ID
from llm_materials.workflow.approval import content_hash

from .dispatcher import (
    _SHELL_CONTROL,
    DPDispatcherAdapter,
    PreparationError,
    RemoteRootRegistry,
    TransferManifest,
    execution_resources_hash,
    execution_task_hash,
    validate_site_script,
)
from .models import (
    BatchType,
    ContextType,
    ExecutionAttempt,
    ExecutionProfile,
    ExecutionTask,
    NormalizedExecutionState,
    ResourceRequest,
    ResourceUsage,
)
from .offline_ssh_machine import _backend, restore_offline_ssh_submission

_MAX_ARTIFACT_BYTES = 1024 * 1024


@dataclass(frozen=True)
class OfflineSSHPreviewEvidence:
    """Identifiers and script byte digests only; not a submission receipt."""

    attempt_id: str
    submission_hash: str
    job_hash: str
    binding_hash: str
    script_sha256: str
    run_script_sha256: str


def _is_reparse(info: os.stat_result) -> bool:
    return bool(getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def _check_directory(path: Path) -> None:
    if not path.is_absolute() or path.as_posix().startswith("//") or ".." in path.parts:
        raise PreparationError("offline preview requires an absolute local directory")
    try:
        for part in (*reversed(path.parents), path):
            info = part.lstat()
            if not stat.S_ISDIR(info.st_mode) or _is_reparse(info):
                raise PreparationError("offline preview directory is aliased or not ordinary")
        if str(path.resolve(strict=True)) != str(path):
            raise PreparationError("offline preview directory is not canonical")
    except OSError:
        raise PreparationError("offline preview directory is unavailable") from None


def _read_bytes(path: Path, limit: int = _MAX_ARTIFACT_BYTES) -> bytes:
    def ordinary(info: os.stat_result) -> bool:
        return (
            stat.S_ISREG(info.st_mode)
            and not _is_reparse(info)
            and info.st_nlink == 1
            and info.st_size <= limit
        )

    try:
        expected = path.lstat()
        if not ordinary(expected):
            raise PreparationError(
                f"offline preview file is aliased, not regular, or too large: {path.name}"
            )
        flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
        flags |= getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        with os.fdopen(os.open(path, flags), "rb") as handle:
            opened = os.fstat(handle.fileno())
            if not ordinary(opened) or not os.path.samestat(expected, opened):
                raise PreparationError(f"offline preview file changed during open: {path.name}")
            data = handle.read(limit + 1)
        if len(data) > limit or len(data) != opened.st_size:
            raise PreparationError(f"offline preview file changed during read: {path.name}")
        return data
    except OSError:
        raise PreparationError(f"offline preview file is unavailable: {path.name}") from None


def _read_json(path: Path):
    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("duplicate JSON key")
        return result

    def finite(value):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("non-finite JSON number")
        return number

    try:
        return json.loads(
            _read_bytes(path).decode("utf-8"),
            object_pairs_hook=unique,
            parse_float=finite,
            parse_constant=finite,
        )
    except (ValueError, RecursionError):
        raise PreparationError(f"invalid offline preview JSON: {path.name}") from None


def _matches(actual: object, expected: object) -> bool:
    # Dict equality conflates booleans with integers, and integers with floats.
    try:
        return json.dumps(actual, sort_keys=True) == json.dumps(expected, sort_keys=True)
    except RecursionError:
        return False


def _verify_transfer_metadata(path: Path, task: ExecutionTask, profile: ExecutionProfile) -> None:
    payload = _read_json(path)
    try:
        manifest = TransferManifest.model_validate(payload)
    except ValueError:
        raise PreparationError("invalid offline preview transfer metadata") from None
    if (
        not _matches(payload, manifest.model_dump(mode="json"))
        or manifest.manifest_hash
        != content_hash(manifest.model_dump(mode="json", exclude={"manifest_hash"}))
        or manifest.task_id != task.task_id
        or manifest.work_path != task.work_path
        or manifest.profile_hash != profile.config_hash
        or manifest.input_hash != task.input_hash
        or tuple(item.source for item in manifest.files) != tuple(task.forward_files)
    ):
        raise PreparationError("offline preview transfer metadata does not match trusted task")
    digest = hashlib.sha256()
    for item in manifest.files:
        source = PurePosixPath(item.source)
        purpose = "model" if source.suffix.lower() in {".pb", ".pt", ".pth"} else "task_input"
        if (
            item.target != (PurePosixPath(task.work_path) / source).as_posix()
            or item.purpose != purpose
            or item.shared_model
            or item.size_bytes < 0
        ):
            raise PreparationError(
                "offline preview transfer metadata differs from the preview mapping"
            )
        digest.update(item.source.encode("utf-8") + b"\0" + bytes.fromhex(item.sha256))
    if digest.hexdigest() != task.input_hash:
        raise PreparationError("offline preview transfer digests do not match trusted input hash")


def _verify_checkpoint_fields(
    snapshot: object,
    adapter: DPDispatcherAdapter,
    backend: ModuleType,
    attempt: ExecutionAttempt,
    task: ExecutionTask,
    resources: ResourceRequest,
) -> None:
    source_list = list(resources.source_files)
    launcher = adapter.profile.container_launcher
    if launcher is not None and launcher.environment_script not in source_list:
        source_list.insert(0, launcher.environment_script)
    # Mirror only the writer's stock argument mapping; reuse its option/render helpers.
    expected_resources = backend.Resources(
        number_node=resources.nodes,
        cpu_per_node=resources.cpu_per_node,
        gpu_per_node=resources.gpu_per_node,
        queue_name=resources.queue,
        group_size=resources.group_size,
        custom_flags=adapter._custom_flags(resources, task),
        para_deg=resources.parallel_degree,
        module_list=list(resources.environment_modules),
        module_purge=adapter._module_purge(),
        source_list=source_list,
        envs=dict(resources.environment_values),
        kwargs=adapter._resource_kwargs(),
    ).serialize()
    expected_task = backend.Task(
        command=adapter._render_task_command(task.command),
        task_work_path=task.work_path,
        forward_files=list(task.forward_files),
        backward_files=list(task.backward_files),
        outlog=adapter._task_outlog(),
        errlog="stderr.log",
    ).serialize()
    if not isinstance(snapshot, dict) or not _matches(
        {key: value for key, value in snapshot.items() if key != "machine"},
        {
            "work_base": str(adapter.workspace_root),
            "_abs_work_base": str(adapter.workspace_root),
            "resources": expected_resources,
            "forward_common_files": [],
            "backward_common_files": [],
            "belonging_jobs": [
                {
                    attempt.job_hash: {
                        "job_task_list": [expected_task],
                        "resources": expected_resources,
                        "job_state": None,
                        "job_id": "",
                        "fail_count": 0,
                    }
                }
            ],
        },
    ):
        raise PreparationError(
            "offline preview checkpoint differs from the trusted unsubmitted job"
        )


def read_offline_ssh_preview(
    workspace_root: Path,
    *,
    project_id: str,
    root_registry: RemoteRootRegistry,
    profile: ExecutionProfile,
    attempt: ExecutionAttempt,
    task: ExecutionTask,
    resources: ResourceRequest,
    binding: SubmissionBinding,
) -> OfflineSSHPreviewEvidence:
    """Check preview checkpoint, canonical scripts and local sidecar consistency.

    Never takes trust from the preview files, starts a backend, or reads task
    inputs. The transfer records' names and digests are bound to the task's
    input hash, but their sizes are not. This is not proof of writer provenance,
    current input availability, approvals, site state, or submission readiness.
    Checks are for local files at rest, not concurrent directory replacement.
    Unrelated files are not scanned.
    """
    try:
        profile = ExecutionProfile.model_validate(profile.model_dump(mode="json"))
        attempt = ExecutionAttempt.model_validate(attempt.model_dump())
        identifier = UUID(attempt.attempt_id)
    except ValueError:
        raise PreparationError("invalid trusted offline preview profile or attempt") from None
    if (
        identifier.version != 4
        or str(identifier) != attempt.attempt_id
        or attempt.task_id != task.task_id
        or attempt.cluster_id != profile.cluster_id
        or attempt.raw_state != "unsubmitted"
        or attempt.normalized_state is not NormalizedExecutionState.UNSUBMITTED
        or attempt.scheduler_job_id is not None
        or attempt.retry_index != 0
        or attempt.used_budget != ResourceUsage()
        or attempt.resource_allocation is None
    ):
        raise PreparationError("offline preview requires a matching unsubmitted prepared attempt")
    if (
        PROJECT_ID.fullmatch(project_id) is None
        or profile.batch_type is not BatchType.SLURM
        or profile.context_type is not ContextType.SSH
        or profile.approved_remote_root != profile.remote_root
        or task.execution_profile_id != profile.profile_id
        or task.execution_profile_hash != profile.config_hash
        or resources.queue not in profile.queue_allowlist
        or _SHELL_CONTROL.search(task.command)
        or binding
        != SubmissionBinding.create(
            task_hash=execution_task_hash(task),
            resources_hash=execution_resources_hash(resources),
            input_hash=task.input_hash,
            approval_hash=task.approval_hash,
            preflight_hash=binding.preflight_hash,
            profile_hash=profile.config_hash,
        )
    ):
        raise PreparationError("offline preview task, resource, profile, or binding mismatch")

    _check_directory(root_registry.state_root)
    records = _read_json(root_registry.state_root / "remote-root-bindings.json")
    expected_record = {
        "project_id": project_id,
        "cluster_id": profile.cluster_id,
        "server_id": root_registry._server_id(profile),
        "remote_root": profile.remote_root,
    }
    if (
        not isinstance(records, list)
        or any(
            not isinstance(record, dict)
            or record.keys() != expected_record.keys()
            or not all(isinstance(value, str) for value in record.values())
            for record in records
        )
        or records.count(expected_record) != 1
    ):
        raise PreparationError(
            "offline preview exact remote root registration is missing or changed"
        )

    output = workspace_root / "artifacts" / "execution-preview" / attempt.attempt_id
    _check_directory(output)
    adapter = DPDispatcherAdapter(
        workspace_root, profile, project_id=project_id, offline_preview=True
    )
    if not _matches(
        _read_json(output / "submission-binding.json"), binding.model_dump(mode="json")
    ):
        raise PreparationError("offline preview stored binding does not match trusted binding")
    if not _matches(
        _read_json(output / "scheduler-name.json"),
        {
            "task_id": task.task_id,
            "run_id": task.run_id,
            "project_id": project_id,
            "attempt_id": attempt.attempt_id,
            "job_name": adapter._job_name(task),
        },
    ):
        raise PreparationError("offline preview scheduler name does not match trusted identity")
    if not _matches(
        _read_json(output / "resource-allocation.json"),
        attempt.resource_allocation.model_dump(mode="json"),
    ):
        raise PreparationError("offline preview resource allocation does not match trusted attempt")
    _verify_transfer_metadata(output / "transfer-manifest.json", task, profile)

    snapshot = _read_json(output / "submission-preview.json")
    try:
        backend, _ = _backend()  # Version check only, never an import.
    except RuntimeError as exc:
        raise PreparationError(str(exc)) from None
    _verify_checkpoint_fields(snapshot, adapter, backend, attempt, task, resources)
    try:
        restored = restore_offline_ssh_submission(
            snapshot,
            adapter._machine_dict(),
            expected_submission_hash=attempt.submission_hash,
            expected_job_hash=attempt.job_hash,
        )
        job = restored.belonging_jobs[0]
        script = restored.machine.gen_script(job)
        run_script = restored.machine.gen_script_command(job)
        validate_site_script(profile, script, run_script)
    except (ValueError, RuntimeError):
        raise PreparationError(
            "offline preview checkpoint identity or rendering is inconsistent"
        ) from None

    digests = []
    for filename, rendered in (
        (f"{attempt.job_hash}.sub", script),
        (f"{attempt.job_hash}.sub.run", run_script),
    ):
        canonical = rendered.replace("\r\n", "\n").replace("\r", "\n").encode("utf-8")
        if (
            len(canonical) > _MAX_ARTIFACT_BYTES
            or _read_bytes(output / filename, len(canonical)) != canonical
        ):
            raise PreparationError(
                f"offline preview script bytes differ from canonical rendering: {filename}"
            )
        digests.append(hashlib.sha256(canonical).hexdigest())
    return OfflineSSHPreviewEvidence(
        attempt.attempt_id,
        attempt.submission_hash,
        attempt.job_hash,
        binding.binding_hash,
        *digests,
    )
