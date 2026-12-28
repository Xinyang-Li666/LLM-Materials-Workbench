"""Safe conversion from approved contracts to DPDispatcher objects."""

import hashlib
import json
import os
import re
import shlex
import shutil
import sys
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path, PurePosixPath
from typing import Any
from unittest.mock import patch
from uuid import uuid4

from llm_materials.contracts.common import NonEmptyStr, Sha256Hex, StrictContract
from llm_materials.contracts.execution import SubmissionBinding
from llm_materials.storage.layout import PROJECT_ID
from llm_materials.storage.locking import project_lock
from llm_materials.workflow.approval import content_hash

from .models import (
    BatchType,
    ContextType,
    ExecutionAttempt,
    ExecutionProfile,
    ExecutionTask,
    NormalizedExecutionState,
    ResourceAllocationSummary,
    ResourceRequest,
    ResourceUsage,
    SiteAllocationEstimate,
)

_SHELL_CONTROL = re.compile(r"[;&|<>`\r\n]|\$\(")


class PreparationError(RuntimeError):
    """Raised before DPDispatcher can generate or submit unsafe work."""


class RemoteRootRegistry:
    """Private, shared local record of confirmed remote roots per SSH host and port."""

    def __init__(self, state_root: Path, *, branch_id: str | None = None) -> None:
        if branch_id is not None and not re.fullmatch(r"[a-z][a-z0-9-]{0,47}", branch_id):
            raise PreparationError("invalid research branch")
        self.branch_id = branch_id
        self.state_root = state_root.resolve()
        self.path = self.state_root / "remote-root-bindings.json"

    def bindings(self) -> tuple[dict[str, str], ...]:
        if not self.path.exists():
            return ()
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            self.check_rows(payload)
            return tuple(payload)
        except (OSError, ValueError) as exc:
            raise PreparationError("remote root registry is unreadable or invalid") from exc

    @staticmethod
    def check_rows(rows):
        if not isinstance(rows, list) or any(
            not isinstance(item, dict)
            or set(item) - {"branch_id"} != {"project_id", "cluster_id", "server_id", "remote_root"}
            or ("branch_id" in item and not re.fullmatch(r"[a-z][a-z0-9-]{0,47}", str(item["branch_id"])))
            or not all(isinstance(value, str) for value in item.values())
            for item in rows
        ):
            raise PreparationError("invalid remote root bindings")
        seen = {}
        for item in rows:
            server = item["server_id"].casefold()
            root = PurePosixPath(item["remote_root"])
            if (root.anchor != "/" or not root.parts[1:] or ".." in root.parts
                    or "\\" in item["remote_root"] or str(root) != item["remote_root"]):
                raise PreparationError("invalid remote project root")
            identity = (item["project_id"], item.get("branch_id"))
            for owner, previous in seen.setdefault(server, []):
                if owner == identity or root.is_relative_to(previous) or previous.is_relative_to(root):
                    raise PreparationError("remote root would overlap another project or branch")
            seen[server].append((identity,root))

    def registration(self, project_id, profile):
        row = dict(project_id=project_id, cluster_id=profile.cluster_id,
                   server_id=self._server_id(profile), remote_root=profile.remote_root)
        if self.branch_id:
            if getattr(profile, "approved_remote_root", None) != profile.remote_root:
                raise PreparationError("branch remote root must be explicitly approved")
            row["branch_id"] = self.branch_id
        self.check_rows([row])
        return row

    def claim(self, project_id: str, profile: ExecutionProfile) -> None:
        if PROJECT_ID.fullmatch(project_id) is None:
            raise PreparationError("project identity is not a safe identifier")
        server_id = self._server_id(profile)
        root = PurePosixPath(profile.remote_root)
        if root == PurePosixPath("/"):
            raise PreparationError("remote project root cannot be the server filesystem root")
        row = self.registration(project_id,profile)
        with project_lock(self.state_root):
            current = self.bindings()
            for binding in current:
                if binding["server_id"] != server_id:
                    continue
                existing = PurePosixPath(binding["remote_root"])
                if binding["project_id"] == project_id and binding.get("branch_id") == self.branch_id:
                    if existing != root or (self.branch_id and binding != row):
                        raise PreparationError("project already has a different remote root")
                    return
                if root.is_relative_to(existing) or existing.is_relative_to(root):
                    raise PreparationError("remote root would overlap another project")
            updated = [*current, row]
            self.check_rows(updated)
            temporary = self.path.with_name(f".{self.path.name}.{uuid4().hex}.tmp")
            try:
                temporary.write_text(
                    json.dumps(updated, ensure_ascii=False, sort_keys=True) + "\n",
                    encoding="utf-8",
                    newline="\n",
                )
                os.replace(temporary, self.path)
            finally:
                temporary.unlink(missing_ok=True)

    def require_claim(self, project_id: str, profile: ExecutionProfile) -> None:
        server_id = self._server_id(profile)
        row = self.registration(project_id, profile)
        if not any(
            item.get("branch_id") == self.branch_id
            and (not self.branch_id or item == row)
            and item["server_id"] == server_id
            and item["project_id"] == project_id
            and PurePosixPath(item["remote_root"]) == PurePosixPath(profile.remote_root)
            for item in self.bindings()
        ):
            raise PreparationError("remote root binding is missing or changed")

    @staticmethod
    def _server_id(profile: ExecutionProfile) -> str:
        hostname = profile.backend_options.get("hostname")
        port = profile.backend_options.get("port", 22)
        if (
            not isinstance(hostname, str)
            or not hostname.strip()
            or not isinstance(port, int)
            or isinstance(port, bool)
            or not 1 <= port <= 65535
        ):
            raise PreparationError("SSH server identity requires hostname and valid port")
        return f"{hostname.strip().casefold()}:{port}"


class TransferFile(StrictContract):
    source: NonEmptyStr
    target: NonEmptyStr
    purpose: NonEmptyStr
    size_bytes: int
    sha256: Sha256Hex
    shared_model: bool = False


class TransferManifest(StrictContract):
    task_id: NonEmptyStr
    work_path: NonEmptyStr
    profile_hash: Sha256Hex
    input_hash: Sha256Hex
    files: tuple[TransferFile, ...]
    manifest_hash: Sha256Hex


def build_transfer_manifest(
    workspace_root: Path,
    task: ExecutionTask,
    profile: ExecutionProfile,
) -> TransferManifest:
    """Preview only the explicitly declared task files without scanning the workspace."""
    work_dir = (workspace_root.resolve() / task.work_path).resolve()
    if not work_dir.is_relative_to(workspace_root.resolve()):
        raise PreparationError("task work path escapes workspace")
    digest = hashlib.sha256()
    files: list[TransferFile] = []
    for reference in task.forward_files:
        path = PurePosixPath(reference)
        if any(part in {".local", ".git", ".ssh"} for part in path.parts) or (
            path.suffix.lower() in {".pem", ".key"}
        ):
            raise PreparationError(f"private forward file is forbidden: {reference}")
        source = (work_dir / reference).resolve()
        if not source.is_relative_to(work_dir) or not source.is_file():
            raise PreparationError(f"forward file is missing or escapes work path: {reference}")
        content = source.read_bytes()
        file_hash = hashlib.sha256(content)
        digest.update(reference.encode("utf-8"))
        digest.update(b"\0")
        digest.update(file_hash.digest())
        files.append(
            TransferFile(
                source=reference,
                target=(PurePosixPath(task.work_path) / path).as_posix(),
                purpose="model" if path.suffix.lower() in {".pb", ".pt", ".pth"} else "task_input",
                size_bytes=len(content),
                sha256=file_hash.hexdigest(),
            )
        )
    input_hash = digest.hexdigest()
    payload = {
        "task_id": task.task_id,
        "work_path": task.work_path,
        "profile_hash": profile.config_hash,
        "input_hash": input_hash,
        "files": [item.model_dump(mode="json") for item in files],
    }
    return TransferManifest(
        **payload,
        manifest_hash=content_hash(payload),
    )


def render_lammps_subprocess_wrapper(profile: ExecutionProfile) -> str:
    """Render the same declared container MD environment for a host controller."""
    launcher = profile.container_launcher
    if launcher is None or profile.lammps_executable is None:
        raise PreparationError("subprocess launcher requires container and LAMMPS executable")
    argv = ["srun", f"--mpi={launcher.mpi_type}", launcher.runtime, "exec"]
    for bind in launcher.binds:
        mount = f"{bind.source}:{bind.target}" + (":ro" if bind.read_only else "")
        argv.extend(("--bind", mount))
    inner = f'source {shlex.quote(launcher.container_environment_script)}; exec "$@"'
    return (
        "#!/bin/bash\nset -euo pipefail\n"
        f"source {shlex.quote(launcher.environment_script)}\n"
        f"image_path=${{{launcher.image_env_var}:?Image environment variable is unset}}\n"
        'test -f "$image_path"\n'
        f'exec {shlex.join(argv)} "$image_path" bash -lc {shlex.quote(inner)} '
        f'_ {shlex.quote(profile.lammps_executable)} "$@"\n'
    )


def validate_lammps_subprocess_wrapper(profile, work_dir: Path, forward_files) -> None:
    name = profile.container_subprocess_wrapper
    if name is None:
        return
    path = (work_dir / name).resolve()
    if name not in forward_files or not path.is_relative_to(work_dir.resolve()):
        raise PreparationError("native LAMMPS subprocess wrapper must be a frozen forward file")
    if (
        not path.is_file()
        or path.read_bytes() != render_lammps_subprocess_wrapper(profile).encode()
    ):
        raise PreparationError("LAMMPS subprocess wrapper differs from declared container launcher")


def validate_site_script(
    profile: ExecutionProfile,
    script: str,
    run_script: str,
    *,
    allow_array: bool = False,
) -> None:
    """Check only the initialization and launcher sequence declared by this profile."""
    validate_slurm_array_policy(script, allow_array=allow_array)
    purge = profile.backend_options.get("module_purge", False)
    if purge:
        purge_index = script.find("module purge")
        if purge_index < 0:
            raise PreparationError("module purge is missing from site script")
    launcher = profile.container_launcher
    if launcher is None:
        return
    source_marker = f"source {launcher.environment_script}"
    source_index = script.find(source_marker)
    if source_index < 0 or (purge and purge_index >= source_index):
        raise PreparationError("module purge must precede the site environment script")
    if profile.container_subprocess_wrapper is not None:
        # The exact forwarded child launcher is validated separately before prepare.
        return
    required = (
        "srun",
        f"--mpi={launcher.mpi_type}",
        launcher.runtime,
        launcher.image_env_var,
        launcher.container_environment_script,
    )
    if any(marker not in run_script for marker in required):
        raise PreparationError("container launcher is incomplete in generated run script")


def validate_slurm_array_policy(script: str, *, allow_array: bool = False) -> None:
    """Ordinary job approval never authorizes scheduler arrays."""
    if allow_array:
        return  # Only the separately authorized fixed-array backend uses this path.
    for line in script.splitlines():
        if not line.lstrip().startswith("#SBATCH"):
            continue
        tokens = shlex.split(line.lstrip()[len("#SBATCH") :], comments=True)
        if any(
            token == "--array"
            or token.startswith("--array=")
            or (token.startswith("-a") and not token.startswith("--"))
            for token in tokens
        ):
            raise PreparationError("Slurm array requires separate explicit strategy approval")


def readable_job_name(label: str, identity: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "-", label).strip("-._") or "materials"
    return f"{stem[:54]}-{hashlib.sha256(identity.encode()).hexdigest()[:8]}"


@dataclass(frozen=True)
class PreparedSubmission:
    machine: Any
    resources: Any
    task: Any
    submission: Any
    script_ref: str
    run_script_ref: str
    submission_ref: str
    binding_ref: str
    binding: SubmissionBinding
    work_path: str
    forward_files: tuple[str, ...]
    clean: bool = False


def execution_task_hash(task: ExecutionTask) -> str:
    payload = task.model_dump(mode="json", exclude={"approval_hash"})
    return content_hash(payload)


def execution_resources_hash(resources: ResourceRequest) -> str:
    return content_hash(resources.model_dump(mode="json"))


def execution_input_hash(work_dir: Path, files: list[str]) -> str:
    digest = hashlib.sha256()
    root = work_dir.resolve()
    for reference in files:
        path = (root / reference).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise PreparationError(f"forward file is missing or escapes work path: {reference}")
        digest.update(reference.encode("utf-8"))
        digest.update(b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


class DPDispatcherAdapter:
    def __init__(
        self,
        workspace_root: Path,
        profile: ExecutionProfile,
        *,
        project_id: str | None = None,
        root_registry: RemoteRootRegistry | None = None,
        offline_preview: bool = False,
    ) -> None:
        self.workspace_root = workspace_root.resolve()
        self.profile = profile
        self.project_id = project_id
        self.root_registry = root_registry
        self._offline_preview = offline_preview
        self._approved: dict[str, SubmissionBinding] = {}
        self._prepared: dict[str, PreparedSubmission] = {}

    def authorize(
        self,
        *,
        task: ExecutionTask,
        resources: ResourceRequest,
        preflight_hash: str,
    ) -> SubmissionBinding:
        if task.execution_profile_hash is None:
            raise PreparationError("task has no execution profile hash")
        binding = SubmissionBinding.create(
            task_hash=execution_task_hash(task),
            resources_hash=execution_resources_hash(resources),
            profile_hash=task.execution_profile_hash,
            input_hash=task.input_hash,
            preflight_hash=preflight_hash,
            approval_hash=task.approval_hash,
        )
        self._approved[task.task_id] = binding
        return binding

    def prepare(self, task: ExecutionTask, resources: ResourceRequest) -> ExecutionAttempt:
        """Prepare an attempt; opt-in previews only write local execution-preview artifacts."""
        transfer_manifest = self._validate(task, resources)
        if self._offline_preview:
            from .offline_ssh_machine import OfflineSSHMachine

            machine_options = self._machine_dict()
            try:
                machine = OfflineSSHMachine(machine_options)
            except (ValueError, RuntimeError) as exc:
                raise PreparationError(str(exc)) from exc
            # OfflineSSHMachine checks the pin and readiness without importing DPDispatcher.
            dpdispatcher = sys.modules["dpdispatcher"]
        else:
            dpdispatcher = self._load_dpdispatcher()
            machine = dpdispatcher.Machine.load_from_dict(self._machine_dict())
        source_files = list(resources.source_files)
        launcher = self.profile.container_launcher
        if launcher is not None and launcher.environment_script not in source_files:
            source_files.insert(0, launcher.environment_script)
        dp_resources = dpdispatcher.Resources(
            number_node=resources.nodes,
            cpu_per_node=resources.cpu_per_node,
            gpu_per_node=resources.gpu_per_node,
            queue_name=resources.queue,
            group_size=resources.group_size,
            custom_flags=self._custom_flags(resources, task),
            para_deg=resources.parallel_degree,
            module_list=list(resources.environment_modules),
            module_purge=self._module_purge(),
            source_list=source_files,
            envs=dict(resources.environment_values),
            kwargs=self._resource_kwargs(),
        )
        outlog = self._task_outlog()
        dp_task = dpdispatcher.Task(
            command=self._render_task_command(task.command),
            task_work_path=task.work_path,
            forward_files=list(task.forward_files),
            backward_files=list(task.backward_files),
            outlog=outlog,
            errlog="stderr.log",
        )
        submission = dpdispatcher.Submission(
            work_base=str(self.workspace_root),
            machine=machine,
            resources=dp_resources,
            task_list=[dp_task],
        )
        submission.generate_jobs()
        job = submission.belonging_jobs[0]
        script = machine.gen_script(job)
        run_script = machine.gen_script_command(job)
        validate_site_script(self.profile, script, run_script)
        submission.submission_hash = submission.get_hash()
        attempt_id = str(uuid4())
        artifact_kind = "execution-preview" if self._offline_preview else "execution"
        output_dir = self.workspace_root / "artifacts" / artifact_kind / attempt_id
        if self._offline_preview and output_dir.resolve() != output_dir:
            raise PreparationError("offline preview artifacts require a local workspace path")
        output_dir.mkdir(parents=True, exist_ok=False)
        script_path = output_dir / job.script_file_name
        script_path.write_text(
            script.replace("\r\n", "\n").replace("\r", "\n"),
            encoding="utf-8",
            newline="\n",
        )
        run_script_path = output_dir / f"{job.script_file_name}.run"
        run_script_path.write_text(
            run_script.replace("\r\n", "\n").replace("\r", "\n"),
            encoding="utf-8",
            newline="\n",
        )
        # Do not leave a stock-loadable checkpoint even if the directory is aliased.
        snapshot_name = "submission-preview.json" if self._offline_preview else "submission.json"
        submission_path = output_dir / snapshot_name
        submission_path.write_text(
            json.dumps(submission.serialize(), indent=2, default=str) + "\n",
            encoding="utf-8",
        )
        binding = self._approved[task.task_id]
        binding_path = output_dir / "submission-binding.json"
        binding_path.write_text(
            json.dumps(binding.model_dump(mode="json"), indent=2) + "\n",
            encoding="utf-8",
        )
        (output_dir / "scheduler-name.json").write_text(
            json.dumps(
                {
                    "task_id": task.task_id,
                    "run_id": task.run_id,
                    "project_id": self.project_id,
                    "attempt_id": attempt_id,
                    "job_name": self._job_name(task),
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        (output_dir / "transfer-manifest.json").write_text(
            transfer_manifest.model_dump_json(indent=2) + "\n",
            encoding="utf-8",
        )
        if not self._offline_preview:
            self._prepared[attempt_id] = PreparedSubmission(
                machine=machine,
                resources=dp_resources,
                task=dp_task,
                submission=submission,
                script_ref=script_path.relative_to(self.workspace_root).as_posix(),
                run_script_ref=run_script_path.relative_to(self.workspace_root).as_posix(),
                submission_ref=submission_path.relative_to(self.workspace_root).as_posix(),
                binding_ref=binding_path.relative_to(self.workspace_root).as_posix(),
                binding=binding,
                work_path=task.work_path,
                forward_files=tuple(task.forward_files),
            )
        walltime_hours = resources.walltime_minutes / 60
        estimate = self.profile.allocation_estimate
        allocation = ResourceAllocationSummary(
            nodes=resources.nodes,
            requested=SiteAllocationEstimate(
                cpu_per_node=resources.cpu_per_node,
                gpu_per_node=resources.gpu_per_node,
            ),
            estimated_allocated=SiteAllocationEstimate(
                cpu_per_node=max(resources.cpu_per_node, estimate.cpu_per_node if estimate else 0),
                gpu_per_node=max(resources.gpu_per_node, estimate.gpu_per_node if estimate else 0),
            ),
            basis="profile" if estimate else "request",
        )
        (output_dir / "resource-allocation.json").write_text(
            allocation.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
        return ExecutionAttempt(
            attempt_id=attempt_id,
            task_id=task.task_id,
            submission_hash=submission.submission_hash,
            job_hash=job.job_hash,
            scheduler_job_id=None,
            cluster_id=self.profile.cluster_id,
            raw_state="unsubmitted",
            normalized_state=NormalizedExecutionState.UNSUBMITTED,
            retry_index=0,
            reserved_budget=ResourceUsage(
                cpu_hours=(
                    resources.nodes * allocation.estimated_allocated.cpu_per_node * walltime_hours
                ),
                gpu_hours=(
                    resources.nodes * allocation.estimated_allocated.gpu_per_node * walltime_hours
                ),
                memory_gb_hours=resources.memory_gb * walltime_hours,
            ),
            used_budget=ResourceUsage(),
            resource_allocation=allocation,
        )

    def prepared(self, attempt_id: str) -> PreparedSubmission:
        if self._offline_preview:
            raise PreparationError("offline preview cannot expose or recover a runnable attempt")
        try:
            return self._prepared[attempt_id]
        except KeyError:
            try:
                prepared = self._recover_prepared(attempt_id)
            except (OSError, ValueError, KeyError, IndexError) as recovery_exc:
                raise PreparationError(
                    f"unknown or corrupt prepared attempt: {attempt_id}"
                ) from recovery_exc
            self._prepared[attempt_id] = prepared
            return prepared

    def checkpoint(self, attempt_id: str) -> None:
        prepared = self.prepared(attempt_id)
        target = self.workspace_root / prepared.submission_ref
        backup = target.with_suffix(target.suffix + ".bak")
        temporary = target.with_name(f".{target.name}.{uuid4().hex}.tmp")
        if target.exists():
            shutil.copy2(target, backup)
        try:
            with temporary.open("w", encoding="utf-8", newline="\n") as handle:
                handle.write(
                    json.dumps(prepared.submission.serialize(), indent=2, default=str) + "\n"
                )
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)

    def validate_prepared(self, attempt_id: str) -> None:
        prepared = self.prepared(attempt_id)
        if prepared.machine.serialize()["batch_type"] not in ("Slurm", "Shell"):
            raise PreparationError("ordinary submission cannot use an array machine")
        for job in prepared.submission.belonging_jobs:
            validate_slurm_array_policy(prepared.machine.gen_script(job))
        if "SBATCH_ARRAY_INX" in prepared.resources.envs:
            raise PreparationError("Slurm array environment requires explicit strategy approval")
        work_dir = (self.workspace_root / prepared.work_path).resolve()
        actual_hash = execution_input_hash(work_dir, list(prepared.forward_files))
        if actual_hash != prepared.binding.input_hash:
            raise PreparationError("input hash changed after preparation")
        if prepared.binding.profile_hash != self.profile.config_hash:
            raise PreparationError("execution profile changed after preparation")
        if self.profile.context_type is ContextType.SSH:
            if self.project_id is None or self.root_registry is None:
                raise PreparationError("remote root binding context is unavailable")
            self.root_registry.require_claim(self.project_id, self.profile)

    def _recover_prepared(self, attempt_id: str) -> PreparedSubmission:
        output_dir = self.workspace_root / "artifacts" / "execution" / attempt_id
        submission_path = output_dir / "submission.json"
        try:
            payload = json.loads(submission_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            backup_path = submission_path.with_suffix(submission_path.suffix + ".bak")
            payload = json.loads(backup_path.read_text(encoding="utf-8"))
        # Backend deserialization can open SSH and create the remote work root.
        # Check locally verifiable binding information before invoking it.
        binding_path = output_dir / "submission-binding.json"
        binding = SubmissionBinding.model_validate_json(binding_path.read_text(encoding="utf-8"))
        if binding.profile_hash != self.profile.config_hash:
            raise PreparationError("prepared attempt profile no longer matches active profile")
        manifest = TransferManifest.model_validate_json(
            (output_dir / "transfer-manifest.json").read_text(encoding="utf-8")
        )
        manifest_payload = manifest.model_dump(mode="json", exclude={"manifest_hash"})
        if manifest.manifest_hash != content_hash(manifest_payload):
            raise PreparationError("prepared transfer manifest hash is inconsistent")
        if (
            manifest.profile_hash != binding.profile_hash
            or manifest.input_hash != binding.input_hash
        ):
            raise PreparationError("prepared task and transfer manifest identities disagree")
        stored_machine = payload["machine"]
        if (
            stored_machine["context_type"] != self.profile.context_type.value
            or stored_machine["batch_type"] != self.profile.batch_type.value
            or stored_machine["remote_root"] != self.profile.remote_root
        ):
            raise PreparationError("prepared machine does not match active profile")
        if self.profile.context_type is ContextType.SSH:
            if self.project_id is None or self.root_registry is None:
                raise PreparationError("remote root binding context is unavailable")
            self.root_registry.require_claim(self.project_id, self.profile)
        dpdispatcher = self._load_dpdispatcher()
        # Use the backend's normalization without constructing a machine. A snapshot may
        # not replace the approved local root, SSH settings or zero-retry policy.
        expected_machine = dpdispatcher.Machine.arginfo().normalize_value(
            self._machine_dict(), trim_pattern="_*", allow_ref=False
        )
        if content_hash(stored_machine) != content_hash(expected_machine):
            raise PreparationError("prepared machine options do not match active profile")
        submission = dpdispatcher.Submission.deserialize(payload)
        # DPDispatcher 1.0.3 restores jobs, but upload() reads belonging_tasks.
        submission.belonging_tasks = [
            task for job in submission.belonging_jobs for task in job.job_task_list
        ]
        submission.submission_hash = submission.get_hash()
        submission.bind_machine(submission.machine)
        job = submission.belonging_jobs[0]
        task = job.job_task_list[0]
        if (
            manifest.work_path != task.task_work_path
            or tuple(item.source for item in manifest.files) != tuple(task.forward_files)
        ):
            raise PreparationError("prepared task and transfer manifest identities disagree")
        script_path = output_dir / job.script_file_name
        run_script_path = output_dir / f"{job.script_file_name}.run"
        return PreparedSubmission(
            machine=submission.machine,
            resources=submission.resources,
            task=task,
            submission=submission,
            script_ref=script_path.relative_to(self.workspace_root).as_posix(),
            run_script_ref=run_script_path.relative_to(self.workspace_root).as_posix(),
            submission_ref=submission_path.relative_to(self.workspace_root).as_posix(),
            binding_ref=binding_path.relative_to(self.workspace_root).as_posix(),
            binding=binding,
            work_path=task.task_work_path,
            forward_files=tuple(task.forward_files),
        )

    def _validate(self, task: ExecutionTask, resources: ResourceRequest) -> TransferManifest:
        if self._offline_preview and (
            self.profile.batch_type is not BatchType.SLURM
            or self.profile.context_type is not ContextType.SSH
        ):
            raise PreparationError("offline preview requires ordinary Slurm SSH")
        if (
            self.profile.context_type is ContextType.SSH
            and self.profile.approved_remote_root != self.profile.remote_root
        ):
            raise PreparationError(
                "SSH submission requires a confirmed remote root matching the profile"
            )
        binding = self._approved.get(task.task_id)
        if binding is None:
            raise PreparationError("task has not been approved")
        if self.profile.batch_type is not BatchType.SLURM and not (
            self.profile.batch_type is BatchType.SHELL
            and self.profile.context_type is ContextType.LOCAL
            and "inputs/local-launch.json" in task.forward_files
        ):
            raise PreparationError(
                f"DPDispatcher backend {self.profile.batch_type.value} is not validated"
            )
        if binding.approval_hash != task.approval_hash:
            raise PreparationError("approval hash does not match task")
        if binding.task_hash != execution_task_hash(task):
            raise PreparationError("approved task hash does not match current task")
        if binding.resources_hash != execution_resources_hash(resources):
            raise PreparationError("approved resource hash does not match current request")
        if binding.profile_hash != self.profile.config_hash:
            raise PreparationError("approved execution profile hash does not match active profile")
        if binding.input_hash != task.input_hash:
            raise PreparationError("approved input hash does not match current task")
        if (
            task.execution_profile_id != self.profile.profile_id
            or task.execution_profile_hash != self.profile.config_hash
        ):
            raise PreparationError("task execution profile does not match active profile")
        if resources.queue not in self.profile.queue_allowlist:
            raise PreparationError(f"queue is not approved by profile: {resources.queue}")
        if _SHELL_CONTROL.search(task.command):
            raise PreparationError("shell control or injection syntax is forbidden in command")
        work_dir = (self.workspace_root / task.work_path).resolve()
        if not work_dir.is_relative_to(self.workspace_root) or not work_dir.is_dir():
            raise PreparationError("task work path is missing or escapes workspace")
        validate_lammps_subprocess_wrapper(self.profile, work_dir, task.forward_files)
        transfer_manifest = build_transfer_manifest(self.workspace_root, task, self.profile)
        if transfer_manifest.input_hash != task.input_hash:
            raise PreparationError("input hash does not match approved forward files")
        if self.profile.context_type is ContextType.SSH:
            if self.project_id is None or self.root_registry is None:
                raise PreparationError(
                    "SSH preparation requires project identity and shared remote root registry"
                )
            if self._offline_preview or getattr(self.root_registry, "branch_id", None):
                if PROJECT_ID.fullmatch(self.project_id) is None:
                    raise PreparationError("project identity is not a safe identifier")
                self.root_registry.require_claim(self.project_id, self.profile)
            else:
                self.root_registry.claim(self.project_id, self.profile)
        return transfer_manifest

    def _machine_dict(self) -> dict[str, object]:
        options = dict(self.profile.backend_options)
        raw_retry_count = options.pop("retry_count", 0)
        if isinstance(raw_retry_count, bool) or not isinstance(raw_retry_count, int):
            raise PreparationError("backend retry_count must be an integer")
        retry_count = 0
        options.pop("custom_flags", None)
        options.pop("custom_gpu_line", None)
        options.pop("task_outlog", None)
        options.pop("module_purge", None)
        options.pop("job_name", None)
        return {
            "batch_type": self.profile.batch_type.value,
            "context_type": self.profile.context_type.value,
            "local_root": self.profile.local_root,
            "remote_root": self.profile.remote_root,
            "remote_profile": options,
            "retry_count": retry_count,
        }

    def check_environment_assets(self, observed, *, cache_root: Path | None = None) -> dict:
        """Check container files through the existing transport, without staging or scheduling."""
        if self._offline_preview:
            raise PreparationError("offline preview cannot check live environment assets")
        from .environment_assets import check_container_assets

        launcher = self.profile.container_launcher
        if launcher is None:
            return {"status": "unchanged", "reason": "no_container_launcher"}

        def run_command(command: str) -> tuple[int, bytes]:
            if self.profile.context_type is ContextType.SSH:
                from dpdispatcher.contexts.ssh_context import SSHSession

                session = next(
                    (
                        item.machine.context.ssh_session
                        for item in self._prepared.values()
                        if hasattr(item.machine.context, "ssh_session")
                    ),
                    None,
                )
                owned = session is None
                if owned:
                    session = SSHSession(**self._machine_dict()["remote_profile"])
                try:
                    session.ensure_alive()
                    _, stdout, _ = session.exec_command(command)
                    stdout.channel.settimeout(300)
                    output = stdout.read()
                    return stdout.channel.recv_exit_status(), output
                finally:
                    if owned:
                        session.close()
            import subprocess

            completed = subprocess.run(
                ["bash", "-c", command], capture_output=True, timeout=300, check=False
            )
            return completed.returncode, completed.stdout

        key = hashlib.sha256(
            (
                self.profile.cluster_id
                + str(self.profile.backend_options.get("hostname", "local"))
                + str(self.profile.backend_options.get("port", 22))
                + launcher.model_dump_json()
                + str(observed.container_image_digest)
                + str(observed.launcher_environment_hash)
            ).encode()
        ).hexdigest()
        return check_container_assets(
            launcher=launcher,
            observed=observed,
            cache_path=(cache_root or self.workspace_root / "artifacts" / "environment-assets")
            / f"{key}.json",
            run_command=run_command,
        )

    def _render_task_command(self, command: str) -> str:
        launcher = self.profile.container_launcher
        if launcher is None or self.profile.container_subprocess_wrapper is not None:
            return command
        try:
            command_argv = shlex.split(command)
        except ValueError as exc:
            raise PreparationError("task command has invalid quoting") from exc
        if not command_argv:
            raise PreparationError("task command is empty")

        launch_argv = [
            "srun",
            f"--mpi={launcher.mpi_type}",
            launcher.runtime,
            "exec",
        ]
        for bind in launcher.binds:
            mount = f"{bind.source}:{bind.target}"
            if bind.read_only:
                mount += ":ro"
            launch_argv.extend(("--bind", mount))

        inner_script = f'source {shlex.quote(launcher.container_environment_script)}; exec "$@"'
        image_variable = launcher.image_env_var
        probe_observation = "runtime_probe.sh" in command_argv
        observation_setup = ""
        if probe_observation:
            observation_setup = (
                "image_digest=$(sha256sum \"$image_path\" | cut -d ' ' -f1); "
                'export APPTAINERENV_LLM_MC_CONTAINER_IMAGE_SHA256="$image_digest"; '
                f"launcher_digest=$(sha256sum "
                f"{shlex.quote(launcher.environment_script)} | cut -d ' ' -f1); "
                'export APPTAINERENV_LLM_MC_LAUNCHER_ENVIRONMENT_SHA256="$launcher_digest"; '
            )
        shell_script = (
            f"image_path=${{{image_variable}:?{image_variable} is not set}}; "
            'test -f "$image_path"; '
            + observation_setup
            + f'exec {shlex.join(launch_argv)} "$image_path" '
            f"bash -lc {shlex.quote(inner_script)} _ {shlex.join(command_argv)}"
        )
        return f"bash -c {shlex.quote(shell_script)}"

    def _module_purge(self) -> bool:
        value = self.profile.backend_options.get("module_purge", False)
        if not isinstance(value, bool):
            raise PreparationError("backend module_purge must be a boolean")
        return value

    def _resource_kwargs(self) -> dict[str, str]:
        value = self.profile.backend_options.get("custom_gpu_line")
        if value is None:
            return {}
        if (
            not isinstance(value, str)
            or not value.startswith("#SBATCH ")
            or "\n" in value
            or "\r" in value
        ):
            raise PreparationError("backend custom_gpu_line must be one #SBATCH line")
        return {"custom_gpu_line": value}

    def _task_outlog(self) -> str:
        value = self.profile.backend_options.get("task_outlog", "stdout.log")
        if not isinstance(value, str):
            raise PreparationError("backend task_outlog must be a relative POSIX path")
        path = PurePosixPath(value)
        if path.is_absolute() or ".." in path.parts or "\\" in value or not value:
            raise PreparationError("backend task_outlog must be a relative POSIX path")
        return value

    def _job_name(self, task: ExecutionTask) -> str:
        label = self.profile.backend_options.get("job_name")
        if label is not None and (not isinstance(label, str) or not label.strip()):
            raise PreparationError("backend job_name must be a nonempty string")
        return readable_job_name(
            label or f"{self.project_id or task.run_id}-{task.task_id}",
            f"{self.project_id or task.run_id}:{task.task_id}:{task.input_hash}",
        )

    def _custom_flags(self, resources: ResourceRequest, task: ExecutionTask) -> list[str]:
        hours, minutes = divmod(resources.walltime_minutes, 60)
        memory = f"{resources.memory_gb:g}G"
        flags = [f"#SBATCH --mem={memory}", f"#SBATCH --time={hours:02d}:{minutes:02d}:00"]
        configured = self.profile.backend_options.get("custom_flags", [])
        if not isinstance(configured, list):
            raise PreparationError("backend custom_flags must be a list")
        for value in configured:
            if not isinstance(value, str) or not value.startswith("#SBATCH "):
                raise PreparationError("backend custom flag must be one #SBATCH line")
            if "\n" in value or "\r" in value:
                raise PreparationError("backend custom flag contains a newline")
            validate_slurm_array_policy(value)
            tokens = shlex.split(value[len("#SBATCH") :])
            if any(
                t.startswith("--job-name") or (t.startswith("-J") and not t.startswith("--"))
                for t in tokens
            ):
                raise PreparationError(
                    "set backend_options.job_name instead of custom job-name flags"
                )
            flags.append(value)
        if "SBATCH_ARRAY_INX" in resources.environment_values:
            raise PreparationError("Slurm array environment requires explicit strategy approval")
        flags.append(f"#SBATCH --job-name={self._job_name(task)}")
        return flags

    def _load_dpdispatcher(self) -> Any:
        runtime_home = self.workspace_root / "artifacts" / "execution-runtime"
        runtime_home.mkdir(parents=True, exist_ok=True)
        with patch.object(Path, "home", return_value=runtime_home):
            return import_module("dpdispatcher")
