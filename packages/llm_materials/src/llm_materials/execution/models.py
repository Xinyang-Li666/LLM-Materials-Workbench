"""Strict, scheduler-neutral execution contracts."""

import hashlib
import json
import re
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import PurePosixPath, PureWindowsPath
from typing import Annotated, Any, Literal

from pydantic import AwareDatetime, BaseModel, Field, JsonValue, field_validator, model_validator

from llm_materials.contracts.common import NonEmptyStr, Sha256Hex, StrictContract

_ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_MPI_TYPE = re.compile(r"^[A-Za-z0-9_.+-]+$")
_SECRET_KEYS = re.compile(
    r"(^|_)(password|passwd|passphrase|token|secret|private_key|api_key)($|_)", re.I
)


class BatchType(StrEnum):
    SLURM = "Slurm"
    PBS = "PBS"
    LSF = "LSF"
    JH_UNISCHEDULER = "JHUniScheduler"
    SHELL = "Shell"
    CLOUD_SERVER = "DpCloudServer"


class ContextType(StrEnum):
    LOCAL = "LocalContext"
    SSH = "SSHContext"


class NormalizedExecutionState(StrEnum):
    UNSUBMITTED = "UNSUBMITTED"
    SUBMISSION_UNCERTAIN = "SUBMISSION_UNCERTAIN"
    WAITING = "WAITING"
    RUNNING = "RUNNING"
    COMPLETING = "COMPLETING"
    FINISHED = "FINISHED"
    FAILED = "FAILED"
    TERMINATED = "TERMINATED"
    NEEDS_ATTENTION = "NEEDS_ATTENTION"


def _json_ready(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return _json_ready(value.model_dump(mode="json"))
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (set, tuple)):
        return sorted(_json_ready(item) for item in value)
    if isinstance(value, list):
        return [_json_ready(item) for item in value]
    if isinstance(value, StrEnum):
        return value.value
    return value


def profile_config_hash(data: dict[str, object]) -> str:
    """Hash the complete non-secret profile configuration."""
    payload = {key: value for key, value in data.items() if key != "config_hash"}
    if payload.get("container_subprocess_wrapper") is None:
        payload.pop("container_subprocess_wrapper", None)
    # Preserve identities of profiles created before allocation estimates existed.
    if payload.get("allocation_estimate") is None:
        payload.pop("allocation_estimate", None)
    canonical = json.dumps(
        _json_ready(payload), sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _validate_relative_path(value: str) -> str:
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or "\\" in value:
        raise ValueError("execution paths must be relative POSIX paths without '..'")
    return value


def _validate_absolute_posix_path(value: str) -> str:
    path = PurePosixPath(value)
    if not path.is_absolute() or ".." in path.parts or "\\" in value:
        raise ValueError("path must be a normalized absolute POSIX path")
    return value


def _validate_absolute_local_path(value: str) -> str:
    """Accept native Windows or POSIX paths for local DPDispatcher staging."""
    posix = PurePosixPath(value)
    windows = PureWindowsPath(value)
    if (
        (posix.is_absolute() or windows.is_absolute())
        and ".." not in posix.parts
        and ".." not in windows.parts
    ):
        return value
    raise ValueError("path must be an absolute POSIX or Windows local path")


class BindMount(StrictContract):
    source: NonEmptyStr
    target: NonEmptyStr
    read_only: bool = False

    @field_validator("source", "target")
    @classmethod
    def require_absolute_paths(cls, value: str) -> str:
        return _validate_absolute_posix_path(value)


class ContainerLauncher(StrictContract):
    """Site-owned container launch settings, without a hard-coded image path."""

    environment_script: NonEmptyStr
    image_env_var: NonEmptyStr
    mpi_type: NonEmptyStr
    runtime: Literal["singularity", "apptainer"]
    binds: tuple[BindMount, ...]
    container_environment_script: NonEmptyStr

    @field_validator("environment_script", "container_environment_script")
    @classmethod
    def require_absolute_scripts(cls, value: str) -> str:
        return _validate_absolute_posix_path(value)

    @field_validator("image_env_var")
    @classmethod
    def require_environment_variable_name(cls, value: str) -> str:
        if not _ENV_NAME.fullmatch(value):
            raise ValueError("image environment variable name is invalid")
        return value

    @field_validator("mpi_type")
    @classmethod
    def require_safe_mpi_type(cls, value: str) -> str:
        if not _MPI_TYPE.fullmatch(value):
            raise ValueError("MPI type contains unsafe syntax")
        return value

    @field_validator("binds")
    @classmethod
    def require_unique_bind_targets(cls, values: tuple[BindMount, ...]) -> tuple[BindMount, ...]:
        targets = [item.target for item in values]
        if len(targets) != len(set(targets)):
            raise ValueError("container bind targets must be unique")
        return values


class SiteAllocationEstimate(StrictContract):
    """Known per-node allocation; does not alter scheduler requests."""

    cpu_per_node: Annotated[int, Field(ge=1, le=4096)]
    gpu_per_node: Annotated[int, Field(ge=0, le=128)]


class ResourceAllocationSummary(StrictContract):
    nodes: Annotated[int, Field(ge=1, le=1024)]
    requested: SiteAllocationEstimate
    estimated_allocated: SiteAllocationEstimate
    basis: Literal["request", "profile"]


class ExecutionProfile(StrictContract):
    profile_id: NonEmptyStr
    cluster_id: NonEmptyStr
    batch_type: BatchType
    context_type: ContextType
    local_root: NonEmptyStr
    remote_root: NonEmptyStr
    approved_remote_root: NonEmptyStr | None = None
    queue_allowlist: Annotated[list[NonEmptyStr], Field(min_length=1)]
    backend_options: dict[NonEmptyStr, JsonValue]
    credential_ref: NonEmptyStr | None
    container_launcher: ContainerLauncher | None = None
    # Host orchestration may call this frozen, native-rendered MD launcher.
    container_subprocess_wrapper: NonEmptyStr | None = None
    lammps_executable: NonEmptyStr | None = None
    allocation_estimate: SiteAllocationEstimate | None = None
    config_hash: Sha256Hex

    @field_validator("container_subprocess_wrapper")
    @classmethod
    def require_relative_subprocess_wrapper(cls, value: str | None) -> str | None:
        return _validate_relative_path(value) if value is not None else None

    @field_validator("local_root")
    @classmethod
    def require_absolute_local_path(cls, value: str) -> str:
        return _validate_absolute_local_path(value)

    @field_validator("remote_root", "approved_remote_root")
    @classmethod
    def require_absolute_server_root(cls, value: str | None) -> str | None:
        if value is None:
            return None
        path = PurePosixPath(value)
        if not path.is_absolute() or ".." in path.parts or "\\" in value:
            raise ValueError("server roots must be normalized absolute POSIX paths")
        return value

    @field_validator("queue_allowlist")
    @classmethod
    def require_unique_queues(cls, values: list[str]) -> list[str]:
        if len(values) != len(set(values)):
            raise ValueError("queue_allowlist must not contain duplicates")
        return values

    @field_validator("backend_options")
    @classmethod
    def reject_embedded_secrets(cls, values: dict[str, JsonValue]) -> dict[str, JsonValue]:
        def visit(value: JsonValue, path: str = "backend_options") -> None:
            if isinstance(value, dict):
                for key, nested in value.items():
                    if _SECRET_KEYS.search(key):
                        raise ValueError(f"secret field is forbidden at {path}.{key}")
                    visit(nested, f"{path}.{key}")
            elif isinstance(value, list):
                for index, nested in enumerate(value):
                    visit(nested, f"{path}[{index}]")

        visit(values)
        return values

    @field_validator("credential_ref")
    @classmethod
    def require_secret_reference(cls, value: str | None) -> str | None:
        if value is not None and not value.startswith(("secret://", "env://")):
            raise ValueError("credential_ref must be a secret:// or env:// reference")
        return value

    @model_validator(mode="after")
    def validate_context_and_hash(self) -> "ExecutionProfile":
        if self.container_subprocess_wrapper is not None and (
            self.container_launcher is None or self.lammps_executable is None
        ):
            raise ValueError("subprocess wrapper requires container launcher and LAMMPS executable")
        if self.context_type is ContextType.LOCAL and self.credential_ref is not None:
            raise ValueError("LocalContext must not contain a credential reference")
        if self.context_type is ContextType.SSH and self.credential_ref is None:
            raise ValueError("SSHContext requires an external credential reference")
        retry_count = self.backend_options.get("retry_count", 0)
        if retry_count != 0:
            raise ValueError(
                "DPDispatcher retry_count must be 0; every retry requires a new billed attempt"
            )
        profile_data = self.model_dump(mode="json")
        if self.container_launcher is None:
            profile_data.pop("container_launcher")
        if self.lammps_executable is None:
            profile_data.pop("lammps_executable")
        if self.approved_remote_root is None:
            profile_data.pop("approved_remote_root")
        expected = profile_config_hash(profile_data)
        if self.config_hash != expected:
            raise ValueError("config_hash does not match execution profile")
        return self


class ResourceRequest(StrictContract):
    nodes: Annotated[int, Field(ge=1, le=1024)]
    cpu_per_node: Annotated[int, Field(ge=1, le=4096)]
    gpu_per_node: Annotated[int, Field(ge=0, le=128)]
    memory_gb: Annotated[float, Field(gt=0, le=1_048_576)]
    walltime_minutes: Annotated[int, Field(ge=1, le=525_600)]
    queue: NonEmptyStr
    group_size: Annotated[int, Field(ge=1, le=100_000)]
    parallel_degree: Annotated[int, Field(ge=1, le=100_000)]
    environment_modules: list[NonEmptyStr]
    source_files: list[NonEmptyStr]
    environment_values: dict[NonEmptyStr, str]

    @field_validator("source_files")
    @classmethod
    def validate_source_files(cls, values: list[str]) -> list[str]:
        return [_validate_absolute_posix_path(value) for value in values]

    @field_validator("environment_values")
    @classmethod
    def validate_environment(cls, values: dict[str, str]) -> dict[str, str]:
        for name, value in values.items():
            if not _ENV_NAME.fullmatch(name):
                raise ValueError(f"invalid environment variable name: {name}")
            if "\n" in value or "\r" in value or "\0" in value:
                raise ValueError(f"unsafe environment variable value: {name}")
        return values


class ExecutionTask(StrictContract):
    task_id: NonEmptyStr
    run_id: NonEmptyStr
    execution_profile_id: NonEmptyStr | None = None
    execution_profile_hash: Sha256Hex | None = None
    command: NonEmptyStr
    work_path: NonEmptyStr
    forward_files: Annotated[list[NonEmptyStr], Field(min_length=1)]
    backward_files: Annotated[list[NonEmptyStr], Field(min_length=1)]
    expected_outputs: Annotated[list[NonEmptyStr], Field(min_length=1)]
    input_hash: Sha256Hex
    approval_hash: Sha256Hex
    dependencies: list[NonEmptyStr]

    @field_validator("work_path")
    @classmethod
    def validate_work_path(cls, value: str) -> str:
        return _validate_relative_path(value)

    @field_validator("forward_files", "backward_files", "expected_outputs")
    @classmethod
    def validate_file_paths(cls, values: list[str]) -> list[str]:
        normalized = [_validate_relative_path(value) for value in values]
        if len(normalized) != len(set(normalized)):
            raise ValueError("execution file lists must not contain duplicates")
        return normalized

    @model_validator(mode="after")
    def validate_outputs_and_dependencies(self) -> "ExecutionTask":
        if (self.execution_profile_id is None) is not (self.execution_profile_hash is None):
            raise ValueError("execution profile binding must be complete or absent")
        missing = set(self.expected_outputs) - set(self.backward_files)
        if missing:
            raise ValueError(f"expected outputs absent from backward_files: {sorted(missing)}")
        if self.task_id in self.dependencies:
            raise ValueError("task cannot depend on itself")
        if len(self.dependencies) != len(set(self.dependencies)):
            raise ValueError("dependencies must not contain duplicates")
        return self


class ResourceUsage(StrictContract):
    cpu_hours: Annotated[float, Field(ge=0)] = 0
    gpu_hours: Annotated[float, Field(ge=0)] = 0
    memory_gb_hours: Annotated[float, Field(ge=0)] = 0


class ExecutionAttempt(StrictContract):
    attempt_id: NonEmptyStr
    task_id: NonEmptyStr
    submission_hash: Annotated[str, Field(pattern=r"^[0-9a-f]{40}$")]
    job_hash: Annotated[str, Field(pattern=r"^[0-9a-f]{40}$")]
    scheduler_job_id: NonEmptyStr | None
    cluster_id: NonEmptyStr
    raw_state: NonEmptyStr
    normalized_state: NormalizedExecutionState
    retry_index: Annotated[int, Field(ge=0)]
    reserved_budget: ResourceUsage
    used_budget: ResourceUsage
    resource_allocation: ResourceAllocationSummary | None = None
    created_at: AwareDatetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: AwareDatetime = Field(default_factory=lambda: datetime.now(UTC))

    @model_validator(mode="after")
    def validate_timestamps(self) -> "ExecutionAttempt":
        if self.updated_at < self.created_at:
            raise ValueError("updated_at must not precede created_at")
        return self
