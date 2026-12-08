"""Pure conversion from approved R2SCAN manifests to execution contracts."""

from __future__ import annotations

import hashlib
import json
import shlex
from pathlib import Path, PurePosixPath
from typing import Any

from llm_materials.execution.dispatcher import execution_input_hash
from llm_materials.execution.models import ExecutionProfile, ExecutionTask

from .models import R2ScanStageManifest

_MD_FORWARD_FILES = (
    "in.lammps",
    "init_conf.lmp",
    "potential.mod",
    "task-manifest.json",
)


def _input_hash(manifest: R2ScanStageManifest) -> str:
    payload = [
        {
            "role": item.role,
            "size_bytes": item.size_bytes,
            "sha256": item.sha256,
            "source_kind": item.source_kind,
            "private_ref": item.private_ref,
        }
        for item in sorted(manifest.inputs, key=lambda value: value.role)
    ]
    encoded = json.dumps(
        payload,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def prepare_stage_tasks(
    manifest: R2ScanStageManifest,
    *,
    profile: ExecutionProfile,
) -> tuple[ExecutionTask, ...]:
    """Build one stable task without preparing or submitting it."""
    if (
        manifest.execution_profile_id != profile.profile_id
        or manifest.execution_profile_hash != profile.config_hash
        or manifest.function.resource_profile_ref != f"profile://{profile.profile_id}"
    ):
        raise ValueError("execution profile identity does not match approved manifest")

    suffix = manifest.content_hash[:16]
    task = ExecutionTask(
        task_id=f"{manifest.stage.value}-{suffix}",
        run_id=f"{manifest.project_id}-{suffix}",
        execution_profile_id=profile.profile_id,
        execution_profile_hash=profile.config_hash,
        command=shlex.join(manifest.command),
        work_path=manifest.work_path,
        forward_files=list(manifest.forward_files),
        backward_files=list(manifest.backward_files),
        expected_outputs=list(manifest.expected_outputs),
        input_hash=_input_hash(manifest),
        approval_hash=manifest.approval_hash,
        dependencies=[],
    )
    return (task,)


def prepare_md_package_tasks(
    *,
    package_root: Path,
    queue_path: Path,
    manifest_path: Path,
    profile: ExecutionProfile,
    approval_hash: str,
    command: str,
    backward_files: tuple[str, ...],
    expected_outputs: tuple[str, ...],
) -> tuple[ExecutionTask, ...]:
    """Map an already generated, frozen MD package into execution contracts."""
    root = package_root.resolve()
    queue = queue_path.resolve()
    manifest_file = manifest_path.resolve()
    if not queue.is_relative_to(root) or not manifest_file.is_relative_to(root):
        raise ValueError("package manifest and queue must be inside package_root")
    manifest = _json_object(manifest_file)
    if _file_hash(queue) != manifest.get("production_queue_sha256"):
        raise ValueError("production queue hash mismatch")
    rows = [
        _json_line(line, line_number=index)
        for index, line in enumerate(queue.read_text(encoding="utf-8").splitlines(), 1)
        if line.strip()
    ]
    if len(rows) != manifest.get("task_count"):
        raise ValueError("production queue task count mismatch")
    batch_id = manifest.get("batch_id")
    if not isinstance(batch_id, str) or not batch_id.strip():
        raise ValueError("batch manifest has no batch_id")

    tasks: list[ExecutionTask] = []
    seen: set[str] = set()
    for expected_index, row in enumerate(rows, 1):
        if row.get("queue_index") != expected_index:
            raise ValueError("production queue indices must be contiguous and ordered")
        task_id = row.get("task_id")
        work_name = row.get("work_path")
        if not isinstance(task_id, str) or not task_id or task_id in seen:
            raise ValueError("production queue contains an invalid or duplicate task_id")
        if not isinstance(work_name, str):
            raise ValueError("production queue task has no work_path")
        relative_work = PurePosixPath("tasks") / PurePosixPath(work_name)
        if relative_work.is_absolute() or ".." in relative_work.parts:
            raise ValueError("production queue work_path is unsafe")
        work_dir = (root / Path(*relative_work.parts)).resolve()
        if not work_dir.is_relative_to(root) or not work_dir.is_dir():
            raise ValueError(f"task work directory is missing: {task_id}")
        generated = row.get("generated_sha256")
        if not isinstance(generated, dict):
            raise ValueError(f"task has no generated file hashes: {task_id}")
        for name in _MD_FORWARD_FILES:
            expected_hash = generated.get(name)
            path = work_dir / name
            if not isinstance(expected_hash, str) or not path.is_file():
                raise ValueError(f"task input is missing: {task_id}/{name}")
            if _file_hash(path) != expected_hash:
                raise ValueError(f"task input hash mismatch: {task_id}/{name}")
        seen.add(task_id)
        tasks.append(
            ExecutionTask(
                task_id=task_id,
                run_id=batch_id,
                execution_profile_id=profile.profile_id,
                execution_profile_hash=profile.config_hash,
                command=command,
                work_path=relative_work.as_posix(),
                forward_files=list(_MD_FORWARD_FILES),
                backward_files=list(backward_files),
                expected_outputs=list(expected_outputs),
                input_hash=execution_input_hash(work_dir, list(_MD_FORWARD_FILES)),
                approval_hash=approval_hash,
                dependencies=[],
            )
        )
    return tuple(tasks)


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid JSON file: {path.name}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"JSON file must contain an object: {path.name}")
    return value


def _json_line(line: str, *, line_number: int) -> dict[str, Any]:
    try:
        value = json.loads(line)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid queue JSON at line {line_number}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"queue line {line_number} must contain an object")
    return value
