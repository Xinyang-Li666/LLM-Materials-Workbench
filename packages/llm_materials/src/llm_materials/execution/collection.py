"""Two-stage, checksum-verified execution artifact collection."""

import hashlib
import json
import shutil
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Annotated, Literal
from uuid import uuid4

from pydantic import AwareDatetime, Field, field_validator, model_validator

from llm_materials.contracts.common import NonEmptyStr, Sha256Hex, StrictContract
from llm_materials.execution.models import ExecutionTask


class CollectionError(RuntimeError):
    """Raised when archival or approved synchronization cannot be verified."""


def _relative_reference(value: str) -> str:
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or "\\" in value:
        raise ValueError("collection file references must be relative POSIX paths")
    return value


class CollectionRequest(StrictContract):
    attempt_id: NonEmptyStr
    scratch_root: Path
    persistent_root: Path
    summary_file: NonEmptyStr | None = None
    expected_files: Annotated[list[NonEmptyStr], Field(min_length=1)]
    diagnostic_files: list[NonEmptyStr]

    @field_validator("summary_file")
    @classmethod
    def validate_summary(cls, value: str | None) -> str | None:
        return None if value is None else _relative_reference(value)

    @field_validator("expected_files", "diagnostic_files")
    @classmethod
    def validate_files(cls, values: list[str]) -> list[str]:
        normalized = [_relative_reference(value) for value in values]
        if len(normalized) != len(set(normalized)):
            raise ValueError("collection file lists must not contain duplicates")
        return normalized

    @model_validator(mode="after")
    def summary_is_expected(self) -> "CollectionRequest":
        if self.summary_file is not None and self.summary_file not in self.expected_files:
            raise ValueError("summary_file must be one of expected_files")
        return self


class ExecutionArtifact(StrictContract):
    relative_path: NonEmptyStr
    category: Literal["output", "diagnostic"]
    sha256: Sha256Hex
    size_bytes: Annotated[int, Field(ge=0)]


class ExecutionArtifactManifest(StrictContract):
    manifest_id: Sha256Hex
    attempt_id: NonEmptyStr
    server_root: NonEmptyStr
    summary_file: NonEmptyStr | None = None
    artifacts: Annotated[list[ExecutionArtifact], Field(min_length=1)]
    archive_completed: bool
    created_at: AwareDatetime


class LocalSyncReceipt(StrictContract):
    manifest_id: Sha256Hex
    local_root: NonEmptyStr
    synced_files: list[NonEmptyStr]
    server_only_files: list[NonEmptyStr]
    created_at: AwareDatetime


def _default_copy(source: Path, target: Path) -> None:
    shutil.copy2(source, target)


class ResultCollector:
    def __init__(self, *, copy_file: Callable[[Path, Path], None] = _default_copy) -> None:
        self.copy_file = copy_file

    def archive_server(
        self, request: CollectionRequest, *, diagnostics_only: bool = False
    ) -> ExecutionArtifactManifest:
        scratch = request.scratch_root.resolve()
        if not scratch.is_dir():
            raise CollectionError("scratch root does not exist")
        references = list(dict.fromkeys([*request.expected_files, *request.diagnostic_files]))
        sources = {reference: self._source(scratch, reference) for reference in references}
        missing = [reference for reference, path in sources.items() if not path.is_file()]
        if missing and not diagnostics_only:
            raise CollectionError(f"missing expected or diagnostic files: {missing}")
        if diagnostics_only:
            references = [reference for reference in references if reference not in missing]
            if not references:
                raise CollectionError("no available diagnostic files")
        summary_file = None if diagnostics_only else request.summary_file
        if summary_file is not None:
            self._validate_summary(sources[request.summary_file])

        persistent = request.persistent_root.resolve()
        persistent.mkdir(parents=True, exist_ok=True)
        archive_id = f"{request.attempt_id}-{uuid4().hex[:12]}"
        incomplete = persistent / f"{archive_id}.incomplete"
        final = persistent / archive_id
        incomplete.mkdir(parents=False, exist_ok=False)
        artifacts: list[ExecutionArtifact] = []
        output_set = set() if diagnostics_only else set(request.expected_files)
        for reference in references:
            source = sources[reference]
            target = incomplete / Path(*PurePosixPath(reference).parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            self.copy_file(source, target)
            source_hash = self._file_hash(source)
            target_hash = self._file_hash(target)
            if source_hash != target_hash:
                raise CollectionError(f"checksum mismatch after archiving {reference}")
            artifacts.append(
                ExecutionArtifact(
                    relative_path=reference,
                    category="output" if reference in output_set else "diagnostic",
                    sha256=source_hash,
                    size_bytes=target.stat().st_size,
                )
            )
        created_at = datetime.now(UTC)
        payload = {
            "attempt_id": request.attempt_id,
            "server_root": str(final),
            "summary_file": summary_file,
            "artifacts": [item.model_dump(mode="json") for item in artifacts],
            "archive_completed": True,
            "created_at": created_at.isoformat(),
        }
        manifest_id = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        manifest = ExecutionArtifactManifest(
            manifest_id=manifest_id,
            attempt_id=request.attempt_id,
            server_root=str(final),
            summary_file=summary_file,
            artifacts=artifacts,
            archive_completed=True,
            created_at=created_at,
        )
        (incomplete / "manifest.json").write_text(
            json.dumps(manifest.model_dump(mode="json"), indent=2) + "\n",
            encoding="utf-8",
        )
        incomplete.replace(final)
        (final / "archive-completed.json").write_text(
            json.dumps(
                {
                    "event": "archive_completed",
                    "attempt_id": request.attempt_id,
                    "manifest_id": manifest_id,
                    "occurred_at": created_at.isoformat(),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        return manifest

    def sync_local(
        self,
        manifest: ExecutionArtifactManifest,
        local_root: Path,
        *,
        approved_files: list[str],
        max_file_bytes: int,
    ) -> LocalSyncReceipt:
        if max_file_bytes < 0:
            raise CollectionError("max_file_bytes must be non-negative")
        server_root = Path(manifest.server_root).resolve()
        marker = server_root / "archive-completed.json"
        if not marker.is_file():
            raise CollectionError("server archive has no completion event")
        known = {artifact.relative_path: artifact for artifact in manifest.artifacts}
        unknown = sorted(set(approved_files) - set(known))
        if unknown:
            raise CollectionError(f"approved file is not archived: {unknown}")
        destination = local_root.resolve()
        destination.mkdir(parents=True, exist_ok=True)
        synced: list[str] = []
        server_only: list[str] = []
        for reference in approved_files:
            artifact = known[reference]
            source = self._source(server_root, reference)
            if not source.is_file() or self._file_hash(source) != artifact.sha256:
                raise CollectionError(f"server artifact checksum mismatch: {reference}")
            if artifact.size_bytes > max_file_bytes:
                server_only.append(reference)
                continue
            target = destination / Path(*PurePosixPath(reference).parts)
            if target.exists():
                raise CollectionError(f"local sync target already exists: {reference}")
            target.parent.mkdir(parents=True, exist_ok=True)
            self.copy_file(source, target)
            if self._file_hash(target) != artifact.sha256:
                raise CollectionError(f"local artifact checksum mismatch: {reference}")
            synced.append(reference)
        return LocalSyncReceipt(
            manifest_id=manifest.manifest_id,
            local_root=str(destination),
            synced_files=synced,
            server_only_files=server_only,
            created_at=datetime.now(UTC),
        )


    @staticmethod
    def _source(root: Path, reference: str) -> Path:
        path = (root / Path(*PurePosixPath(reference).parts)).resolve()
        if not path.is_relative_to(root):
            raise CollectionError(f"collection path escapes root: {reference}")
        return path

    @staticmethod
    def _file_hash(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    @staticmethod
    def _validate_summary(path: Path) -> None:
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise CollectionError("summary file must contain valid UTF-8 JSON") from exc
        if not isinstance(value, dict):
            raise CollectionError("summary file must contain a JSON object")


def collection_request_for_task(
    task: ExecutionTask,
    *,
    attempt_id: str,
    scratch_base: Path,
    persistent_root: Path,
    diagnostic_files: list[str] | None = None,
    summary_file: str | None = None,
) -> CollectionRequest:
    """Map one execution contract to its actual task output directory."""
    diagnostics = list(diagnostic_files or [])
    unknown = set(diagnostics) - set(task.backward_files)
    if unknown:
        raise CollectionError(f"diagnostic files absent from backward_files: {sorted(unknown)}")
    if summary_file is not None and summary_file not in task.expected_outputs:
        raise CollectionError("summary file must be an expected task output")
    base = scratch_base.resolve()
    task_root = (base / Path(*PurePosixPath(task.work_path).parts)).resolve()
    if not task_root.is_relative_to(base):
        raise CollectionError("task work path escapes scratch base")
    return CollectionRequest(
        attempt_id=attempt_id,
        scratch_root=task_root,
        persistent_root=persistent_root,
        summary_file=summary_file,
        expected_files=list(task.expected_outputs),
        diagnostic_files=diagnostics,
    )
