"""Immutable, hash-bound research design and plan artifacts."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Callable
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Literal

from filelock import FileLock
from pydantic import ConfigDict, Field, JsonValue

from llm_materials.contracts.common import NonEmptyStr, Sha256Hex, StrictContract
from llm_materials.storage.layout import StorageLayout
from llm_materials.storage.locking import project_lock

from .approval import canonical_json, content_hash


class ResearchArtifactType(StrEnum):
    MATERIAL_DESIGN = "material_design"
    DESIGN = "design"
    PLAN = "plan"
    SUBMISSION = "submission"
    MODEL_ROUTE_OVERRIDE = "model_route_override"
    REMOTE_FUNCTION_REGISTRY = "remote_function_registry"
    CAMPAIGN_STATE = "campaign_state"
    DIFFUSION_PREPARATION = "diffusion_preparation"
    DIFFUSION_STATE = "diffusion_state"
    STRUCTURE_OPERATION = "structure_operation"
    STRUCTURE_RESULT = "structure_result"
    STRUCTURE_ACTION_APPROVAL = "structure_action_approval"
    RESEARCH_AUTHORIZATION = "research_authorization"
    RESEARCH_AUTHORIZATION_DECISION = "research_authorization_decision"
    AUTONOMY_EVENT = "autonomy_event"
    GK_FILL = "gk_fill"
    BATCH_DECISION = "batch_decision"
    PROJECT_SLOT_LIMIT = "project_slot_limit"
    SUBMISSION_SCOPE = "submission_scope"
    RESEARCH_AUTHORIZATION_USAGE = "research_authorization_usage"
    STAGE_COMPLETION = "stage_completion"
    EXECUTION_COLLECTION = "execution_collection"
    RESEARCH_CONTEXT = "research_context"


class ArtifactConflictError(RuntimeError):
    """Raised when immutable artifact identity is reused for different content."""


class ResearchArtifact(StrictContract):
    project_id: NonEmptyStr
    artifact_type: ResearchArtifactType
    version: int = Field(ge=1)
    content: dict[str, JsonValue]
    content_hash: Sha256Hex
    path: Path


class _FillReceiptArtifact(ResearchArtifact):
    """Native confirmation text participates in both grant and child digests."""

    model_config = ConfigDict(str_strip_whitespace=False)


def _artifact_model(kind: ResearchArtifactType) -> type[ResearchArtifact]:
    return _FillReceiptArtifact if kind == ResearchArtifactType.GK_FILL else ResearchArtifact


class CheckOutcome(StrictContract):
    status: Literal["passed", "failed"]
    evidence_refs: tuple[NonEmptyStr, ...] = ()
    failure_codes: tuple[NonEmptyStr, ...] = ()


class CheckReceipt(StrictContract):
    check_id: Sha256Hex
    check_name: NonEmptyStr
    dependency_hashes: dict[NonEmptyStr, Sha256Hex]
    checker_version: NonEmptyStr
    status: Literal["passed", "failed"]
    evidence_refs: tuple[NonEmptyStr, ...]
    failure_codes: tuple[NonEmptyStr, ...] = ()
    checked_at: datetime
    invalidation_reason: NonEmptyStr | None = None


class ResearchArtifactStore:
    def __init__(
        self,
        layout: StorageLayout,
        *,
        replacer: Callable[[Path, Path], None] = os.replace,
    ) -> None:
        self._layout = layout
        self._replace = replacer

    def project_directory(self, project_id: str) -> Path:
        """Return the validated project directory for operation-level locking."""
        return self._layout.project_dir(project_id)

    def run_check_once(
        self,
        project_id: str,
        check_name: str,
        *,
        dependency_hashes: dict[str, str],
        checker_version: str,
        checker: Callable[[], CheckOutcome],
        evidence_available: Callable[[str], bool] | None = None,
        force_new_version: bool = False,
    ) -> CheckReceipt:
        """Reuse a frozen local check; callers decide when dependencies need refresh."""
        identity = {
            "check_name": check_name,
            "dependency_hashes": dependency_hashes,
            "checker_version": checker_version,
        }
        check_id = content_hash(identity)
        # Keep filesystem paths short on Windows; the full digest remains in the receipt.
        directory = self._layout.project_dir(project_id) / "artifacts" / "checks" / check_id[:24]
        with project_lock(self._layout.project_dir(project_id)):
            versions = sorted(directory.glob("v*.json"))
            invalidation_reason = None
            if versions and not force_new_version:
                receipt = CheckReceipt.model_validate_json(versions[-1].read_text(encoding="utf-8"))
                if receipt.check_id != check_id or (
                    receipt.check_name != check_name
                    or receipt.dependency_hashes != dependency_hashes
                    or receipt.checker_version != checker_version
                ):
                    raise ArtifactConflictError("persisted check receipt is inconsistent")
                if evidence_available is None or all(
                    evidence_available(ref) for ref in receipt.evidence_refs
                ):
                    return receipt
                invalidation_reason = "evidence_missing"
            outcome = checker()
            receipt = CheckReceipt(
                check_id=check_id,
                check_name=check_name,
                dependency_hashes=dependency_hashes,
                checker_version=checker_version,
                status=outcome.status,
                evidence_refs=outcome.evidence_refs,
                failure_codes=outcome.failure_codes,
                checked_at=datetime.now(UTC),
                invalidation_reason=invalidation_reason,
            )
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / f"v{len(versions) + 1:06d}.json"
            self._persist_text(path, receipt.model_dump_json() + "\n")
            return receipt

    def read_latest_check(self, project_id: str, check_id: str) -> CheckReceipt | None:
        """Read the authoritative latest stored version for one frozen check ID."""
        directory = self._layout.project_dir(project_id) / "artifacts" / "checks" / check_id[:24]
        versions = sorted(
            path for path in directory.glob("v*.json") if path.stem.removeprefix("v").isdigit()
        )
        if not versions:
            return None
        try:
            receipt = CheckReceipt.model_validate_json(versions[-1].read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ArtifactConflictError("persisted check receipt is invalid") from exc
        if receipt.check_id != check_id:
            raise ArtifactConflictError("latest check receipt has a different check ID")
        return receipt

    def register_environment_check(
        self,
        project_id: str,
        receipt: CheckReceipt,
        *,
        declared_identity_hash: str | None = None,
    ) -> None:
        """Publish a pointer to an existing receipt; the artifact store remains authoritative."""
        identity_hash = receipt.dependency_hashes.get("environment_identity")
        if receipt.check_name != "md-environment-node" or identity_hash is None:
            raise ValueError("only environment receipts with an identity can be indexed")
        if self.read_latest_check(project_id, receipt.check_id) is None:
            raise ArtifactConflictError("cannot index a check receipt that is not stored")
        index_path = self._layout.root / ".llm-materials" / "environment-checks" / "index.json"
        lock_path = index_path.with_suffix(".lock")
        with FileLock(str(lock_path), timeout=10):
            if index_path.exists():
                try:
                    index = json.loads(index_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError) as exc:
                    raise ArtifactConflictError("environment check index is corrupt") from exc
                if not isinstance(index, dict) or index.get("schema_version") != 1:
                    raise ArtifactConflictError("environment check index has an unsupported schema")
                entries = index.get("entries")
                declared_entries = index.get("declared_entries", {})
                if not isinstance(entries, dict) or not isinstance(declared_entries, dict):
                    raise ArtifactConflictError("environment check index entries are invalid")
            else:
                index = {"schema_version": 1, "entries": {}, "declared_entries": {}}
                entries = index["entries"]
                declared_entries = index["declared_entries"]
            previous = entries.get(identity_hash, {})
            if not isinstance(previous, dict):
                raise ArtifactConflictError("environment check index entry is invalid")
            entries[identity_hash] = {
                "project_id": project_id,
                "check_id": receipt.check_id,
                "updated_at": receipt.checked_at.isoformat(),
                "declared_identity_hash": declared_identity_hash
                or previous.get("declared_identity_hash"),
            }
            if declared_identity_hash is not None:
                declared_entries[declared_identity_hash] = identity_hash
            index_path.parent.mkdir(parents=True, exist_ok=True)
            self._persist_text(index_path, canonical_json(index) + "\n")

    def read_environment_check(self, identity_hash: str) -> CheckReceipt | None:
        """Resolve an environment pointer and verify its authoritative receipt version."""
        result = self.read_environment_check_source(identity_hash)
        return None if result is None else result[1]

    def read_environment_check_source(self, identity_hash: str) -> tuple[str, CheckReceipt] | None:
        """Return the source project with an indexed receipt for evidence resolution."""
        index_path = self._layout.root / ".llm-materials" / "environment-checks" / "index.json"
        if not index_path.exists():
            return None
        try:
            index = json.loads(index_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ArtifactConflictError("environment check index is corrupt") from exc
        if not isinstance(index, dict) or index.get("schema_version") != 1:
            raise ArtifactConflictError("environment check index has an unsupported schema")
        entries = index.get("entries")
        if not isinstance(entries, dict):
            raise ArtifactConflictError("environment check index entries are invalid")
        entry = entries.get(identity_hash)
        if entry is None:
            return None
        if not isinstance(entry, dict):
            raise ArtifactConflictError("environment check index entry is invalid")
        project_id, check_id = entry.get("project_id"), entry.get("check_id")
        if not isinstance(project_id, str) or not isinstance(check_id, str):
            raise ArtifactConflictError("environment check index target is invalid")
        receipt = self.read_latest_check(project_id, check_id)
        if (
            receipt is None
            or receipt.check_name != "md-environment-node"
            or receipt.dependency_hashes.get("environment_identity") != identity_hash
        ):
            raise ArtifactConflictError("environment check index target does not match receipt")
        return project_id, receipt

    def read_environment_check_for_declared_source(
        self, declared_identity_hash: str
    ) -> tuple[str, CheckReceipt] | None:
        """Find newest candidate; caller still verifies full identity and evidence."""
        index_path = self._layout.root / ".llm-materials" / "environment-checks" / "index.json"
        if not index_path.exists():
            return None
        try:
            index = json.loads(index_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ArtifactConflictError("environment check index is corrupt") from exc
        if not isinstance(index, dict) or index.get("schema_version") != 1:
            raise ArtifactConflictError("environment check index has an unsupported schema")
        entries = index.get("entries")
        if not isinstance(entries, dict):
            raise ArtifactConflictError("environment check index entries are invalid")
        declared_entries = index.get("declared_entries", {})
        if not isinstance(declared_entries, dict):
            raise ArtifactConflictError("environment check declared index is invalid")
        indexed_identity = declared_entries.get(declared_identity_hash)
        if indexed_identity is not None:
            if not isinstance(indexed_identity, str):
                raise ArtifactConflictError("environment declared index target is invalid")
            result = self.read_environment_check_source(indexed_identity)
            if result is None:
                raise ArtifactConflictError("environment declared index target is missing")
            project_id, receipt = result
            entry = entries.get(indexed_identity)
            if (
                not isinstance(entry, dict)
                or entry.get("declared_identity_hash") != declared_identity_hash
            ):
                raise ArtifactConflictError("environment declared index target has changed")
            if project_id != entry.get("project_id"):
                raise ArtifactConflictError("environment declared index owner does not match")
            return result
        candidates = [
            (identity, entry)
            for identity, entry in entries.items()
            if isinstance(entry, dict)
            and entry.get("declared_identity_hash") == declared_identity_hash
        ]
        candidates.sort(key=lambda pair: str(pair[1].get("updated_at", "")), reverse=True)
        for identity_hash, entry in candidates:
            result = self.read_environment_check_source(identity_hash)
            if result is not None:
                project_id, receipt = result
                if project_id != entry.get("project_id"):
                    raise ArtifactConflictError("environment selector points to a different owner")
                return result
        return None

    def next_version(
        self,
        project_id: str,
        artifact_type: ResearchArtifactType,
    ) -> int:
        directory = self._layout.project_dir(project_id) / "artifacts" / artifact_type.value
        versions = (
            [
                int(path.stem.removeprefix("v"))
                for path in directory.glob("v*.json")
                if path.stem.removeprefix("v").isdigit()
            ]
            if directory.exists()
            else []
        )
        return max(versions, default=0) + 1

    def read(
        self,
        project_id: str,
        artifact_type: ResearchArtifactType,
        version: int,
    ) -> ResearchArtifact | None:
        path = self._layout.artifact_file(project_id, artifact_type.value, version)
        if not path.exists():
            return None
        try:
            envelope = json.loads(path.read_text(encoding="utf-8"))
            content = envelope["content"]
            digest = content_hash(content)
            if (
                envelope["project_id"] != project_id
                or envelope["artifact_type"] != artifact_type.value
                or envelope["version"] != version
                or envelope["content_hash"] != digest
            ):
                raise ArtifactConflictError("persisted artifact envelope is inconsistent")
            return _artifact_model(artifact_type)(
                project_id=project_id,
                artifact_type=artifact_type,
                version=version,
                content=content,
                content_hash=digest,
                path=path,
            )
        except (KeyError, TypeError, json.JSONDecodeError) as exc:
            raise ArtifactConflictError("persisted artifact is invalid") from exc

    def write(
        self,
        project_id: str,
        artifact_type: ResearchArtifactType,
        version: int,
        content: dict[str, JsonValue],
    ) -> ResearchArtifact:
        with project_lock(self._layout.project_dir(project_id)):
            return self._write_unlocked(project_id, artifact_type, version, content)

    def write_next(
        self,
        project_id: str,
        artifact_type: ResearchArtifactType,
        content: dict[str, JsonValue],
    ) -> ResearchArtifact:
        """Allocate and persist one version under the same project lock."""
        with project_lock(self._layout.project_dir(project_id)):
            version = self.next_version(project_id, artifact_type)
            return self._write_unlocked(project_id, artifact_type, version, content)

    def _write_unlocked(
        self,
        project_id: str,
        artifact_type: ResearchArtifactType,
        version: int,
        content: dict[str, JsonValue],
    ) -> ResearchArtifact:
        if version < 1:
            raise ValueError("artifact version must be positive")
        path = self._layout.artifact_file(project_id, artifact_type.value, version)
        digest = content_hash(content)
        artifact = _artifact_model(artifact_type)(
            project_id=project_id,
            artifact_type=artifact_type,
            version=version,
            content=content,
            content_hash=digest,
            path=path,
        )
        envelope = {
            "project_id": project_id,
            "artifact_type": artifact_type.value,
            "version": version,
            "content_hash": digest,
            "content": content,
        }
        serialized = canonical_json(envelope) + "\n"
        if path.exists():
            existing = json.loads(path.read_text(encoding="utf-8"))
            if existing.get("content_hash") != digest:
                raise ArtifactConflictError("artifact version already has different content")
            return artifact

        path.parent.mkdir(parents=True, exist_ok=True)
        self._persist_text(path, serialized)
        return artifact

    def _persist_text(self, path: Path, serialized: str) -> None:
        # Keep the pending basename short even when the final path is near MAX_PATH.
        descriptor, name = tempfile.mkstemp(prefix=".a-", suffix=".tmp", dir=path.parent)
        temporary = Path(name)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
                stream.write(serialized)
            self._replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
