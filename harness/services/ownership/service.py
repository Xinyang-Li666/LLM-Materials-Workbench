"""Ownership registration, recovery and P0-02 identity resolution."""

import hashlib
import json
import os
import re
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, NotRequired, Protocol, TypedDict, TypeGuard, cast

from .store import (
    Binding,
    ExactManifest,
    ExecutionLedgerRef,
    Kernel,
    OwnershipStore,
    RegistryRecord,
    RegistryTransaction,
    StoreUnavailable,
)

SCHEMA_VERSION = 1
SHA256 = re.compile(r"[0-9a-f]{64}")

ERRORS = {
    "UNSUPPORTED_SCHEMA_VERSION": ("请求的身份合同版本未受支持。", "使用双方支持的版本 1。"),
    "MISSING_IDENTITY": ("请求缺少稳定身份字段。", "从权威登记或原批次记录补齐字段。"),
    "INVALID_IDENTITY": ("身份字段无效或与原请求不一致。", "核对字段约束和原始请求。"),
    "PROJECT_NOT_FOUND": ("可信登记中查无项目。", "从原项目元数据和登记记录补证。"),
    "AMBIGUOUS_IDENTITY": ("可信登记或批次证据冲突。", "交统一登记入口核对权威记录。"),
    "BINDING_VERSION_MISMATCH": ("绑定版本与期望值不同。", "重读当前登记并复核拟执行动作。"),
    "NON_AUTHORITATIVE_ROOT": ("调用的源目录与权威根不同。", "回到权威项目入口重试。"),
    "BINDING_NOT_ACTIVE": ("登记状态不允许所请求的操作。", "核对登记状态及落盘证据。"),
    "ACCESS_DENIED": ("访问范围或实例绑定不匹配。", "核对服务端授权和实例绑定。"),
    "BATCH_MISMATCH": ("项目下查无该批次绑定。", "从本项目的原冻结记录补齐批次身份。"),
    "MANIFEST_MISMATCH": ("精确清单与可信绑定不一致。", "复核原冻结清单的版本、摘要和批准。"),
    "EVIDENCE_UNAVAILABLE": ("权威证据缺失或无法读取。", "恢复原证据后按同一身份重试。"),
}


class RegistryError(RuntimeError):
    def __init__(self, code: str, *evidence_refs: str) -> None:
        self.code = code
        self.evidence_refs = evidence_refs
        super().__init__(f"{code}: {ERRORS[code][0]}")

    def receipt(self) -> dict[str, object]:
        message, remediation = ERRORS[self.code]
        return {
            "schema_version": SCHEMA_VERSION,
            "status": "rejected",
            "error": {
                "code": self.code,
                "message": message,
                "evidence_refs": list(self.evidence_refs),
                "remediation": remediation,
            },
        }


@dataclass(frozen=True)
class ResolveContext:
    """Authenticated facts provided by the trusted server for this invocation."""

    entrypoint: Kernel
    caller_instance_id: str
    operation: Literal["project_read", "batch_read", "write"]
    project_access_scope: Literal["read", "write"]
    authorized_projects: frozenset[tuple[str, str]]
    source_project_root: str | None = None


@dataclass(frozen=True)
class PersistedState:
    ref: str
    request_id: str
    input_digest: str
    binding: Binding


class SubmissionArtifact(TypedDict):
    artifact_ref: str
    project_id: str
    artifact_type: Literal["submission"]
    version: int
    content_hash: str
    content: dict[str, object]


class Identity(TypedDict):
    schema_version: int
    workspace_id: str
    project_id: str
    expected_binding_version: int
    batch_id: NotRequired[str]
    candidate_project_root: NotRequired[str]


class ResolveReceipt(TypedDict):
    schema_version: int
    status: Literal["resolved"]
    workspace_id: str
    project_id: str
    authoritative_project_root: str
    execution_ledger: ExecutionLedgerRef
    owner_kernel: Kernel
    instance_id: str
    binding_version: int
    binding_ref: str
    access_mode: Literal["read_only", "owner_write_eligible"]
    batch_id: NotRequired[str]
    exact_manifest: NotRequired[ExactManifest]


class OwnershipEvidence(Protocol):
    def read_persisted_state(self, record: RegistryRecord) -> PersistedState | None:
        """Read the committed state. None means absence has been confirmed."""
        ...

    def read_submission(
        self,
        binding: Binding,
        exact_manifest: ExactManifest,
    ) -> SubmissionArtifact | None:
        """Read the exact version through the trusted source for this project."""
        ...

    def binding_conflicts(
        self,
        workspace_id: str,
        project_id: str,
        *,
        batch_id: str | None = None,
    ) -> tuple[str, ...]:
        """Return safe references for known conflicts in trusted source records."""
        ...


def _nonempty(value: object) -> TypeGuard[str]:
    return isinstance(value, str) and bool(value.strip()) and "\x00" not in value


def _positive_integer(value: object) -> TypeGuard[int]:
    return type(value) is int and value > 0


def _digest(value: object) -> bool:
    return isinstance(value, str) and SHA256.fullmatch(value) is not None


def _absolute_path(value: object) -> TypeGuard[str]:
    return _nonempty(value) and Path(value).is_absolute()


class OwnershipService:
    def __init__(
        self,
        store: OwnershipStore,
        evidence: OwnershipEvidence,
        context: ResolveContext,
        *,
        allowed_roots: tuple[Path, ...],
    ) -> None:
        self._store = store
        self._evidence = evidence
        self._context = context
        self._allowed_roots = tuple(root.resolve(strict=True) for root in allowed_roots)

    @contextmanager
    def _transaction(self, *, write: bool = False) -> Iterator[RegistryTransaction]:
        try:
            with self._store.transaction(write=write) as tx:
                yield tx
        except StoreUnavailable:
            raise RegistryError("EVIDENCE_UNAVAILABLE", "registry:database") from None

    def register_pending(
        self, request_id: str, input_digest: str, binding: Binding
    ) -> RegistryRecord:
        if not _nonempty(request_id) or not _digest(input_digest):
            raise RegistryError("INVALID_IDENTITY", "registry:request-id-or-digest")
        with self._transaction(write=True) as tx:
            record = tx.request(request_id)
            if record is not None:
                if record.input_digest != input_digest:
                    raise RegistryError("INVALID_IDENTITY", "registry:request-digest")
                return record
            binding = self._validated_binding(binding)
            return tx.insert_pending(
                request_id,
                input_digest,
                binding,
                project_root_key=os.path.normcase(binding["authoritative_project_root"]),
                data_directory_key=os.path.normcase(binding["data_directory"]),
            )

    def activate(
        self,
        request_id: str,
        persisted_state_ref: str,
        expected_binding_version: int,
    ) -> RegistryRecord:
        if not _nonempty(persisted_state_ref):
            raise RegistryError("INVALID_IDENTITY", "registry:persisted-state-ref")
        with self._transaction(write=True) as tx:
            record = self._pending_request(tx, request_id, expected_binding_version)
            state = self._persisted_state(record)
            if state is None:
                raise RegistryError("EVIDENCE_UNAVAILABLE", "registry:persisted-state")
            if (
                state.ref != persisted_state_ref
                or state.request_id != record.request_id
                or state.input_digest != record.input_digest
                or state.binding != record.binding
            ):
                raise RegistryError("INVALID_IDENTITY", "registry:persisted-state-binding")
            binding = record.binding
            self._check_binding_paths(binding)
            self._check_conflicts(binding["workspace_id"], binding["project_id"])
            if tx.has_active_conflict(request_id):
                raise RegistryError("ACCESS_DENIED", "registry:active-binding-conflict")
            return tx.transition_pending(
                request_id,
                version=expected_binding_version,
                state="active",
                reference=persisted_state_ref,
            )

    def scan_pending(self) -> tuple[RegistryRecord, ...]:
        with self._transaction() as tx:
            return tx.scan_pending()

    def revoke_pending(
        self,
        request_id: str,
        expected_binding_version: int,
        revocation_ref: str,
    ) -> RegistryRecord:
        if not _nonempty(revocation_ref):
            raise RegistryError("INVALID_IDENTITY", "registry:revocation-ref")
        with self._transaction(write=True) as tx:
            record = self._pending_request(tx, request_id, expected_binding_version)
            if self._persisted_state(record) is not None:
                raise RegistryError("BINDING_NOT_ACTIVE", "registry:persisted-state-present")
            return tx.transition_pending(
                request_id,
                version=expected_binding_version,
                state="revoked",
                reference=revocation_ref,
            )

    def resolve(self, identity: Mapping[str, object]) -> ResolveReceipt | dict[str, object]:
        try:
            validated = self._validate_identity(identity)
            with self._transaction(write=self._context.operation == "write") as tx:
                receipt = self._resolve(tx, validated)
            return receipt
        except RegistryError as exc:
            return exc.receipt()

    @contextmanager
    def write_guard(
        self,
        identity: Mapping[str, object],
        *,
        artifact_version: int,
        content_hash: str,
    ) -> Iterator[ResolveReceipt]:
        """Recheck ownership and the action's exact manifest at the MCP write boundary."""
        if self._context.operation != "write":
            raise RegistryError("ACCESS_DENIED", "identity:operation")
        validated = self._validate_identity(identity)
        with self._transaction(write=True) as tx:
            receipt = self._resolve(tx, validated)
            manifest = receipt["exact_manifest"]
            if (
                not _positive_integer(artifact_version)
                or artifact_version != manifest["artifact_version"]
                or content_hash != manifest["content_hash"]
            ):
                raise RegistryError("MANIFEST_MISMATCH", "identity:action-manifest")
            yield receipt

    @staticmethod
    def _pending_request(
        tx: RegistryTransaction,
        request_id: str,
        expected_version: int,
    ) -> RegistryRecord:
        if not _nonempty(request_id) or not _positive_integer(expected_version):
            raise RegistryError("INVALID_IDENTITY", "registry:request-id-or-version")
        record = tx.request(request_id)
        if record is None:
            raise RegistryError("PROJECT_NOT_FOUND", "registry:request")
        if record.binding["binding_version"] != expected_version:
            raise RegistryError("BINDING_VERSION_MISMATCH", record.binding["binding_ref"])
        if record.binding_state != "pending":
            raise RegistryError("BINDING_NOT_ACTIVE", record.binding["binding_ref"])
        return record

    def _persisted_state(self, record: RegistryRecord) -> PersistedState | None:
        try:
            return self._evidence.read_persisted_state(record)
        except (OSError, TypeError, ValueError):
            raise RegistryError("EVIDENCE_UNAVAILABLE", "registry:persisted-state") from None

    def _canonical_path(self, value: str, *, directory: bool) -> Path:
        path = Path(value).resolve(strict=directory)
        if directory and not path.is_dir():
            raise NotADirectoryError
        if not any(path.is_relative_to(root) for root in self._allowed_roots):
            raise PermissionError
        return path

    def _validated_binding(self, binding: Binding) -> Binding:
        if not isinstance(binding, dict):
            raise RegistryError("INVALID_IDENTITY", "binding:fields")
        for key in ("workspace_id", "project_id", "instance_id", "binding_ref"):
            if not _nonempty(binding.get(key)):
                raise RegistryError("INVALID_IDENTITY", f"binding:{key}")
        if (
            set(binding) - Binding.__annotations__.keys()
            or binding.get("owner_kernel") not in ("dsh", "llm_materials")
            or not _positive_integer(binding.get("binding_version"))
        ):
            raise RegistryError("INVALID_IDENTITY", "binding:fields")
        if (binding["owner_kernel"] == "dsh" or "progress_session_id" in binding) and not _nonempty(
            binding.get("progress_session_id")
        ):
            raise RegistryError("INVALID_IDENTITY", "binding:progress_session_id")
        ledger = binding.get("execution_ledger")
        if (
            not isinstance(ledger, dict)
            or set(ledger) != {"kind", "path"}
            or ledger["kind"] != "sqlite"
            or not _absolute_path(ledger["path"])
        ):
            raise RegistryError("INVALID_IDENTITY", "binding:execution_ledger")
        for key in ("authoritative_project_root", "data_directory"):
            if not _absolute_path(binding.get(key)):
                raise RegistryError("INVALID_IDENTITY", f"binding:{key}")
        batches = binding.get("batches")
        if not isinstance(batches, dict):
            raise RegistryError("INVALID_IDENTITY", "binding:batches")
        for batch_id, manifest in batches.items():
            if (
                not _nonempty(batch_id)
                or not isinstance(manifest, dict)
                or set(manifest) != ExactManifest.__annotations__.keys()
                or manifest["artifact_type"] != "submission"
                or manifest["algorithm"] != "sha256"
                or not _positive_integer(manifest["artifact_version"])
                or not _digest(manifest["content_hash"])
                or not _nonempty(manifest["artifact_ref"])
            ):
                raise RegistryError("INVALID_IDENTITY", "binding:exact-manifest")
        normalized = deepcopy(binding)
        project_root, data_dir, ledger_path = self._binding_paths(binding, project_exists=False)
        normalized["authoritative_project_root"] = str(project_root)
        normalized["data_directory"] = str(data_dir)
        normalized["execution_ledger"]["path"] = str(ledger_path)
        return normalized

    def _binding_paths(
        self,
        binding: Binding,
        *,
        project_exists: bool = True,
    ) -> tuple[Path, Path, Path]:
        try:
            return (
                self._canonical_path(
                    binding["authoritative_project_root"], directory=project_exists
                ),
                self._canonical_path(binding["data_directory"], directory=True),
                self._canonical_path(binding["execution_ledger"]["path"], directory=False),
            )
        except (OSError, ValueError, RuntimeError):
            raise RegistryError("EVIDENCE_UNAVAILABLE", "registry:binding-paths") from None

    def _check_binding_paths(self, binding: Binding) -> Path:
        project_root, data_dir, ledger_path = self._binding_paths(binding)
        if (
            project_root != Path(binding["authoritative_project_root"])
            or data_dir != Path(binding["data_directory"])
            or ledger_path != Path(binding["execution_ledger"]["path"])
        ):
            raise RegistryError("EVIDENCE_UNAVAILABLE", "registry:binding-paths")
        return project_root

    def _validate_identity(self, identity: Mapping[str, object]) -> Identity:
        if not isinstance(identity, Mapping):
            raise RegistryError("INVALID_IDENTITY", "identity:request")
        if "schema_version" not in identity:
            raise RegistryError("MISSING_IDENTITY", "identity:schema_version")
        version = identity["schema_version"]
        if type(version) is not int:
            raise RegistryError("INVALID_IDENTITY", "identity:schema_version")
        if version != SCHEMA_VERSION:
            raise RegistryError(
                "UNSUPPORTED_SCHEMA_VERSION", "identity:schema_version", "contract:v1"
            )

        required = ["workspace_id", "project_id", "expected_binding_version"]
        if self._context.operation != "project_read":
            required.append("batch_id")
        for key in required:
            if key not in identity:
                raise RegistryError("MISSING_IDENTITY", f"identity:{key}")
        for key in ("workspace_id", "project_id", "batch_id"):
            if key in identity and not _nonempty(identity[key]):
                raise RegistryError("INVALID_IDENTITY", f"identity:{key}")
        if not _positive_integer(identity["expected_binding_version"]):
            raise RegistryError("INVALID_IDENTITY", "identity:expected_binding_version")
        if "candidate_project_root" in identity and not _absolute_path(
            identity["candidate_project_root"]
        ):
            raise RegistryError("INVALID_IDENTITY", "identity:candidate_project_root")
        return cast(Identity, dict(identity))

    def _check_conflicts(
        self,
        workspace_id: str,
        project_id: str,
        *,
        batch_id: str | None = None,
    ) -> None:
        try:
            conflicts = self._evidence.binding_conflicts(
                workspace_id, project_id, batch_id=batch_id
            )
        except (OSError, ValueError):
            raise RegistryError("EVIDENCE_UNAVAILABLE", "registry:source-bindings") from None
        if conflicts:
            raise RegistryError("AMBIGUOUS_IDENTITY", *conflicts)

    def _resolve(self, tx: RegistryTransaction, identity: Identity) -> ResolveReceipt:
        context = self._context
        workspace_id, project_id = identity["workspace_id"], identity["project_id"]
        pair = (workspace_id, project_id)
        write = context.operation == "write"
        if (
            pair not in context.authorized_projects
            or context.project_access_scope not in ("read", "write")
            or (write and context.project_access_scope != "write")
        ):
            raise RegistryError("ACCESS_DENIED", "identity:project-access")
        self._check_conflicts(workspace_id, project_id)
        record = tx.project(workspace_id, project_id)
        if record is None:
            raise RegistryError("PROJECT_NOT_FOUND", "registry:project")
        if record.binding_state != "active":
            raise RegistryError("BINDING_NOT_ACTIVE", "registry:binding-state")
        binding = record.binding
        if write and (context.entrypoint, context.caller_instance_id) != (
            binding["owner_kernel"],
            binding["instance_id"],
        ):
            raise RegistryError("ACCESS_DENIED", "identity:owner-instance")
        if identity["expected_binding_version"] != binding["binding_version"]:
            raise RegistryError("BINDING_VERSION_MISMATCH", binding["binding_ref"])
        project_root = self._check_binding_paths(binding)
        for candidate in (identity.get("candidate_project_root"), context.source_project_root):
            if candidate is not None:
                self._check_source_root(candidate, project_root, binding["binding_ref"])

        receipt: ResolveReceipt = {
            "schema_version": SCHEMA_VERSION,
            "status": "resolved",
            "workspace_id": workspace_id,
            "project_id": project_id,
            "authoritative_project_root": binding["authoritative_project_root"],
            "execution_ledger": binding["execution_ledger"],
            "owner_kernel": binding["owner_kernel"],
            "instance_id": binding["instance_id"],
            "binding_version": binding["binding_version"],
            "binding_ref": binding["binding_ref"],
            "access_mode": "owner_write_eligible" if write else "read_only",
        }
        if "batch_id" in identity:
            batch_id = identity["batch_id"]
            self._check_conflicts(workspace_id, project_id, batch_id=batch_id)
            receipt["batch_id"] = batch_id
            receipt["exact_manifest"] = self._verified_manifest(binding, batch_id)
        return receipt

    def _check_source_root(self, candidate: str, project_root: Path, binding_ref: str) -> None:
        refs = ("identity:candidate_project_root", binding_ref)
        if not _absolute_path(candidate):
            raise RegistryError("INVALID_IDENTITY", *refs)
        try:
            if self._canonical_path(candidate, directory=True).samefile(project_root):
                return
        except (FileNotFoundError, NotADirectoryError, PermissionError):
            pass
        except (OSError, ValueError, RuntimeError):
            raise RegistryError("EVIDENCE_UNAVAILABLE", *refs) from None
        raise RegistryError("NON_AUTHORITATIVE_ROOT", *refs)

    def _verified_manifest(self, binding: Binding, batch_id: str) -> ExactManifest:
        expected = binding["batches"].get(batch_id)
        refs = (binding["binding_ref"], "identity:batch_id")
        if expected is None:
            raise RegistryError("BATCH_MISMATCH", *refs)
        try:
            artifact = self._evidence.read_submission(binding, expected)
            if artifact is None or not isinstance(artifact["content"], dict):
                raise ValueError
            serialized = json.dumps(
                artifact["content"],
                allow_nan=False,
                ensure_ascii=False,
                separators=(",", ":"),
                sort_keys=True,
            )
            digest = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
            matches = (
                artifact["project_id"] == binding["project_id"]
                and artifact["artifact_ref"] == expected["artifact_ref"]
                and artifact["artifact_type"] == expected["artifact_type"]
                and type(artifact["version"]) is int
                and artifact["version"] == expected["artifact_version"]
                and artifact["content_hash"] == digest == expected["content_hash"]
            )
        except (KeyError, OSError, TypeError, ValueError):
            raise RegistryError("EVIDENCE_UNAVAILABLE", *refs) from None
        if not matches:
            raise RegistryError("MANIFEST_MISMATCH", *refs)
        return expected
