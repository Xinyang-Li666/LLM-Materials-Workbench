"""Thin adapter to the existing SciCrucible P03 calculation publication entry points."""

import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from llm_materials.knowledge.contracts import (
    ArtifactRef,
    PrepareCalculationPayload,
    PublishCalculationPayload,
    QueryPayload,
    SciCrucibleRequest,
    SciCrucibleResult,
    StageCalculationPayload,
)
from llm_materials.knowledge.scicrucible import SciCrucibleClient

from ..mcp import (
    ACTION_FIELDS,
    Action,
    CallContext,
    Capability,
    Json,
    ProjectAccess,
    Rejection,
    WriteAuthority,
    receipt,
    require_fields,
    require_ref,
    scoped_path,
)
from ..ownership.service import ResolveReceipt

PUBLISH = "materials.scicrucible.publish"
CAPABILITIES = {PUBLISH: Capability("scicrucible", "scicrucible:publish", write=True)}
_NATIVE_PAYLOADS = {
    "prepare_calculation": PrepareCalculationPayload,
    "stage_calculation": StageCalculationPayload,
    "publish_calculation": PublishCalculationPayload,
    "query": QueryPayload,
}


class CalculationPublisher:
    """Call P03 with native contracts and a host-bound project artifact root and dataset."""

    def __init__(self, client: SciCrucibleClient, artifact_root: Path, dataset: Path) -> None:
        self._client = client
        self.artifact_root = scoped_path(artifact_root, artifact_root)
        self.dataset = scoped_path(dataset, dataset)

    def _validate(self, request: SciCrucibleRequest, action: str) -> None:
        if request.action != action or not isinstance(request.payload, _NATIVE_PAYLOADS[action]):
            raise Rejection("INVALID_PARAMETER", "publication:native-action")
        root = self.artifact_root
        if request.artifact_root != root and not (
            action == "query" and request.artifact_root is None
        ):
            raise Rejection("ACCESS_DENIED", "publication:artifact-root")
        payload = request.payload
        if (
            hasattr(payload, "dataset")
            and scoped_path(payload.dataset, self.dataset) != self.dataset
        ):
            raise Rejection("ACCESS_DENIED", "publication:dataset")
        for field in ("prepared_dir", "feedback_package", "source_root", "output_dir"):
            path = getattr(payload, field, None)
            if path is not None:
                scoped_path(path, root)
                if field == "output_dir" and path == root:
                    raise Rejection("ACCESS_DENIED", "publication:output-dir")
        for value in vars(payload).values():
            if isinstance(value, ArtifactRef):
                scoped_path(root / value.relative_path, root)
                try:
                    value.resolve(root)
                except ValueError:
                    raise Rejection("DIGEST_MISMATCH", "publication:artifact") from None
                except OSError:
                    raise Rejection("EVIDENCE_UNAVAILABLE", "publication:artifact") from None
        binding = self._client.binding
        if binding.status == "available":
            if (
                binding.root is None
                or not binding.root.is_absolute()
                or not binding.python.is_absolute()
            ):
                raise Rejection("CAPABILITY_UNAVAILABLE", "publication:fixed-entrypoint")
            scoped_path(binding.python, binding.python)
            for script in ("material_dataset.py", "research_materials.py"):
                scoped_path(binding.root / "scripts" / script, binding.root)

    def _execute(
        self,
        request: SciCrucibleRequest,
        *,
        timeout: float | None = None,
    ) -> SciCrucibleResult:
        client = self._client
        if timeout is not None:
            client = SciCrucibleClient(
                client.binding,
                runner=client.runner,
                timeout=min(client.timeout, timeout),
            )
        return client.execute(request, workspace=self.artifact_root)

    def prepare(self, request: SciCrucibleRequest) -> SciCrucibleResult:
        """Create or reuse the native candidate in the project workspace."""
        self._validate(request, "prepare_calculation")
        return self._execute(request)

    def confirm(
        self,
        request: SciCrucibleRequest,
        verify_confirmation: Callable[[SciCrucibleRequest], None],
    ) -> SciCrucibleResult:
        """Stage the frozen native batch with a host-verified human confirmation."""
        self._validate(request, "stage_calculation")
        verify_confirmation(request)
        return self._execute(request)

    def reread(self, request: SciCrucibleRequest) -> SciCrucibleResult:
        """Read the committed records by their exact IDs through the native query entry point."""
        self._validate(request, "query")
        ids = request.payload.record_ids
        if not ids or any(record_id.startswith("-") or "\x00" in record_id for record_id in ids):
            raise Rejection("INVALID_PARAMETER", "publication:record-ids")
        return self._execute(request)


@dataclass(frozen=True, slots=True)
class FrozenPublication:
    """Native request resolved from the approved P03 batch and the original budget binding."""

    request: SciCrucibleRequest
    authority_ref: str
    reservation_ref: str | None = None


@dataclass(frozen=True, slots=True)
class PublishedRecord:
    action_id: str
    attempt_id: str
    input_digest: str
    authority_ref: str
    reservation_ref: str | None
    publication_ref: str | None = None
    native_ref: str | None = None
    external_writes: int | None = None
    error_code: str | None = None


class PublicationAuthority(Protocol):
    """Bind the original approval, claim and receipt readers at assembly time."""

    def authorize(
        self,
        request: Json,
        context: CallContext,
        binding: ResolveReceipt,
    ) -> FrozenPublication:
        """Verify committed approval, exact batch/target/attempt, budget and artifact digest."""
        ...

    def lookup(self, action: str, attempt: str) -> PublishedRecord | None:
        """Read or reconcile by either ID. None means both are known to be unused."""
        ...

    def reserve(self, pending: PublishedRecord) -> None:
        """Durably bind both identities to the dispatch before calling P03."""
        ...

    def complete(
        self, pending: PublishedRecord, native_result: SciCrucibleResult
    ) -> PublishedRecord:
        """Record the native result and return verified references/counts from the authority."""
        ...


class PublicationTools:
    """C3 bridge. The publication authority owns replay and reconciliation evidence."""

    def __init__(
        self,
        access: ProjectAccess,
        writes: WriteAuthority,
        sources: dict[tuple[str, str], tuple[CalculationPublisher, PublicationAuthority]],
    ) -> None:
        self._access, self._writes, self._sources = access, writes, sources

    def call(self, request: Json, context: CallContext) -> Json:
        try:
            binding, deadline = self._access.authorize(request, context, CAPABILITIES)
            source = self._sources.get((binding["workspace_id"], binding["project_id"]))
            if source is None:
                raise Rejection("CAPABILITY_UNAVAILABLE", "publication:binding")
            bridge, authority = source
            scoped_path(bridge.artifact_root, Path(binding["authoritative_project_root"]))
            action, attempt = self._parse(request, binding)
            with self._writes.hold(binding, context):
                self._access.check_deadline(deadline)
                prior = authority.lookup(action.action_id, attempt)
                if prior is not None:
                    self._check_binding(prior, action, attempt)
                    return self._answer(request, prior, replay=True)
                action.verify_digest()
                self._writes.verify_decision(request, context, binding)
                frozen = authority.authorize(request, context, binding)
                if frozen.request.project_id not in (None, binding["project_id"]):
                    raise Rejection("ACCESS_DENIED", "publication:project")
                bridge._validate(frozen.request, "publish_calculation")
                pending = PublishedRecord(
                    action.action_id,
                    attempt,
                    action.input_digest,
                    require_ref(frozen.authority_ref, "publication:authority"),
                    _optional_ref(frozen.reservation_ref, "publication:reservation"),
                )
                self._access.check_deadline(deadline)
                authority.reserve(pending)
                timeout = (deadline - self._access.clock()).total_seconds()
                if timeout <= 0:
                    return self._answer(request, pending)
                try:
                    result = bridge._execute(frozen.request, timeout=timeout)
                    diagnostic = (result.error or {}).get("code")
                    if result.status not in {
                        "ok",
                        "conflict",
                        "unavailable",
                    } and diagnostic not in {
                        "invalid_artifact_or_output",
                        "missing_entrypoint",
                        "launch_failed",
                    }:
                        return self._answer(request, pending)
                    record = authority.complete(pending, result)
                    self._check_binding(record, action, attempt)
                    return self._answer(request, record)
                except (Rejection, OSError, ValueError, sqlite3.Error):
                    return self._answer(request, pending)
        except Rejection as exc:
            return receipt(request, status=exc.status, error=exc.error)
        except (OSError, ValueError, sqlite3.Error):
            error = Rejection("EVIDENCE_UNAVAILABLE", "publication:original-evidence").error
            return receipt(request, status="failed", error=error)

    @staticmethod
    def _parse(request: Json, binding: ResolveReceipt) -> tuple[Action, str]:
        data = request["input"]
        action = Action.read(data)
        if not data.get("attempt_id"):
            raise Rejection("MISSING_ATTEMPT_ID", "publication:attempt")
        attempt = require_ref(data["attempt_id"], "publication:attempt")
        require_fields(
            data,
            ACTION_FIELDS
            | {
                "attempt_id",
                "budget_ref",
                "approval_ref",
                "exact_manifest",
                "parameters",
            },
        )
        require_ref(data["budget_ref"], "publication:budget")
        require_ref(data["approval_ref"], "publication:approval")
        if not request["identity"].get("batch_id"):
            raise Rejection("MISSING_IDENTITY", "identity:batch_id")
        manifest = data["exact_manifest"]
        if (
            not isinstance(manifest, dict)
            or type(manifest.get("artifact_version")) is not int
            or manifest != binding.get("exact_manifest")
        ):
            raise Rejection("MANIFEST_MISMATCH", "publication:exact-manifest")
        params = data["parameters"]
        if not isinstance(params, dict):
            raise Rejection("INVALID_PARAMETER", "publication:parameters")
        if {"actor", "principal_role", "role", "session_id"} & params.keys():
            raise Rejection("ACCESS_DENIED", "credential:caller-asserted-identity")
        require_fields(params, {"publication_ref", "target_ref"})
        for field in params:
            require_ref(params[field], f"publication:{field}")
        return action, attempt

    @staticmethod
    def _check_binding(record: PublishedRecord, action: Action, attempt: str) -> None:
        if (
            record.action_id != action.action_id
            or record.attempt_id != attempt
            or not record.input_digest == action.input_digest == action.actual_digest
        ):
            raise Rejection("ACTION_CONFLICT", "publication:action-binding")

    @staticmethod
    def _answer(request: Json, record: PublishedRecord, *, replay: bool = False) -> Json:
        native = _optional_ref(record.native_ref, "publication:native-receipt")
        publication = _optional_ref(record.publication_ref, "publication:formal-ref")
        writes = 0
        result = None
        error = None
        if (
            record.error_code in {"NATIVE_FAILED", "CAPABILITY_UNAVAILABLE", "ACTION_CONFLICT"}
            and native
        ):
            status = "failed"
            error = Rejection(record.error_code, "publication:native-receipt").error
        else:
            confirmed_count = type(record.external_writes) is int and record.external_writes in (
                0,
                1,
            )
            published = (
                record.error_code is None
                and native is not None
                and publication is not None
                and (replay or confirmed_count)
            )
            result = {
                "action_id": record.action_id,
                "attempt_id": record.attempt_id,
                "input_digest": record.input_digest,
                "state": "published" if published else "pending_reconciliation",
                "authority_ref": require_ref(record.authority_ref, "publication:authority"),
                "reservation_ref": _optional_ref(record.reservation_ref, "publication:reservation"),
            }
            if published:
                status = "replayed" if replay else "succeeded"
                result.update(publication_ref=publication, original_receipt_ref=native)
                writes = 0 if replay else record.external_writes
            else:
                status = "unknown"
                writes = 0 if replay else None
                error = Rejection("RECONCILIATION_REQUIRED", "publication:original-result").error
        return {
            **receipt(request, status=status, result=result, error=error, native_ref=native),
            "external_write_count": writes,
        }


def _optional_ref(value: str | None, field: str) -> str | None:
    return require_ref(value, field) if value is not None else None
