"""Validated native SciCrucible exchange contracts."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Annotated, Any, Literal

from pydantic import Field, StringConstraints, field_validator, model_validator

from ..contracts.common import NonEmptyStr, Sha256Hex, StrictContract


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
    ).hexdigest()


class ArtifactRef(StrictContract):
    relative_path: Annotated[str, StringConstraints(strip_whitespace=False, min_length=1)]
    sha256: Sha256Hex
    size_bytes: int = Field(ge=0)
    media_type: NonEmptyStr

    @model_validator(mode="after")
    def safe_path(self) -> ArtifactRef:
        p = PurePosixPath(self.relative_path)
        reserved = {
            "CON",
            "PRN",
            "AUX",
            "NUL",
            *(f"COM{i}" for i in range(1, 10)),
            *(f"LPT{i}" for i in range(1, 10)),
        }
        if self.relative_path in ("", "."):
            raise ValueError("empty artifact path")
        for part in self.relative_path.split("/"):
            if (
                not part
                or part in (".", "..")
                or any(c in part for c in ':<>"|?*')
                or part.rstrip(" .") != part
                or part.split(".")[0].upper() in reserved
                or any(ord(c) < 32 for c in part)
            ):
                raise ValueError("unsafe artifact path")
        if (
            p.is_absolute()
            or PureWindowsPath(self.relative_path).drive
            or ".." in p.parts
            or "\\" in self.relative_path
        ):
            raise ValueError("artifact path must be relative POSIX without traversal")
        return self

    def resolve(self, root: Path) -> Path:
        base = root.resolve()
        path = (base / self.relative_path).resolve()
        if not path.is_relative_to(base):
            raise ValueError("artifact escapes root")
        data = path.read_bytes()
        if len(data) != self.size_bytes or hashlib.sha256(data).hexdigest() != self.sha256:
            raise ValueError("artifact fingerprint mismatch")
        return path


class EmptyPayload(StrictContract):
    pass


class ProbePayload(StrictContract):
    query: NonEmptyStr
    limit: int = Field(default=5, ge=1, le=5)


class ExpandPayload(StrictContract):
    source_id: NonEmptyStr
    record_ids: list[NonEmptyStr] = Field(default_factory=list)
    columns: list[NonEmptyStr] = Field(default_factory=list)
    where: dict[str, Any] = Field(default_factory=dict)
    limit: int = Field(default=20, ge=1, le=100)
    line: int | None = Field(default=None, strict=True, ge=1, exclude_if=lambda v: v is None)
    expected_sha256: Sha256Hex | None = Field(default=None, exclude_if=lambda v: v is None)

    @model_validator(mode="after")
    def wiki_window(self) -> ExpandPayload:
        if (self.line is None) != (self.expected_sha256 is None):
            raise ValueError("Wiki line and fingerprint must be provided together")
        if self.line is not None and (self.record_ids or self.columns or self.where):
            raise ValueError("Wiki location cannot be mixed with database selectors")
        return self


class QueryPayload(StrictContract):
    dataset: Path
    record_ids: list[NonEmptyStr] = Field(default_factory=list)
    property_ids: list[NonEmptyStr] = Field(default_factory=list)
    where: dict[str, Any] = Field(default_factory=dict)
    columns: list[NonEmptyStr] = Field(default_factory=list)
    limit: int = Field(default=20, ge=1, le=100)
    max_chars: int = Field(default=10000, ge=100, le=20000)
    summary_only: bool = False

    @model_validator(mode="after")
    def selector(self) -> QueryPayload:
        if not (self.summary_only or self.record_ids or self.property_ids or self.where):
            raise ValueError("query requires selector")
        return self

    @field_validator("columns", "where")
    @classmethod
    def valid_paths(cls, value: list[str] | dict[str, Any]) -> list[str] | dict[str, Any]:
        if any(not _valid_query_pointer(path) for path in value):
            raise ValueError("Only valid JSON pointers supported for query field selectors")
        return value


def _valid_query_pointer(path: str) -> bool:
    return path.startswith("/") and not re.search(r"~(?![01])", path)


class DatasetExport(StrictContract):
    route: Literal["dataset"]
    dataset: Path
    requirements_ref: ArtifactRef
    view: str | None = None
    output_dir: Path


class TaskCompileExport(StrictContract):
    route: Literal["task_compile"]
    task_ref: ArtifactRef
    sources_ref: ArtifactRef
    derivations_ref: ArtifactRef
    output_dir: Path


class TaskViewExport(StrictContract):
    route: Literal["task_view"]
    package_dir: Path
    spec_ref: ArtifactRef
    max_records: int = Field(default=20, ge=1)
    max_chars: int = Field(default=10000, ge=100)
    output_dir: Path


class PrepareCalculationPayload(StrictContract):
    feedback_package: Path | None = None
    result_request: dict[str, Any] | None = None
    source_root: Path | None = None
    profile_ref: ArtifactRef
    dataset: Path
    expected_catalog_sha256: Sha256Hex
    output_dir: Path

    @model_validator(mode="after")
    def route(self) -> PrepareCalculationPayload:
        if (self.feedback_package is None) == (self.result_request is None):
            raise ValueError("choose feedback_package or result_request")
        if self.result_request is not None and self.source_root is None:
            raise ValueError("result export requires source_root")
        if self.result_request is not None:
            from .result_export import ResultExportRequest

            ResultExportRequest.model_validate(self.result_request)
        return self


class PrepareExperimentPayload(StrictContract):
    observation_package: Path
    profile_ref: ArtifactRef
    dataset: Path
    expected_catalog_sha256: Sha256Hex
    output_dir: Path


class StageCalculationPayload(StrictContract):
    prepared_dir: Path
    confirmation_ref: ArtifactRef
    output_dir: Path


class PublishCalculationPayload(StrictContract):
    batch_ref: ArtifactRef
    dataset: Path
    expected_catalog_sha256: Sha256Hex


Action = Literal[
    "capabilities",
    "probe",
    "expand",
    "query",
    "export",
    "prepare_calculation",
    "stage_calculation",
    "publish_calculation",
    "prepare_experiment",
    "stage_experiment",
    "publish_experiment",
]


class SciCrucibleRequest(StrictContract):
    schema_version: Literal["llm-mc-scicrucible-request/1.0"] = "llm-mc-scicrucible-request/1.0"
    action: Action
    artifact_root: Path | None = None
    project_id: str | None = None
    actor: str | None = None
    payload: Any = Field(default_factory=dict)

    @model_validator(mode="after")
    def typed_payload(self) -> SciCrucibleRequest:
        types: dict[str, type[StrictContract]] = {
            "capabilities": EmptyPayload,
            "probe": ProbePayload,
            "expand": ExpandPayload,
            "query": QueryPayload,
        }
        cls: type[StrictContract]
        if self.action == "export":
            route = (
                self.payload.get("route") if isinstance(self.payload, dict) else self.payload.route
            )
            if not isinstance(route, str):
                raise ValueError("unknown export route")
            export_types: dict[str, type[StrictContract]] = {
                "dataset": DatasetExport,
                "task_compile": TaskCompileExport,
                "task_view": TaskViewExport,
            }
            if route not in export_types:
                raise ValueError("unknown export route")
            cls = export_types[route]
            if self.artifact_root is None:
                raise ValueError("export requires artifact_root")
        elif self.action in types:
            cls = types[self.action]
        else:
            calculation_types: dict[str, type[StrictContract]] = {
                "prepare_experiment": PrepareExperimentPayload,
                "stage_experiment": StageCalculationPayload,
                "publish_experiment": PublishCalculationPayload,
                "prepare_calculation": PrepareCalculationPayload,
                "stage_calculation": StageCalculationPayload,
                "publish_calculation": PublishCalculationPayload,
            }
            cls = (
                calculation_types[self.action]
                if self.payload or self.action.endswith("_experiment")
                else EmptyPayload
            )
            if (self.payload or self.action.endswith("_experiment")) and self.artifact_root is None:
                raise ValueError("calculation action requires artifact_root")
        object.__setattr__(self, "payload", cls.model_validate(self.payload))
        return self


ResultStatus = Literal["ok", "no_match", "unavailable", "failed", "conflict"]


class SciCrucibleResult(StrictContract):
    status: ResultStatus
    action: Action
    capability_id: str
    source_identity: dict[str, Any] = Field(default_factory=dict)
    payload: dict[str, Any] = Field(default_factory=dict)
    artifact_refs: list[ArtifactRef] = Field(default_factory=list)
    error: dict[str, Any] | None = None
