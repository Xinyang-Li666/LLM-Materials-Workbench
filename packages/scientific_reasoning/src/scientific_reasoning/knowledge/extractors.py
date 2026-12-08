"""Strict source-specific scientific extraction contracts."""

from __future__ import annotations

import json
from collections.abc import Mapping
from enum import StrEnum
from typing import Annotated, Generic, Protocol, TypeVar, cast

from pydantic import AwareDatetime, BaseModel, Field, JsonValue, model_validator

from ..models import NonEmptyStr, PermissionLevel, StrictContract
from ..routing import RoutingRequest, RoutingResult, RoutingStatus, ScientificTask
from .models import KnowledgeSourceKind
from .prompts import prompt_for_source

NonEmptyStrings = Annotated[tuple[NonEmptyStr, ...], Field(min_length=1)]
T = TypeVar("T")


class ExtractedFieldStatus(StrEnum):
    REPORTED = "reported"
    NOT_REPORTED = "not_reported"
    NOT_APPLICABLE = "not_applicable"


class ExtractedField(StrictContract, Generic[T]):
    status: ExtractedFieldStatus
    value: T | None
    evidence_ids: tuple[NonEmptyStr, ...] = ()
    explanation: NonEmptyStr | None = None

    @model_validator(mode="after")
    def validate_presence(self) -> ExtractedField[T]:
        if self.status is ExtractedFieldStatus.REPORTED:
            if self.value is None or not self.evidence_ids:
                raise ValueError("reported field requires a value and evidence IDs")
        elif self.value is not None or self.evidence_ids or self.explanation is None:
            raise ValueError(
                "unreported or inapplicable field requires no value/evidence and an explanation"
            )
        return self


class PaperExtraction(StrictContract):
    systems: ExtractedField[NonEmptyStrings]
    model_scale: ExtractedField[NonEmptyStr]
    software: ExtractedField[NonEmptyStrings]
    parameters: ExtractedField[NonEmptyStrings]
    boundary_conditions: ExtractedField[NonEmptyStrings]
    sampling: ExtractedField[NonEmptyStrings]
    properties: ExtractedField[NonEmptyStrings]
    mechanisms: ExtractedField[NonEmptyStrings]


class ThesisFinding(StrictContract):
    claim: NonEmptyStr
    evidence_location: NonEmptyStr


class ThesisExtraction(StrictContract):
    review_findings: Annotated[tuple[ThesisFinding, ...], Field(min_length=1)]
    original_findings: Annotated[tuple[ThesisFinding, ...], Field(min_length=1)]


class ParameterDefinition(StrictContract):
    name: NonEmptyStr
    semantics: NonEmptyStr
    units: NonEmptyStr
    default: NonEmptyStr
    legal_combinations: NonEmptyStrings


class ManualCommandExtraction(StrictContract):
    command: NonEmptyStr
    syntax: NonEmptyStr
    parameters: ExtractedField[
        Annotated[tuple[ParameterDefinition, ...], Field(min_length=1)]
    ]
    warnings: ExtractedField[NonEmptyStrings]
    software: NonEmptyStr
    software_version: NonEmptyStr


class EquationRecord(StrictContract):
    expression: NonEmptyStr
    symbols: NonEmptyStrings
    assumptions: NonEmptyStrings
    applicability: NonEmptyStrings
    evidence_location: NonEmptyStr


class BookExtraction(StrictContract):
    equations: Annotated[tuple[EquationRecord, ...], Field(min_length=1)]
    chapter_summary: NonEmptyStr
    evidence_locations: NonEmptyStrings


class WebEvidenceExtraction(StrictContract):
    title: NonEmptyStr
    url: NonEmptyStr
    accessed_at: AwareDatetime
    summary: NonEmptyStr
    minimal_excerpt: NonEmptyStr
    evidence_locations: NonEmptyStrings
    formal_conclusion_allowed: bool = False

    @model_validator(mode="after")
    def prohibit_formal_conclusion(self) -> WebEvidenceExtraction:
        if self.formal_conclusion_allowed:
            raise ValueError("web evidence cannot independently authorize a formal conclusion")
        if not self.url.startswith("https://"):
            raise ValueError("web evidence requires an HTTPS source")
        return self


class NoteExtraction(StrictContract):
    summary: NonEmptyStr
    evidence_locations: NonEmptyStrings


class SimulationArtifactExtraction(StrictContract):
    observations: NonEmptyStrings
    interpretations: tuple[NonEmptyStr, ...] = ()
    evidence_locations: NonEmptyStrings


_CONTRACTS: Mapping[KnowledgeSourceKind, type[BaseModel]] = {
    KnowledgeSourceKind.RESEARCH_PAPER: PaperExtraction,
    KnowledgeSourceKind.THESIS: ThesisExtraction,
    KnowledgeSourceKind.SOFTWARE_MANUAL: ManualCommandExtraction,
    KnowledgeSourceKind.BOOK_CHAPTER: BookExtraction,
    KnowledgeSourceKind.USER_NOTE: NoteExtraction,
    KnowledgeSourceKind.WEB_EVIDENCE: WebEvidenceExtraction,
    KnowledgeSourceKind.SIMULATION_ARTIFACT: SimulationArtifactExtraction,
}


def extraction_contract_for(kind: KnowledgeSourceKind) -> type[BaseModel]:
    return _CONTRACTS[kind]


def parse_extraction(kind: KnowledgeSourceKind, content: str) -> BaseModel:
    payload = json.loads(content)
    return extraction_contract_for(kind).model_validate(payload)


class ExtractionRouter(Protocol):
    def run(self, request: RoutingRequest) -> RoutingResult: ...


class ExtractionPausedError(RuntimeError):
    """Raised when model routing cannot produce a validated extraction."""


class SourceExtractor:
    def __init__(self, router: ExtractionRouter) -> None:
        self._router = router

    def extract(
        self,
        *,
        kind: KnowledgeSourceKind,
        request_id: str,
        role: str,
        evidence_refs: tuple[str, ...],
        selected_excerpts: tuple[str, ...],
        permission_level: PermissionLevel,
        evidence_conflict: bool = False,
    ) -> BaseModel:
        contract = extraction_contract_for(kind)
        if len(evidence_refs) != len(selected_excerpts) or len(set(evidence_refs)) != len(
            evidence_refs
        ):
            raise ValueError("selected excerpts require unique, one-to-one evidence refs")
        evidence = "\n\n".join(
            f"[Evidence ID: {evidence_id}]\n{excerpt}"
            for evidence_id, excerpt in zip(evidence_refs, selected_excerpts, strict=True)
        )
        prompt = f"{prompt_for_source(kind)}\n\nSELECTED EVIDENCE ONLY:\n{evidence}"
        schema = cast("dict[str, JsonValue]", contract.model_json_schema())
        result = self._router.run(
            RoutingRequest(
                request_id=request_id,
                task=ScientificTask.EXTRACTION,
                role=role,
                prompt=prompt,
                contract_ref=f"knowledge-extraction://{kind.value}/v1",
                evidence_refs=evidence_refs,
                permission_level=permission_level,
                output_schema=schema,
                escalation_signals=("EVIDENCE_CONFLICT",) if evidence_conflict else (),
            )
        )
        if result.status is not RoutingStatus.COMPLETED or result.primary_output is None:
            raise ExtractionPausedError(result.pause_reason or "EXTRACTION_UNAVAILABLE")
        extraction = parse_extraction(kind, result.primary_output)
        unknown = _evidence_ids(extraction) - set(evidence_refs)
        if unknown:
            raise ValueError(f"extraction contains unknown evidence IDs: {sorted(unknown)}")
        return extraction


def _evidence_ids(value: object) -> set[str]:
    if isinstance(value, ExtractedField):
        return set(value.evidence_ids)
    if isinstance(value, BaseModel):
        return {
            evidence_id
            for field_name in value.__class__.model_fields
            for evidence_id in _evidence_ids(getattr(value, field_name))
        }
    if isinstance(value, (tuple, list)):
        return {evidence_id for item in value for evidence_id in _evidence_ids(item)}
    return set()
