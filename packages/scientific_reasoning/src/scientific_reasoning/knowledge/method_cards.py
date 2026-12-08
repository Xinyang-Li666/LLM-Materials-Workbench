"""Evidence-bound computation method cards and deterministic merging."""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated

from pydantic import Field, model_validator

from ..models import NonEmptyStr, Sha256Hex, StrictContract
from .models import EvidenceGrade

NonEmptyStrings = Annotated[tuple[NonEmptyStr, ...], Field(min_length=1)]


class EvidenceRole(StrEnum):
    COMMAND_SEMANTICS = "command_semantics"
    RESEARCH_USAGE = "research_usage"
    THEORY_BASIS = "theory_basis"


class MethodPhase(StrEnum):
    MODELING = "modeling"
    EQUILIBRATION = "equilibration"
    PRODUCTION = "production"
    POSTPROCESSING = "postprocessing"


class MethodParameter(StrictContract):
    name: NonEmptyStr
    semantics: NonEmptyStr
    units: NonEmptyStr
    default: NonEmptyStr
    recommended_range: NonEmptyStr
    constraints: NonEmptyStrings


class MethodStep(StrictContract):
    phase: MethodPhase
    instruction: NonEmptyStr
    command_refs: NonEmptyStrings
    evidence_ids: NonEmptyStrings


class MethodOutput(StrictContract):
    file_pattern: NonEmptyStr
    physical_meaning: NonEmptyStr


class ValidationCriterion(StrictContract):
    name: NonEmptyStr
    condition: NonEmptyStr
    evidence_ids: NonEmptyStrings


class CommonMethodError(StrictContract):
    symptom: NonEmptyStr
    diagnosis: NonEmptyStr
    allowed_fixes: NonEmptyStrings
    evidence_ids: NonEmptyStrings


class MethodEvidence(StrictContract):
    evidence_id: NonEmptyStr
    source_id: NonEmptyStr
    role: EvidenceRole
    locator: NonEmptyStr
    grade: EvidenceGrade


class MethodConflict(StrictContract):
    field_path: NonEmptyStr
    values: NonEmptyStrings
    evidence_ids: NonEmptyStrings


class ComputationalMethodCard(StrictContract):
    card_id: NonEmptyStr
    content_hash: Sha256Hex
    method_name: NonEmptyStr
    software: NonEmptyStr
    software_version: NonEmptyStr
    purpose: NonEmptyStr
    theory_basis: NonEmptyStr | None = None
    key_assumptions: tuple[NonEmptyStr, ...] = ()
    applicable_systems: tuple[NonEmptyStr, ...] = ()
    prerequisites: tuple[NonEmptyStr, ...] = ()
    prohibited_scope: tuple[NonEmptyStr, ...] = ()
    input_commands: tuple[NonEmptyStr, ...] = ()
    parameters: tuple[MethodParameter, ...] = ()
    steps: Annotated[tuple[MethodStep, ...], Field(min_length=1)]
    outputs: Annotated[tuple[MethodOutput, ...], Field(min_length=1)]
    validation_criteria: Annotated[tuple[ValidationCriterion, ...], Field(min_length=1)]
    common_errors: tuple[CommonMethodError, ...] = ()
    evidence: Annotated[tuple[MethodEvidence, ...], Field(min_length=1)]
    conflicts: tuple[MethodConflict, ...] = ()
    knowledge_gaps: tuple[NonEmptyStr, ...] = ()
    orchestration_stages: tuple[NonEmptyStr, ...] = ()
    recipe_refs: tuple[NonEmptyStr, ...] = ()
    analyzer_refs: tuple[NonEmptyStr, ...] = ()

    @model_validator(mode="after")
    def require_evidence_bindings(self) -> ComputationalMethodCard:
        known = {item.evidence_id for item in self.evidence}
        referenced = {
            evidence_id
            for values in (
                *(step.evidence_ids for step in self.steps),
                *(criterion.evidence_ids for criterion in self.validation_criteria),
                *(error.evidence_ids for error in self.common_errors),
                *(conflict.evidence_ids for conflict in self.conflicts),
            )
            for evidence_id in values
        }
        if not referenced <= known:
            raise ValueError("method card contains unbound evidence IDs")
        return self


class MethodCardMergeResult(StrictContract):
    version_views: Annotated[tuple[ComputationalMethodCard, ...], Field(min_length=1)]
    version_differences: tuple[NonEmptyStr, ...]
    conflicts: tuple[MethodConflict, ...]


class MethodCardMerger:
    def merge(
        self, cards: tuple[ComputationalMethodCard, ...]
    ) -> MethodCardMergeResult:
        if not cards:
            raise ValueError("at least one method card is required")
        identities = {(card.method_name, card.software) for card in cards}
        if len(identities) != 1:
            raise ValueError("only cards for the same method and software can be merged")
        views = tuple(sorted(cards, key=lambda card: (card.software_version, card.card_id)))
        versions = tuple(dict.fromkeys(card.software_version for card in views))
        differences = (
            (f"Separate version views retained: {', '.join(versions)}",)
            if len(versions) > 1
            else ()
        )
        return MethodCardMergeResult(
            version_views=views,
            version_differences=differences,
            conflicts=_parameter_conflicts(views),
        )


def _parameter_conflicts(
    cards: tuple[ComputationalMethodCard, ...],
) -> tuple[MethodConflict, ...]:
    conflicts: list[MethodConflict] = []
    fields = ("units", "default", "recommended_range", "constraints")
    for version in {card.software_version for card in cards}:
        version_cards = [card for card in cards if card.software_version == version]
        names = {parameter.name for card in version_cards for parameter in card.parameters}
        for name in names:
            parameters = [
                parameter
                for card in version_cards
                for parameter in card.parameters
                if parameter.name == name
            ]
            for field_name in fields:
                raw_values = [getattr(parameter, field_name) for parameter in parameters]
                values = tuple(dict.fromkeys(_display(value) for value in raw_values))
                if len(values) <= 1:
                    continue
                evidence_ids = tuple(
                    dict.fromkeys(
                        evidence.evidence_id
                        for card in version_cards
                        for evidence in card.evidence
                    )
                )
                conflicts.append(
                    MethodConflict(
                        field_path=f"parameters.{name}.{field_name}",
                        values=values,
                        evidence_ids=evidence_ids,
                    )
                )
    return tuple(conflicts)


def _display(value: object) -> str:
    if isinstance(value, tuple):
        return "; ".join(str(item) for item in value)
    return str(value)


def render_method_card_markdown(card: ComputationalMethodCard) -> str:
    sources = "\n".join(
        f"- `{item.evidence_id}` / `{item.source_id}` / {item.role.value}: {item.locator}"
        for item in card.evidence
    )
    parameters = "\n".join(
        f"- `{item.name}` ({item.units}; default: {item.default}; recommended: "
        f"{item.recommended_range}) — {item.semantics}"
        for item in card.parameters
    )
    steps = "\n".join(
        f"- **{item.phase.value}**: {item.instruction}" for item in card.steps
    )
    prerequisites = _bullets(card.prerequisites)
    prohibited = _bullets(card.prohibited_scope)
    outputs = "\n".join(
        f"- `{item.file_pattern}` — {item.physical_meaning}" for item in card.outputs
    )
    validation = "\n".join(
        f"- **{item.name}**: {item.condition} "
        f"(evidence: {_comma_joined(item.evidence_ids)})"
        for item in card.validation_criteria
    )
    errors = "\n".join(
        f"- **{item.symptom}** — {item.diagnosis}; allowed fixes: "
        f"{_semicolon_joined(item.allowed_fixes)}"
        for item in card.common_errors
    )
    conflicts = "\n".join(
        f"- `{item.field_path}`: {_slash_joined(item.values)}"
        for item in card.conflicts
    ) or "- None recorded."
    gaps = _bullets(card.knowledge_gaps)
    return (
        f"# {card.method_name}\n\n"
        f"- Card ID: `{card.card_id}`\n"
        f"- Software: {card.software} `{card.software_version}`\n"
        f"- Content hash: `{card.content_hash}`\n\n"
        f"## Purpose\n\n{card.purpose}\n\n"
        f"## Theory and assumptions\n\n{card.theory_basis or 'Not reported.'}\n\n"
        f"## Prerequisites\n\n{prerequisites}\n\n"
        f"## Prohibited scope\n\n{prohibited}\n\n"
        f"## Parameters\n\n{parameters}\n\n"
        f"## Workflow\n\n{steps}\n\n"
        f"## Outputs\n\n{outputs}\n\n"
        f"## Validation criteria\n\n{validation}\n\n"
        f"## Common errors\n\n{errors}\n\n"
        f"## Conflicts\n\n{conflicts}\n\n"
        f"## Knowledge gaps\n\n{gaps}\n\n"
        f"## Evidence\n\n{sources}\n"
    )


def _comma_joined(values: tuple[str, ...]) -> str:
    return ", ".join(values)


def _semicolon_joined(values: tuple[str, ...]) -> str:
    return "; ".join(values)


def _slash_joined(values: tuple[str, ...]) -> str:
    return " / ".join(values)


def _bullets(values: tuple[str, ...]) -> str:
    return "\n".join(f"- {item}" for item in values) or "- Not reported."
