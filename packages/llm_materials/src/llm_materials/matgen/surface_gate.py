"""Explicit surface termination selection and adsorption history policy."""

from datetime import UTC, datetime
from enum import StrEnum
from importlib import import_module
from typing import Annotated, Literal
from uuid import uuid4

from pydantic import AwareDatetime, Field, JsonValue

from llm_materials.contracts.common import NonEmptyStr, Sha256Hex, StrictContract
from llm_materials.workflow.approval import content_hash

from .models import GeneratorKind, StructureArtifact, StructureRequest


class AdsorptionGateError(RuntimeError):
    """Raised when adsorption would bypass a surface or history gate."""


class HistoryPolicy(StrEnum):
    OFF = "off"
    PREFER = "prefer"
    REQUIRE = "require"


class SurfaceCandidate(StrictContract):
    candidate_id: Sha256Hex
    structure_hash: Sha256Hex
    structure_ref: NonEmptyStr
    miller_index: tuple[int, int, int]
    termination: Annotated[int, Field(ge=0)]


class SurfaceSelection(StrictContract):
    selection_id: NonEmptyStr
    candidate_id: Sha256Hex
    structure_hash: Sha256Hex
    structure_ref: NonEmptyStr
    actor: NonEmptyStr
    selected_at: AwareDatetime


class HistoryDecision(StrictContract):
    policy: HistoryPolicy
    source: Literal["algorithmic", "history"]
    match_ids: list[NonEmptyStr]
    warning: NonEmptyStr | None


class CaseRecord(StrictContract):
    case_id: NonEmptyStr
    revision_id: NonEmptyStr
    status: Literal["eligible", "draft", "rejected"]
    index_revision: Annotated[int, Field(ge=0)]
    completeness: Annotated[float, Field(ge=0, le=1)]
    features: dict[NonEmptyStr, JsonValue]


class CaseQuery(StrictContract):
    anchor_element: NonEmptyStr | None = None
    surface_side: Literal["top", "bottom", "both"] | None = None
    min_completeness: Annotated[float, Field(ge=0, le=1)] = 0
    index_revision: Annotated[int, Field(ge=0)] | None = None
    top_k: Annotated[int, Field(ge=1, le=100)] = 10


class SurfaceAdsorptionGate:
    def __init__(self) -> None:
        self._candidates: dict[str, SurfaceCandidate] = {}
        self._selections: dict[str, SurfaceSelection] = {}

    def register_candidates(
        self, artifacts: list[StructureArtifact]
    ) -> list[SurfaceCandidate]:
        if not artifacts:
            raise AdsorptionGateError("surface generation returned no candidates")
        if any(
            "truncated" in warning.lower()
            for artifact in artifacts
            for warning in artifact.warnings
        ):
            raise AdsorptionGateError(
                "surface candidate set was truncated; increase the approved max_structures"
            )

        candidates: list[SurfaceCandidate] = []
        for artifact in artifacts:
            termination = artifact.actual_parameters.get("termination")
            miller = artifact.actual_parameters.get("miller_index")
            if not isinstance(termination, int) or termination < 0:
                raise AdsorptionGateError("surface artifact has no finite termination index")
            if not isinstance(miller, list) or len(miller) != 3:
                raise AdsorptionGateError("surface artifact has an invalid Miller index")
            miller_values: list[int] = []
            for value in miller:
                if not isinstance(value, int) or isinstance(value, bool):
                    raise AdsorptionGateError("surface artifact has an invalid Miller index")
                miller_values.append(value)
            normalized_miller = (miller_values[0], miller_values[1], miller_values[2])
            candidate_id = content_hash(
                {
                    "structure_hash": artifact.structure_hash,
                    "miller_index": miller,
                    "termination": termination,
                }
            )
            candidate = SurfaceCandidate(
                candidate_id=candidate_id,
                structure_hash=artifact.structure_hash,
                structure_ref=artifact.structure_ref,
                miller_index=normalized_miller,
                termination=termination,
            )
            self._candidates[candidate_id] = candidate
            candidates.append(candidate)
        return sorted(candidates, key=lambda item: (item.miller_index, item.termination))

    def select(
        self,
        candidate_id: str,
        *,
        expected_structure_hash: str,
        actor: str,
    ) -> SurfaceSelection:
        try:
            candidate = self._candidates[candidate_id]
        except KeyError as exc:
            raise AdsorptionGateError("surface candidate is not registered") from exc
        if candidate.structure_hash != expected_structure_hash:
            raise AdsorptionGateError("surface selection hash does not match candidate structure")
        selection = SurfaceSelection(
            selection_id=str(uuid4()),
            candidate_id=candidate.candidate_id,
            structure_hash=candidate.structure_hash,
            structure_ref=candidate.structure_ref,
            actor=actor,
            selected_at=datetime.now(UTC),
        )
        self._selections[selection.selection_id] = selection
        return selection

    def authorize(self, request: StructureRequest, selection: SurfaceSelection) -> None:
        if request.generator is not GeneratorKind.ADSORPTION:
            raise AdsorptionGateError("surface selection can authorize adsorption only")
        registered = self._selections.get(selection.selection_id)
        if registered != selection:
            raise AdsorptionGateError("adsorption requires a registered surface selection")
        candidate = self._candidates.get(selection.candidate_id)
        if candidate is None or candidate.structure_hash != selection.structure_hash:
            raise AdsorptionGateError("selected surface structure hash is no longer registered")
        if not request.input_refs or request.input_refs[0] != selection.structure_ref:
            raise AdsorptionGateError("adsorption slab does not match selected surface structure")


def resolve_history_policy(
    policy: HistoryPolicy, matches: list[str]
) -> HistoryDecision:
    if policy is HistoryPolicy.OFF:
        return HistoryDecision(
            policy=policy,
            source="algorithmic",
            match_ids=[],
            warning=None,
        )
    if matches:
        return HistoryDecision(
            policy=policy,
            source="history",
            match_ids=matches,
            warning=None,
        )
    if policy is HistoryPolicy.REQUIRE:
        raise AdsorptionGateError("required adsorption history has no matching case")
    return HistoryDecision(
        policy=policy,
        source="algorithmic",
        match_ids=[],
        warning="no matching history; using algorithmic proposals",
    )


def query_history(
    records: list[CaseRecord], query: CaseQuery, policy: HistoryPolicy
) -> HistoryDecision:
    if policy is HistoryPolicy.OFF:
        return resolve_history_policy(policy, [])
    retrieval = import_module("llm_matgen.adsorption.retrieval")
    result = retrieval.RetrievalEngine().query(
        records,
        retrieval.RetrievalQuery(
            anchor_element=query.anchor_element,
            surface_side=query.surface_side,
            min_completeness=query.min_completeness,
            index_revision=query.index_revision,
            top_k=query.top_k,
        ),
    )
    return resolve_history_policy(policy, [match.case_id for match in result.matches])
