"""Connect transport analysis to existing immutable result records and output cache."""

from __future__ import annotations

from datetime import UTC, datetime

from ..recipes.base import RecipeCard
from .cache import write_outputs
from .models import AnalysisRecord, ClaimLevel, GateStatus, ScientificClaim, TerminalStatus
from .transport import analyze_transport
from .transport_io import load_transport_series
from .transport_models import (
    TransportAnalysisParameters,
    TransportQualification,
    TransportSeriesContract,
)


def run_transport_analysis(request, resolved, identity, output_dir):
    p = TransportAnalysisParameters.model_validate(request.parameters["transport_analysis"])
    card = RecipeCard.model_validate(request.parameters["transport_recipe"])
    if (
        card.property_kind != request.property_kind
        or p.property_kind != request.property_kind.value
    ):
        raise ValueError("analysis property and recipe differ")
    if request.recipe_ref != f"recipe://{card.recipe_id}/{card.content_hash}":
        raise ValueError("recipe reference must bind exact recipe hash")
    controls = card.parameter_values["controls"]
    contracts = request.parameters["transport_contracts"]
    if set(contracts) != set(resolved):
        raise ValueError("transport contract references differ from data")
    qualifications = tuple(
        TransportQualification.model_validate(q)
        for q in request.parameters["transport_qualifications"]
    )
    if any(q.recipe_hash != card.content_hash for q in qualifications):
        raise ValueError("qualification recipe identity changed")
    if any(q.model_hash != request.parameters["model_hash"] for q in qualifications):
        raise ValueError("qualification model identity changed")
    if p.replicas != controls["replicas"] or p.target_temperature_K != controls["temperature_K"]:
        raise ValueError("analysis state or replica count differs from recipe")
    if p.target_pressure_bar != controls["pressure_GPa"] * 1e4:
        raise ValueError("analysis pressure differs from recipe")
    contract_models = {
        ref: TransportSeriesContract.model_validate(contracts[ref]) for ref in resolved
    }
    total_estimate = sum(c.expected_samples * (14 * 64 + 6 * 128) for c in contract_models.values())
    if total_estimate > p.memory_budget_bytes:
        raise ValueError("total transport memory budget exceeded")
    series = []
    for ref, path in resolved.items():
        contract = contract_models[ref]
        if (
            contract.source_hash != request.artifact_hashes[ref]
            or contract.sample_every != controls["sample_every"]
            or contract.timestep_ps != controls["timestep_ps"]
        ):
            raise ValueError("production source or sampling differs from recipe")
        series.append(
            load_transport_series(path, contract, memory_budget_bytes=p.memory_budget_bytes)
        )
    started = datetime.now(UTC)
    result = analyze_transport(tuple(series), p, qualifications)
    summary = result["formal_summary"] or result["diagnostic_summary"]
    qualified = result["formal_summary"] is not None
    # Statistical calibration/finite-size validation is a separate level of evidence.
    terminal = TerminalStatus.PROVISIONAL_RESULT if qualified else TerminalStatus.INCONCLUSIVE
    gate = dict(
        gate_id="transport-quality",
        gate_name="Transport physical and statistical checks",
        status=GateStatus.PASSED if qualified else GateStatus.INCONCLUSIVE,
        metrics={"replica_count": len({s.contract.replica_id for s in series})},
        thresholds=p.model_dump(mode="json"),
        evidence_refs=request.artifact_refs,
        failure_codes=tuple(result["failure_codes"]),
        recommended_terminal_status=terminal,
    )
    claims = []
    if summary:
        for index, name in enumerate([*result["components"], "mean"]):
            error = (
                summary["mean_standard_error"]
                if index == 3
                else (summary["component_standard_error"] or [None] * 3)[index]
            )
            claims.append(
                ScientificClaim(
                    claim_id=f"{request.analysis_id}-{name}",
                    claim_type=p.property_kind,
                    level=ClaimLevel.PROVISIONAL if qualified else ClaimLevel.DIAGNOSTIC,
                    statement="Green-Kubo estimate; three-channel mean does not assume isotropy",
                    value=summary["mean"] if index == 3 else summary["components"][index],
                    unit=result["unit"],
                    uncertainty=error,
                    conditions={"component": name, "target_temperature_K": p.target_temperature_K},
                    evidence_refs=request.artifact_refs,
                    limitations=("Finite-size and uncertainty coverage not calibrated",),
                )
            )
    params = dict(request.parameters)
    params["property_kind"] = request.property_kind.value
    # The existing record hash helper excludes content_hash recursively. Store the
    # nested card identity explicitly, rather than another field of that name.
    params["transport_recipe"] = card.model_dump(mode="json", exclude={"content_hash"})
    params["transport_recipe_hash"] = card.content_hash
    record = AnalysisRecord.create(
        analysis_id=request.analysis_id,
        analyzer_version="transport-analyzer-v1",
        input_hashes=request.artifact_hashes,
        parameters=params,
        statistics={"transport_result": result, "analysis_cache_identity": identity},
        quality_gates=(gate,),
        claims=tuple(claims),
        terminal_status=terminal,
        artifact_refs=request.artifact_refs,
        started_at=started,
        completed_at=datetime.now(UTC),
    )
    write_outputs(output_dir, record)
    return record
