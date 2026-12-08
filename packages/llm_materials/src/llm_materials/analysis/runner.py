"""Build and run deterministic server-side scientific analysis tasks."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Annotated, Literal, cast

from filelock import FileLock
from pydantic import Field, JsonValue, field_validator, model_validator
from pymatgen.core.structure import Structure

from ..contracts.common import NonEmptyStr, Sha256Hex, StrictContract
from ..execution.models import ExecutionTask, ResourceRequest
from ..recipes.base import PropertyKind
from ..recipes.diffusion import ProductionQualification
from ..recipes.elastic import CellMatrix, read_lammps_data_cell, validate_elastic_cell_change
from ..workflow.approval import content_hash
from .cache import (
    DIFFUSION_OUTPUT_FILES,
    OUTPUT_FILES,
    cache_identity,
    cached_record,
    write_outputs,
)
from .diffusion import analyze_self_diffusion
from .diffusion_arrhenius import ArrheniusPoint, fit_arrhenius
from .diffusion_io import load_diffusion_trajectory
from .diffusion_models import DiffusionAnalysisParameters, TrajectoryContract
from .elastic import (
    ElasticAnalysisParameters,
    ElasticObservation,
    ElasticTensorResult,
    analyze_elastic_tensor,
)
from .io import sha256_file
from .models import (
    AnalysisRecord,
    AnalysisRequest,
    ClaimLevel,
    GateStatus,
    QualityGateResult,
    ScientificClaim,
    TerminalStatus,
)
from .plots import elastic_statistics_payload

REQUEST_FILE = "analysis-request.json"
ARTIFACT_MAP_FILE = "artifact-map.json"


class AnalysisRunError(RuntimeError):
    """Raised when an analysis input cannot be trusted or analyzed."""


class AnalysisArtifactMap(StrictContract):
    files: dict[NonEmptyStr, NonEmptyStr]
    server_sources: dict[NonEmptyStr, ServerAnalysisSource] = Field(default_factory=dict)

    @field_validator("files")
    @classmethod
    def require_safe_unique_paths(cls, values: dict[str, str]) -> dict[str, str]:
        paths = []
        for value in values.values():
            path = PurePosixPath(value)
            if path.is_absolute() or ".." in path.parts or "\\" in value:
                raise ValueError("analysis artifact paths must be relative POSIX paths")
            paths.append(value)
        if len(paths) != len(set(paths)):
            raise ValueError("analysis artifact paths must be unique")
        return values

    @model_validator(mode="after")
    def require_disjoint_sources(self) -> AnalysisArtifactMap:
        if set(self.files) & set(self.server_sources):
            raise ValueError("an artifact cannot be both uploaded and server-resident")
        return self


class ServerAnalysisSource(StrictContract):
    parent_task_id: NonEmptyStr
    parent_attempt_id: NonEmptyStr
    path: NonEmptyStr
    approved_root: NonEmptyStr
    sha256: Sha256Hex
    size_bytes: Annotated[int, Field(gt=0)]
    stage: Literal["production"]
    terminal_state: Literal["FINISHED"]
    persistent: Literal[True]
    closed: Literal[True]

    @model_validator(mode="after")
    def require_persistent_approved_path(self) -> ServerAnalysisSource:
        root = PurePosixPath(self.approved_root)
        path = PurePosixPath(self.path)
        if (
            not root.is_absolute()
            or not path.is_absolute()
            or ".." in root.parts
            or ".." in path.parts
        ):
            raise ValueError("server analysis paths must be normalized absolute POSIX paths")
        if path == root or not path.is_relative_to(root):
            raise ValueError("server source must stay under the approved persistent root")
        if "scratch" in (part.lower() for part in path.parts):
            raise ValueError("scratch paths cannot be used as persistent analysis sources")
        return self


class AnalysisExecutionPackage(StrictContract):
    task: ExecutionTask
    resources: ResourceRequest
    artifact_map: AnalysisArtifactMap


def build_analysis_execution_package(
    *,
    request: AnalysisRequest,
    artifact_map: AnalysisArtifactMap,
    dependency_task_ids: tuple[str, ...],
    resources: ResourceRequest,
    approval_hash: str,
    execution_profile_id: str | None = None,
    execution_profile_hash: str | None = None,
) -> AnalysisExecutionPackage:
    """Bind a scientific analysis to completed simulation tasks and a resource budget."""
    if set(artifact_map.files) | set(artifact_map.server_sources) != set(request.artifact_refs):
        raise ValueError("artifact map keys must exactly match request artifact references")
    if not dependency_task_ids:
        raise ValueError("analysis execution requires simulation task dependencies")
    payload_hash = content_hash(
        {
            "request": request.model_dump(mode="json"),
            "artifact_map": artifact_map.model_dump(mode="json"),
            "dependencies": list(dependency_task_ids),
        }
    )
    output_files = (
        DIFFUSION_OUTPUT_FILES if request.property_kind is PropertyKind.DIFFUSION else OUTPUT_FILES
    )
    if request.property_kind in {PropertyKind.THERMAL_CONDUCTIVITY, PropertyKind.SHEAR_VISCOSITY}:
        from .transport_plots import TRANSPORT_OUTPUT_FILES

        output_files = TRANSPORT_OUTPUT_FILES
    if request.property_kind is PropertyKind.LOCAL_STRESS_DISTORTION:
        from .local_structure_outputs import LOCAL_STRUCTURE_OUTPUT_FILES

        output_files = (*LOCAL_STRUCTURE_OUTPUT_FILES, "frames")
    forward_files = [
        REQUEST_FILE,
        ARTIFACT_MAP_FILE,
        *(
            artifact_map.files[reference]
            for reference in request.artifact_refs
            if reference in artifact_map.files
        ),
    ]
    task = ExecutionTask(
        task_id=f"analysis-{request.analysis_id}",
        run_id=request.analysis_id,
        execution_profile_id=execution_profile_id,
        execution_profile_hash=execution_profile_hash,
        command=(
            "python -m llm_materials.analysis.runner "
            f"--request {REQUEST_FILE} --artifact-map {ARTIFACT_MAP_FILE} --output-dir ."
        ),
        work_path=request.output_root,
        forward_files=forward_files,
        backward_files=list(output_files),
        expected_outputs=list(output_files),
        input_hash=payload_hash,
        approval_hash=approval_hash,
        dependencies=list(dependency_task_ids),
    )
    return AnalysisExecutionPackage(task=task, resources=resources, artifact_map=artifact_map)


def run_analysis(request_path: Path, artifact_map_path: Path, output_dir: Path) -> AnalysisRecord:
    """Validate staged artifacts, analyze elasticity, and write auditable outputs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output_dir / ".analysis.lock")):
        return _run_analysis(request_path, artifact_map_path, output_dir)


def _run_analysis(request_path: Path, artifact_map_path: Path, output_dir: Path) -> AnalysisRecord:
    try:
        request = AnalysisRequest.model_validate_json(request_path.read_text(encoding="utf-8"))
        artifact_map = AnalysisArtifactMap.model_validate_json(
            artifact_map_path.read_text(encoding="utf-8")
        )
    except (OSError, ValueError) as error:
        raise AnalysisRunError(f"invalid analysis control file: {error}") from error
    if set(artifact_map.files) | set(artifact_map.server_sources) != set(request.artifact_refs):
        raise AnalysisRunError("artifact map does not match analysis request")
    if request.property_kind not in {
        PropertyKind.LOCAL_STRESS_DISTORTION,
        PropertyKind.ELASTIC, PropertyKind.DIFFUSION,
        PropertyKind.THERMAL_CONDUCTIVITY, PropertyKind.SHEAR_VISCOSITY,
    }:
        raise AnalysisRunError(f"unsupported analysis property: {request.property_kind.value}")
    if request.property_kind is PropertyKind.ELASTIC and request.unit_system.pressure != "GPa":
        raise AnalysisRunError("elastic observation stresses must use GPa")
    if request.property_kind is PropertyKind.DIFFUSION and (
        request.unit_system.time != "ps" or request.unit_system.length != "angstrom"
    ):
        raise AnalysisRunError("diffusion analysis requires ps and angstrom units")

    root = request_path.parent
    resolved_root = root.resolve(strict=True)
    resolved: dict[str, Path] = {}
    for reference in request.artifact_refs:
        if reference in artifact_map.files:
            path = root / artifact_map.files[reference]
            try:
                resolved_path = path.resolve(strict=True)
            except OSError as error:
                raise AnalysisRunError(f"analysis artifact is unavailable: {reference}") from error
            if not resolved_path.is_relative_to(resolved_root):
                raise AnalysisRunError(
                    f"analysis artifact escaped its staging directory: {reference}"
                )
            path = resolved_path
        else:
            server_source = artifact_map.server_sources[reference]
            path = Path(server_source.path)
            try:
                resolved_path = path.resolve(strict=True)
                approved_root = Path(server_source.approved_root).resolve(strict=True)
            except OSError as error:
                raise AnalysisRunError(
                    f"server analysis source is unavailable: {reference}"
                ) from error
            if not resolved_path.is_relative_to(approved_root):
                raise AnalysisRunError(
                    f"server analysis source escaped its approved root: {reference}"
                )
            path = resolved_path
            if path.stat().st_size != server_source.size_bytes:
                raise AnalysisRunError(f"server analysis source size changed: {reference}")
        if not path.is_file():
            raise AnalysisRunError(f"analysis artifact is missing: {reference}")
        source_hash = (
            artifact_map.server_sources[reference].sha256
            if reference in artifact_map.server_sources
            else request.artifact_hashes[reference]
        )
        if source_hash != request.artifact_hashes[reference] or sha256_file(path) != source_hash:
            raise AnalysisRunError(f"analysis artifact hash mismatch: {reference}")
        resolved[reference] = path

    identity = cache_identity(request, artifact_map.model_dump(mode="json"))
    previous = cached_record(output_dir, identity)
    if previous is not None:
        return previous

    if request.property_kind is PropertyKind.LOCAL_STRESS_DISTORTION:
        from .local_structure_runner import run_local_structure_analysis

        try:
            return run_local_structure_analysis(request, resolved, identity, output_dir)
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
            raise AnalysisRunError(f"local structure analysis failed: {error}") from error

    if request.property_kind is PropertyKind.DIFFUSION:
        return _run_diffusion_analysis(request, resolved, identity, output_dir)

    if request.property_kind in {PropertyKind.THERMAL_CONDUCTIVITY, PropertyKind.SHEAR_VISCOSITY}:
        from .transport_runner import run_transport_analysis

        if request.unit_system.model_dump() != dict(
            time="ps", length="angstrom", energy="eV", pressure="bar", volume="angstrom^3"
        ):
            raise AnalysisRunError("transport input must use metal units")
        try:
            return run_transport_analysis(request, resolved, identity, output_dir)
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise AnalysisRunError(f"transport analysis failed: {error}") from error

    observation_path = resolved[request.artifact_refs[0]]
    try:
        raw_observations = json.loads(observation_path.read_text(encoding="utf-8"))
        observations = tuple(ElasticObservation.model_validate(item) for item in raw_observations)
        parameters = _elastic_parameters(request)
    except (OSError, TypeError, ValueError) as error:
        raise AnalysisRunError(f"invalid elastic observations: {error}") from error

    equilibrium_structure = _equilibrium_structure(request, resolved, parameters)
    started = datetime.now(UTC)
    result = analyze_elastic_tensor(
        observations,
        parameters,
        equilibrium_structure=equilibrium_structure,
    )
    if len(result.raw_tensor_GPa) != 6:
        raise AnalysisRunError(
            "elastic analysis was inconclusive: " + ",".join(result.failure_codes)
        )
    statistics = elastic_statistics_payload(observations, result)
    statistics["analysis_cache_identity"] = cast(JsonValue, identity)
    statistics["elastic_fit"] = {
        "fit_rmse_GPa": result.fit_rmse_GPa,
        "relative_fit_residual": result.relative_fit_residual,
        "condition_number": result.condition_number,
        "positive_negative_asymmetry": result.positive_negative_asymmetry,
        "strain_pair_diagnostics": [
            item.model_dump(mode="json") for item in result.strain_pair_diagnostics
        ],
        "failure_codes": list(result.failure_codes),
    }
    if parameters.crystal_symmetry.required:
        statistics["elastic_symmetry"] = {
            "crystal_system": result.crystal_system,
            "space_group_symbol": result.space_group_symbol,
            "space_group_number": result.space_group_number,
            "projected_tensor_GPa": [list(row) for row in result.symmetry_projected_tensor_GPa],
            "relative_projection_deviation": (result.symmetry_projection_relative_deviation),
            "independent_constants_GPa": dict(result.independent_constants_GPa),
            "stiffness_eigenvalues_GPa": list(result.stiffness_eigenvalues_GPa),
        }
    gate = _quality_gate(result.terminal_status, result.failure_codes, result, parameters)
    gates = [gate]
    geometry_gate = _elastic_geometry_gate(request, resolved, observations)
    if geometry_gate is not None:
        gates.append(geometry_gate)
        statistics["elastic_geometry"] = geometry_gate.metrics
    if parameters.crystal_symmetry.required:
        gates.append(_symmetry_quality_gate(result, parameters))
    terminal_status = (
        TerminalStatus.INCONCLUSIVE
        if geometry_gate is not None and geometry_gate.status is not GateStatus.PASSED
        else result.terminal_status
    )
    claim_tensor = (
        result.symmetry_projected_tensor_GPa
        if result.symmetry_projected_tensor_GPa
        else result.symmetrized_tensor_GPa
    )
    claims = _claims(terminal_status, claim_tensor, request.artifact_refs)
    record = AnalysisRecord.create(
        analysis_id=request.analysis_id,
        analyzer_version=(
            "elastic-analyzer-v3" if geometry_gate is not None else "elastic-analyzer-v2"
        ),
        input_hashes=request.artifact_hashes,
        parameters=request.parameters,
        statistics=statistics,
        quality_gates=tuple(gates),
        claims=claims,
        terminal_status=terminal_status,
        artifact_refs=request.artifact_refs,
        started_at=started,
        completed_at=datetime.now(UTC),
    )
    try:
        write_outputs(output_dir, record)
    except (OSError, ValueError) as error:
        raise AnalysisRunError(f"cannot write analysis outputs: {error}") from error
    return record


def _run_diffusion_analysis(
    request: AnalysisRequest,
    resolved: dict[str, Path],
    identity: dict[str, str],
    output_dir: Path,
) -> AnalysisRecord:
    raw_parameters = request.parameters.get("diffusion_analysis")
    raw_contract = request.parameters.get("trajectory_contract")
    raw_qualification = request.parameters.get("production_qualification")
    if not isinstance(raw_parameters, dict) or not isinstance(raw_contract, dict):
        raise AnalysisRunError("diffusion request needs analysis and trajectory contracts")
    try:
        parameters = DiffusionAnalysisParameters.model_validate(raw_parameters)
        contract = TrajectoryContract.model_validate(raw_contract)
        qualification = (
            ProductionQualification.model_validate(raw_qualification)
            if isinstance(raw_qualification, dict)
            else None
        )
    except ValueError as error:
        raise AnalysisRunError(f"invalid diffusion analysis contract: {error}") from error
    if contract.segment_refs != request.artifact_refs:
        raise AnalysisRunError("trajectory segment refs must match request artifact refs exactly")
    if contract.segment_hashes != request.artifact_hashes:
        raise AnalysisRunError("trajectory segment hashes must match the request hash binding")
    started = datetime.now(UTC)
    trajectory = None
    try:
        trajectory = load_diffusion_trajectory(
            tuple(resolved[reference] for reference in request.artifact_refs),
            contract,
            memory_limit_bytes=parameters.maximum_working_memory_bytes,
        )
        result = analyze_self_diffusion(trajectory, parameters, qualification)
    except (MemoryError, ImportError, OSError, TypeError, ValueError) as error:
        raise AnalysisRunError(f"diffusion analysis failed: {error}") from error
    finally:
        if trajectory is not None:
            trajectory.universe.trajectory.close()

    failure_codes = sorted(
        {code for estimate in result.estimates for code in estimate.failure_codes}
    )
    if qualification is None:
        failure_codes.append("PRODUCTION_QUALIFICATION_MISSING")
    elif not qualification.qualified:
        failure_codes.extend(qualification.failure_codes)
        failure_codes.append("PRODUCTION_UNQUALIFIED")
    if any(estimate.calibration_status != "calibrated" for estimate in result.estimates):
        failure_codes.append("UNCERTAINTY_NOT_CALIBRATED")
    failure_codes = sorted(set(failure_codes))
    arrhenius_data = None
    raw_arrhenius_points = request.parameters.get("arrhenius_points")
    if raw_arrhenius_points is not None:
        if not isinstance(raw_arrhenius_points, list):
            raise AnalysisRunError(
                "arrhenius_points must be a list of qualified temperature estimates"
            )
        try:
            points = tuple(ArrheniusPoint.model_validate(item) for item in raw_arrhenius_points)
            actual_temperature = request.parameters.get("temperature_K")
            if not isinstance(actual_temperature, (int, float)) or not any(
                abs(point.temperature_K - float(actual_temperature)) < 1e-8 for point in points
            ):
                raise ValueError(
                    "Arrhenius inputs must include this run's actual production temperature"
                )
            arrhenius_data = fit_arrhenius(points).model_dump(mode="json")
        except ValueError as error:
            raise AnalysisRunError(f"invalid Arrhenius series: {error}") from error
    terminal_status = {
        "VERIFIED_RESULT": TerminalStatus.VERIFIED_RESULT,
        "PROVISIONAL_RESULT": TerminalStatus.PROVISIONAL_RESULT,
        "INCONCLUSIVE": TerminalStatus.INCONCLUSIVE,
    }[result.analysis_status]
    gate_status = {
        TerminalStatus.VERIFIED_RESULT: GateStatus.PASSED,
        TerminalStatus.PROVISIONAL_RESULT: GateStatus.WARNING,
        TerminalStatus.INCONCLUSIVE: GateStatus.INCONCLUSIVE,
    }[terminal_status]
    metrics = {
        "resolved_estimate_count": sum(
            estimate.diffusion_A2_per_ps is not None for estimate in result.estimates
        ),
        "estimate_count": len(result.estimates),
        "resource_estimate_bytes": result.resource_estimate_bytes,
        "production_qualified": qualification.qualified if qualification is not None else False,
    }
    gate = QualityGateResult(
        gate_id="diffusion-quality",
        gate_name="Diffusion physical, fit, and statistical qualification",
        status=gate_status,
        metrics=metrics,
        thresholds={
            "working_memory_limit_bytes": parameters.maximum_working_memory_bytes,
            "nominal_confidence_level": 0.95,
        },
        evidence_refs=request.artifact_refs,
        failure_codes=tuple(failure_codes) if gate_status is not GateStatus.PASSED else (),
        recommended_terminal_status=terminal_status,
    )
    claims = []
    for estimate in result.estimates:
        is_diagnostic = (
            estimate.diffusion_A2_per_ps is None or estimate.physical_status != "qualified"
        )
        claim_level = ClaimLevel.DIAGNOSTIC if is_diagnostic else ClaimLevel.PROVISIONAL
        claims.append(
            ScientificClaim(
                claim_id=f"diffusion-{estimate.species}-{estimate.direction}-{estimate.estimate_kind}",
                claim_type="diffusion_coefficient",
                level=claim_level,
                statement=(
                    "Diagnostic diffusion estimate; production physics is unqualified."
                    if is_diagnostic
                    else "Provisional diffusion estimate; uncertainty calibration is incomplete."
                ),
                value=estimate.diffusion_A2_per_ps,
                unit="angstrom^2/ps" if claim_level is ClaimLevel.PROVISIONAL else None,
                uncertainty=estimate.standard_error_A2_per_ps,
                conditions={
                    "species": estimate.species,
                    "direction": estimate.direction,
                    "estimate_kind": estimate.estimate_kind,
                    "window_start_ps": estimate.window_start_ps,
                    "window_end_ps": estimate.window_end_ps,
                },
                evidence_refs=request.artifact_refs,
                limitations=estimate.failure_codes
                or (
                    ("CI calibration has not been assessed.",)
                    if not is_diagnostic
                    else ("Not a qualified physical result.",)
                ),
            )
        )
    statistics = {
        "diffusion_result": result.model_dump(mode="json"),
        "analysis_cache_identity": identity,
    }
    if arrhenius_data is not None:
        statistics["arrhenius_result"] = arrhenius_data
    analysis_parameters = dict(request.parameters)
    analysis_parameters["property_kind"] = "diffusion"
    record = AnalysisRecord.create(
        analysis_id=request.analysis_id,
        analyzer_version="diffusion-analyzer-v1",
        input_hashes=request.artifact_hashes,
        parameters=analysis_parameters,
        statistics=statistics,
        quality_gates=(gate,),
        claims=tuple(claims),
        terminal_status=terminal_status,
        artifact_refs=request.artifact_refs,
        started_at=started,
        completed_at=datetime.now(UTC),
    )
    try:
        write_outputs(output_dir, record)
    except (OSError, ValueError) as error:
        raise AnalysisRunError(f"cannot write diffusion outputs: {error}") from error
    return record


def _elastic_geometry_gate(
    request: AnalysisRequest,
    resolved: dict[str, Path],
    observations: tuple[ElasticObservation, ...],
) -> QualityGateResult | None:
    if not request.recipe_ref.endswith("/v2"):
        return None
    specification = request.parameters.get("elastic_geometry")
    if not isinstance(specification, dict):
        return _geometry_gate(
            status=GateStatus.INCONCLUSIVE,
            failure_codes=("MISSING_GEOMETRY_EVIDENCE",),
            checked=0,
            expected=len(observations),
            invalid=(),
            evidence_refs=("analysis://elastic-geometry",),
        )
    reference_cell = specification.get("reference_cell")
    task_artifacts = specification.get("task_artifacts")
    if not isinstance(task_artifacts, dict) or not isinstance(reference_cell, list):
        return _geometry_gate(
            status=GateStatus.INCONCLUSIVE,
            failure_codes=("INVALID_GEOMETRY_SPEC",),
            checked=0,
            expected=len(observations),
            invalid=(),
            evidence_refs=("analysis://elastic-geometry",),
        )
    expected_ids = {item.task_id for item in observations}
    if set(task_artifacts) != expected_ids or any(
        not isinstance(reference, str) or reference not in resolved
        for reference in task_artifacts.values()
    ):
        return _geometry_gate(
            status=GateStatus.INCONCLUSIVE,
            failure_codes=("MISSING_GEOMETRY_EVIDENCE",),
            checked=0,
            expected=len(observations),
            invalid=(),
            evidence_refs=("analysis://elastic-geometry",),
        )
    invalid: list[str] = []
    validated_artifacts = cast(dict[str, str], task_artifacts)
    task_checks: dict[str, JsonValue] = {}
    try:
        for observation in observations:
            xx, yy, zz, yz, xz, xy = observation.engineering_strain
            target = (
                (xx, xy / 2, xz / 2),
                (xy / 2, yy, yz / 2),
                (xz / 2, yz / 2, zz),
            )
            actual_cell = read_lammps_data_cell(resolved[validated_artifacts[observation.task_id]])
            check = validate_elastic_cell_change(
                cast(CellMatrix, reference_cell), actual_cell, target
            )
            task_checks[observation.task_id] = {
                "target_tensor": [list(row) for row in target],
                "actual_tensor": [list(row) for row in check.actual_tensor],
                "tolerance": check.tolerance,
                "max_component_error": check.max_component_error,
                "failed_components": list(check.failed_components),
                "evidence_ref": validated_artifacts[observation.task_id],
            }
            if not check.passed:
                invalid.append(observation.task_id)
    except (OSError, UnicodeError, ValueError, TypeError):
        return _geometry_gate(
            status=GateStatus.INCONCLUSIVE,
            failure_codes=("INVALID_GEOMETRY_EVIDENCE",),
            checked=0,
            expected=len(observations),
            invalid=(),
            evidence_refs=tuple(validated_artifacts.values()),
        )
    return _geometry_gate(
        status=GateStatus.FAILED if invalid else GateStatus.PASSED,
        failure_codes=("ELASTIC_INPUT_GEOMETRY_INVALID",) if invalid else (),
        checked=len(observations),
        expected=len(observations),
        invalid=tuple(invalid),
        evidence_refs=tuple(validated_artifacts.values()),
        task_checks=task_checks,
    )


def _geometry_gate(
    *,
    status: GateStatus,
    failure_codes: tuple[str, ...],
    checked: int,
    expected: int,
    invalid: tuple[str, ...],
    evidence_refs: tuple[str, ...],
    task_checks: dict[str, JsonValue] | None = None,
) -> QualityGateResult:
    return QualityGateResult(
        gate_id="elastic-input-geometry",
        gate_name="Actual finite-strain cell geometry",
        status=status,
        metrics={
            "checked_count": checked,
            "expected_count": expected,
            "invalid_task_ids": list(invalid),
            "task_checks": task_checks or {},
        },
        thresholds={},
        evidence_refs=evidence_refs,
        failure_codes=failure_codes,
        recommended_terminal_status=(
            None if status is GateStatus.PASSED else TerminalStatus.INCONCLUSIVE
        ),
    )


def _elastic_parameters(request: AnalysisRequest) -> ElasticAnalysisParameters:
    allowed = {
        "max_condition_number",
        "max_relative_fit_residual",
        "max_positive_negative_asymmetry",
        "stability_eigenvalue_tolerance_GPa",
        "external_pressure_GPa",
        "stability_correction",
        "crystal_symmetry",
    }
    selected = {key: value for key, value in request.parameters.items() if key in allowed}
    return ElasticAnalysisParameters.model_validate(selected)


def _equilibrium_structure(
    request: AnalysisRequest,
    resolved: dict[str, Path],
    parameters: ElasticAnalysisParameters,
) -> Structure | None:
    if not parameters.crystal_symmetry.required:
        return None
    reference = request.parameters.get("equilibrium_structure_ref")
    if not isinstance(reference, str) or reference not in resolved:
        raise AnalysisRunError(
            "equilibrium structure reference is required for crystal symmetry analysis"
        )
    try:
        return Structure.from_file(resolved[reference])
    except Exception as error:
        raise AnalysisRunError(f"invalid equilibrium structure: {error}") from error


def _quality_gate(
    status: TerminalStatus,
    failure_codes: tuple[str, ...],
    result: ElasticTensorResult,
    parameters: ElasticAnalysisParameters,
) -> QualityGateResult:
    if status is TerminalStatus.VERIFIED_RESULT:
        gate_status = GateStatus.PASSED
    elif status is TerminalStatus.PROVISIONAL_RESULT:
        gate_status = GateStatus.WARNING
    else:
        gate_status = GateStatus.INCONCLUSIVE
    metrics: dict[str, JsonValue] = {
        "relative_fit_residual": result.relative_fit_residual,
        "condition_number": result.condition_number,
        "positive_negative_asymmetry": result.positive_negative_asymmetry,
        "strain_pair_diagnostics": [
            item.model_dump(mode="json") for item in result.strain_pair_diagnostics
        ],
    }
    return QualityGateResult(
        gate_id="elastic-fit-quality",
        gate_name="Finite-strain elastic fit quality",
        status=gate_status,
        metrics=metrics,
        thresholds={
            "max_condition_number": parameters.max_condition_number,
            "max_relative_fit_residual": parameters.max_relative_fit_residual,
            "max_positive_negative_asymmetry": parameters.max_positive_negative_asymmetry,
            "stability_eigenvalue_tolerance_GPa": parameters.stability_eigenvalue_tolerance_GPa,
        },
        evidence_refs=("analysis://elastic-fit",),
        failure_codes=failure_codes,
        recommended_terminal_status=None if gate_status is GateStatus.PASSED else status,
    )


def _symmetry_quality_gate(
    result: ElasticTensorResult,
    parameters: ElasticAnalysisParameters,
) -> QualityGateResult:
    symmetry_failures = tuple(
        code
        for code in result.failure_codes
        if code.startswith("CRYSTAL_") or code == "MECHANICALLY_UNSTABLE"
    )
    if result.crystal_system is None:
        gate_status = GateStatus.INCONCLUSIVE
    elif symmetry_failures:
        gate_status = GateStatus.WARNING
    else:
        gate_status = GateStatus.PASSED
    return QualityGateResult(
        gate_id="elastic-crystal-symmetry",
        gate_name="Crystal-symmetry projection and Born stability",
        status=gate_status,
        metrics={
            "crystal_system": result.crystal_system,
            "space_group_symbol": result.space_group_symbol,
            "space_group_number": result.space_group_number,
            "relative_projection_deviation": result.symmetry_projection_relative_deviation,
            "minimum_stiffness_eigenvalue_GPa": (
                min(result.stiffness_eigenvalues_GPa) if result.stiffness_eigenvalues_GPa else None
            ),
        },
        thresholds={
            "max_relative_projection_deviation": (
                parameters.crystal_symmetry.max_relative_projection_deviation
            ),
            "stability_eigenvalue_tolerance_GPa": (parameters.stability_eigenvalue_tolerance_GPa),
        },
        evidence_refs=("analysis://elastic-crystal-symmetry",),
        failure_codes=symmetry_failures,
        recommended_terminal_status=(
            None if gate_status is GateStatus.PASSED else result.terminal_status
        ),
    )


def _claims(
    status: TerminalStatus,
    tensor: tuple[tuple[float, ...], ...],
    evidence_refs: tuple[str, ...],
) -> tuple[ScientificClaim, ...]:
    if status not in {TerminalStatus.VERIFIED_RESULT, TerminalStatus.PROVISIONAL_RESULT}:
        return ()
    level = (
        ClaimLevel.VERIFIED if status is TerminalStatus.VERIFIED_RESULT else ClaimLevel.PROVISIONAL
    )
    return (
        ScientificClaim(
            claim_id="elastic-stiffness-tensor",
            claim_type="elastic_tensor",
            level=level,
            statement="Finite-strain stiffness tensor from the registered stress response.",
            value=[list(row) for row in tensor],
            unit="GPa",
            uncertainty=None,
            conditions={},
            evidence_refs=evidence_refs,
            limitations=("Valid only for the registered strain range and model boundary.",),
        ),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--artifact-map", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        run_analysis(args.request, args.artifact_map, args.output_dir)
    except AnalysisRunError as error:
        print(json.dumps({"error": "analysis_failed", "message": str(error)}, ensure_ascii=False))
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
