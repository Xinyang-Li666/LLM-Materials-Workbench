"""Python-API adapter over the pinned LLM-MatGen release."""

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast
from uuid import uuid4

from ..config.components import ExternalComponentBinding, llm_matgen_exporter_digest
from .capabilities import detect_capabilities
from .lammps_io import read_lammps_structure, validate_lammps_export
from .lineage import logical_ref, resolve_workspace_ref
from .models import (
    ArtifactManifest,
    ArtifactRef,
    CheckIssue,
    CheckReport,
    GeneratorKind,
    MatGenCapabilities,
    RevisionArtifact,
    RevisionImportRequest,
    StructureArtifact,
    StructureFormat,
    StructureRequest,
    TrajectoryReviewRequest,
)

if TYPE_CHECKING:
    from pymatgen.core.structure import Structure

    from .surface_gate import SurfaceAdsorptionGate, SurfaceSelection

GENERATOR_NAMES = {
    "solid_solution": "solid-solution",
    "grain_boundary": "grain-boundary",
    "stacking_fault": "stacking-fault",
}
SEEDED_GENERATORS = {"vacancy", "interstitial", "doping", "solid-solution"}
LAMMPS_STRUCTURE_ONLY = (
    "LAMMPS data contains structure, masses, and type mapping only; "
    "it does not include a potential or simulation parameters."
)


@dataclass(frozen=True)
class GenerationOutcome:
    """Detailed outcome including incomplete upstream runs."""

    status: str
    artifacts: list[StructureArtifact]
    errors: list[str]
    run_count: int
    success_count: int
    failure_count: int

    @property
    def ok(self) -> bool:
        return self.status == "completed"

    @property
    def state(self) -> str:
        """Alias for consumers that use the operation state terminology."""
        return self.status


class MatGenAdapter:
    def __init__(
        self,
        workspace_root: Path,
        *,
        surface_gate: "SurfaceAdsorptionGate | None" = None,
        external_binding: ExternalComponentBinding | None = None,
    ) -> None:
        self.workspace_root = workspace_root.resolve()
        self.surface_gate = surface_gate
        self.external_binding = external_binding

    def _require_current_binding(self) -> None:
        if self.external_binding is None:
            return
        loaded = import_module("llm_matgen")
        loaded_path = Path(loaded.__file__ or "").resolve()
        expected = (self.external_binding.root / "llm_matgen").resolve()
        if not loaded_path.is_relative_to(expected):
            raise RuntimeError(
                "CAPABILITY_UNAVAILABLE: imported LLM-MatGen is not the configured external binding"
            )

    def capabilities(self) -> MatGenCapabilities:
        self._require_current_binding()
        return detect_capabilities()

    def review_trajectory(self, request: TrajectoryReviewRequest) -> ArtifactManifest:
        self._require_current_binding()
        from .trajectory import review_trajectory

        return review_trajectory(self.workspace_root, request, self.capabilities())

    def generate(
        self,
        request: StructureRequest,
        *,
        surface_selection: "SurfaceSelection | None" = None,
        output_root: Path | None = None,
    ) -> list[StructureArtifact]:
        outcome = self.generate_detailed(
            request, surface_selection=surface_selection, output_root=output_root
        )
        if not outcome.ok:
            raise ValueError("LLM-MatGen generation incomplete: " + "; ".join(outcome.errors))
        return outcome.artifacts

    def generate_detailed(
        self,
        request: StructureRequest,
        *,
        surface_selection: "SurfaceSelection | None" = None,
        output_root: Path | None = None,
    ) -> GenerationOutcome:
        """Return upstream status and independently checked outputs."""
        self._require_current_binding()
        if request.generator is GeneratorKind.ADSORPTION:
            if self.surface_gate is None or surface_selection is None:
                from .surface_gate import AdsorptionGateError

                raise AdsorptionGateError(
                    "adsorption requires an explicit registered surface selection"
                )
            self.surface_gate.authorize(request, surface_selection)
        services = import_module("llm_matgen.services.generation")
        sources = import_module("llm_matgen.sources.local")
        exporters = import_module("llm_matgen.io.exporters")
        upstream_models = import_module("llm_matgen.generators.models")

        input_paths = [
            str(resolve_workspace_ref(self.workspace_root, reference))
            for reference in request.input_refs
        ]
        generator = GENERATOR_NAMES.get(request.generator.value, request.generator.value)
        parameters = dict(request.parameters)
        if generator in SEEDED_GENERATORS:
            parameters["seed"] = request.seed
        selected_output_root = (
            output_root.resolve()
            if output_root is not None
            else self.workspace_root / "artifacts" / "matgen"
        )
        if not selected_output_root.is_relative_to(self.workspace_root):
            raise ValueError("generation output root escapes workspace")
        source = _MappedLocalSource(
            sources.LocalStructureSource([self.workspace_root]),
            tuple(Path(path) for path in input_paths),
            request.lammps_type_map,
        )
        service = services.GenerationService(source)
        export_formats = [upstream_models.OutputFormat(item.value) for item in request.formats]
        export_values: dict[str, object] = {"formats": export_formats}
        if request.lammps_type_map is not None and StructureFormat.LAMMPS_DATA in request.formats:
            if "lammps_type_map" not in exporters.ExportOptions.model_fields:
                raise RuntimeError("CAPABILITY_UNAVAILABLE: bound exporter lacks full type-map API")
            export_values["lammps_type_map"] = request.lammps_type_map
        upstream_request = services.GenerationRequest(
            generator=generator,
            input_refs=input_paths,
            parameters=parameters,
            export_options=exporters.ExportOptions(**export_values),
            limits=services.ExecutionLimits(
                max_structures=request.max_structures,
                max_atoms_per_structure=request.max_atoms,
                output_root=selected_output_root,
            ),
            viewer=request.viewer,
        )
        result = service.run(upstream_request)
        artifacts: list[StructureArtifact] = []
        errors: list[str] = []
        accepted_formats: dict[tuple[int, str], set[StructureFormat]] = {}
        generated_count = 0
        for run_number, run in enumerate(result.runs):
            generated_count += len(run.generation.generated)
            generated = {item.record.structure_id: item for item in run.generation.generated}
            records = {key: item.record for key, item in generated.items()}
            errors.extend(f"run {run_number + 1}: {message}" for message in run.errors)
            if not run.ok and not run.errors:
                errors.append(f"run {run_number + 1}: upstream generation did not complete")
            for exported in run.artifacts:
                generated_source = generated.get(exported.structure_id)
                if generated_source is None:
                    errors.append(
                        f"run {run_number + 1}: unknown exported structure {exported.structure_id}"
                    )
                    continue
                record = records[exported.structure_id]
                report = run.check_reports.get(exported.structure_id)
                if report is None:
                    errors.append(f"run {run_number + 1}: missing structure check report")
                    continue
                warnings = [*run.generation.warnings, *run.errors]
                warnings.extend(
                    issue.message for issue in report.issues if issue.level.value != "info"
                )
                metadata = dict(exported.metadata)
                if exported.format.value == StructureFormat.LAMMPS_DATA.value:
                    try:
                        metadata = self._verified_lammps_metadata(
                            exported,
                            generated_source.structure,
                            requested_type_map=request.lammps_type_map,
                        )
                    except (OSError, TypeError, ValueError, KeyError) as exc:
                        errors.append(
                            f"run {run_number + 1}, {record.structure_id}: "
                            f"LAMMPS data validation failed: {exc}"
                        )
                        continue
                    warnings.append(LAMMPS_STRUCTURE_ONLY)
                accepted_formats.setdefault((run_number, exported.structure_id), set()).add(
                    StructureFormat(exported.format.value)
                )
                parent_hashes = [record.parent_structure_id, *record.parent_structure_ids.values()]
                artifacts.append(
                    StructureArtifact(
                        artifact_id=exported.sha256,
                        structure_ref=logical_ref(self.workspace_root, exported.path),
                        format=StructureFormat(exported.format.value),
                        formula=record.formula,
                        atom_count=record.n_atoms,
                        structure_hash=record.structure_id,
                        parent_hashes=list(dict.fromkeys(parent_hashes)),
                        actual_parameters=record.actual_parameters,
                        warnings=warnings,
                        manifest_ref=logical_ref(self.workspace_root, run.manifest_path),
                        viewer_ref=(
                            logical_ref(self.workspace_root, run.viewer_path)
                            if run.viewer_path is not None
                            else None
                        ),
                        metadata=metadata,
                    )
                )
        if not result.ok and not errors:
            errors.append("upstream LLM-MatGen service returned an incomplete result")
        if not artifacts:
            errors.append("generation produced no accepted structure artifacts")
        success_count = 0
        for run_number, run in enumerate(result.runs):
            for item in run.generation.generated:
                key = (run_number, item.record.structure_id)
                missing = request.formats - accepted_formats.get(key, set())
                if missing:
                    errors.append(
                        f"run {run_number + 1}, {key[1]}: missing validated formats "
                        + ", ".join(sorted(value.value for value in missing))
                    )
                else:
                    success_count += 1
        failure_count = generated_count - success_count
        if not result.runs:
            failure_count = max(failure_count, 1)
        elif generated_count == 0 and errors:
            failure_count = max(failure_count, sum(not run.ok for run in result.runs))
        if errors:
            failure_count = max(failure_count, 1)
        state = "completed" if not errors else "partial" if artifacts else "failed"
        return GenerationOutcome(
            status=state,
            artifacts=artifacts,
            errors=errors,
            run_count=len(result.runs),
            success_count=success_count,
            failure_count=failure_count,
        )

    def _verified_lammps_metadata(
        self,
        exported: Any,
        source: "Structure",
        *,
        requested_type_map: dict[int, str] | None,
    ) -> dict[str, Any]:
        actual_hash = hashlib.sha256(exported.path.read_bytes()).hexdigest()
        if actual_hash != exported.sha256:
            raise ValueError("LAMMPS exported artifact hash does not match its content")
        metadata = dict(exported.metadata)
        raw_map = metadata.get("type_map")
        if not isinstance(raw_map, dict):
            raise ValueError("LAMMPS export requires explicit element metadata")
        mapping = {int(key): str(value) for key, value in raw_map.items()}
        style = metadata.get("atom_style")
        tilted = validate_lammps_export(
            exported.path,
            source,
            type_map=mapping,
            atom_style=style if isinstance(style, str) else None,
        )
        validated: list[str] = []
        if requested_type_map is not None:
            expected = {str(index): symbol for index, symbol in requested_type_map.items()}
            if metadata.get("type_map") != expected:
                raise ValueError("LAMMPS data did not retain the full model type map")
            validated.append("explicit_full_type_map")
        if tilted:
            validated.append("triclinic_cell")
        metadata["cell_kind"] = "triclinic" if tilted else "orthogonal"
        metadata["round_trip_reader"] = "pymatgen.io.lammps.data.LammpsData"
        metadata["round_trip_checks"] = [
            "lattice_metric",
            "periodic_coordinates",
            "atom_types",
            "full_mass_table",
        ]
        metadata["validated_capabilities"] = validated
        if self.external_binding is not None:
            metadata["capability_component_digest"] = llm_matgen_exporter_digest(
                self.external_binding
            )
        return metadata

    def check(self, artifact: StructureArtifact) -> CheckReport:
        self._require_current_binding()
        checks = import_module("llm_matgen.checks.checker")
        structure = self.read_structure(artifact)
        report = checks.LightStructureChecker().check(structure)
        return CheckReport(
            atom_count=report.n_atoms,
            formula=report.formula,
            issues=[
                CheckIssue(
                    code=issue.code,
                    level=issue.level.value,
                    message=issue.message,
                    details=issue.details,
                )
                for issue in report.issues
            ],
            metrics=report.metrics,
            can_export=report.can_export,
        )

    def export(
        self,
        artifact: StructureArtifact,
        formats: set[StructureFormat],
        *,
        lammps_type_map: dict[int, str] | None = None,
        output_root: Path | None = None,
    ) -> list[ArtifactRef]:
        if not formats:
            raise ValueError("at least one export format is required")
        if lammps_type_map is not None and StructureFormat.LAMMPS_DATA not in formats:
            raise ValueError("lammps_type_map requires LAMMPS data export")
        self._require_current_binding()
        exporters = import_module("llm_matgen.io.exporters")
        upstream_models = import_module("llm_matgen.generators.models")
        if (
            lammps_type_map is not None
            and "lammps_type_map" not in exporters.ExportOptions.model_fields
        ):
            raise RuntimeError(
                "CAPABILITY_UNAVAILABLE: bound LLM-MatGen exporter lacks "
                "explicit LAMMPS type-map support"
            )
        structure = self.read_structure(artifact)
        output_dir = (
            output_root.resolve()
            if output_root is not None
            else self.workspace_root / "artifacts" / "matgen-exports" / f"export-{uuid4().hex}"
        )
        if not output_dir.is_relative_to(self.workspace_root):
            raise ValueError("export output root escapes workspace")
        option_values = {
            "formats": [upstream_models.OutputFormat(item.value) for item in formats],
            "output_dir": output_dir,
        }
        if lammps_type_map is not None:
            option_values["lammps_type_map"] = lammps_type_map
        options = exporters.ExportOptions(**option_values)
        exported = exporters.StructureExporter().export_structure(
            structure, artifact.structure_hash, options
        )
        artifacts: list[ArtifactRef] = []
        for item in exported.artifacts:
            metadata = dict(item.metadata)
            if item.format.value == StructureFormat.LAMMPS_DATA.value:
                metadata = self._verified_lammps_metadata(
                    item, structure, requested_type_map=lammps_type_map
                )
            artifacts.append(
                ArtifactRef(
                    artifact_id=item.sha256,
                    ref=logical_ref(self.workspace_root, item.path),
                    format=StructureFormat(item.format.value),
                    sha256=item.sha256,
                    metadata=metadata,
                )
            )
        return artifacts

    def import_revision(self, request: RevisionImportRequest) -> RevisionArtifact:
        self._require_current_binding()
        parent_path = resolve_workspace_ref(self.workspace_root, request.parent_ref)
        child_path = resolve_workspace_ref(self.workspace_root, request.child_ref)
        sidecar_path = resolve_workspace_ref(self.workspace_root, request.sidecar_ref)
        output_root = (self.workspace_root / request.output_root).resolve()
        if not output_root.is_relative_to(self.workspace_root):
            raise ValueError("revision output root escapes workspace")

        readers = import_module("llm_matgen.io.readers")
        revisions = import_module("llm_matgen.adsorption.revision")
        parent = readers.read_structure(parent_path)
        child = readers.read_structure(child_path)
        sidecar_data = json.loads(sidecar_path.read_text(encoding="utf-8"))
        if not isinstance(sidecar_data, dict) or sidecar_data.get("version") != 2:
            raise ValueError("only revision sidecar v2 is accepted")
        sidecar = revisions.RevisionSidecarV2.model_validate(sidecar_data)
        imported = revisions.RevisionImporter(output_root).import_revision(parent, child, sidecar)
        manifest_path = imported.path / "manifest.json"
        manifest_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        return RevisionArtifact(
            revision_id=imported.child_hash,
            version=2,
            ref=logical_ref(self.workspace_root, imported.path),
            parent_hash=imported.parent_hash,
            child_hash=imported.child_hash,
            manifest_ref=logical_ref(self.workspace_root, manifest_path),
            manifest_hash=manifest_hash,
        )

    def read_structure(self, artifact: StructureArtifact) -> "Structure":
        """Use the bound component with standard mapped LAMMPS I/O at the boundary."""
        self._require_current_binding()
        path = resolve_workspace_ref(self.workspace_root, artifact.structure_ref)
        if artifact.format is not StructureFormat.LAMMPS_DATA:
            readers = import_module("llm_matgen.io.readers")
            return cast("Structure", readers.read_structure(path, fmt=artifact.format.value))
        raw_mapping = artifact.metadata.get("type_map", {})
        if not isinstance(raw_mapping, dict):
            raise ValueError("LAMMPS artifact type_map is invalid")
        style = artifact.metadata.get("atom_style")
        return read_lammps_structure(
            path,
            type_map={int(key): str(value) for key, value in raw_mapping.items()},
            atom_style=style if isinstance(style, str) else None,
        )


class _MappedLocalSource:
    """Inject standard mapped data reading through MatGen's existing source protocol."""

    def __init__(
        self, source: Any, inputs: tuple[Path, ...], mapping: dict[int, str] | None
    ) -> None:
        self.source = source
        self.inputs = {path.resolve() for path in inputs}
        self.mapping = mapping

    def get(self, reference: str) -> Any:
        path = Path(reference).resolve()
        if path not in self.inputs:
            raise ValueError("structure source was not declared by this request")
        if path.suffix.lower() not in {".data", ".lammps"}:
            return self.source.get(reference)
        structure = read_lammps_structure(path, type_map=self.mapping or {})
        upstream = import_module("llm_matgen.sources.models")
        hashing = import_module("llm_matgen.utils.structure")
        digest = hashing.structure_sha256(structure)
        return upstream.SourceStructure(
            artifact_id=digest,
            source_kind="local",
            source_reference=reference,
            structure_hash=digest,
            retrieved_at=datetime.now(UTC),
            local_path=path,
            structure=structure,
        )

    def get_molecule(self, reference: str) -> Any:
        return self.source.get_molecule(reference)
