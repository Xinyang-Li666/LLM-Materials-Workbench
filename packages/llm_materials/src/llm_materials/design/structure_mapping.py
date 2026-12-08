"""Composition mapping to existing MatGen and already-authorized execution plans."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from llm_materials.knowledge.contracts import ArtifactRef, canonical_sha256
from llm_materials.matgen.operation_models import StructureOperationRequest

from .candidates import check_candidate
from .contracts import Candidate, DesignTask
from .data import read_ref


def candidate_to_structure_request(
    candidate: Candidate | dict[str, Any],
    template_ref: ArtifactRef,
    *,
    task: DesignTask,
    project_root: Path,
    seed: int,
) -> StructureOperationRequest:
    candidate = candidate.model_dump(mode="json") if hasattr(candidate, "model_dump") else candidate
    if check_candidate(candidate, task)["feasibility"] == "failed":
        raise ValueError("candidate violates task")
    template_ref.resolve(project_root)
    from pymatgen.core.structure import Structure

    template = Structure.from_file(template_ref.resolve(project_root))
    species = [e for site in task.sites for e in site.species]
    if len(species) != len(set(species)):
        raise ValueError("overlapping sublattice species require explicit existing site mapping")
    steps = []
    for i, site in enumerate(task.sites):
        host = site.species[0]
        if host not in template.symbol_set:
            raise ValueError("template must explicitly contain each first-species site host")
        ratios = {e: v for e, v in candidate["site_fractions"][site.site_id].items() if v > 0}
        steps.append(
            dict(
                step_id="site-" + site.site_id,
                kind="generate",
                request=dict(
                    request_id="map-" + site.site_id,
                    generator="solid_solution",
                    input_refs=[
                        template_ref.relative_path
                        if i == 0
                        else "@step:site-" + task.sites[i - 1].site_id + ":0"
                    ],
                    parameters=dict(
                        target_element=host, substituents=ratios, method="random", variants=1
                    ),
                    formats=["cif"],
                    seed=seed,
                    max_structures=1,
                    max_atoms=len(template),
                    viewer=False,
                ),
            )
        )
    return StructureOperationRequest.model_validate(
        dict(
            operation_id="design-" + canonical_sha256(candidate)[:20],
            steps=steps,
            required_elements=[],
            max_total_structures=len(steps),
        )
    )


def generate_candidate_structure(
    candidate: Candidate | dict[str, Any],
    template_ref: ArtifactRef,
    *,
    task: DesignTask,
    project_root: Path,
    seed: int,
    predict_realized: Callable[[dict[str, Any]], Any] | None = None,
) -> dict[str, Any]:
    """Invoke the pinned adapter; this helper neither authorizes nor submits MD."""
    from pymatgen.core.structure import Structure

    from llm_materials.matgen.adapter import MatGenAdapter
    from llm_materials.matgen.lineage import resolve_workspace_ref

    request = candidate_to_structure_request(
        candidate, template_ref, task=task, project_root=project_root, seed=seed
    )
    adapter = MatGenAdapter(project_root)
    outputs: list[Any] = []
    for step in request.steps:
        source = template_ref.relative_path if not outputs else outputs[-1].structure_ref
        assert step.request is not None
        generation = step.request.model_copy(
            update={"input_refs": [source], "request_id": request.operation_id + "-" + step.step_id}
        )
        generated = adapter.generate(generation)
        if len(generated) != 1:
            raise ValueError("expected one real MatGen structure per site")
        outputs.append(generated[0])
    structure = Structure.from_file(resolve_workspace_ref(project_root, outputs[-1].structure_ref))
    counts = structure.composition.get_el_amt_dict()
    actual = {}
    for site in task.sites:
        total = sum(counts.get(e, 0) for e in site.species)
        if not total:
            raise ValueError("realized sublattice missing")
        actual[site.site_id] = {e: counts.get(e, 0) / total for e in site.species}
    raw = candidate.model_dump(mode="json") if hasattr(candidate, "model_dump") else candidate
    deviation = {
        site.site_id: {
            e: actual[site.site_id][e] - raw["site_fractions"][site.site_id][e]
            for e in site.species
        }
        for site in task.sites
    }
    changed = any(abs(value) > 1e-10 for values in deviation.values() for value in values.values())
    realized = {**raw, "site_fractions": actual}
    return dict(
        schema_version="material-design-structure-mapping/1.0",
        candidate_id=raw["candidate_id"],
        template_ref=template_ref.model_dump(mode="json"),
        seed=seed,
        operation=request.model_dump(mode="json"),
        artifacts=[o.model_dump(mode="json") for o in outputs],
        actual_site_fractions=actual,
        composition_deviation=deviation,
        atom_count=len(structure),
        requires_reprediction=changed,
        realized_candidate=realized,
        realized_prediction=predict_realized(realized) if predict_realized else None,
        model_applicability="unknown",
        validation_state="needs_reprediction"
        if changed and predict_realized is None
        else "insufficient_evidence",
    )


def prepare_validation(
    candidate_refs: Sequence[ArtifactRef],
    route_ref: ArtifactRef,
    *,
    project_root: Path,
    authorization_service: Any = None,
) -> dict[str, Any]:
    """Read only existing exact execution manifests; no thermal-conductivity backend."""
    from llm_materials.workflow.artifacts import ResearchArtifactType

    from .authorization import DesignScopeEvidence, validate_design_evidence
    from .contracts import Candidate

    root = Path(project_root)
    route = read_ref(route_ref, root)
    if route.get("schema_version") != "material-design-validation-route/1.0":
        raise ValueError("unknown validation route")
    from .contracts import DesignTask

    task_ref = ArtifactRef.model_validate(route["task_ref"])
    task = DesignTask.model_validate(read_ref(task_ref, root))
    if task.project_id != route["project_id"]:
        raise ValueError("validation project/task differs")
    if (
        authorization_service is not None
        and authorization_service.layout.project_dir(route["project_id"]).resolve()
        != root.resolve()
    ):
        raise ValueError("validation project root differs")
    candidates = [Candidate.model_validate(read_ref(ref, root)) for ref in candidate_refs]
    if not candidates:
        raise ValueError("candidate references required")
    for candidate in candidates:
        if check_candidate(candidate.model_dump(mode="json"), task)["feasibility"] == "failed":
            raise ValueError("validation candidate differs from task")
        for model_ref in candidate.model_refs:
            model = read_ref(model_ref, root)
            if model.get("task_sha256") != task_ref.sha256:
                raise ValueError("candidate model belongs to another task")
    if set(route.get("candidate_sha256", [])) != {ref.sha256 for ref in candidate_refs}:
        raise ValueError("route candidate binding differs")
    if authorization_service is None:
        return dict(
            status="needs_input",
            execution_tasks=[],
            submitted_count=0,
            remaining_gaps=["existing approved execution context required"],
            model_applicability="unknown",
        )
    service = authorization_service
    active = service.active(route["project_id"])
    if active is None:
        raise ValueError("approved validation scope required")
    if hasattr(active[1], "task_ref") and active[1].task_ref != task_ref:
        raise ValueError("active scope task differs")
    tasks: list[dict[str, Any]] = []
    for value in route["scope_evidence_refs"]:
        raw = read_ref(ArtifactRef.model_validate(value), root)
        if raw.get("schema_version") == "design-scope-evidence/1.0":
            evidence = DesignScopeEvidence.model_validate(raw)
            if evidence.method_id != route["method_id"]:
                raise ValueError("validation method identity differs")
            _, bound = validate_design_evidence(service, active, evidence)
            tasks.extend(t.model_dump(mode="json") for t in bound)
        else:
            from llm_materials.workflow.research_authorization import SubmissionScopeEvidence

            md_evidence = SubmissionScopeEvidence.model_validate(raw)
            if md_evidence.stage_id != route["method_id"]:
                raise ValueError("validation stage identity differs")
            service._validate(active, md_evidence)
            manifest = service.artifacts.read(
                route["project_id"], ResearchArtifactType.SUBMISSION, md_evidence.manifest_version
            )
            tasks.extend(manifest.content["tasks"])
    if not tasks:
        raise ValueError("existing bound execution tasks required")
    return dict(
        status="prepared",
        execution_tasks=tasks,
        submitted_count=0,
        model_applicability="unknown",
        method_id=route["method_id"],
        remaining_gaps=["inherits existing method limitations; no new scientific backend"],
    )
