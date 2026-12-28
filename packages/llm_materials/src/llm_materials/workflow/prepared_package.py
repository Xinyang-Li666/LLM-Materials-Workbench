"""Freeze an already prepared project package through the common execution path."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path, PurePosixPath

from filelock import FileLock
from pydantic import Field

from llm_materials.contracts.common import NonEmptyStr, Sha256Hex, StrictContract
from llm_materials.contracts.execution import ApprovalStage
from llm_materials.execution.dispatcher import (
    execution_input_hash,
    execution_resources_hash,
    execution_task_hash,
)
from llm_materials.execution.models import ExecutionTask, NormalizedExecutionState, ResourceRequest
from llm_materials.execution.strategy import (
    ExecutionStrategyRequest,
    ordinary_submission_preview,
    resolve_execution_strategy,
)
from llm_materials.routing.co_research_policy import CliBinding

from .approval import content_hash
from .artifacts import ResearchArtifactType
from .discussion import ImplementationPlanDraft
from .orchestration import CapabilityUnavailable
from .research_authorization import ResearchAuthorizationService
from .states import WorkflowPhase

PACKAGE_FILENAME = "prepared-execution-package.json"


def reopen_unsubmitted_prepared_plan(workflow, project_id, plan, *, actor, scopes=None):
    """Revise an unsubmitted package without deleting its immutable preparation history.

    This does not approve the replacement plan or authorize a retry. A submission
    intent, including an uncertain one, must be reconciled rather than superseded.
    """
    from .events import EventType, make_event

    state = workflow.status(project_id)
    if state.phase is not WorkflowPhase.SUBMISSION_REVIEW:
        raise ValueError("plan revision requires an unapproved submission review")
    stored = workflow.artifacts.read(project_id, ResearchArtifactType.PLAN, plan.version)
    if stored != plan or plan.project_id != project_id:
        raise ValueError("replacement plan must be persisted in this project")
    scopes = scopes or ResearchAuthorizationService(workflow)
    ledger = scopes.execution_context(project_id).ledger
    version = workflow.artifacts.next_version(project_id, ResearchArtifactType.SUBMISSION) - 1
    manifest = workflow.artifacts.read(project_id, ResearchArtifactType.SUBMISSION, version)
    if manifest is None or not manifest.content.get("attempts"):
        raise ValueError("current prepared attempts are unavailable")
    for item in manifest.content["attempts"]:
        attempt_id = item["attempt_id"]
        try:
            ledger.get_submission_intent(attempt_id)
        except KeyError:
            pass
        else:
            raise ValueError("submission intent exists; reconcile instead of revising")
        attempt = ledger.get_attempt(attempt_id)
        if (
            attempt.scheduler_job_id
            or attempt.normalized_state != NormalizedExecutionState.UNSUBMITTED
        ):
            raise ValueError("only never-submitted attempts may be superseded")
    workflow.event_store.append(
        make_event(
            project_id,
            state.revision + 1,
            EventType.PLAN_DRAFTED,
            actor,
            {
                "artifact_type": "plan",
                "artifact_version": plan.version,
                "artifact_hash": plan.content_hash,
                "superseded_unsubmitted_manifest_hash": manifest.content_hash,
            },
            previous_hash=state.last_event_hash,
        ),
        expected_revision=state.revision,
    )
    return workflow.status(project_id)


def stage_execution_package(
    tasks,
    resources,
    execution_strategy,
    workspace_root: Path,
    files_by_task: Mapping[str, Mapping[str, bytes]],
) -> dict:
    """Stage explicit package bytes before plan approval and return their true hashes.

    UTF-8 shell files are normalized to LF here, before input hashes and plan binding
    are produced. Existing different files are never overwritten.
    """
    root = workspace_root.resolve()
    staged = []
    for raw_task in tasks:
        task = ExecutionTask.model_validate(raw_task)
        files = files_by_task.get(task.task_id, {})
        if set(files) != set(task.forward_files):
            raise ValueError("package bytes must cover exactly the declared forward files")
        work = (root / task.work_path).resolve()
        if not work.is_relative_to(root):
            raise ValueError("task work path escapes execution workspace")
        for name, data in files.items():
            relative = PurePosixPath(name)
            if relative.is_absolute() or ".." in relative.parts or "\\" in name:
                raise ValueError("package file path must be relative POSIX")
            content = data
            if relative.suffix.lower() in {".sh", ".bash"}:
                content = (
                    content.decode("utf-8")
                    .replace("\r\n", "\n")
                    .replace("\r", "\n")
                    .encode("utf-8")
                )
            destination = (work / name).resolve()
            if not destination.is_relative_to(work):
                raise ValueError("package file escapes task work path")
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists() and destination.read_bytes() != content:
                raise FileExistsError(f"refusing to overwrite different package input: {name}")
            if not destination.exists():
                destination.write_bytes(content)
        task = task.model_copy(
            update={"input_hash": execution_input_hash(work, task.forward_files)}
        )
        staged.append(task.model_dump(mode="json"))
    return {
        "tasks": staged,
        "resources": ResourceRequest.model_validate(resources).model_dump(mode="json"),
        "execution_strategy": ExecutionStrategyRequest.model_validate(
            execution_strategy
        ).model_dump(mode="json"),
    }


def prepared_package_hash(raw: dict) -> str:
    """Hash the reviewed package specification without its approval back-reference."""
    tasks = []
    for item in raw.get("tasks", []):
        if not isinstance(item, dict):
            raise ValueError("prepared package tasks must be objects")
        tasks.append({key: value for key, value in item.items() if key != "approval_hash"})
    return content_hash(
        {
            "tasks": tasks,
            "resources": raw.get("resources"),
            "execution_strategy": raw.get("execution_strategy"),
            "environment_runtime_profile": raw.get("environment_runtime_profile"),
            "environment_preflight": raw.get("environment_preflight"),
            **({"trial_bindings": _trial_bindings(raw)} if "trial_bindings" in raw else {}),
        }
    )


def _trial_bindings(raw):
    from pydantic import TypeAdapter

    hashes = TypeAdapter(dict[str, Sha256Hex]).validate_python(raw["trial_bindings"])
    if set(hashes) != {"mapping_hash", "recipe_hash", "model_contract_hash", "potential_hash"}:
        raise ValueError("invalid prepared trial bindings")
    resources = ResourceRequest.model_validate(raw["resources"])
    return {**hashes, "resource_hash": execution_resources_hash(resources)}


class BoundReview(StrictContract):
    expected_revision: int = Field(ge=1)
    task_ref: NonEmptyStr = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]*$")
    ownership_version: int = Field(ge=1)
    binding_revision: int = Field(ge=1)


class ModelingPlanReview(BoundReview):
    design_hash: Sha256Hex
    requests_file: NonEmptyStr
    requests_hash: Sha256Hex


class PreparedPlanReview(BoundReview):
    package_file: NonEmptyStr
    package_hash: Sha256Hex
    workspace: NonEmptyStr


def _within_project(project: Path, name: str) -> Path:
    path = (project / name).resolve()
    if Path(name).is_absolute() or not path.is_relative_to(project):
        raise ValueError("prepared plan source escapes the project")
    return path


def _review_binding(project: Path, project_id: str, request: BoundReview):
    project = project.resolve()
    scope = dict(
        project_id=project_id,
        ownership_version=request.ownership_version,
        task_ref=request.task_ref,
    )
    assignment_name = f"routing/assignments/{request.task_ref}.json"
    assignment = json.loads(_within_project(project, assignment_name).read_text(encoding="utf-8"))
    if any(assignment.get(key) != value for key, value in scope.items()):
        raise ValueError("prepared plan assignment scope mismatch")
    binding_name = f"routing/lead/workflow-{content_hash(scope)}.json"
    bindings = json.loads(_within_project(project, binding_name).read_text(encoding="utf-8"))[
        "bindings"
    ]
    if not bindings:
        raise ValueError("prepared plan requires a current workflow binding")
    binding = bindings[-1]
    if (
        binding["scope"] != scope
        or binding["revision"] != request.binding_revision
        or binding["workflow_id"] != "research-loop"
    ):
        raise ValueError("prepared plan workflow binding changed")
    switch = {
        key: binding[key]
        for key in (
            "request_id",
            "expected_revision",
            "workflow_id",
            "workflow_version",
            "policy_hash",
            "models",
        )
    }
    if content_hash(switch) != binding["command_hash"]:
        raise ValueError("prepared plan workflow binding checksum mismatch")
    models = {}
    policy_hashes = set()
    for seat in ("peer-1", "peer-2"):
        route = binding["routes"][seat]
        cli = CliBinding.model_validate(route["cli"])
        if (
            route["seat"] != seat
            or route["route_id"] != binding["models"][seat]
            or content_hash(cli.model_dump(mode="json")) != route["route_id"]
        ):
            raise ValueError("prepared plan model binding mismatch")
        models[seat] = cli.model
        policy_hashes.add(route["policy_hash"])
    if len(set(models.values())) != 2 or len(policy_hashes) != 1:
        raise ValueError("prepared plan requires distinct co-research models")

    return (
        models,
        f"{binding_name}#revision={request.binding_revision}&sha256={content_hash(binding)}",
    )


def modeling_plan_draft(project: Path, project_id: str, request: ModelingPlanReview, design):
    """Only a design-referenced local list can become a modeling-only plan."""
    import hashlib

    from llm_materials.matgen.lineage import resolve_workspace_ref
    from llm_materials.matgen.operation_models import StructureOperationRequest

    models, binding_ref = _review_binding(project, project_id, request)
    refs = design.content["evidence_refs"]
    if design.content_hash != request.design_hash or not any(
        ref.endswith("#sha256=" + request.requests_hash) for ref in refs
    ):
        raise ValueError("modeling requests must be frozen by the approved design")
    raw = _within_project(project, request.requests_file).read_bytes()
    if hashlib.sha256(raw).hexdigest() != request.requests_hash:
        raise ValueError("modeling request file changed")
    operations = json.loads(raw)
    if not isinstance(operations, list) or not operations:
        raise ValueError("expected a nonempty list of modeling requests")
    entries = []
    sources = {}
    for item in operations:
        from llm_materials.matgen.operation_models import validate_generation_parameters
        op = StructureOperationRequest.model_validate(item)
        validate_generation_parameters(op)
        if any(row["operation_id"] == op.operation_id for row in entries):
            raise ValueError("duplicate modeling operation")
        for step in op.steps:
            if step.kind.value == "collect_mp" or step.material_ids:
                raise ValueError("local modeling cannot download materials")
            inputs = list(step.source_refs)
            if step.request:
                inputs.extend(step.request.input_refs)
            for name in inputs:
                if not name.startswith("@step:"):
                    path = resolve_workspace_ref(project, name)
                    sources[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        entries.append(
            dict(
                operation_id=op.operation_id, request_hash=content_hash(op.model_dump(mode="json"))
            )
        )
    if not sources:
        raise ValueError("local modeling requires a source")
    draft = ImplementationPlanDraft(
        steps=[
            "Local modeling only. No MD submission or remote execution.",
            *[f"Build and check {row['operation_id']}" for row in entries],
            "Verify site identities, composition, atom count, "
            "charge and exports before package review.",
        ],
        approval_gates=["plan", "start"],
        structure_operations=entries,
        evidence_refs=[
            f"approved-design#sha256={design.content_hash}",
            binding_ref,
            f"local-modeling:{request.requests_file}#sha256={request.requests_hash}",
            *[f"model-source:{name}#sha256={digest}" for name, digest in sorted(sources.items())],
            *refs,
        ],
    )
    return draft, models


def local_modeling_plan(workflow, project_id):
    record = workflow.current_approval(project_id, ApprovalStage.PLAN)
    if record is None:
        return None
    plan = workflow.artifacts.read(project_id, ResearchArtifactType.PLAN, record.artifact_version)
    if plan and any(
        ref.startswith("local-modeling:") for ref in plan.content.get("evidence_refs", [])
    ):
        if plan.content_hash != record.artifact_hash:
            raise ValueError("modeling plan changed")
        return plan
    return None


def check_model_sources(project, plan):
    import hashlib

    from llm_materials.matgen.lineage import resolve_workspace_ref

    for ref in plan.content["evidence_refs"]:
        if ref.startswith("model-source:"):
            name, digest = ref.removeprefix("model-source:").rsplit("#sha256=", 1)
            if (
                hashlib.sha256(resolve_workspace_ref(project, name).read_bytes()).hexdigest()
                != digest
            ):
                raise ValueError("modeling source changed")


def _approved_supplement(service, project_id, manifest):
    service._verify_approval_identity(project_id, manifest)
    service._verify_frozen_sources(project_id, manifest)
    action = service._find_action_approval(project_id, manifest.content_hash)
    if (
        not action
        or action.content["approvals"] != manifest.content["approvals"]
        or action.content["approval_record"]["stage"] != "action"
        or action.content["approval_record"]["project_id"] != project_id
        or action.content["approval_record"]["actor"] != action.content["actor"]
        or action.content["approval_record"]["artifact_version"] != manifest.version
        or action.content["operation_id"] != manifest.content["operation_id"]
        or action.content["manifest_version"] != manifest.version
        or action.content["approval_record"]["artifact_hash"] != manifest.content_hash
    ):
        raise ValueError("missing exact supplemental action approval")


def _budget_revision(original, revised):
    if (
        original["max_total_structures"] >= revised["max_total_structures"]
        or {**original, "max_total_structures": revised["max_total_structures"]} != revised
    ):
        raise ValueError("supplement may only increase output budget")


def _continuation(service, project_id, manifest, result):
    import copy

    if (
        result.content["errors"] != ["operation exceeded approved output budget"]
        or len(result.content["outputs"]) != 1
        or not service._result_files_intact(project_id, result)
    ):
        raise ValueError("ineligible partial result")
    op = manifest.content["request"]
    name = op["operation_id"] + "-continuation"
    tail = service._find_operation(project_id, name)
    if not tail:
        raise ValueError("missing approved continuation")
    _approved_supplement(service, project_id, tail)
    output = result.content["outputs"][0]
    ref = output["structure_ref"]
    if tail.content["source_hashes"] != {ref: output["artifact_id"]}:
        raise ValueError("continuation source mismatch")
    expected = copy.deepcopy(op)
    base, *steps = expected["steps"]
    previous, last, check = steps[-3:]
    if (
        base["kind"] != "import"
        or check["kind"] != "check"
        or last["kind"] != "generate"
        or previous["kind"] != "generate"
        or previous["step_id"] not in PurePosixPath(ref).parts
        or last["request"]["input_refs"] != ["@step:" + previous["step_id"] + ":0"]
    ):
        raise ValueError("continuation requires the original penultimate output")
    base["source_refs"] = [ref]
    last["request"]["input_refs"] = ["@step:" + base["step_id"] + ":0"]
    expected.update(operation_id=name, steps=[base, last, check], max_total_structures=1)
    if tail.content["request"] != expected:
        raise ValueError("continuation differs from frozen final step")
    return tail


def _original_requests(directory, plan):
    from llm_materials.matgen.operation_models import StructureOperationRequest

    import hashlib

    # The design and the derived plan may both carry the same frozen reference.
    # Compare full strings before resolving paths, never merge aliases or hashes.
    refs = {ref for ref in plan.content["evidence_refs"] if ref.startswith("local-modeling:")}
    if len(refs) != 1:
        raise ValueError("expected one distinct local-modeling reference")
    original_ref = next(iter(refs))
    path, marker, digest = original_ref.removeprefix("local-modeling:").rpartition("#sha256=")
    if not path or not marker or len(digest) != 64:
        raise ValueError("invalid local-modeling reference")
    raw = _within_project(directory, path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("modeling request list changed")
    originals = {
        item["operation_id"]: StructureOperationRequest.model_validate(item).model_dump(mode="json")
        for item in json.loads(raw)
    }
    entries = plan.content["structure_operations"]
    if (len(originals) != len(entries) or len(originals) != len(json.loads(raw))
            or list(originals) != [e["operation_id"] for e in entries]
            or any(content_hash(originals[e["operation_id"]]) != e["request_hash"] for e in entries)):
        raise ValueError("changed modeling request set")
    return originals


def _mixed_steps(op):
    return [s for s in op["steps"] if s.get("request")
            and s["request"]["generator"] == "vacancy"
            and {"substituents", "target_element"} <= s["request"]["parameters"].keys()]


def _corrected_operation(service, project_id, original):
    from copy import deepcopy

    op = deepcopy(original)
    name = op["operation_id"]
    step, = _mixed_steps(op)
    req = step["request"]
    params = req["parameters"]
    if (set(params) != {"counts", "target_elements", "variants_per_count", "target_element",
                        "substituents", "max_atoms_per_structure", "max_structures"}
            or params["variants_per_count"] != 1 or params["max_structures"] != 1
            or req["seed"] is None):
        raise ValueError("unsupported mixed generator revision")
    for key in ("counts", "target_elements", "variants_per_count"):
        del params[key]
    params.update(method="random", variants=1)
    req["generator"] = "solid_solution"
    op["operation_id"] += "-bfix"
    old = service._find_operation(project_id, name)
    if old is None:
        if service.ledger.get(project_id, "structure:" + name) is not None:
            raise ValueError("original modeling action requires reconciliation")
        return op, {}
    service._verify_approval_identity(project_id, old)
    service._verify_frozen_sources(project_id, old)
    result = service._find_result(project_id, old.content_hash)
    if (old.content["request"] != original or not result or result.content["state"] != "partial"
            or result.content["operation_id"] != name or len(result.content["outputs"]) != 1
            or len(result.content["errors"]) != 1 or "VacancyParams" not in result.content["errors"][0]
            or not service._result_files_intact(project_id, result)):
        raise ValueError("ineligible partial generator revision")
    base, previous, last, check = op["steps"]
    out = result.content["outputs"][0]
    ref = out["structure_ref"]
    if (base["kind"] != "import" or previous["kind"] != "generate" or last != step
            or check["kind"] != "check" or previous["request"]["generator"] != "solid_solution"
            or previous["request"]["input_refs"] != ["@step:" + base["step_id"] + ":0"]
            or req["input_refs"] != ["@step:" + previous["step_id"] + ":0"]
            or PurePosixPath(ref).parts[:3] != ("structures", name, previous["step_id"])):
        raise ValueError("partial source does not match prior step")
    base["source_refs"] = [ref]
    req["input_refs"] = ["@step:" + base["step_id"] + ":0"]
    op.update(steps=[base, last, check], max_total_structures=1)
    return op, dict(original_manifest=old.content_hash, partial_result=result.content_hash,
                    retained_source=ref, retained_sha256=out["artifact_id"])


def correction_set(service, project_id, review):
    review = ModelingPlanReview.model_validate(review)
    directory = service.layout.project_dir(project_id)
    return preview_corrections(service, project_id, review,
                               _within_project(directory, review.requests_file).read_bytes())


def preview_corrections(service, project_id, review, raw):
    """Compare draft bytes without staging anything. Execution always reopens the bound file."""
    import hashlib
    from llm_materials.matgen.operation_models import StructureOperationRequest, validate_generation_parameters

    review = ModelingPlanReview.model_validate(review)
    plan = local_modeling_plan(service.workflow, project_id)
    directory = service.layout.project_dir(project_id)
    _, binding = _review_binding(directory, project_id, review)
    if (not plan or binding not in plan.content["evidence_refs"]
            or "approved-design#sha256=" + review.design_hash not in plan.content["evidence_refs"]
            or service._approvals(project_id)["design"]["hash"] != review.design_hash):
        raise ValueError("correction plan or design binding changed")
    check_model_sources(directory, plan)
    if hashlib.sha256(raw).hexdigest() != review.requests_hash:
        raise ValueError("correction list changed")
    originals = _original_requests(directory, plan)
    expected = {}
    for name, original in originals.items():
        if _mixed_steps(original):
            op, lineage = _corrected_operation(service, project_id, original)
            validate_generation_parameters(StructureOperationRequest.model_validate(op))
            expected[op["operation_id"]] = (op, dict(
                review=review.model_dump(mode="json"), plan_hash=plan.content_hash,
                original_id=name, original_hash=content_hash(original), **lineage))
    if not expected or content_hash({"items": json.loads(raw)}) != content_hash(
            {"items": [v[0] for v in expected.values()]}):
        raise ValueError("correction must exactly preserve frozen inputs, composition, seed and remaining steps")
    return expected


def verify_correction(service, project_id, manifest):
    proof = manifest.content.get("modeling_correction")
    if not proof:
        raise ValueError("missing modeling correction")
    op, expected = correction_set(service, project_id, proof["review"])[manifest.content["operation_id"]]
    if (proof != expected or manifest.content["request"] != op
            or manifest.content["expected_revision"] != proof["review"]["expected_revision"]
            or ("retained_source" in proof and manifest.content["source_hashes"] !=
                {proof["retained_source"]: proof["retained_sha256"]})):
        raise ValueError("modeling correction mismatch")
    service._verify_frozen_sources(project_id, manifest)


def require_modeling_results(service, project_id, request):
    if service is None:
        raise ValueError("structure service unavailable")
    workflow = service.workflow
    plan = local_modeling_plan(workflow, project_id)
    if not plan or not plan.content.get("structure_operations"):
        raise ValueError("replacement requires a local modeling plan")
    directory = service.layout.project_dir(project_id)
    _, binding_ref = _review_binding(directory, project_id, request)
    if binding_ref not in plan.content["evidence_refs"]:
        raise ValueError("modeling workflow binding changed")
    check_model_sources(directory, plan)
    originals = _original_requests(directory, plan)
    correction_hash = None
    finals = {}
    supplemented = False
    for entry in plan.content["structure_operations"]:
        name = entry["operation_id"]
        mixed = _mixed_steps(originals[name])
        if mixed:
            manifest = service._find_operation(project_id, name + "-bfix")
            if not manifest:
                raise ValueError("missing approved generator correction")
            verify_correction(service, project_id, manifest)
            _approved_supplement(service, project_id, manifest)
            digest = manifest.content["modeling_correction"]["review"]["requests_hash"]
            if correction_hash and correction_hash != digest:
                raise ValueError("mixed correction lists")
            correction_hash = digest
            supplemented = True
        else:
            manifest = service._find_operation(project_id, name)
        if not manifest or content_hash(originals[name]) != entry["request_hash"]:
            raise ValueError("missing or changed modeling manifest")
        service._verify_approval_identity(project_id, manifest)
        service._verify_frozen_sources(project_id, manifest)
        if not mixed and content_hash(manifest.content["request"]) != entry["request_hash"]:
            _budget_revision(originals[name], manifest.content["request"])
            _approved_supplement(service, project_id, manifest)
            supplemented = True
        result = service._find_result(project_id, manifest.content_hash)
        if result and result.content["state"] == "partial":
            if mixed:
                raise ValueError("correction incomplete")
            manifest = _continuation(service, project_id, manifest, result)
            result = service._find_result(project_id, manifest.content_hash)
            supplemented = True
        if (
            not result
            or result.content["state"] != "completed"
            or result.content.get("operation_id") != manifest.content["operation_id"]
            or not result.content.get("outputs")
            or not service._result_files_intact(project_id, result)
        ):
            raise ValueError("modeling result incomplete or changed")
        finals[manifest.content_hash] = [o["artifact_id"] for o in result.content["outputs"]]
    if supplemented:
        package = json.loads(_within_project(directory, request.package_file).read_bytes())
        for task in package["tasks"]:
            if "task-manifest.json" not in task["forward_files"]:
                raise ValueError("missing supplemental lineage")
            work = _within_project(_within_project(directory, request.workspace), task["work_path"])
            row = json.loads(_within_project(work, "task-manifest.json").read_bytes())
            if row["task_id"] != task["task_id"] or finals.pop(
                row["structure_native_manifest_hash"], None
            ) != [row["source_native_export_sha256"]]:
                raise ValueError("supplemental task lineage mismatch")
        if finals:
            raise ValueError("incomplete supplemental package")


def prepared_plan_draft(
    project: Path,
    project_id: str,
    request: PreparedPlanReview,
    design_hash: str,
) -> tuple[ImplementationPlanDraft, dict[str, str]]:
    """Review a prepared package locally under the assignment's frozen model binding."""
    project = project.resolve()
    models, binding_ref = _review_binding(project, project_id, request)
    path = _within_project(project, request.package_file)
    package = json.loads(path.read_text(encoding="utf-8"))
    digest = prepared_package_hash(package)
    if digest != request.package_hash:
        raise ValueError("prepared plan package hash mismatch")
    tasks = tuple(ExecutionTask.model_validate(row) for row in package["tasks"])
    if not tasks or len({row.task_id for row in tasks}) != len(tasks):
        raise ValueError("prepared plan requires unique execution tasks")
    ResourceRequest.model_validate(package["resources"])
    ExecutionStrategyRequest.model_validate(package["execution_strategy"])
    workspace = _within_project(project, request.workspace)
    for task in tasks:
        work_dir = _within_project(workspace, task.work_path)
        if execution_input_hash(work_dir, task.forward_files) != task.input_hash:
            raise ValueError(f"prepared plan input hash mismatch: {task.task_id}")
    return ImplementationPlanDraft(
        steps=tuple(f"Review prepared task {task.task_id}" for task in tasks),
        approval_gates=("plan", "start", "submission"),
        evidence_refs=(
            f"approved-design#sha256={design_hash}",
            binding_ref,
            f"{request.package_file}#sha256={digest}",
        ),
        prepared_execution_package_hash=digest,
    ), models


def prepare_execution_package(tasks, resources, context, *, approval_hash: str):
    """Verify staged bytes and prepare DPDispatcher attempts; never submits them."""
    normalized = tuple(ExecutionTask.model_validate(task) for task in tasks)
    if not normalized or len({task.task_id for task in normalized}) != len(normalized):
        raise ValueError("execution package requires nonempty unique tasks")
    resources = ResourceRequest.model_validate(resources)
    prepared, attempts = [], []
    for original in normalized:
        task = original
        profile = context.adapter.profile
        if task.execution_profile_hash != profile.config_hash:
            raise ValueError("prepared task is bound to a different execution profile")
        work_dir = context.adapter.workspace_root / task.work_path
        actual_hash = execution_input_hash(work_dir, task.forward_files)
        if task.input_hash != actual_hash:
            raise ValueError(f"prepared input bytes differ from task hash: {task.task_id}")
        if task.approval_hash != approval_hash:
            raise ValueError(f"task is outside the approved plan: {task.task_id}")
        context.ledger.register_task(task)
        existing = context.ledger.attempts_for_task(task.task_id)
        if len(existing) > 1:
            raise CapabilityUnavailable("PREPARED_PACKAGE_MULTIPLE_ATTEMPTS_REQUIRE_REVIEW")
        if existing:
            attempt = existing[0]
            if attempt.retry_index != 0:
                raise ValueError("prepared package cannot authorize a retry")
            context.adapter.validate_prepared(attempt.attempt_id)
        else:
            # This is an integrity/preparation identity, not evidence of a run-zero.
            prepare_identity = content_hash(
                {
                    "task": execution_task_hash(task),
                    "input": actual_hash,
                    "resources": execution_resources_hash(resources),
                    "profile": profile.config_hash,
                }
            )
            context.adapter.authorize(
                task=task, resources=resources, preflight_hash=prepare_identity
            )
            attempt = context.adapter.prepare(task, resources)
            context.ledger.record_attempt(attempt)
        task_manifest = task.model_dump(mode="json")
        task_manifest["execution_input_hash"] = actual_hash
        prepared.append(task_manifest)
        attempts.append({"task_id": task.task_id, "attempt_id": attempt.attempt_id})
    return {
        "tasks": prepared,
        "attempts": attempts,
        "resources_hash": execution_resources_hash(resources),
        "prepared_count": len(prepared),
        "submitted_count": 0,
    }


def freeze_prepared_execution_package(workflow, artifacts, layout, project_id, *, scopes=None):
    """Route only projects whose approved design explicitly selects this route."""
    directory = layout.project_dir(project_id)
    directory.mkdir(parents=True, exist_ok=True)
    with (FileLock(directory / ".execution-runtime.lock", timeout=10),
          FileLock(directory / ".prepared-execution-package.lock", timeout=10)):
        return _freeze(workflow, artifacts, layout, project_id, scopes=scopes)


def _freeze(workflow, artifacts, layout, project_id, *, scopes, addition=None, verified_fill=None):
    design_approval = workflow.current_approval(project_id, ApprovalStage.DESIGN)
    if design_approval is None:
        return None
    design = artifacts.read(
        project_id, ResearchArtifactType.DESIGN, design_approval.artifact_version
    )
    if design is None or design.content_hash != design_approval.artifact_hash:
        raise ValueError("approved design artifact is unavailable")
    if design.content.get("execution_route") != "prepared_package":
        return None
    plan_approval = workflow.current_approval(project_id, ApprovalStage.PLAN)
    start_approval = workflow.current_approval(project_id, ApprovalStage.START)
    if plan_approval is None or start_approval is None:
        raise ValueError("prepared package requires approved plan and start")
    rolling = None
    if start_approval.actor.startswith("rolling:") and workflow.status(project_id).phase in (
        WorkflowPhase.READY, WorkflowPhase.PREPARING,
    ):
        from .rolling_trial import guard_local

        rolling = guard_local(workflow, project_id)
    plan = artifacts.read(project_id, ResearchArtifactType.PLAN, plan_approval.artifact_version)
    if plan is None or plan.content_hash != plan_approval.artifact_hash:
        raise ValueError("approved plan artifact is unavailable")
    if start_approval.artifact_hash != plan.content_hash:
        raise ValueError("start approval belongs to a different plan")
    state = workflow.status(project_id)
    if addition is not None:
        raw = addition.package
        package_hash = prepared_package_hash(raw)
        if package_hash != addition.package_hash:
            raise ValueError("additional package differs from its declared digest")
        if state.phase is WorkflowPhase.EXECUTION_COMPLETED:
            from .gk_fill import require_completed_fill
            require_completed_fill(project_id, addition, verified_fill)
        elif state.phase is not WorkflowPhase.EXECUTING:
            raise ValueError("additional package requires an executing project")
    else:
        path = layout.project_dir(project_id) / PACKAGE_FILENAME
        if not path.is_file():
            raise CapabilityUnavailable("PREPARED_EXECUTION_PACKAGE_REQUIRED")
        raw = json.loads(path.read_text(encoding="utf-8"))
        package_hash = prepared_package_hash(raw)
        if plan.content.get("prepared_execution_package_hash") != package_hash:
            raise ValueError("prepared package differs from approved plan")
    if addition is None and state.phase not in {
        WorkflowPhase.READY,
        WorkflowPhase.PREPARING,
        WorkflowPhase.SUBMISSION_REVIEW,
        WorkflowPhase.EXECUTION_COMPLETED,
    }:
        raise ValueError("prepared package is not valid in the current workflow phase")
    if addition is None and state.phase is WorkflowPhase.EXECUTION_COMPLETED:
        # An additional batch may be the newest stored version, while the approved
        # primary manifest still owns this package and its completed attempts.
        parent = workflow.current_approval(project_id, ApprovalStage.SUBMISSION)
        if parent is not None:
            original = artifacts.read(
                project_id, ResearchArtifactType.SUBMISSION, parent.artifact_version
            )
            if (
                original is not None
                and original.content_hash == parent.artifact_hash
                and original.content.get("request_hash") == package_hash
            ):
                return {
                    "phase": state.phase.value,
                    "paused": True,
                    "pause_code": "PACKAGE_EXECUTION_COMPLETED",
                }
    scopes = scopes or ResearchAuthorizationService(workflow)
    context = scopes.execution_context(project_id)
    if rolling:
        from .rolling_trial import check_window, history, quota, template
        scope, _ = rolling
        trial = scope.trial_window
        policy = trial.rolling
        _, first, _ = template(scopes, project_id, policy.primary)
        recipe = _trial_bindings(raw)["recipe_hash"]
        ref = policy.primary if recipe == first["bindings"]["recipe_hash"] else policy.followup
        _, frozen, _ = template(scopes, project_id, ref)
        n = len(raw["tasks"])
        check_window(scopes, project_id, trial, raw["execution_strategy"], frozen, n)
        _, used = history(scopes, project_id, trial)
        quota(scopes, project_id, trial, used, [dict(manifest_hash=package_hash,
              task_count=n, recipe=recipe, cost={k:n*v for k,v in frozen["cost_per_task"].items()})])
    resources = ResourceRequest.model_validate(raw["resources"])
    evidence_owner_project = project_id
    from llm_materials.execution.environment_cache import resolve_md_environment_check
    from llm_materials.validation.capabilities import LammpsRuntimeProfile

    runtime_data = raw.get("environment_runtime_profile")
    if not isinstance(runtime_data, dict):
        from .environment_preflight import find_reusable_md_environment

        observed_candidate, candidate_owner, candidate_decision = find_reusable_md_environment(
            profile=context.adapter.profile, resources=resources, artifacts=artifacts
        )
        if (
            observed_candidate is not None
            and candidate_decision is not None
            and candidate_decision.status == "reusable"
        ):
            runtime_data = observed_candidate.model_dump(mode="json")
            evidence_owner_project = candidate_owner or project_id
        else:
            if (
                candidate_decision is not None
                and "latest_receipt_failed" in candidate_decision.reason_codes
            ):
                return {
                    "phase": state.phase.value,
                    "paused": True,
                    "pause_code": "MD_ENVIRONMENT_CHECK_FAILED",
                    "reason_codes": list(candidate_decision.reason_codes),
                }
            preflight_spec = raw.get("environment_preflight")
            if addition is None and isinstance(preflight_spec, dict):
                return _prepare_environment_probe(
                    workflow,
                    artifacts,
                    project_id,
                    state,
                    context,
                    design,
                    plan,
                    raw,
                    resources,
                    preflight_spec,
                )
            return {
                "phase": state.phase.value,
                "paused": True,
                "pause_code": "MD_ENVIRONMENT_VERIFICATION_REQUIRED",
                "reason_codes": (
                    list(candidate_decision.reason_codes)
                    if candidate_decision is not None
                    else ["runtime_identity_unobserved"]
                ),
            }
    observed = LammpsRuntimeProfile.model_validate(runtime_data)
    receipts = []
    check_ids = raw.get("environment_check_ids", [])
    if not isinstance(check_ids, list):
        raise ValueError("environment_check_ids must be a list")
    for check_id in check_ids:
        if not isinstance(check_id, str) or len(check_id) != 64:
            raise ValueError("invalid environment check identity")
        candidate = artifacts.read_latest_check(project_id, check_id)
        if candidate is not None:
            receipts.append(candidate)
    environment = resolve_md_environment_check(
        context.adapter.profile,
        observed,
        tuple(receipts),
        resources=resources,
        evidence_resolver=lambda ref: _environment_evidence_available(
            evidence_owner_project, ref, artifacts
        ),
    )
    has_local_identity_receipt = any(
        item.dependency_hashes.get("environment_identity") == environment.identity_hash
        for item in receipts
    )
    if environment.identity_hash is not None and not has_local_identity_receipt:
        indexed_source = artifacts.read_environment_check_source(environment.identity_hash)
        if indexed_source is not None:
            evidence_owner_project, indexed = indexed_source
            receipts.append(indexed)
            environment = resolve_md_environment_check(
                context.adapter.profile,
                observed,
                tuple(receipts),
                resources=resources,
                evidence_resolver=lambda ref: _environment_evidence_available(
                    evidence_owner_project, ref, artifacts
                ),
            )
    if environment.status != "reusable":
        return {
            "phase": state.phase.value,
            "paused": True,
            "pause_code": "MD_ENVIRONMENT_VERIFICATION_REQUIRED",
            "reason_codes": list(environment.reason_codes),
        }
    if context.adapter.profile.container_launcher is not None:
        asset_check = context.adapter.check_environment_assets(
            observed, cache_root=layout.root / ".llm-materials" / "environment-assets"
        )
        if asset_check["status"] != "unchanged":
            return {
                "phase": state.phase.value,
                "paused": True,
                "pause_code": "MD_ENVIRONMENT_ASSETS_" + asset_check["status"].upper(),
                "environment_assets": asset_check,
            }
    tasks = tuple(ExecutionTask.model_validate(item) for item in raw["tasks"])
    strategy_request = ExecutionStrategyRequest.model_validate(raw["execution_strategy"])
    strategy = resolve_execution_strategy(context.adapter.profile, strategy_request)
    if any(task.run_id != project_id for task in tasks):
        raise ValueError("prepared task belongs to another project")
    if addition is not None:
        if strategy.mode != "sliding_window" or any(t.dependencies for t in tasks):
            raise ValueError("additional package requires independent ordinary jobs")
        from .additional_batches import validate_addition

        existing = validate_addition(workflow, project_id, addition, tasks, resources, context)
        if existing is not None:
            return existing
    if addition is None and start_approval.actor.startswith("rolling:"):
        from . import hto_v1 as hto
        opts = scope.trial_window.rolling.autonomy if rolling else None
        if project_id != hto.PROJECT and opts and opts.bind_reviewed_tasks and any(
                t.approval_hash != plan.content_hash for t in tasks):
            from .gk_binding import bound_tasks
            from .rolling_trial import completed, preview_plan
            from .autonomous import log_binding
            parent = start_approval.actor.split(":")[1]
            preview_plan(scopes,project_id,plan,scope,context,
                         completed(scopes,project_id,parent,used,context),used)
            tasks = bound_tasks(tasks,plan.content_hash)
            log_binding(scopes,project_id,parent,plan,raw)
        if project_id == hto.PROJECT and (any(t.approval_hash != plan.content_hash for t in tasks)
                or any("cte-parent-acceptance.json" in t.forward_files and
                       "historical_gk_group" in json.loads((context.adapter.workspace_root/t.work_path/
                                                           "cte-parent-acceptance.json").read_bytes())
                       for t in tasks)):
            from .gk_binding import bound_tasks, verify
            if rolling:
                from .rolling_trial import completed, preview_plan
                parent = start_approval.actor.split(":")[1]
                preview_plan(scopes, project_id, plan, scope, context,
                             completed(scopes,project_id,parent,used,context), used)
            options = scope.trial_window.rolling.autonomy if rolling else None
            if (options and options.bind_reviewed_tasks and
                    not any("historical_gk_group" in json.loads((context.adapter.workspace_root /
                        t.work_path / "cte-parent-acceptance.json").read_bytes())
                        for t in tasks if "cte-parent-acceptance.json" in t.forward_files)):
                from .autonomous import log_binding
                log_binding(scopes,project_id,parent,plan,raw)
            else:
                verify(scopes,project_id,plan,raw,context)
            tasks = bound_tasks(tasks,plan.content_hash)
    batch = prepare_execution_package(
        tasks, resources, context, approval_hash=package_hash if addition else plan.content_hash
    )
    manifest = {
        "campaign_kind": "prepared_execution_package",
        "stage": "prepared_package",
        "request_hash": package_hash,
        "bindings": {
            "design_hash": design.content_hash,
            "plan_hash": plan.content_hash,
            "profile_hash": context.adapter.profile.config_hash,
            "resources_hash": batch["resources_hash"],
            **(_trial_bindings(raw) if "trial_bindings" in raw else {}),
        },
        "tasks": batch["tasks"],
        "attempts": batch["attempts"],
        "execution_strategy": strategy.model_dump(mode="json"),
        "prepared_execution_package": {
            "package_hash": package_hash,
            "prepared_count": batch["prepared_count"],
            "submitted_count": 0,
            "environment_identity_hash": environment.identity_hash,
            "environment_receipt_ref": environment.receipt_ref,
        },
    }
    from .additional_batches import project_limit

    preview = ordinary_submission_preview(
        strategy,
        task_count=len(tasks),
        project_occupied=context.ledger.occupied_slots(project_id) if strategy.mode == "sliding_window" else 0,
        project_limit=addition.project_max_unfinished if addition else (
            project_limit(workflow, project_id) if strategy.mode == "sliding_window" else None
        ),
        has_dependencies=any(task.dependencies for task in tasks),
    )
    advisory = {"submission_preview": preview} if preview is not None else {}
    if addition is not None:
        from .additional_batches import review

        manifest["additional_batch"] = {
            "parent_manifest_hash": addition.parent_manifest_hash,
            "project_max_unfinished": addition.project_max_unfinished,
        }
        artifact = artifacts.write_next(project_id, ResearchArtifactType.SUBMISSION, manifest)
        return review(artifact) | advisory
    latest = artifacts.next_version(project_id, ResearchArtifactType.SUBMISSION) - 1
    previous = (
        artifacts.read(project_id, ResearchArtifactType.SUBMISSION, latest) if latest else None
    )
    if previous is not None and previous.content.get("request_hash") == package_hash:
        if state.phase is WorkflowPhase.EXECUTION_COMPLETED:
            return {
                "phase": state.phase.value,
                "paused": True,
                "pause_code": "PACKAGE_EXECUTION_COMPLETED",
            }
        artifact = previous
    else:
        if previous is not None:
            manifest["parent_manifest_hash"] = previous.content_hash
        artifact = artifacts.write_next(project_id, ResearchArtifactType.SUBMISSION, manifest)
    from .diffusion_freeze import _review

    return _review(workflow, project_id, artifact) | advisory


def _prepare_environment_probe(
    workflow,
    artifacts,
    project_id,
    state,
    context,
    design,
    plan,
    raw,
    resources,
    preflight_spec,
):
    from llm_materials.validation.preflight import PreflightRequest

    from .environment_preflight import prepare_md_environment_preflight

    request = PreflightRequest.model_validate(preflight_spec["request"])
    if request.runtime_profile is not None:
        raise ValueError(
            "first-use environment preflight cannot contain an observed runtime profile"
        )
    package, batch = prepare_md_environment_preflight(
        context,
        request=request,
        setup_input=str(preflight_spec["setup_input"]),
        potential_mod=str(preflight_spec["potential_mod"]),
        model_path=Path(str(preflight_spec["model_path"])),
        resources=resources,
        approval_hash=plan.content_hash,
    )
    strategy_request = ExecutionStrategyRequest.model_validate(raw["execution_strategy"])
    strategy = resolve_execution_strategy(context.adapter.profile, strategy_request)
    request_hash = content_hash(
        {
            "plan_hash": plan.content_hash,
            "preflight_binding": package.binding.binding_hash,
            "resources": resources.model_dump(mode="json"),
        }
    )
    manifest = {
        "campaign_kind": "md_environment_preflight",
        "stage": "md_environment_preflight",
        "request_hash": request_hash,
        "bindings": {
            "design_hash": design.content_hash,
            "plan_hash": plan.content_hash,
            "profile_hash": context.adapter.profile.config_hash,
            "resources_hash": batch["resources_hash"],
        },
        "tasks": batch["tasks"],
        "attempts": batch["attempts"],
        "execution_strategy": strategy.model_dump(mode="json"),
        "environment_preflight": {
            "package": package.model_dump(mode="json"),
            "resources": resources.model_dump(mode="json"),
            "submitted_count": 0,
        },
    }
    latest_version = artifacts.next_version(project_id, ResearchArtifactType.SUBMISSION) - 1
    latest = (
        artifacts.read(project_id, ResearchArtifactType.SUBMISSION, latest_version)
        if latest_version
        else None
    )
    artifact = (
        latest
        if latest is not None and latest.content.get("request_hash") == request_hash
        else artifacts.write_next(project_id, ResearchArtifactType.SUBMISSION, manifest)
    )
    if state.phase is WorkflowPhase.SUBMISSION_REVIEW:
        return _environment_probe_review_result(artifact, batch)
    from .events import EventType, make_event

    if state.phase is WorkflowPhase.READY:
        workflow.event_store.append(
            make_event(
                project_id,
                state.revision + 1,
                EventType.PREPARATION_STARTED,
                "md-environment-preflight",
                {},
                previous_hash=state.last_event_hash,
            ),
            expected_revision=state.revision,
        )
    state = workflow.status(project_id)
    workflow.event_store.append(
        make_event(
            project_id,
            state.revision + 1,
            EventType.SUBMISSION_PACKAGE_READY,
            "md-environment-preflight",
            {
                "pending_approval": {
                    "artifact_type": ResearchArtifactType.SUBMISSION.value,
                    "artifact_version": artifact.version,
                    "artifact_hash": artifact.content_hash,
                    "proposed_action": "approve bounded MD environment preflight",
                }
            },
            previous_hash=state.last_event_hash,
        ),
        expected_revision=state.revision,
    )
    return _environment_probe_review_result(artifact, batch)


def _environment_probe_review_result(artifact, batch):
    return {
        "phase": WorkflowPhase.SUBMISSION_REVIEW.value,
        "paused": True,
        "pause_code": "APPROVAL_REQUIRED",
        "campaign_kind": "md_environment_preflight",
        "stage": "md_environment_preflight",
        "manifest_version": artifact.version,
        "manifest_hash": artifact.content_hash,
        "task_ids": [item["task_id"] for item in batch["tasks"]],
        "submitted_count": 0,
    }


def _environment_evidence_available(project_id: str, reference: str, artifacts) -> bool:
    from .environment_preflight import project_evidence_available

    return project_evidence_available(
        project_id=project_id, references=(reference,), artifacts=artifacts
    )
