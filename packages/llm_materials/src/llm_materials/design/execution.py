"""Freeze design workers into the existing prepared-package execution path."""

from __future__ import annotations

import hashlib
import json
import shlex
import subprocess
from pathlib import Path, PurePosixPath

from llm_materials.design.authorization import DesignScopeEvidence, validate_scope_files
from llm_materials.design.contracts import (
    DesignResponse,
    WorkerResponse,
    parse_task,
    parse_worker_request,
)
from llm_materials.design.data import artifact_ref
from llm_materials.design.learning import LEGACY_WORKER_FILES, TABULAR_WORKER_FILES
from llm_materials.execution.dispatcher import execution_input_hash, execution_resources_hash
from llm_materials.execution.models import ContextType
from llm_materials.execution.strategy import ExecutionStrategyRequest
from llm_materials.knowledge.contracts import canonical_sha256
from llm_materials.workflow.artifacts import ResearchArtifactType
from llm_materials.workflow.prepared_package import (
    prepare_execution_package,
    stage_execution_package,
)


def prepare_design_execution(
    request,
    task,
    scope,
    *,
    project_root,
    worker_files=None,
    inputs=None,
    resources=None,
    service=None,
    round_id="1",
):
    if scope is None or service is None or project_root is None:
        raise ValueError("bound design scope and standard execution service required")
    request = parse_worker_request(request)
    task = parse_task(task)
    tabular = task.schema_version == "material-design-task/2.0"
    if tabular != (request.schema_version == "material-design-worker-request/2.0"):
        raise ValueError("worker schema does not match task representation")
    active = service.active(task.project_id)
    if active is None or active[1] != scope:
        raise ValueError("approved research scope required")
    root, context = validate_scope_files(service, scope)
    if (
        root.resolve() != Path(project_root).resolve()
        or request.task_ref.sha256 != scope.task_ref.sha256
    ):
        raise ValueError("project/task binding differs")
    if any(spec.method_id not in scope.allowed_method_ids for spec in request.model_specs):
        raise ValueError("method not in approved scope")
    if (
        resources is None
        or resources.nodes != 1
        or resources.gpu_per_node != 0
        or resources.cpu_per_node != request.limits.max_threads
        or resources.cpu_per_node > 2
        or resources.walltime_minutes > 5
        or resources.memory_gb > 8
        or resources.group_size != 1
        or resources.parallel_degree != 1
        or request.limits.timeout_s > resources.walltime_minutes * 60
    ):
        raise ValueError("design worker must fit frozen CPU/thread/time/memory bounds")
    worker_files = worker_files or {}
    inputs = inputs or {}
    allowed = TABULAR_WORKER_FILES if tabular else LEGACY_WORKER_FILES
    if set(worker_files) != set(allowed):
        raise ValueError("frozen worker file set differs from task representation")
    implementation = canonical_sha256(
        {k: hashlib.sha256(v).hexdigest() for k, v in sorted(worker_files.items())}
    )
    approved_plan = service.artifacts.read(
        task.project_id, ResearchArtifactType.PLAN, scope.plan_version
    )
    if (
        approved_plan is None
        or approved_plan.content_hash != scope.plan_hash
        or approved_plan.content.get("design_implementation_sha256") != implementation
    ):
        raise ValueError("worker implementation differs from approved plan")
    env = json.loads(scope.environment_ref.resolve(root).read_text(encoding="utf8"))
    python = env.get("python")
    is_absolute = isinstance(python, str) and (
        Path(python).is_absolute()
        if context.adapter.profile.context_type is ContextType.LOCAL
        else PurePosixPath(python).is_absolute()
    )
    if not is_absolute:
        raise ValueError("bound interpreter required")
    argv = [
        python,
        "-X",
        "utf8",
        "-B",
        "worker/main.py",
        "--request",
        "inputs/request.json",
        "--response",
        "outputs/response.json",
    ]
    command = (
        subprocess.list2cmdline(argv)
        if context.adapter.profile.context_type is ContextType.LOCAL
        else shlex.join(argv)
    )
    files = {"worker/" + k: v for k, v in worker_files.items()}
    if set(files) & set(inputs):
        raise ValueError("input files overlap frozen worker sources")
    if "inputs/local-launch.json" in inputs:
        raise ValueError("local launch is framework-owned")
    files.update(inputs)
    if "inputs/request.json" in files:
        raise ValueError("worker request is framework-owned")
    files["inputs/request.json"] = (request.model_dump_json() + "\n").encode("utf8")
    rules = {
        "response": "outputs/response.json",
        "action_id": request.action_id,
        "input_sha256": request.input_sha256,
        "environment_sha256": request.environment_ref.sha256,
    }
    rules_path = root / "design" / (canonical_sha256(rules) + ".json")
    rules_path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(rules, sort_keys=True) + "\n").encode()
    if rules_path.exists() and rules_path.read_bytes() != data:
        raise ValueError("output rule conflict")
    rules_path.write_bytes(data)
    output_ref = artifact_ref(rules_path, root)
    launch = dict(
        kind="material-design-worker/1.0",
        argv=argv,
        timeout_s=request.limits.timeout_s,
        input_hash=request.input_sha256,
    )
    files["inputs/local-launch.json"] = (json.dumps(launch, sort_keys=True) + "\n").encode("utf8")
    work_path = "design-actions/" + canonical_sha256(request.model_dump(mode="json"))[:24]
    raw = dict(
        task_id=request.action_id,
        run_id=task.project_id,
        execution_profile_id=context.adapter.profile.profile_id,
        execution_profile_hash=context.adapter.profile.config_hash,
        command=command,
        work_path=work_path,
        forward_files=sorted(files),
        backward_files=["outputs/response.json"],
        expected_outputs=["outputs/response.json"],
        input_hash="0" * 64,
        approval_hash=scope.plan_hash,
        dependencies=[],
    )
    strategy = ExecutionStrategyRequest(mode="sliding_window", max_unfinished=1)
    package = stage_execution_package(
        [raw],
        resources.model_dump(mode="json"),
        strategy,
        context.adapter.workspace_root,
        {request.action_id: files},
    )
    batch = prepare_execution_package(
        package["tasks"], resources, context, approval_hash=scope.plan_hash
    )
    methods = [spec.method_id for spec in request.model_specs]
    if not methods:
        for ref in request.model_refs:
            rawmodel = (
                json.loads(inputs[ref.relative_path].decode("utf8"))
                if ref.relative_path in inputs
                else json.loads(ref.resolve(root).read_text(encoding="utf8"))
            )
            methods.append(rawmodel["method_id"])
    if request.operation == "propose":
        ref = request.proposal_ref
        if ref is None:
            raise ValueError("proposal identity required")
        data = inputs.get(ref.relative_path)
        if data is None:
            data = ref.resolve(root).read_bytes()
        if len(data) != ref.size_bytes or hashlib.sha256(data).hexdigest() != ref.sha256:
            raise ValueError("proposal fingerprint differs")
        proposal = json.loads(data)
        if proposal.get("route") == "cvae":
            methods.append("cvae")
        elif tabular and proposal.get("route") in ("random", "sobol"):
            methods.append("sobol")
    if not methods or not set(methods) <= set(scope.allowed_method_ids):
        raise ValueError("actual method identity not authorized")
    method = methods[0]
    estimate = dict(
        cpu_hours=max(
            resources.nodes * resources.cpu_per_node * resources.walltime_minutes / 60,
            request.limits.timeout_s * request.limits.max_threads / 3600,
        ),
        walltime_hours=max(resources.walltime_minutes / 60, request.limits.timeout_s / 3600),
        storage_gb=request.limits.max_output_bytes / 1e9,
        gpu_hours=0,
        money=0,
    )
    manifest = {
        **batch,
        "action_id": request.action_id,
        "round_id": round_id,
        "method_ids": methods,
        "execution_strategy": strategy.model_dump(mode="json"),
        "design_estimate": estimate,
        "design_bindings": dict(
            task=scope.task_ref.sha256,
            environment=scope.environment_ref.sha256,
            implementation=implementation,
            resources=execution_resources_hash(resources),
            profile=context.adapter.profile.config_hash,
            output_rules=output_ref.sha256,
        ),
    }
    old = [
        a
        for a in service._all(task.project_id, ResearchArtifactType.SUBMISSION)
        if a.content.get("action_id") == request.action_id
    ]
    if old and old[-1].content != manifest:
        raise ValueError("action manifest conflict")
    artifact = (
        old[-1]
        if old
        else service.artifacts.write_next(
            task.project_id, ResearchArtifactType.SUBMISSION, manifest
        )
    )
    evidence = DesignScopeEvidence(
        task_ref=scope.task_ref,
        action_id=request.action_id,
        round_id=round_id,
        method_id=method,
        input_refs=(scope.task_ref, scope.environment_ref),
        implementation_sha256=implementation,
        environment_sha256=scope.environment_ref.sha256,
        profile_sha256=context.adapter.profile.config_hash,
        resource_sha256=execution_resources_hash(resources),
        manifest_version=artifact.version,
        manifest_hash=artifact.content_hash,
        output_rules_ref=output_ref,
    )
    service.bind_submission(task.project_id, evidence)
    from llm_materials.workflow.events import EventType, make_event
    from llm_materials.workflow.states import WorkflowPhase

    state = service.workflow.status(task.project_id)
    if state.phase is WorkflowPhase.EXECUTION_COMPLETED:
        from llm_materials.execution.models import NormalizedExecutionState

        unsubmitted = True
        for item in batch["attempts"]:
            attempt = context.ledger.get_attempt(item["attempt_id"])
            if attempt.normalized_state is not NormalizedExecutionState.UNSUBMITTED:
                unsubmitted = False
            try:
                context.ledger.get_submission_intent(attempt.attempt_id)
            except KeyError:
                pass
            else:
                unsubmitted = False
        if unsubmitted:
            from llm_materials.design.authorization import DesignBudgetService

            latest = {
                item.content["action_id"]: item
                for item in DesignBudgetService(service).events(task.project_id)
                if item.content["scope_hash"] == active[0].content_hash
            }
            if any(item.content["state"] in ("reserved", "unknown") for item in latest.values()):
                raise ValueError(
                    "collect and reconcile earlier execution before preparing next stage"
                )
            service.workflow.begin_next_submission_stage(task.project_id, "material-design")
            state = service.workflow.status(task.project_id)
    if state.phase is WorkflowPhase.READY:
        service.workflow.event_store.append(
            make_event(
                task.project_id,
                state.revision + 1,
                EventType.PREPARATION_STARTED,
                "material-design",
                {},
                previous_hash=state.last_event_hash,
            ),
            expected_revision=state.revision,
        )
        state = service.workflow.status(task.project_id)
    if state.phase is WorkflowPhase.PREPARING:
        service.workflow.event_store.append(
            make_event(
                task.project_id,
                state.revision + 1,
                EventType.SUBMISSION_PACKAGE_READY,
                "material-design",
                {
                    "pending_approval": {
                        "artifact_type": "submission",
                        "artifact_version": artifact.version,
                        "artifact_hash": artifact.content_hash,
                    }
                },
                previous_hash=state.last_event_hash,
            ),
            expected_revision=state.revision,
        )
    return dict(
        manifest_version=artifact.version,
        manifest_hash=artifact.content_hash,
        task=batch["tasks"][0],
        work_path=work_path,
        submitted_count=0,
        evidence=evidence.model_dump(mode="json"),
    )


def collect_design_result(execution_refs, *, project_root, service=None):
    if service is None:
        raise ValueError("standard execution context required")
    if not execution_refs:
        raise ValueError("execution references required")
    root = Path(project_root).resolve()
    responses = []
    from llm_materials.execution.models import NormalizedExecutionState

    for entry in execution_refs:
        manifest = service.artifacts.read(
            entry["project_id"], ResearchArtifactType.SUBMISSION, entry["manifest_version"]
        )
        if manifest is None or manifest.content_hash != entry["manifest_hash"]:
            raise ValueError("execution manifest mismatch")
        context = service.execution_context(entry["project_id"])
        for raw in manifest.content["tasks"]:
            attempts = context.ledger.attempts_for_task(raw["task_id"])
            if (
                len(attempts) != 1
                or attempts[0].normalized_state is not NormalizedExecutionState.FINISHED
            ):
                raise ValueError("successful standard execution required")
            work = (context.adapter.workspace_root / raw["work_path"]).resolve()
            if not work.is_relative_to(context.adapter.workspace_root.resolve()):
                raise ValueError("worker path escape")
            if execution_input_hash(work, raw["forward_files"]) != raw["input_hash"]:
                raise ValueError("frozen inputs changed")
            response, _ = validated_design_response(work)
            receipts = [
                a
                for a in service._all(
                    entry["project_id"], ResearchArtifactType.EXECUTION_COLLECTION
                )
                if a.content.get("submission_hash") == manifest.content_hash
                and not a.content.get("diagnostics_only", False)
                and a.content.get("archive", {}).get("attempt_id") == attempts[0].attempt_id
            ]
            if not receipts:
                raise ValueError("standard collected archive required")
            archive = receipts[-1].content["archive"]
            archive_root = Path(archive["server_root"]).resolve()
            if (
                not archive_root.is_relative_to(root)
                or not (archive_root / "archive-completed.json").is_file()
            ):
                raise ValueError("collected archive identity invalid")
            for output in archive["artifacts"]:
                from llm_materials.knowledge.contracts import ArtifactRef

                ArtifactRef(
                    relative_path=output["relative_path"],
                    sha256=output["sha256"],
                    size_bytes=output["size_bytes"],
                    media_type="application/octet-stream",
                ).resolve(archive_root)
            archived_hashes = {
                item["relative_path"]: item["sha256"] for item in archive["artifacts"]
            }
            _, output_names = validated_design_response(work)
            live_hashes = {
                name: hashlib.sha256((work / name).read_bytes()).hexdigest()
                for name in output_names
            }
            if archived_hashes != live_hashes:
                raise ValueError("working outputs differ from standard collected archive")
            request = parse_worker_request(
                json.loads((work / "inputs/request.json").read_text(encoding="utf8"))
            )
            if (
                response.status != "ok"
                or response.action_id != request.action_id
                or response.input_sha256 != request.input_sha256
                or response.environment_sha256 != request.environment_ref.sha256
            ):
                raise ValueError("worker result identity/failure")
            for ref in (*response.files, response.metrics_ref):
                if ref is not None:
                    ref.resolve(work)
            responses.append(response.model_dump(mode="json"))
    return DesignResponse(
        action_id=responses[-1]["action_id"],
        status="ok",
        payload={"responses": responses, "execution_authorized": False},
    )


def validated_design_response(work):
    """Validate exact declared worker outputs before common collector archival."""
    import math

    work = Path(work).resolve()
    response = WorkerResponse.model_validate_json(
        (work / "outputs/response.json").read_text(encoding="utf8")
    )
    request = parse_worker_request(
        json.loads((work / "inputs/request.json").read_text(encoding="utf8"))
    )
    if (
        response.status != "ok"
        or response.action_id != request.action_id
        or response.input_sha256 != request.input_sha256
        or response.environment_sha256 != request.environment_ref.sha256
    ):
        raise ValueError("worker failed or result identity differs")
    refs = {r.relative_path: r for r in (*response.files, response.metrics_ref) if r is not None}

    def finite(value):
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("nonfinite worker JSON")
        if isinstance(value, dict):
            for child in value.values():
                finite(child)
        if isinstance(value, list):
            for child in value:
                finite(child)

    for name, ref in refs.items():
        if not name.startswith("outputs/") or name == "outputs/response.json":
            raise ValueError("worker output outside declared outputs")
        path = ref.resolve(work)
        if path.suffix == ".json":
            finite(json.loads(path.read_text(encoding="utf8")))
    actual = {p.relative_to(work).as_posix() for p in (work / "outputs").rglob("*") if p.is_file()}
    if actual != set(refs) | {"outputs/response.json"}:
        raise ValueError("unknown or missing worker output files")
    if sum((work / name).stat().st_size for name in actual) > request.limits.max_output_bytes:
        raise ValueError("worker output budget exceeded")
    return response, sorted(actual)
