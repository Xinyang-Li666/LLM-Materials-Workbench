"""Prepare frozen transport files and tasks without external side effects."""

from __future__ import annotations

from pydantic import TypeAdapter

from llm_materials.contracts.common import NonEmptyStr, Sha256Hex
from llm_materials.execution.models import ExecutionTask
from llm_materials.potentials.dp import DPModelBinding
from llm_materials.recipes.diffusion import EquilibratedCellReceipt, FixedCellEquilibrationReceipt
from llm_materials.recipes.transport import (
    TransportCapabilityReceipt,
    TransportParameters,
    TransportStageReceipt,
    build_transport_inputs,
    build_transport_recipe_cards,
)
from llm_materials.recipes.transport_render import safe_input_path

from .approval import content_hash
from .ports import StepStatus, WorkflowStepRequest, WorkflowStepResult


class TransportPreparationSteps:
    def prepare(self, request: WorkflowStepRequest) -> WorkflowStepResult:
        import hashlib
        import json

        raw = request.inputs
        p = TransportParameters.model_validate(raw["parameters"])
        binding = DPModelBinding.model_validate(raw["binding"])
        cell = (
            EquilibratedCellReceipt.model_validate(raw["cell_receipt"])
            if raw.get("cell_receipt") is not None
            else None
        )
        fixed = tuple(
            FixedCellEquilibrationReceipt.model_validate(item)
            for item in raw.get("fixed_cell_receipts", [])
        )
        drift = tuple(
            TransportStageReceipt.model_validate(item) for item in raw.get("drift_receipts", [])
        )
        capability = (
            TransportCapabilityReceipt.model_validate(raw["capability"])
            if raw.get("capability") is not None
            else None
        )
        bundle = build_transport_inputs(
            binding=binding,
            parameters=p,
            run_id=raw["run_id"],
            stage=raw["stage"],
            structure_path=raw["structure_path"],
            cell_receipt=cell,
            fixed_cell_receipts=fixed,
            drift_receipts=drift,
            capability=capability,
            backend_hash=raw.get("backend_hash"),
        )
        source_hashes = TypeAdapter(dict[NonEmptyStr, Sha256Hex]).validate_python(
            raw["source_hashes"]
        )
        if source_hashes.get("model.pb") != binding.model_hash:
            raise ValueError("staged model hash must match actual model binding")
        for name in source_hashes:
            safe_input_path(name)
        cards = build_transport_recipe_cards(p)
        task_files, tasks = {}, []
        for item in bundle.tasks:
            potential = item.potential_mod
            words = binding.pair_style.split()
            if len(words) < 2 or words[0] != "deepmd":
                raise ValueError("transport DP stage requires an explicit single model")
            potential = potential.replace(
                binding.pair_style, " ".join([words[0], "model.pb", *words[2:]])
            )
            files = {"input.lammps": item.input_text, "potential.mod": potential}
            required = set(item.input_files) | {"model.pb"}
            if not required <= set(source_hashes):
                raise ValueError("input source hashes are incomplete")
            for name, digest in item.source_hashes.items():
                if name in required and source_hashes[name] != digest:
                    raise ValueError("restart/source identity changed after qualification")
            files["transport-contract.json"] = json.dumps(
                {
                    "project_id": request.project_id,
                    "bundle": bundle.model_dump(mode="json"),
                    "task_id": item.task_id,
                    "sources": {name: source_hashes[name] for name in sorted(required)},
                    "profile_hash": raw["profile_hash"],
                },
                sort_keys=True,
                ensure_ascii=False,
            )
            # WorkflowStepResult's StrictContract normalizes outer string whitespace.
            # Hash the same text that survives that public payload boundary.
            files = {name: text.strip() for name, text in files.items()}
            forward_files = [*files, *sorted(required)]
            # Match dispatcher.execution_input_hash exactly while freezing expected
            # hashes before bytes are staged; that adapter verifies actual files.
            digest = hashlib.sha256()
            for name in forward_files:
                digest.update(name.encode("utf-8"))
                digest.update(b"\0")
                digest.update(
                    hashlib.sha256(files[name].encode("utf-8")).digest()
                    if name in files
                    else bytes.fromhex(source_hashes[name])
                )
            task_hash = digest.hexdigest()
            command = raw.get("lammps_executable", "lmp")
            safe_input_path(command)
            task = ExecutionTask(
                task_id=item.task_id,
                run_id=raw["run_id"],
                execution_profile_id=raw["profile_id"],
                execution_profile_hash=raw["profile_hash"],
                command=f"{command} -in input.lammps",
                work_path=f"transport/{item.task_id}",
                forward_files=forward_files,
                backward_files=list(item.expected_outputs),
                expected_outputs=list(item.expected_outputs),
                input_hash=task_hash,
                approval_hash=raw["approval_hash"],
                dependencies=list(item.depends_on),
            )
            task_files[item.task_id] = files
            tasks.append(task.model_dump(mode="json"))
        return WorkflowStepResult(
            status=StepStatus.COMPLETED,
            payload={
                "input_bundle": bundle.model_dump(mode="json"),
                "execution_tasks": tasks,
                "task_files": task_files,
                "recipe_cards": [c.model_dump(mode="json") for c in cards],
                "source_hashes": source_hashes,
                "submitted_count": 0,
            },
        )


def freeze_prepared_transport_stage(workflow, artifacts, layout, project_id):
    """Freeze an already prepared snapshot through the existing submission review gate."""
    from filelock import FileLock

    directory = layout.project_dir(project_id)
    directory.mkdir(parents=True, exist_ok=True)
    with FileLock(str(directory / ".transport-preparation.lock")):
        return _freeze_prepared_transport_stage(workflow, artifacts, layout, project_id)


def _freeze_prepared_transport_stage(workflow, artifacts, layout, project_id):
    import json

    from llm_materials.contracts.execution import ApprovalStage
    from llm_materials.workflow.artifacts import ResearchArtifactType
    from llm_materials.workflow.events import EventType, make_event
    from llm_materials.workflow.orchestration import CapabilityUnavailable
    from llm_materials.workflow.states import WorkflowPhase

    path = layout.project_dir(project_id) / "transport-preparation.json"
    if not path.is_file():
        raise CapabilityUnavailable("TRANSPORT_PREPARATION_SNAPSHOT_REQUIRED")
    raw = json.loads(path.read_text(encoding="utf-8"))
    request = WorkflowStepRequest.model_validate(raw["request"])
    if request.project_id != project_id:
        raise ValueError("transport snapshot belongs to another project")
    plan_approval = workflow.current_approval(project_id, ApprovalStage.PLAN)
    if plan_approval is None:
        raise ValueError("transport requires an approved research plan")
    plan = artifacts.read(project_id, ResearchArtifactType.PLAN, plan_approval.artifact_version)
    if plan is None or plan.content_hash != plan_approval.artifact_hash:
        raise ValueError("approved transport plan changed")
    if plan.content.get("transport_parameters_hash") != content_hash(request.inputs["parameters"]):
        raise ValueError("transport parameters are outside approved plan")
    if plan.content.get("transport_binding_hash") != content_hash(request.inputs["binding"]):
        raise ValueError("transport model binding is outside approved plan")
    if plan.content.get("transport_profile_hash") != request.inputs["profile_hash"]:
        raise ValueError("transport execution profile is outside approved plan")
    result = TransportPreparationSteps().prepare(request)
    tasks = result.payload["execution_tasks"]
    attempts = raw["attempts"]
    if (
        len(attempts) != len(tasks)
        or len({a["task_id"] for a in attempts}) != len(tasks)
        or {a["task_id"]: a["input_hash"] for a in attempts}
        != {t["task_id"]: t["input_hash"] for t in tasks}
    ):
        raise ValueError("prepared transport attempts do not match frozen task inputs")
    manifest = {
        "campaign_kind": "green_kubo_transport",
        "stage": request.inputs["stage"],
        "request_hash": content_hash(request),
        "bindings": {
            "plan_hash": plan.content_hash,
            "profile_hash": request.inputs["profile_hash"],
        },
        "tasks": tasks,
        "attempts": attempts,
        "transport_preparation": result.payload,
    }
    latest_version = artifacts.next_version(project_id, ResearchArtifactType.SUBMISSION) - 1
    previous = (
        artifacts.read(project_id, ResearchArtifactType.SUBMISSION, latest_version)
        if latest_version
        else None
    )
    if previous is not None:
        if (
            previous.content.get("request_hash") == manifest["request_hash"]
            and "parent_manifest_hash" in previous.content
        ):
            manifest["parent_manifest_hash"] = previous.content["parent_manifest_hash"]
        if previous.content_hash == content_hash(manifest):
            if workflow.status(project_id).phase is WorkflowPhase.EXECUTION_COMPLETED:
                return None
            artifact = previous
        else:
            if previous.content.get("campaign_kind") != "green_kubo_transport":
                raise ValueError("transport cannot replace another campaign manifest")
            previous_stage = previous.content["stage"]
            old_bundle = previous.content["transport_preparation"]["input_bundle"]
            new_bundle = result.payload["input_bundle"]
            if (
                old_bundle["parameters_hash"] != new_bundle["parameters_hash"]
                or old_bundle["model_hash"] != new_bundle["model_hash"]
                or previous.content["bindings"]["profile_hash"] != request.inputs["profile_hash"]
            ):
                raise ValueError("transport campaign parameters/model/profile changed")
            next_stages = {
                "probe": "npt_equilibration",
                "npt_equilibration": "fixed_cell_equilibration",
                "fixed_cell_equilibration": "drift",
                "drift": "production",
            }
            if next_stages.get(previous_stage) != request.inputs["stage"]:
                raise ValueError("transport stage is frozen or out of sequence")
            if workflow.status(project_id).phase is not WorkflowPhase.EXECUTION_COMPLETED:
                raise ValueError(
                    "previous transport stage must complete before freezing next stage"
                )
            previous_task_ids = {t["task_id"] for t in previous.content["tasks"]}
            if any(not set(t["dependencies"]) <= previous_task_ids for t in tasks):
                raise ValueError("transport predecessor identity changed")
            manifest["parent_manifest_hash"] = previous.content_hash
            artifact = artifacts.write_next(project_id, ResearchArtifactType.SUBMISSION, manifest)
    else:
        if request.inputs["stage"] not in {"probe", "npt_equilibration"}:
            raise ValueError("transport must begin with interface probe or NPT preparation")
        artifact = artifacts.write_next(project_id, ResearchArtifactType.SUBMISSION, manifest)
    state = workflow.status(project_id)
    if state.phase in {WorkflowPhase.READY, WorkflowPhase.EXECUTION_COMPLETED}:
        workflow.event_store.append(
            make_event(
                project_id,
                state.revision + 1,
                EventType.PREPARATION_STARTED
                if state.phase is WorkflowPhase.READY
                else EventType.NEXT_STAGE_PREPARATION_STARTED,
                "transport-adapter",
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
                "transport-adapter",
                {
                    "pending_approval": {
                        "artifact_type": ResearchArtifactType.SUBMISSION.value,
                        "artifact_version": artifact.version,
                        "artifact_hash": artifact.content_hash,
                        "proposed_action": "approve exact transport stage submission",
                    }
                },
                previous_hash=state.last_event_hash,
            ),
            expected_revision=state.revision,
        )
    return dict(
        phase=WorkflowPhase.SUBMISSION_REVIEW.value,
        paused=True,
        pause_code="APPROVAL_REQUIRED",
        campaign_kind="green_kubo_transport",
        stage=request.inputs["stage"],
        manifest_version=artifact.version,
        manifest_hash=artifact.content_hash,
        task_ids=[t["task_id"] for t in tasks],
        submitted_count=0,
    )


def qualify_transport_drift(
    series,
    parameters,
    *,
    parent_task_id,
    model_hash,
    restart_path,
    restart_hash,
    source_attempt_id=None,
    source_scheduler_job_id=None,
    segment_id=None,
):
    """Compute drift receipt values from collected uniform samples, not a pass flag."""
    import numpy as np

    times = np.asarray(series.times_ps)
    energy = np.asarray(series.energy_eV)
    temp = np.asarray(series.temperature_K)
    volume = np.asarray(series.volume_A3)
    if (
        len(times) < 3
        or any(len(values) != len(times) for values in (energy, temp, volume))
        or not np.isfinite(np.concatenate((times, energy, temp, volume))).all()
        or np.any(np.diff(times) <= 0)
        or np.any(volume <= 0)
    ):
        raise ValueError("invalid drift samples")
    safe_input_path(restart_path)
    return TransportStageReceipt(
        parent_task_id=parent_task_id,
        replica_id=series.contract.replica_id,
        segment_id=segment_id or series.contract.segment_id,
        source_attempt_id=source_attempt_id,
        source_scheduler_job_id=source_scheduler_job_id,
        start_step=series.contract.first_step,
        end_step=(
            series.contract.last_step
            if series.contract.last_step is not None
            else series.contract.first_step
            + (len(times) - 1) * series.contract.sample_every
        ),
        start_time_ps=float(times[0]),
        end_time_ps=float(times[-1]),
        model_hash=model_hash,
        parameters_hash=content_hash(parameters),
        source_hash=series.contract.source_hash,
        restart_path=restart_path,
        restart_hash=restart_hash,
        mean_temperature_K=float(temp.mean()),
        cell_relative_deviation=float(np.max(abs(volume / volume.mean() - 1))),
        energy_drift_eV_per_atom_ps=float(
            np.polyfit(times - times[0], energy / series.contract.atom_count, 1)[0]
        ),
    )
