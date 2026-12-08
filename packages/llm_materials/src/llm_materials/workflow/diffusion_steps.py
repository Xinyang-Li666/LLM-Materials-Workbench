"""Prepare hash-bound self-diffusion tasks without submitting them."""

from __future__ import annotations

import hashlib
import json
import re
import shlex
from pathlib import Path, PurePosixPath
from typing import Any, cast
from urllib.parse import quote

from pydantic import JsonValue

from llm_materials.execution.dispatcher import execution_input_hash
from llm_materials.execution.models import ExecutionTask
from llm_materials.recipes.diffusion import (
    DiffusionInputBundle,
    EquilibratedCellReceipt,
    FixedCellEquilibrationReceipt,
    build_diffusion_inputs,
)

from .approval import content_hash
from .diffusion_models import (
    DiffusionCase,
    DiffusionExecutionStage,
    DiffusionPreparationSnapshot,
)
from .ports import StepStatus, WorkflowStepRequest, WorkflowStepResult

_COMMAND = re.compile(r"^[A-Za-z0-9_./+-]+$")
_SIMULATION_STAGES = {
    DiffusionExecutionStage.NPT_EQUILIBRATION,
    DiffusionExecutionStage.FIXED_CELL_EQUILIBRATION,
    DiffusionExecutionStage.PRODUCTION,
}


class DiffusionPreparationSteps:
    def prepare(self, request: WorkflowStepRequest) -> WorkflowStepResult:
        raw = request.inputs
        snapshot = DiffusionPreparationSnapshot.model_validate(raw["snapshot"])
        if request.project_id != snapshot.project_id:
            raise ValueError("diffusion snapshot belongs to another project")
        if raw.get("profile_hash") != snapshot.profile_hash:
            raise ValueError("execution profile hash differs from the frozen snapshot")
        stage = DiffusionExecutionStage(raw["stage"])
        workspace = _workspace_root(raw["workspace_root"])
        source_paths = _source_paths(raw.get("source_paths", {}))
        _validate_model_evidence_sources(snapshot, workspace, source_paths)
        if stage is DiffusionExecutionStage.PREFLIGHT:
            return _prepare_preflight(request, snapshot, workspace, source_paths)
        if stage not in _SIMULATION_STAGES:
            raise ValueError("analysis is prepared by the analysis execution adapter")

        case_ids = tuple(cast(list[str], raw.get("case_ids", [])))
        if not case_ids or len(case_ids) != len(set(case_ids)):
            raise ValueError("case_ids must be nonempty and unique")
        by_id = {case.case_id: case for case in snapshot.cases}
        if not set(case_ids) <= set(by_id):
            raise ValueError("case_ids include a case outside the frozen snapshot")
        cases = tuple(by_id[case_id] for case_id in case_ids)
        parents = cast(dict[str, dict[str, JsonValue]], raw.get("parent_receipts", {}))
        if stage is DiffusionExecutionStage.NPT_EQUILIBRATION and parents:
            raise ValueError("NPT preparation must not accept parent receipts")

        executable = raw.get("lammps_executable")
        if not isinstance(executable, str):
            raise ValueError("LAMMPS executable must be explicitly configured")
        if "\n" in executable or "\r" in executable or "\0" in executable:
            raise ValueError("LAMMPS executable contains unsafe syntax")
        if "/" in executable and (
            not PurePosixPath(executable).is_absolute() or ".." in PurePosixPath(executable).parts
        ):
            raise ValueError("LAMMPS executable path must be absolute and normalized")
        if "/" not in executable and _COMMAND.fullmatch(executable) is None:
            raise ValueError("LAMMPS command name contains unsafe syntax")
        profile_executable = raw.get("profile_lammps_executable")
        if profile_executable is not None and executable != profile_executable:
            raise ValueError("LAMMPS executable differs from the frozen execution profile")

        prepared_items: list[dict[str, object]] = []
        task_files: dict[str, dict[str, str]] = {}
        execution_tasks: list[dict[str, JsonValue]] = []
        input_bundles: dict[str, dict[str, JsonValue]] = {}
        identity_map: dict[str, dict[str, JsonValue]] = {}
        frozen_sources: dict[str, dict[str, str]] = {}
        frozen_parents: dict[str, JsonValue] = {}
        for case in cases:
            for seed in case.parameters.replica_seeds:
                replica_id = f"replica-{seed}"
                identity_key = _identity_key(case, replica_id)
                parent = parents.get(identity_key)
                if stage is not DiffusionExecutionStage.NPT_EQUILIBRATION and parent is None:
                    return WorkflowStepResult(
                        status=StepStatus.WAITING,
                        error_code="PARENT_QUALIFICATION_REQUIRED",
                        payload={"missing_parent": identity_key},
                    )
                prepared = _prepare_simulation_task(
                    request=request,
                    snapshot=snapshot,
                    case=case,
                    seed=seed,
                    replica_id=replica_id,
                    stage=stage,
                    workspace=workspace,
                    source_paths=source_paths,
                    parent=parent,
                    executable=executable,
                )
                prepared_items.append(prepared)
                task = prepared["task"]
                task_id = cast(str, task["task_id"])
                execution_tasks.append(cast(dict[str, JsonValue], task))
                task_files[task_id] = cast(dict[str, str], prepared["task_files"])
                input_bundles[identity_key] = cast(dict[str, JsonValue], prepared["input_bundle"])
                identity_map[task_id] = cast(dict[str, JsonValue], prepared["identity"])
                frozen_sources[task_id] = cast(dict[str, str], prepared["source_hashes"])
                if parent is not None:
                    frozen_parents[identity_key] = cast(JsonValue, prepared["parent_receipt"])

        _preflight_materialization(workspace, prepared_items)
        _materialize_prepared_inputs(workspace, prepared_items)
        for prepared in prepared_items:
            task = ExecutionTask.model_validate(prepared["task"])
            if (
                execution_input_hash(workspace / task.work_path, task.forward_files)
                != task.input_hash
            ):
                raise ValueError("materialized diffusion inputs differ from the prepared hash")

        payload: dict[str, JsonValue] = {
            "execution_tasks": execution_tasks,
            "task_files": task_files,
            "input_bundles": input_bundles,
            "identity_map": identity_map,
            "source_hashes": frozen_sources,
            "resource_summary": snapshot.resources_by_stage[stage].model_dump(mode="json"),
            "parent_receipts": frozen_parents,
            "submitted_count": 0,
        }
        payload["preparation_hash"] = content_hash(payload)
        return WorkflowStepResult(status=StepStatus.COMPLETED, payload=payload)


def _prepare_simulation_task(
    *,
    request: WorkflowStepRequest,
    snapshot: DiffusionPreparationSnapshot,
    case: DiffusionCase,
    seed: int,
    replica_id: str,
    stage: DiffusionExecutionStage,
    workspace: Path,
    source_paths: dict[str, str],
    parent: dict[str, JsonValue] | None,
    executable: str,
) -> dict[str, object]:
    cell: EquilibratedCellReceipt | None = None
    fixed: FixedCellEquilibrationReceipt | None = None
    parent_summary: dict[str, JsonValue] = {}
    source_inputs: list[tuple[str, Path, str]] = []
    structure_receipt_path = _verified_source(
        workspace,
        source_paths,
        case.structure_receipt_ref,
        case.structure_receipt_hash,
        "structure receipt",
    )
    _validate_structure_receipt(structure_receipt_path, request.project_id, case)
    structure_receipt = json.loads(structure_receipt_path.read_text("utf-8"))
    metadata = structure_receipt.get("metadata", {}) if isinstance(structure_receipt, dict) else {}
    atom_style = metadata.get("atom_style") if isinstance(metadata, dict) else None
    if atom_style not in {"atomic", "charge"}:
        raise ValueError("structure receipt lacks a supported, validated atom_style")
    if stage is DiffusionExecutionStage.NPT_EQUILIBRATION:
        structure = _verified_source(
            workspace,
            source_paths,
            case.structure_ref,
            case.structure_hash,
            "structure",
        )
        source_inputs.append(("structure.data", structure, case.structure_hash))
    else:
        assert parent is not None
        cell, fixed, restart, restart_hash, parent_summary = _validated_parent(
            parent,
            stage=stage,
            case=case,
            seed=seed,
            workspace=workspace,
            source_paths=source_paths,
            project_id=request.project_id,
        )
        restart_name = (
            "npt.final.restart"
            if stage is DiffusionExecutionStage.FIXED_CELL_EQUILIBRATION
            else fixed.restart_path  # type: ignore[union-attr]
        )
        source_inputs.append((restart_name, restart, restart_hash))

    model_path = _verified_source(
        workspace,
        source_paths,
        snapshot.model_binding.model_ref,
        snapshot.model_binding.model_hash,
        "model",
    )
    source_inputs.append(("model.pb", model_path, snapshot.model_binding.model_hash))
    bundle = build_diffusion_inputs(
        binding=snapshot.model_binding,
        state=case.state,
        parameters=case.parameters,
        structure_path="structure.data",
        replica_seed=seed,
        cell_receipt=cell,
        fixed_cell_receipt=fixed,
        atom_style=atom_style,
    )
    local = bundle.tasks[0]
    if local.stage != stage.value:
        raise ValueError("existing diffusion recipe produced an unexpected stage")
    potential_source = _verified_source(
        workspace,
        source_paths,
        "potential.mod",
        snapshot.model_evidence.potential_sha256,
        "potential.mod",
    )
    if _normalized_text(potential_source.read_text("utf-8")) != _normalized_text(
        local.potential_mod
    ):
        raise ValueError("potential.mod source differs from the recipe-bound potential")
    task_id = _task_id(request.project_id, case, replica_id, stage)
    dependencies = [
        _dependency_id(request.project_id, case, replica_id, seed, value)
        for value in local.depends_on
    ]
    namespaced = local.model_copy(update={"task_id": task_id, "depends_on": tuple(dependencies)})
    potential = _redirect_model_path(local.potential_mod, snapshot.model_binding.pair_style)
    potential = _normalized_text(potential)
    potential_hash = hashlib.sha256(potential.encode("utf-8")).hexdigest()

    sources = {name: digest for name, _, digest in source_inputs}
    sources["potential.source"] = snapshot.model_evidence.potential_sha256
    sources["structure-receipt.json"] = case.structure_receipt_hash
    identity: dict[str, JsonValue] = {
        "project_id": request.project_id,
        "case_id": case.case_id,
        "protocol": case.parameters.protocol.value,
        "replica_id": replica_id,
        "stage": stage.value,
    }
    contract = _normalized_text(
        json.dumps(
            {
                "identity": identity,
                "snapshot_hash": content_hash(
                    snapshot.model_dump(mode="json", exclude={"design_hash", "plan_hash"})
                ),
                "design_hash": snapshot.design_hash,
                "plan_hash": snapshot.plan_hash,
                "model_hash": snapshot.model_binding.model_hash,
                "potential_hash": potential_hash,
                "profile_hash": snapshot.profile_hash,
                "sources": sources,
                "parent_receipt": parent_summary,
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
    )
    files = {
        "input.lammps": _normalized_text(local.input_text),
        "potential.mod": potential,
        "diffusion-contract.json": contract,
    }
    work_path = f".diffusion-prepared/{hashlib.sha256(task_id.encode()).hexdigest()[:24]}"
    forward_files = [*files, *(name for name, _, _ in source_inputs)]
    actual_hash = _planned_input_hash(files, source_inputs, forward_files)
    task = ExecutionTask(
        task_id=task_id,
        run_id=str(request.inputs["run_id"]),
        execution_profile_id=str(request.inputs["profile_id"]),
        execution_profile_hash=str(request.inputs["profile_hash"]),
        command=f"{shlex.quote(executable)} -in input.lammps",
        work_path=work_path,
        forward_files=forward_files,
        backward_files=list(local.expected_outputs),
        expected_outputs=list(local.expected_outputs),
        input_hash=actual_hash,
        approval_hash=str(request.inputs["approval_hash"]),
        dependencies=dependencies,
    )
    return {
        "task": task.model_dump(mode="json"),
        "task_files": files,
        "input_bundle": DiffusionInputBundle(
            tasks=(namespaced,),
            required_capabilities=bundle.required_capabilities,
            production_ready=bundle.production_ready,
            cell_receipt_hash=bundle.cell_receipt_hash,
        ).model_dump(mode="json"),
        "identity": identity,
        "source_hashes": {**sources, "potential.mod": potential_hash},
        "parent_receipt": parent_summary,
        "source_inputs": source_inputs,
    }


def _validated_parent(
    raw: dict[str, JsonValue],
    *,
    stage: DiffusionExecutionStage,
    case: DiffusionCase,
    seed: int,
    workspace: Path,
    source_paths: dict[str, str],
    project_id: str,
) -> tuple[
    EquilibratedCellReceipt,
    FixedCellEquilibrationReceipt | None,
    Path,
    str,
    dict[str, JsonValue],
]:
    envelope_ref = str(raw.get("parent_envelope_ref", ""))
    envelope_hash = str(raw.get("parent_envelope_hash", ""))
    _project_ref(envelope_ref, project_id)
    envelope_path = _verified_source(
        workspace, source_paths, envelope_ref, envelope_hash, "parent envelope"
    )
    try:
        envelope = json.loads(envelope_path.read_text("utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("parent envelope is not valid JSON") from exc
    parent_stage = (
        DiffusionExecutionStage.NPT_EQUILIBRATION
        if stage is DiffusionExecutionStage.FIXED_CELL_EQUILIBRATION
        else DiffusionExecutionStage.FIXED_CELL_EQUILIBRATION
    )
    expected_identity = {
        "project_id": project_id,
        "case_id": case.case_id,
        "protocol": case.parameters.protocol.value,
        "replica_id": f"replica-{seed}",
        "stage": parent_stage.value,
    }
    expected_parent_task = _task_id(project_id, case, f"replica-{seed}", parent_stage)
    if (
        not isinstance(envelope, dict)
        or envelope.get("identity") != expected_identity
        or envelope.get("parent_task_id") != expected_parent_task
    ):
        raise ValueError("parent envelope identity does not match this case replica")

    cell = EquilibratedCellReceipt.model_validate(raw.get("cell_receipt"))
    cell_ref = str(raw.get("cell_receipt_ref", ""))
    cell_hash = str(raw.get("cell_receipt_hash", ""))
    _project_ref(cell_ref, project_id)
    cell_path = _verified_source(workspace, source_paths, cell_ref, cell_hash, "cell receipt")
    if EquilibratedCellReceipt.model_validate(json.loads(cell_path.read_text("utf-8"))) != cell:
        raise ValueError("cell receipt content differs from the structured parent receipt")
    expected_npt = f"diffusion-npt-{seed}"
    if cell.parent_task_id != expected_npt or not cell.qualified:
        raise ValueError("cell receipt is not qualified for this case replica")

    fixed = None
    fixed_ref: str | None = None
    fixed_hash: str | None = None
    if stage is DiffusionExecutionStage.PRODUCTION:
        fixed = FixedCellEquilibrationReceipt.model_validate(raw.get("fixed_cell_receipt"))
        fixed_ref = str(raw.get("fixed_cell_receipt_ref", ""))
        fixed_hash = str(raw.get("fixed_cell_receipt_hash", ""))
        _project_ref(fixed_ref, project_id)
        fixed_path = _verified_source(
            workspace, source_paths, fixed_ref, fixed_hash, "fixed-cell receipt"
        )
        if (
            FixedCellEquilibrationReceipt.model_validate(json.loads(fixed_path.read_text("utf-8")))
            != fixed
        ):
            raise ValueError(
                "fixed-cell receipt content differs from the structured parent receipt"
            )
        if not fixed.qualified or fixed.replica_seed != seed:
            raise ValueError("fixed-cell receipt is not qualified for this case replica")

    restart_ref = str(raw.get("restart_ref", ""))
    restart_hash = str(raw.get("restart_hash", ""))
    _project_ref(restart_ref, project_id)
    restart = _verified_source(workspace, source_paths, restart_ref, restart_hash, "restart")
    envelope_bindings = {
        "cell_receipt_ref": cell_ref,
        "cell_receipt_hash": cell_hash,
        "fixed_cell_receipt_ref": fixed_ref,
        "fixed_cell_receipt_hash": fixed_hash,
        "restart_ref": restart_ref,
        "restart_hash": restart_hash,
    }
    if any(envelope.get(name) != value for name, value in envelope_bindings.items()):
        raise ValueError("parent envelope does not bind the receipt and restart hashes")
    summary: dict[str, JsonValue] = {
        "parent_envelope_ref": envelope_ref,
        "parent_envelope_hash": envelope_hash,
        "parent_task_id": expected_parent_task,
        "cell_receipt_ref": cell_ref,
        "cell_receipt_hash": cell_hash,
        "restart_ref": restart_ref,
        "restart_hash": restart_hash,
    }
    if fixed_ref is not None and fixed_hash is not None:
        summary["fixed_cell_receipt_ref"] = fixed_ref
        summary["fixed_cell_receipt_hash"] = fixed_hash
    return cell, fixed, restart, restart_hash, summary


def _validate_structure_receipt(path: Path, project_id: str, case: DiffusionCase) -> None:
    try:
        receipt = json.loads(path.read_text("utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("structure receipt is not valid JSON") from exc
    if not isinstance(receipt, dict):
        raise ValueError("structure receipt must be a JSON object")
    if (
        receipt.get("project_id") != project_id
        or receipt.get("structure_hash") != case.structure_hash
        or receipt.get("composition_counts") != case.structure_composition_counts
    ):
        raise ValueError("structure receipt identity or integer composition counts changed")
    metadata = receipt.get("metadata")
    if not isinstance(metadata, dict) or metadata.get("atom_style") not in {"atomic", "charge"}:
        raise ValueError("structure receipt lacks a supported, validated atom_style")


def _prepare_preflight(
    request: WorkflowStepRequest,
    snapshot: DiffusionPreparationSnapshot,
    workspace: Path,
    source_paths: dict[str, str],
) -> WorkflowStepResult:
    package = snapshot.short_test_package
    required = [package.task_ref, package.checker_ref, *package.source_hashes]
    if any(reference not in source_paths for reference in required):
        return WorkflowStepResult(
            status=StepStatus.WAITING,
            error_code="PREFLIGHT_PACKAGE_REQUIRED",
            payload={"missing_inputs": [ref for ref in required if ref not in source_paths]},
        )
    try:
        task_path = _verified_source(
            workspace, source_paths, package.task_ref, package.task_hash, "preflight task"
        )
        _verified_source(
            workspace, source_paths, package.checker_ref, package.checker_hash, "preflight checker"
        )
        raw_task: Any = json.loads(task_path.read_text("utf-8"))
        if isinstance(raw_task, dict) and "tasks" in raw_task:
            if not isinstance(raw_task["tasks"], list) or len(raw_task["tasks"]) != 1:
                raise ValueError("preflight package must contain exactly one task")
            raw_task = raw_task["tasks"][0]
        task = ExecutionTask.model_validate(raw_task)
        if (
            task.execution_profile_id != request.inputs["profile_id"]
            or task.execution_profile_hash != request.inputs["profile_hash"]
        ):
            raise ValueError("preflight task profile differs from the actual execution context")
        if task.run_id != request.inputs["run_id"]:
            raise ValueError("preflight task run_id differs from this project run")
        if task.dependencies:
            raise ValueError("preflight task must not have dependencies")
        actual_sources: dict[str, str] = {}
        source_inputs: list[tuple[str, Path, str]] = []
        for name in task.forward_files:
            expected = package.source_hashes.get(name)
            if expected is None:
                raise ValueError("preflight package source hashes are incomplete")
            source = _verified_source(
                workspace, source_paths, name, expected, f"preflight source {name}"
            )
            source_inputs.append((name, source, expected))
            actual_sources[name] = expected
        prepared = {
            "task": task.model_dump(mode="json"),
            "task_files": {},
            "source_inputs": source_inputs,
        }
        _preflight_materialization(workspace, [prepared])
        _materialize_prepared_inputs(workspace, [prepared])
        work_dir = _resolved_work_dir(workspace, task.work_path)
        if execution_input_hash(work_dir, task.forward_files) != task.input_hash:
            raise ValueError("preflight execution input hash changed")
    except (KeyError, TypeError):
        return WorkflowStepResult(
            status=StepStatus.WAITING,
            error_code="PREFLIGHT_PACKAGE_REQUIRED",
        )
    identity: dict[str, JsonValue] = {
        "project_id": request.project_id,
        "case_id": "preflight",
        "protocol": "preflight",
        "replica_id": "preflight",
        "stage": DiffusionExecutionStage.PREFLIGHT.value,
    }
    payload: dict[str, JsonValue] = {
        "execution_tasks": [task.model_dump(mode="json")],
        "task_files": {task.task_id: {}},
        "input_bundles": {},
        "identity_map": {task.task_id: identity},
        "source_hashes": {task.task_id: actual_sources},
        "resource_summary": snapshot.resources_by_stage[
            DiffusionExecutionStage.PREFLIGHT
        ].model_dump(mode="json"),
        "parent_receipts": {},
        "submitted_count": 0,
    }
    payload["preparation_hash"] = content_hash(payload)
    return WorkflowStepResult(status=StepStatus.COMPLETED, payload=payload)


def _workspace_root(value: JsonValue) -> Path:
    if not isinstance(value, str):
        raise ValueError("workspace_root must be an absolute path")
    path = Path(value)
    if not path.is_absolute() or not path.is_dir():
        raise ValueError("workspace_root must be an existing absolute directory")
    return path.resolve()


def _source_paths(value: JsonValue) -> dict[str, str]:
    if not isinstance(value, dict):
        raise ValueError("source_paths must be a reference-to-path mapping")
    result: dict[str, str] = {}
    for reference, raw_path in value.items():
        if not isinstance(reference, str) or not isinstance(raw_path, str):
            raise ValueError("source_paths must contain strings")
        path = PurePosixPath(raw_path)
        if path.is_absolute() or ".." in path.parts or "\\" in raw_path:
            raise ValueError("source path escapes the workspace")
        result[reference] = raw_path
    return result


def _verified_source(
    workspace: Path,
    source_paths: dict[str, str],
    reference: str,
    expected_hash: str,
    label: str,
) -> Path:
    path = _resolved_source_path(workspace, source_paths, reference, label)
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected_hash:
        raise ValueError(f"{label} hash changed after the preparation snapshot")
    return path


def _resolved_source_path(
    workspace: Path,
    source_paths: dict[str, str],
    reference: str,
    label: str,
) -> Path:
    relative = source_paths.get(reference)
    if relative is None:
        raise ValueError(f"{label} source path is missing")
    path = (workspace / PurePosixPath(relative)).resolve()
    if not path.is_relative_to(workspace) or not path.is_file():
        raise ValueError(f"{label} source path escapes the workspace or is missing")
    return path


def _validate_model_evidence_sources(
    snapshot: DiffusionPreparationSnapshot,
    workspace: Path,
    source_paths: dict[str, str],
) -> None:
    contract_path = _resolved_source_path(
        workspace,
        source_paths,
        snapshot.model_evidence.contract_ref,
        "model contract",
    )
    try:
        persisted_contract = type(snapshot.model_contract).model_validate_json(
            contract_path.read_text("utf-8")
        )
    except (OSError, ValueError) as exc:
        raise ValueError("model contract source is invalid") from exc
    if (
        persisted_contract != snapshot.model_contract
        or content_hash(persisted_contract.model_dump(mode="json"))
        != snapshot.model_evidence.contract_hash
    ):
        raise ValueError("model contract source differs from the frozen contract hash")
    for reference in snapshot.model_evidence.evidence_refs:
        _verified_source(
            workspace,
            source_paths,
            reference,
            snapshot.model_evidence.evidence_hashes[reference],
            "model evidence",
        )


def _redirect_model_path(potential: str, pair_style: str) -> str:
    words = pair_style.split()
    if len(words) < 2 or words[0] != "deepmd":
        raise ValueError("diffusion DP stage requires one explicit DeepMD model")
    source_line = f"pair_style {pair_style}"
    target_line = "pair_style " + " ".join([words[0], "model.pb", *words[2:]])
    lines = potential.splitlines()
    if lines.count(source_line) != 1:
        raise ValueError("potential input does not contain the exact bound model path")
    return "\n".join(target_line if line == source_line else line for line in lines)


def _normalized_text(value: str) -> str:
    # WorkflowStepResult strips string boundaries; write and hash that same public form.
    return value.replace("\r\n", "\n").replace("\r", "\n").strip()


def _planned_input_hash(
    files: dict[str, str],
    source_inputs: list[tuple[str, Path, str]],
    forward_files: list[str],
) -> str:
    source_bytes = {name: path.read_bytes() for name, path, _ in source_inputs}
    digest = hashlib.sha256()
    for name in forward_files:
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        data = files[name].encode("utf-8") if name in files else source_bytes[name]
        digest.update(hashlib.sha256(data).digest())
    return digest.hexdigest()


def _preflight_materialization(workspace: Path, prepared_items: list[dict[str, object]]) -> None:
    planned: dict[Path, bytes] = {}
    for prepared in prepared_items:
        task = ExecutionTask.model_validate(prepared["task"])
        files = cast(dict[str, str], prepared["task_files"])
        sources = cast(list[tuple[str, Path, str]], prepared["source_inputs"])
        expected_names = [*files, *(name for name, _, _ in sources)]
        if task.forward_files != expected_names:
            raise ValueError("prepared forward-file order differs from its frozen task")
        work_dir = _resolved_work_dir(workspace, task.work_path)
        values = {name: text.encode("utf-8") for name, text in files.items()}
        values.update({name: path.read_bytes() for name, path, _ in sources})
        for name in task.forward_files:
            target = _child_path(work_dir, name)
            data = values[name]
            previous = planned.get(target)
            if previous is not None and previous != data:
                raise ValueError("prepared tasks target the same file with different bytes")
            planned[target] = data
            if target.exists() and (not target.is_file() or target.read_bytes() != data):
                raise ValueError(f"existing prepared input differs: {target}")


def _materialize_prepared_inputs(workspace: Path, prepared_items: list[dict[str, object]]) -> None:
    for prepared in prepared_items:
        task = ExecutionTask.model_validate(prepared["task"])
        files = cast(dict[str, str], prepared["task_files"])
        sources = cast(list[tuple[str, Path, str]], prepared["source_inputs"])
        work_dir = _resolved_work_dir(workspace, task.work_path)
        work_dir.mkdir(parents=True, exist_ok=True)
        work_dir = _resolved_work_dir(workspace, task.work_path)
        values = {name: text.encode("utf-8") for name, text in files.items()}
        values.update({name: path.read_bytes() for name, path, _ in sources})
        for name in task.forward_files:
            target = _child_path(work_dir, name)
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                if not target.is_file() or target.read_bytes() != values[name]:
                    raise ValueError(f"existing prepared input differs: {target}")
                continue
            target.write_bytes(values[name])


def _resolved_work_dir(workspace: Path, work_path: str) -> Path:
    relative = PurePosixPath(work_path)
    if relative.is_absolute() or ".." in relative.parts or "\\" in work_path:
        raise ValueError("task work directory escapes the workspace")
    resolved = (workspace / relative).resolve()
    if not resolved.is_relative_to(workspace):
        raise ValueError("task work directory escapes the workspace")
    return resolved


def _child_path(root: Path, name: str) -> Path:
    relative = PurePosixPath(name)
    if relative.is_absolute() or ".." in relative.parts or "\\" in name:
        raise ValueError("task file path escapes its work directory")
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("task file path escapes its work directory")
    return path


def _identity_key(case: DiffusionCase, replica_id: str) -> str:
    return f"{case.case_id}/{case.parameters.protocol.value}/{replica_id}"


def _task_id(
    project_id: str,
    case: DiffusionCase,
    replica_id: str,
    stage: DiffusionExecutionStage,
) -> str:
    parts = (project_id, case.case_id, case.parameters.protocol.value, replica_id, stage.value)
    return "--".join(quote(part, safe="-_.") for part in parts)


def _dependency_id(
    project_id: str,
    case: DiffusionCase,
    replica_id: str,
    seed: int,
    local_id: str,
) -> str:
    expected = {
        f"diffusion-npt-{seed}": DiffusionExecutionStage.NPT_EQUILIBRATION,
        f"diffusion-fixed-cell-{seed}": DiffusionExecutionStage.FIXED_CELL_EQUILIBRATION,
    }
    stage = expected.get(local_id)
    if stage is None:
        raise ValueError("diffusion recipe returned an unknown dependency identity")
    return _task_id(project_id, case, replica_id, stage)


def _project_ref(reference: str, project_id: str) -> None:
    if not reference.startswith(f"artifact://projects/{project_id}/"):
        raise ValueError("parent receipt reference belongs to another project")
