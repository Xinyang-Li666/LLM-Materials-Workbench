"""Discover action contracts and local prerequisites without starting a worker."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, get_args

from llm_materials.config.models import LearningConfig

ACTIONS = (
    "capabilities",
    "bind_task",
    "prepare_dataset",
    "prepare_training",
    "prepare_prediction",
    "prepare_candidates",
    "select",
    "collect",
    "receive_observations",
    "compare",
    "record_round",
    "resume",
)
LEARNING_ACTIONS = frozenset({"prepare_training", "prepare_prediction", "prepare_candidates"})
TASK_FREE_ACTIONS = frozenset({"capabilities", "bind_task"})
TABULAR_ACTIONS = frozenset(
    {
        "capabilities",
        "bind_task",
        "prepare_dataset",
        "prepare_training",
        "prepare_prediction",
        "prepare_candidates",
        "collect",
        "select",
        "record_round",
        "resume",
    }
)
TABULAR_METHODS = frozenset({"ridge", "cvae", "sobol"})


def _describe_task(
    task: dict[str, Any] | None, legacy_methods: tuple[str, ...]
) -> dict[str, Any] | None:
    if task is None:
        return None
    representation = task.get("representation")
    objective = task.get("objective", {})
    compatible_feature_shape = True
    if representation:
        kind = representation["kind"]
        features = [
            {key: feature[key] for key in ("name", "role", "unit")}
            for feature in representation["feature_specs"]
        ]
        allowed = set(TABULAR_METHODS) if kind == "tabular_composition_v1" else set()
        temperature_role = representation.get("condition_roles", {}).get("temperature_K")
    else:
        kind = "binary_sites_v1"
        sites = task.get("sites", ())
        compatible_feature_shape = len(sites) == 2 and all(
            len(site["species"]) == 2 for site in sites
        )
        features = [
            {
                "name": f"{site['site_id']}/{site['species'][-1]}",
                "role": "composition",
                "unit": "fraction",
            }
            for site in sites
        ]
        features.append({"name": "temperature_K", "role": "condition", "unit": "K"})
        allowed = set(legacy_methods) | {"search", "random"}
        temperature_role = "feature"
    return {
        "representation": kind,
        "compatible_feature_shape": compatible_feature_shape,
        "features": features,
        "target_domain": objective.get("target_domain"),
        "property_id": objective.get("property_id"),
        "temperature_role": temperature_role,
        "evaluation_mode": task.get("evaluation_mode"),
        "method_support": {
            method: "supported" if method in allowed else "unsupported"
            for method in task.get("method_ids", ())
        },
    }


def _readiness(action: str, task: dict[str, Any] | None, environment_bound: bool) -> dict[str, Any]:
    kind = task["representation"] if task else None
    supported = (
        True
        if action in TASK_FREE_ACTIONS or kind == "binary_sites_v1"
        else action in TABULAR_ACTIONS
        if kind == "tabular_composition_v1"
        else False
        if kind
        else None
    )
    needs_environment = action in LEARNING_ACTIONS
    if task and not task["compatible_feature_shape"] and needs_environment:
        supported = False
    reasons = []
    if supported is False:
        reasons.append("REPRESENTATION_ACTION_UNSUPPORTED")
    elif supported is None:
        reasons.append("TASK_REQUIRED")
    if needs_environment and not environment_bound:
        reasons.append("LEARNING_ENVIRONMENT_UNBOUND")
    if action not in ("capabilities", "resume"):
        reasons.append("ACTION_INPUTS_NOT_SUPPLIED")
    if needs_environment:
        if environment_bound:
            reasons.append("ENVIRONMENT_IDENTITY_NOT_CHECKED")
        reasons.append("EXECUTION_AUTHORIZATION_NOT_CHECKED")
    return {
        "implemented": True,
        "representation_supported": supported,
        "environment_bound": environment_bound if needs_environment else None,
        "input_ready": action == "capabilities" or (action == "resume" and supported is True),
        "execution_authorized": False,
        "reasons": reasons,
    }


def inspect_design_capabilities(
    config: LearningConfig | None = None,
    registry: dict[str, Any] | None = None,
    *,
    task: Any = None,
    project_root: Path | None = None,
    program_root: Path | None = None,
) -> dict[str, Any]:
    from llm_materials.design.contracts import DesignRequest, ModelSpec, ProposalSpec
    from llm_materials.design.tabular_candidates import ProposalSpecV2

    config = config or LearningConfig()
    interpreter = config.python
    manifest = config.environment_manifest
    configured = interpreter is not None and manifest is not None
    files_present = bool(
        interpreter is not None
        and interpreter.is_file()
        and manifest is not None
        and manifest.is_file()
    )
    legacy_methods = get_args(ModelSpec.model_fields["method_id"].annotation)
    task_data = task if isinstance(task, dict) or task is None else task.model_dump(mode="json")
    description = _describe_task(task_data, legacy_methods)
    return {
        "request_schema": DesignRequest.model_json_schema(),
        "schema_version": "material-design-capabilities/2.0",
        "status": "available",
        "actions": {action: "available" for action in ACTIONS},
        "action_readiness": {
            action: _readiness(action, description, files_present) for action in ACTIONS
        },
        "task": description,
        "representations": {
            "binary_sites_v1": {
                "methods": list(legacy_methods),
                "routes": list(get_args(ProposalSpec.model_fields["route"].annotation)),
                "temperature_required": True,
            },
            "tabular_composition_v1": {
                "methods": ["ridge"],
                "routes": list(get_args(ProposalSpecV2.model_fields["route"].annotation)),
                "route_methods": {"cvae": "cvae", "random": "sobol"},
                "temperature_required": False,
                "source_domain_rule": "declared target domain; cross-source transfer not wired",
            },
        },
        "learning_environment_bound": configured,
        "environment": {
            "device": config.device,
            "learning_python": str(interpreter) if interpreter else None,
            "manifest": str(manifest) if manifest else None,
            "binding_files_present": files_present,
            "execution_identity_verified": False,
            "program_python": sys.executable,
        },
        "roots": {
            "program": str(program_root.resolve()) if program_root else None,
            "project_artifacts": str(project_root.resolve()) if project_root else None,
            "allowed_output_root": "runtime_project_artifact_root",
        },
        "reference": ".agents/skills/llm-materials-research/references/inverse-design.md",
        "execution_authorized": False,
        "requirements": {
            "learning": "需已批准任务、数据、环境、实现与预算；配置不等于执行批准",
            "models": "immutable successful standard collection provenance",
            "publication": "separate bound host human confirmation",
        },
        "validation": {
            "software_acceptance_ref": (
                "docs/reports/2026-11-16-materials-inverse-design-acceptance.md"
            ),
            "task_scientific_evaluation": "unknown",
        },
    }
