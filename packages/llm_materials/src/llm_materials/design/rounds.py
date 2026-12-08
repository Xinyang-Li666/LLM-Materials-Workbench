"""Immutable round references and read-only task continuation; no execution grant."""

import json
from pathlib import Path
from typing import Any

from filelock import FileLock

from llm_materials.knowledge.contracts import ArtifactRef, canonical_sha256
from llm_materials.storage.layout import StorageLayout
from llm_materials.workflow.artifacts import (
    ResearchArtifact,
    ResearchArtifactStore,
    ResearchArtifactType,
)

from .contracts import DesignTask, ObservationBatch, RoundRecord, parse_snapshot, parse_task
from .data import artifact_ref, read_ref
from .tabular_candidates import parse_candidate_batch


def _required_artifact(
    store: ResearchArtifactStore, project_id: str, artifact_type: ResearchArtifactType, version: int
) -> ResearchArtifact:
    artifact = store.read(project_id, artifact_type, version)
    if artifact is None:
        raise ValueError("required round artifact is missing")
    return artifact


def _store(root: Path, task: DesignTask) -> ResearchArtifactStore:
    layout = StorageLayout(root.parent.parent)
    if layout.project_dir(task.project_id).resolve() != root.resolve():
        raise ValueError("round project root binding differs")
    return ResearchArtifactStore(layout)


def validate_round(record: RoundRecord, *, project_root: Path) -> dict[str, Any]:
    root = Path(project_root).resolve()
    task = parse_task(read_ref(record.task_ref, root))
    store = _store(root, task)
    dataset = parse_snapshot(read_ref(record.dataset_ref, root))
    candidates = parse_candidate_batch(read_ref(record.candidate_ref, root))
    if (
        dataset.task_ref != record.task_ref
        or candidates.task_ref != record.task_ref
        or candidates.dataset_ref != record.dataset_ref
    ):
        raise ValueError("cross-task round data")
    for ref in (
        dataset.rows_ref,
        dataset.split_ref,
        dataset.coverage_ref,
        dataset.excluded_ref,
        dataset.mapping_ref,
        dataset.transform_ref,
        *dataset.source_refs,
        candidates.candidates_ref,
        candidates.feasibility_ref,
        *candidates.model_refs,
        getattr(dataset, "split_spec_ref", None),
        getattr(dataset, "training_coverage_ref", None),
        getattr(dataset, "search_constraints_ref", None),
        getattr(candidates, "generation_ref", None),
        getattr(candidates, "raw_proposals_ref", None),
        getattr(candidates, "execution_receipt_ref", None),
    ):
        if ref is not None:
            ref.resolve(root)
    from .learning import verified_model_manifest

    if not record.model_refs:
        raise ValueError("completed collected model required")
    for ref in record.model_refs:
        model = verified_model_manifest(
            ref, project_root=root, artifacts=store, project_id=task.project_id
        )
        if (
            model["task_sha256"] != record.task_ref.sha256
            or model["dataset_sha256"] != record.dataset_ref.sha256
        ):
            raise ValueError("round model dataset/task differs")
    if not {x.sha256 for x in candidates.model_refs} <= {x.sha256 for x in record.model_refs}:
        raise ValueError("candidate predictor absent from round")
    observations = []
    from .observations import receive_observations

    for ref in record.observation_refs:
        batch = ObservationBatch.model_validate(read_ref(ref, root))
        if (
            batch.candidate_batch_ref is not None
            and batch.candidate_batch_ref != record.candidate_ref
        ):
            raise ValueError("observation belongs to another candidate batch")
        if batch.task_ref != record.task_ref:
            raise ValueError("cross-task observation")
        canonical = (
            root
            / "design/observations"
            / (canonical_sha256(batch.model_dump(mode="json")) + ".json")
        )
        if not canonical.is_file():
            raise ValueError("observation was not received")
        receive_observations(batch, project_root=root)
        observations.extend(read_ref(batch.records_ref, root))
    budget = read_ref(record.budget_snapshot_ref, root)
    content = budget.get("content", budget)
    entries = [
        _required_artifact(
            store, task.project_id, ResearchArtifactType.RESEARCH_AUTHORIZATION_USAGE, v
        )
        for v in range(
            1,
            store.next_version(task.project_id, ResearchArtifactType.RESEARCH_AUTHORIZATION_USAGE),
        )
    ]
    if content.get("schema_version") != "design-budget-entry/1.0" or not any(
        a.content == content for a in entries
    ):
        raise ValueError("actual immutable budget entry required")
    scopes = [
        _required_artifact(store, task.project_id, ResearchArtifactType.RESEARCH_AUTHORIZATION, v)
        for v in range(
            1, store.next_version(task.project_id, ResearchArtifactType.RESEARCH_AUTHORIZATION)
        )
    ]
    if not any(
        a.content_hash == content["scope_hash"]
        and a.content.get("task_ref") == record.task_ref.model_dump(mode="json")
        for a in scopes
    ):
        raise ValueError("budget belongs to another task scope")
    record.comparison_ref.resolve(root)
    record.report_ref.resolve(root)
    if record.report_ref.relative_path == task.report_path:
        raise ValueError("round report must reference immutable version snapshot")
    pending = [r["row_id"] for r in observations if r.get("measurement_status") == "pending"]
    failed = [r["row_id"] for r in observations if r.get("measurement_status") == "failed"]
    return dict(task=task, pending=pending, failed=failed, budget=content)


def record_round(record: RoundRecord, *, project_root: Path) -> ArtifactRef:
    root = Path(project_root).resolve()
    validate_round(record, project_root=root)
    base = root / "design/rounds"
    base.mkdir(parents=True, exist_ok=True)
    identity = canonical_sha256(
        dict(task=record.task_ref.model_dump(mode="json"), round_id=record.round_id)
    )
    path = base / (identity + ".json")
    data = json.dumps(record.model_dump(mode="json"), ensure_ascii=False, sort_keys=True) + "\n"
    with FileLock(str(base / "rounds.lock")):
        existing = list(base.glob("*-" + identity + ".json"))
        if existing:
            path = existing[0]
        else:
            task = parse_task(read_ref(record.task_ref, root))
            if (
                sum(
                    RoundRecord.model_validate_json(p.read_text(encoding="utf8")).task_ref
                    == record.task_ref
                    for p in base.glob("*.json")
                )
                >= task.stop.max_rounds
            ):
                raise ValueError("task round limit exhausted")
            path = base / (f"{len(list(base.glob('*.json'))) + 1:06d}-" + identity + ".json")
        if path.exists() and path.read_text(encoding="utf8") != data:
            raise ValueError("immutable round identity conflict")
        if not path.exists():
            path.write_text(data, encoding="utf8")
    return artifact_ref(path, root)


def resume_design(task_ref: ArtifactRef, *, project_root: Path) -> dict[str, Any]:
    root = Path(project_root).resolve()
    task = parse_task(read_ref(task_ref, root))
    rounds = []
    for path in sorted((root / "design/rounds").glob("*.json")):
        record = RoundRecord.model_validate_json(path.read_text(encoding="utf8"))
        if record.task_ref != task_ref:
            continue
        state = validate_round(record, project_root=root)
        rounds.append(
            dict(
                record=record.model_dump(mode="json"),
                ref=artifact_ref(path, root).model_dump(mode="json"),
                pending=state["pending"],
                failed=state["failed"],
            )
        )
    store = _store(root, task) if root.parent.name == "projects" else None
    budget: list[dict[str, Any]] = []
    prepared = {}
    completed = set()
    latest_types = {}
    received = {}
    models = {}
    if store:
        budget = [
            _required_artifact(
                store, task.project_id, ResearchArtifactType.RESEARCH_AUTHORIZATION_USAGE, v
            ).content
            for v in range(
                1,
                store.next_version(
                    task.project_id, ResearchArtifactType.RESEARCH_AUTHORIZATION_USAGE
                ),
            )
        ]
        for v in range(
            1, store.next_version(task.project_id, ResearchArtifactType.MATERIAL_DESIGN)
        ):
            c: dict[str, Any] = _required_artifact(
                store, task.project_id, ResearchArtifactType.MATERIAL_DESIGN, v
            ).content
            if c.get("task_id") != task.task_id or c.get("task_version") != task.version:
                continue
            for value in c.get("artifact_refs", []):
                ref = ArtifactRef.model_validate(value)
                ref.resolve(root)
                if ref.media_type != "application/json":
                    continue
                obj = read_ref(ref, root)
                schema = obj.get("schema_version")
                if schema in ("material-design-dataset/1.0", "material-design-dataset/2.0"):
                    ds = parse_snapshot(obj)
                    if ds.task_ref != task_ref:
                        raise ValueError("latest dataset belongs to another task")
                    for child in (
                        ds.rows_ref,
                        ds.split_ref,
                        ds.coverage_ref,
                        ds.excluded_ref,
                        ds.transform_ref,
                        ds.mapping_ref,
                        *ds.source_refs,
                        getattr(ds, "split_spec_ref", None),
                        getattr(ds, "training_coverage_ref", None),
                        getattr(ds, "search_constraints_ref", None),
                    ):
                        if child is not None:
                            child.resolve(root)
                    latest_types["dataset_ref"] = value
                if schema in ("material-design-candidates/1.0", "material-design-candidates/2.0"):
                    latest_types["candidate_ref"] = value
                if schema == "material-design-predictions/2.0":
                    latest_types["prediction_ref"] = value
                if schema == "material-design-worker-model/1.0":
                    from .learning import verified_model_manifest

                    verified_model_manifest(
                        ref, project_root=root, artifacts=store, project_id=task.project_id
                    )
                    if obj["task_sha256"] != task_ref.sha256:
                        raise ValueError("latest model belongs to another task")
                    models[obj["method_id"]] = (value, obj)
                if schema == "material-design-observations/1.0":
                    batch = ObservationBatch.model_validate(obj)
                    for child in (batch.records_ref, *batch.source_files):
                        child.resolve(root)
                    for row in read_ref(batch.records_ref, root):
                        identity = canonical_sha256(
                            {
                                k: row.get(k)
                                for k in (
                                    "candidate_id",
                                    "domain",
                                    "temperature_K",
                                    "method_identity",
                                )
                            }
                        )
                        received[identity] = row
                    latest_types["observation_ref"] = value
            if c.get("status") == "prepared":
                prepared[c["action_id"]] = c
            for response in c.get("result_payload", {}).get("responses", []):
                if response.get("status") == "ok":
                    completed.add(response["action_id"])
    if store:
        scopes = {
            _required_artifact(
                store, task.project_id, ResearchArtifactType.RESEARCH_AUTHORIZATION, v
            ).content_hash
            for v in range(
                1, store.next_version(task.project_id, ResearchArtifactType.RESEARCH_AUTHORIZATION)
            )
            if _required_artifact(
                store, task.project_id, ResearchArtifactType.RESEARCH_AUTHORIZATION, v
            ).content.get("task_ref")
            == task_ref.model_dump(mode="json")
        }
        budget = [b for b in budget if b.get("scope_hash") in scopes]
    latest_budget = {b["action_id"]: b for b in budget}
    current = rounds[-1]["record"] if rounds else None
    current_refs = (
        {
            key: current[key]
            for key in ("dataset_ref", "model_refs", "candidate_ref", "budget_snapshot_ref")
        }
        if current
        else {}
    )
    current_refs.update(latest_types)
    if models:
        current_refs["model_refs"] = [value for value, obj in models.values()]
    stale = [
        value
        for value, obj in models.values()
        if obj.get("dataset_sha256") != current_refs.get("dataset_ref", {}).get("sha256")
    ]
    gaps = [] if rounds else ["尚无已记录轮次；复用已完成动作回执，不推导执行授权"]
    if stale:
        gaps.append("最新数据已有更新，既有模型仍绑定原训练数据；需要在授权/预算内决定是否更新")
    return dict(
        task_ref=task_ref.model_dump(mode="json"),
        rounds=rounds,
        pending=[x for r in rounds for x in r["pending"]],
        failed=[x for r in rounds for x in r["failed"]],
        pending_actions=[action for action in prepared if action not in completed],
        current_refs=current_refs,
        stale_model_refs=stale,
        pending_observations=[
            row for row in received.values() if row.get("measurement_status") == "pending"
        ],
        latest_budget_entry=budget[-1] if budget else None,
        budget_latest_actions=latest_budget,
        gaps=gaps,
        execution_authorized=False,
    )


def compare_evaluations(
    evaluation_refs: tuple[ArtifactRef, ...], protocol_ref: ArtifactRef, *, project_root: Path
) -> dict[str, Any]:
    protocol = read_ref(protocol_ref, project_root)
    metrics = protocol.get("metrics")
    if not isinstance(metrics, list) or not metrics or any(not isinstance(x, str) for x in metrics):
        raise ValueError("explicit frozen metrics required")
    outputs = []
    for ref in evaluation_refs:
        value = read_ref(ref, project_root)
        outputs.append(
            dict(
                evaluation_ref=ref.model_dump(mode="json"),
                metrics={key: value.get(key) for key in metrics},
                missing=[key for key in metrics if key not in value],
            )
        )
    return dict(
        schema_version="material-design-comparison/1.0",
        protocol_ref=protocol_ref.model_dump(mode="json"),
        evaluations=outputs,
        execution_authorized=False,
    )
