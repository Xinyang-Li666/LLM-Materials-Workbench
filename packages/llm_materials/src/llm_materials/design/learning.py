"""Host learning preparation and collected-result checks; never fit here."""

from pathlib import Path
from typing import Any

from .worker.protocol import read_ref


def validate_learning_result(response_ref, execution_refs, *, project_root, service=None):
    if service is None or not execution_refs:
        raise ValueError("standard successful execution and collection required")
    from .execution import collect_design_result

    result = collect_design_result(execution_refs, project_root=project_root, service=service)
    response = read_ref(response_ref, project_root)
    if response not in result.payload["responses"]:
        raise ValueError("response not bound to completed execution")
    return response


LEGACY_WORKER_FILES = ("main.py", "protocol.py", "learning.py", "generation.py")
TABULAR_WORKER_FILES = (*LEGACY_WORKER_FILES, "representation.py")


def worker_sources(representation="binary_sites_v1"):
    root = Path(__file__).parent / "worker"
    if representation == "binary_sites_v1":
        return {name: (root / name).read_bytes() for name in LEGACY_WORKER_FILES}
    if representation != "tabular_composition_v1":
        raise ValueError("unsupported design representation")
    return {
        "main.py": (root / "main.py").read_bytes(),
        "protocol.py": (root / "protocol.py").read_bytes(),
        "learning.py": (root / "tabular_learning.py").read_bytes(),
        "generation.py": (root / "tabular_generation.py").read_bytes(),
        "representation.py": (root.parent / "representation.py").read_bytes(),
    }


def verified_model_manifest(
    ref: Any, *, project_root: Path, artifacts: Any, project_id: str
) -> Any:
    """Only an immutable successful collection artifact can attest pickle identity."""
    from llm_materials.workflow.artifacts import ResearchArtifactType

    from .contracts import ModelBundle

    raw = read_ref(ref.model_dump(mode="json") if hasattr(ref, "model_dump") else ref, project_root)
    found = False
    for version in range(
        1, artifacts.next_version(project_id, ResearchArtifactType.MATERIAL_DESIGN)
    ):
        record = artifacts.read(project_id, ResearchArtifactType.MATERIAL_DESIGN, version)
        if (
            record.content.get("schema_version") == "material-design-collected-model/1.0"
            and record.content.get("manifest_sha256") == ref.sha256
        ):
            bundle = ModelBundle.model_validate(record.content["bundle"])
            for child in (bundle.model_ref, bundle.environment_ref, bundle.training_receipt_ref):
                child.resolve(project_root)
            if bundle.model_ref.model_dump(mode="json") != raw["model_ref"]:
                raise ValueError("collected model binding changed")
            found = True
            break
    if not found:
        raise ValueError("model lacks immutable successful collection provenance")
    return raw


def prepare_training(request, *, project_root, scope, service, artifacts):
    """Freeze approved training/prediction/proposal inputs into standard executor."""
    import json

    from llm_materials.execution.models import ResourceRequest
    from llm_materials.knowledge.contracts import ArtifactRef, canonical_sha256

    from .contracts import TabularRidgeSpec, TabularWorkerRequest, WorkerRequest, parse_snapshot
    from .data import artifact_ref
    from .execution import prepare_design_execution

    root = Path(project_root)
    task = read_ref(request.task_ref.model_dump(mode="json"), root)
    action = request.action
    tabular = task.get("schema_version") == "material-design-task/2.0"
    worker_cls = TabularWorkerRequest if tabular else WorkerRequest
    models = ()
    if action == "prepare_candidates":
        from .tabular_candidates import ProposalSpecV2

        if isinstance(request.proposal, ProposalSpecV2) != tabular:
            raise ValueError("proposal schema differs from task representation")
    if action == "prepare_training":
        dataset_ref = request.dataset_ref
        model_specs = request.model_specs
        if tabular:
            if (
                len(model_specs) != 1
                or not isinstance(model_specs[0], TabularRidgeSpec)
                or model_specs[0].training_domain != task["objective"]["target_domain"]
            ):
                raise ValueError(
                    "tabular training requires one ridge model in the task target domain"
                )
        else:
            if any(isinstance(spec, TabularRidgeSpec) for spec in model_specs):
                raise ValueError("ridge requires the tabular representation")
            validate_model_specs(model_specs)
        operation = "fit_suite"
    else:
        models = (
            request.model_refs if action == "prepare_prediction" else (request.proposal.model_ref,)
        )
        manifests = [
            verified_model_manifest(
                ref, project_root=root, artifacts=artifacts, project_id=task["project_id"]
            )
            for ref in models
        ]
        if any(m["environment_sha256"] != scope.environment_ref.sha256 for m in manifests):
            raise ValueError("collected model environment changed")
        dataset_ref = ArtifactRef.model_validate(manifests[0]["dataset_ref"])
        model_specs = ()
        operation = "predict" if action == "prepare_prediction" else "propose"
    snapshot = parse_snapshot(read_ref(dataset_ref.model_dump(mode="json"), root)).model_dump(
        mode="json"
    )
    if snapshot.get("task_ref") != request.task_ref.model_dump(mode="json"):
        raise ValueError("dataset belongs to a different task")
    if tabular and action == "prepare_training":
        split = read_ref(snapshot["split_ref"], root)
        if not split["row_ids"]["train"]:
            raise ValueError("INSUFFICIENT_EVIDENCE: no eligible training rows")
    if action != "prepare_training" and any(
        m["dataset_ref"] != dataset_ref.model_dump(mode="json") for m in manifests
    ):
        raise ValueError("prediction models use different data versions")
    if action != "prepare_training" and any(
        m["task_sha256"] != request.task_ref.sha256 for m in manifests
    ):
        raise ValueError("collected model belongs to a different task")
    if action != "prepare_training" and any(
        m["method_id"] not in scope.allowed_method_ids for m in manifests
    ):
        raise ValueError("model method outside approved scope")
    env = read_ref(scope.environment_ref.model_dump(mode="json"), root)
    if env.get("device") != "cpu" or env.get("status") != "available":
        raise ValueError("CPU learning environment not ready")
    inputs = {}

    def include(ref, *, follow=True):
        value = ref.model_dump(mode="json") if hasattr(ref, "model_dump") else ref
        if value["relative_path"] in inputs:
            import hashlib

            cached = inputs[value["relative_path"]]
            if (
                len(cached) != value["size_bytes"]
                or hashlib.sha256(cached).hexdigest() != value["sha256"]
            ):
                raise ValueError("conflicting input references")
            return
        data = read_ref(value, root, binary=True)
        inputs[value["relative_path"]] = data
        if follow and value["media_type"] == "application/json":
            raw = json.loads(data)

            def descend(obj):
                if isinstance(obj, dict):
                    if {"relative_path", "sha256", "size_bytes", "media_type"} <= set(obj):
                        include(obj)
                    else:
                        for key, child in obj.items():
                            if key == "previous_candidates_ref" and child is not None:
                                include(child, follow=False)
                                batch = read_ref(child, root)
                                include(batch["candidates_ref"], follow=False)
                            elif key not in (
                                "collection_ref",
                                "training_receipt_ref",
                                "evaluation_ref",
                            ):
                                descend(child)
                elif isinstance(obj, list):
                    for child in obj:
                        descend(child)

            descend(raw)

    for ref in (request.task_ref, dataset_ref, scope.environment_ref, *models):
        include(ref)
    proposal_ref = None
    features_ref = None
    if operation == "predict":
        features_ref = request.features_ref
        include(features_ref)
        if tabular:
            from .representation import prediction_features

            prediction_features(
                read_ref(features_ref.model_dump(mode="json"), root),
                task["representation"],
            )
    if operation == "propose":
        if tabular and request.proposal.previous_candidates_ref is not None:
            from .candidates import validate_previous_candidates

            validate_previous_candidates(
                request.proposal.previous_candidates_ref,
                task_ref=request.task_ref,
                dataset_ref=dataset_ref,
                project_root=root,
                artifacts=artifacts,
                project_id=task["project_id"],
                route=request.proposal.route,
            )
        p = root / "design" / (canonical_sha256(request.proposal.model_dump(mode="json")) + ".json")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(request.proposal.model_dump_json() + "\n", encoding="utf8")
        proposal_ref = artifact_ref(p, root)
        include(proposal_ref)
    if operation == "propose" and request.proposal.route == "cvae":
        if "cvae" not in scope.allowed_method_ids:
            raise ValueError("CVAE outside approved methods")
        generator = request.proposal.generator_ref
        if generator is not None:
            raw_generator = read_ref(generator.model_dump(mode="json"), root)
            from llm_materials.workflow.artifacts import ResearchArtifactType

            found = False
            for version in range(
                1, artifacts.next_version(task["project_id"], ResearchArtifactType.MATERIAL_DESIGN)
            ):
                record = artifacts.read(
                    task["project_id"], ResearchArtifactType.MATERIAL_DESIGN, version
                )
                if (
                    record.content.get("schema_version")
                    == "material-design-collected-generator/1.0"
                    and record.content.get("manifest_sha256") == generator.sha256
                    and record.content.get("generator") == raw_generator
                ):
                    found = True
                    break
            if (
                not found
                or raw_generator.get("task_sha256") != request.task_ref.sha256
                or raw_generator.get("environment_sha256") != scope.environment_ref.sha256
            ):
                raise ValueError("generator has no matching immutable collection provenance")
            include(generator)
    seed = request.seed if action != "prepare_candidates" else request.proposal.seed
    raw = dict(
        action_id=request.action_id,
        operation=operation,
        environment_ref=scope.environment_ref.model_dump(mode="json"),
        task_ref=request.task_ref.model_dump(mode="json"),
        dataset_ref=dataset_ref.model_dump(mode="json"),
        model_refs=[r.model_dump(mode="json") for r in models],
        model_specs=[m.model_dump(mode="json") for m in model_specs],
        output_prefix="outputs/results",
        seed=seed,
        limits=dict(timeout_s=300, max_threads=2, max_output_bytes=100000000),
        proposal_ref=proposal_ref.model_dump(mode="json") if proposal_ref else None,
        features_ref=features_ref.model_dump(mode="json") if features_ref else None,
        schema_version=worker_cls.model_fields["schema_version"].default,
    )
    raw["input_sha256"] = canonical_sha256(raw)
    worker = worker_cls.model_validate(raw)
    inputs["inputs/worker-request.schema.json"] = json.dumps(
        worker_cls.model_json_schema(), sort_keys=True
    ).encode()
    resources = ResourceRequest(
        nodes=1,
        cpu_per_node=2,
        gpu_per_node=0,
        memory_gb=8,
        walltime_minutes=5,
        queue=service.execution_context(task["project_id"]).adapter.profile.queue_allowlist[0],
        group_size=1,
        parallel_degree=1,
        environment_modules=[],
        source_files=[],
        environment_values={
            "CUDA_VISIBLE_DEVICES": "",
            "OMP_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "OPENBLAS_NUM_THREADS": "2",
        },
    )
    return prepare_design_execution(
        worker,
        task,
        scope,
        project_root=root,
        worker_files=worker_sources("tabular_composition_v1" if tabular else "binary_sites_v1"),
        inputs=inputs,
        resources=resources,
        service=service,
    )


def validated_operation_models(
    worker_request: dict[str, Any], payload: Any
) -> list[dict[str, Any]]:
    """Validate each worker operation before a success receipt or budget settlement."""
    import math

    from llm_materials.knowledge.contracts import ArtifactRef

    def finite(value: Any) -> None:
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("nonfinite worker result")
        if isinstance(value, dict):
            for child in value.values():
                finite(child)
        elif isinstance(value, list):
            for child in value:
                finite(child)

    finite(payload)
    operation = worker_request["operation"]
    if operation == "fit_suite":
        models = payload.get("models") if isinstance(payload, dict) else None
        expected = [m["method_id"] for m in worker_request["model_specs"]]
        if not isinstance(models, list) or not models or not expected:
            raise ValueError("fit suite requires nonempty completed models")
        names = [m.get("method_id") if isinstance(m, dict) else None for m in models]
        if (
            len(names) != len(expected)
            or len(set(names)) != len(names)
            or set(names) != set(expected)
        ):
            raise ValueError("fit result methods differ from request")
        for model in models:
            if (
                model.get("schema_version") != "material-design-worker-model/1.0"
                or model.get("status") != "worker_completed_not_collected"
            ):
                raise ValueError("invalid completed worker model identity")
            ArtifactRef.model_validate(model.get("model_ref"))
            for field, ref_field in (
                ("task_sha256", "task_ref"),
                ("dataset_sha256", "dataset_ref"),
                ("environment_sha256", "environment_ref"),
            ):
                if model.get(field) != worker_request[ref_field]["sha256"]:
                    raise ValueError("worker model input binding differs")
        return models
    if operation == "predict":
        if (
            not isinstance(payload, list)
            or not payload
            or len(payload) != len(worker_request["model_refs"])
        ):
            raise ValueError("prediction results must match requested model list")
        for model_ref, result in zip(worker_request["model_refs"], payload, strict=True):
            if (
                not isinstance(result, dict)
                or not isinstance(result.get("domain"), str)
                or not result["domain"]
            ):
                raise ValueError("prediction domain missing")
            means = result.get("mean")
            if (
                not isinstance(means, list)
                or not means
                or any(type(x) not in (int, float) for x in means)
            ):
                raise ValueError("finite prediction vector required")
            if worker_request.get("schema_version") == "material-design-worker-request/2.0":
                from .tabular_candidates import PredictionAssessment

                assessments = result.get("assessments")
                if not isinstance(assessments, list) or len(assessments) != len(means):
                    raise ValueError("each tabular prediction requires one assessment")
                for raw in assessments:
                    assessment = PredictionAssessment.model_validate(raw)
                    if (
                        assessment.model_ref.model_dump(mode="json") != model_ref
                        or assessment.dataset_ref.model_dump(mode="json")
                        != worker_request["dataset_ref"]
                        or assessment.task_sha256 != worker_request["task_ref"]["sha256"]
                        or assessment.execution_action_id != worker_request["action_id"]
                    ):
                        raise ValueError("prediction assessment differs from frozen request")
            std = result.get("std")
            interval = result.get("interval")
            kind = result.get("uncertainty_kind")
            if std is not None and (
                not isinstance(std, list)
                or len(std) != len(means)
                or any(type(x) not in (int, float) or x < 0 for x in std)
            ):
                raise ValueError("invalid standard deviation vector")
            if interval is not None and (
                not isinstance(interval, list)
                or len(interval) != len(means)
                or any(
                    not isinstance(row, list)
                    or len(row) != 2
                    or any(type(x) not in (int, float) for x in row)
                    or row[0] > row[1]
                    for row in interval
                )
            ):
                raise ValueError("invalid prediction interval vector")
            if (
                kind not in ("none", "gp_std", "conformal_interval")
                or (kind == "gp_std" and std is None)
                or (kind == "conformal_interval" and interval is None)
                or (kind == "none" and (std is not None or interval is not None))
            ):
                raise ValueError("prediction uncertainty semantics differ")
        return []
    if operation == "propose":
        if not isinstance(payload, dict):
            raise ValueError("proposal result must be an object")
        keys = (
            "proxy_calls",
            "proposal_limit",
            "raw_proposals",
            "rejected_count",
            "candidate_count",
        )
        if any(type(payload.get(key)) is not int or payload[key] < 0 for key in keys):
            raise ValueError("invalid proposal result counts")
        if (
            not 1 <= payload["proposal_limit"] <= 4096
            or payload["proxy_calls"] > payload["proposal_limit"]
            or payload["raw_proposals"] > payload["proposal_limit"]
            or payload["rejected_count"] > payload["raw_proposals"]
            or payload["candidate_count"] > 16
        ):
            raise ValueError("proposal result exceeds budget")
        ArtifactRef.model_validate(payload.get("candidates_ref"))
        if not isinstance(payload.get("domain"), str) or not payload["domain"]:
            raise ValueError("proposal domain missing")
        return []
    raise ValueError("unknown worker operation")


def collect_learning_models(entries, *, project_root, service, artifacts):
    """Promote validated standard-worker outputs; no pickle is loaded in host."""
    import json

    from llm_materials.workflow.artifacts import ResearchArtifactType

    from .contracts import ModelBundle
    from .data import artifact_ref
    from .execution import collect_design_result
    from .worker.protocol import write_json

    root = Path(project_root)
    result = collect_design_result(entries, project_root=root, service=service)
    promoted = []
    collected_outputs = []
    for entry, response in zip(entries, result.payload["responses"], strict=True):
        manifest = artifacts.read(
            entry["project_id"], ResearchArtifactType.SUBMISSION, entry["manifest_version"]
        )
        task = manifest.content["tasks"][0]
        work = (
            service.execution_context(entry["project_id"]).adapter.workspace_root
            / task["work_path"]
        )
        request = json.loads((work / "inputs/request.json").read_text(encoding="utf8"))
        destination = root / "design/collected" / manifest.content_hash
        destination.mkdir(parents=True, exist_ok=True)
        refs = {}
        for ref in response["files"]:
            collections = [
                artifacts.read(entry["project_id"], ResearchArtifactType.EXECUTION_COLLECTION, v)
                for v in range(
                    1,
                    artifacts.next_version(
                        entry["project_id"], ResearchArtifactType.EXECUTION_COLLECTION
                    ),
                )
            ]
            archived = next(
                item.content["archive"]
                for item in reversed(collections)
                if item.content.get("submission_hash") == manifest.content_hash
                and not item.content.get("diagnostics_only", False)
            )
            archived_ref = next(
                value
                for value in archived["artifacts"]
                if value["relative_path"] == ref["relative_path"]
            )
            if (
                archived_ref["sha256"] != ref["sha256"]
                or archived_ref["size_bytes"] != ref["size_bytes"]
            ):
                raise ValueError("output differs from immutable collected archive")
            data = read_ref(ref, Path(archived["server_root"]), binary=True)
            target = destination / ref["relative_path"]
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists() and target.read_bytes() != data:
                raise ValueError("collected output conflict")
            target.write_bytes(data)
            refs[ref["relative_path"]] = artifact_ref(target, root).model_copy(
                update={"media_type": ref["media_type"]}
            )
        evaluation = json.loads(
            read_ref(
                refs[response["metrics_ref"]["relative_path"]].model_dump(mode="json"),
                root,
                binary=True,
            )
        )
        operation_models = validated_operation_models(request, evaluation)
        receipt_ref = artifact_ref(
            write_json(
                destination / "execution-receipt.json",
                dict(
                    **{k: v for k, v in entry.items() if k != "schema_version"},
                    schema_version="material-design-collected-execution/1.0",
                    action_id=response["action_id"],
                    response=response,
                ),
            ),
            root,
        )
        metrics_ref = refs[response["metrics_ref"]["relative_path"]]
        collected_outputs.extend([receipt_ref, metrics_ref])
        if (
            request["schema_version"] == "material-design-worker-request/2.0"
            and request["operation"] == "predict"
        ):
            prediction_ref = artifact_ref(
                write_json(
                    destination / "predictions-collected.json",
                    dict(
                        schema_version="material-design-predictions/2.0",
                        task_ref=request["task_ref"],
                        dataset_ref=request["dataset_ref"],
                        model_refs=request["model_refs"],
                        features_ref=request["features_ref"],
                        predictions_ref=metrics_ref.model_dump(mode="json"),
                        execution_ref=receipt_ref.model_dump(mode="json"),
                    ),
                ),
                root,
            )
            collected_outputs.append(prediction_ref)
        from .authorization import DesignBudgetService

        budget = DesignBudgetService(service)
        revision = (
            artifacts.next_version(
                entry["project_id"], ResearchArtifactType.RESEARCH_AUTHORIZATION_USAGE
            )
            - 1
        )
        budget.settle_design_action(
            entry["project_id"], response["action_id"], receipt_ref, expected_revision=revision
        )
        for raw in operation_models:
            if raw["method_id"] == "mlp_transfer":
                validate_transfer_lineage(raw["lineage"])
            updated = {
                **raw,
                "status": "collected",
                "model_ref": refs[raw["model_ref"]["relative_path"]].model_dump(mode="json"),
                "dataset_ref": request["dataset_ref"],
                "collection_ref": receipt_ref.model_dump(mode="json"),
            }
            if request["schema_version"] == "material-design-worker-request/2.0":
                updated["evaluation_ref"] = metrics_ref.model_dump(mode="json")
            if updated.get("lineage", {}).get("parent_model_ref"):
                old = updated["lineage"]["parent_model_ref"]
                updated["lineage"]["parent_model_ref"] = refs[old["relative_path"]].model_dump(
                    mode="json"
                )
            model_manifest = artifact_ref(
                write_json(destination / (raw["method_id"] + "-collected.json"), updated), root
            )
            bundle = ModelBundle(
                method_id=raw["method_id"],
                task_ref=request["task_ref"],
                dataset_ref=request["dataset_ref"],
                environment_ref=request["environment_ref"],
                parameter_ref=model_manifest,
                model_ref=updated["model_ref"],
                transform_ref=model_manifest,
                evaluation_ref=refs[response["metrics_ref"]["relative_path"]],
                training_receipt_ref=receipt_ref,
            )
            content = dict(
                schema_version="material-design-collected-model/1.0",
                manifest_sha256=model_manifest.sha256,
                bundle=bundle.model_dump(mode="json"),
                execution_manifest=entry,
            )
            old = [
                artifacts.read(entry["project_id"], ResearchArtifactType.MATERIAL_DESIGN, v)
                for v in range(
                    1,
                    artifacts.next_version(
                        entry["project_id"], ResearchArtifactType.MATERIAL_DESIGN
                    ),
                )
            ]
            if not any(x.content == content for x in old):
                artifacts.write_next(
                    entry["project_id"], ResearchArtifactType.MATERIAL_DESIGN, content
                )
            promoted.append(model_manifest)
    result = result.model_copy(
        update={
            "payload": {
                **result.payload,
                "collected_output_refs": [r.model_dump(mode="json") for r in collected_outputs],
            }
        }
    )
    return result, promoted


def validate_transfer_lineage(lineage):
    if lineage.get("parent_parameter_sha256") != lineage.get("initial_parameter_sha256"):
        raise ValueError("transfer did not inherit parent weights")
    if not lineage.get("source_scaler_frozen"):
        raise ValueError("transfer changed frozen source scalers")
    if lineage.get("adapted_parameter_sha256") == lineage.get("initial_parameter_sha256"):
        raise ValueError("transfer skipped adaptation")


def verify_learning_artifact(content, *, project_id, layout, artifacts):
    """Read-only expansion of typed execution/model artifacts for research context."""
    from llm_materials.workflow.artifacts import ResearchArtifactType

    from .contracts import ModelBundle

    root = layout.project_dir(project_id)
    schema = content.get("schema_version")
    if schema == "material-design-execution-ref/1.0":
        if content["project_id"] != project_id:
            raise ValueError("cross-project execution")
        submission = artifacts.read(
            project_id, ResearchArtifactType.SUBMISSION, content["manifest_version"]
        )
        if submission is None or submission.content_hash != content["manifest_hash"]:
            raise ValueError("execution descriptor mismatch")
    elif schema == "material-design-collected-execution/1.0":
        if content["project_id"] != project_id:
            raise ValueError("cross-project collected execution")
        submission = artifacts.read(
            project_id, ResearchArtifactType.SUBMISSION, content["manifest_version"]
        )
        if (
            submission is None
            or submission.content_hash != content["manifest_hash"]
            or content["response"]["status"] != "ok"
        ):
            raise ValueError("collected execution mismatch")
        for ref in content["response"]["files"]:
            value = {
                **ref,
                "relative_path": "design/collected/"
                + submission.content_hash
                + "/"
                + ref["relative_path"],
            }
            read_ref(value, root, binary=True)
    elif schema == "material-design-predictions/2.0":
        from llm_materials.knowledge.contracts import ArtifactRef

        for ref in (
            content["task_ref"],
            content["dataset_ref"],
            content["features_ref"],
            *content["model_refs"],
            content["predictions_ref"],
        ):
            ArtifactRef.model_validate(ref).resolve(root)
        receipt = read_ref(content["execution_ref"], root)
        verify_learning_artifact(receipt, project_id=project_id, layout=layout, artifacts=artifacts)
        frozen = receipt["response"]["metrics_ref"]
        if content["predictions_ref"]["sha256"] != frozen["sha256"]:
            raise ValueError("collected predictions differ from execution outputs")
    elif schema == "material-design-model/1.0":
        bundle = ModelBundle.model_validate(content)
        for field in type(bundle).model_fields:
            ref = getattr(bundle, field)
            if hasattr(ref, "resolve"):
                ref.resolve(root)
        receipt = read_ref(bundle.training_receipt_ref.model_dump(mode="json"), root)
        verify_learning_artifact(receipt, project_id=project_id, layout=layout, artifacts=artifacts)
    elif schema == "material-design-worker-model/1.0":
        # Find the exact JSON manifest by its canonical serialized byte fingerprint.

        candidates = []
        for version in range(
            1, artifacts.next_version(project_id, ResearchArtifactType.MATERIAL_DESIGN)
        ):
            item = artifacts.read(project_id, ResearchArtifactType.MATERIAL_DESIGN, version)
            if item.content.get("schema_version") == "material-design-collected-model/1.0":
                ref = item.content["bundle"]["parameter_ref"]
                if read_ref(ref, root) == content:
                    candidates.append(ref)
        if not candidates:
            raise ValueError("model manifest has no collected provenance")
        from llm_materials.knowledge.contracts import ArtifactRef

        verified_model_manifest(
            ArtifactRef.model_validate(candidates[0]),
            project_root=root,
            artifacts=artifacts,
            project_id=project_id,
        )
    else:
        raise ValueError("unsupported learning artifact")
    return content


def validate_model_specs(specs):
    for spec in specs:
        if spec.method_id == "cvae":
            raise ValueError("CVAE training belongs to candidate generation")
        expected = "source_frozen" if spec.method_id == "mlp_transfer" else "train_only"
        if spec.transform_policy != expected:
            raise ValueError("model preprocessing policy differs from method semantics")
