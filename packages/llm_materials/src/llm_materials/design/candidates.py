"""Shared, bounded composition checks and transparent candidate selection."""

from __future__ import annotations

import math
from collections import Counter
from typing import Any

from llm_materials.knowledge.contracts import canonical_sha256


def _read_ref(ref, root):
    from llm_materials.knowledge.contracts import ArtifactRef

    from .data import read_ref

    return read_ref(ArtifactRef.model_validate(ref) if isinstance(ref, dict) else ref, root)


def decode_composition(free_values, sites):
    """First release: one last-species fraction per binary site; no projection."""
    if len(free_values) != len(sites) or any(len(s.species) != 2 for s in sites):
        raise ValueError("binary-site coordinate contract required")
    result = {}
    for value, site in zip(free_values, sites, strict=True):
        if not math.isfinite(value) or value < -1e-10 or value > 1 + 1e-10:
            raise ValueError("invalid composition coordinate")
        # Only roundoff repair, never projecting a scientifically infeasible point.
        value = min(1.0, max(0.0, value))
        fractions = {site.species[0]: 1 - value, site.species[1]: value}
        if any(
            not lo - 1e-10 <= fractions[e] <= hi + 1e-10
            for e, lo, hi in zip(site.species, site.lower, site.upper, strict=True)
        ):
            raise ValueError("composition outside task bounds")
        result[site.site_id] = fractions
    return result


def _tabular(task):
    return getattr(task, "schema_version", None) == "material-design-task/2.0"


def _representation(task):
    representation = task.representation
    return (
        representation.model_dump(mode="json")
        if hasattr(representation, "model_dump")
        else representation
    )


def _check_tabular_candidate(candidate, task):
    from .representation import check_composition, encode_features

    representation = _representation(task)
    reasons = []
    composition = candidate.get("composition", {})
    conditions = candidate.get("conditions", {})
    if candidate.get("composition_basis") != representation["composition_spec"]["basis"]:
        reasons.append("composition_basis_mismatch")
    for issue in check_composition(composition, representation, search=True):
        reasons.append(issue["code"] + (":" + issue["component"] if "component" in issue else ""))
    if candidate.get("domain") != task.objective.target_domain:
        reasons.append("prediction_domain_mismatch")
    if (
        task.objective.temperatures_K
        and conditions.get("temperature_K") not in task.objective.temperatures_K
    ):
        reasons.append("temperature_outside_objective")
    if any(conditions.get(key) != value for key, value in task.fixed_conditions.items()):
        reasons.append("fixed_conditions_mismatch")
    if not reasons:
        features = {
            feature["name"]: (
                composition[feature.get("component") or feature["name"]]
                if feature["role"] == "composition"
                else conditions.get(feature["name"])
            )
            for feature in representation["feature_specs"]
        }
        try:
            encode_features([{"model_features": features}], representation)
        except ValueError:
            reasons.append("condition_features_incomplete")
        assessment = candidate.get("assessment")
        if assessment is not None and (
            list(features) != list(assessment["modeled_features"])
            or features
            != {
                name: entry["value"]
                for name, entry in assessment["per_feature_range_check"].items()
            }
        ):
            reasons.append("prediction_feature_binding_differs")
    if reasons:
        return dict(feasibility="failed", validation_state="needs_input", reasons=reasons)
    return dict(
        feasibility="unknown",
        validation_state="insufficient_evidence",
        reasons=["physical_stability_not_verified"],
    )


def tabular_calibration_applies(row, calibration, *, task_ref, dataset_ref):
    """Qualification requires explicit, matching artifacts for tabular conditions."""
    if (
        not calibration
        or calibration.get("schema_version") != "material-design-calibration/2.0"
        or calibration.get("method") != "held_out_group_conformal"
        or row.get("uncertainty_kind") != "conformal_interval"
        or row.get("interval") is None
        or row["assessment"].get("evaluation_status") != "evaluated"
    ):
        return False
    group_count = calibration.get("calibration_group_count")
    return (
        type(group_count) is int
        and group_count > 0
        and calibration.get("task_ref") == task_ref
        and calibration.get("dataset_ref") == dataset_ref
        and calibration.get("model_ref") in row["model_refs"]
        and calibration.get("feature_order") == list(row["assessment"]["modeled_features"])
        and calibration.get("domain") == row["domain"]
        and calibration.get("conditions") == row["conditions"]
    )


def validate_previous_candidates(
    ref, *, task_ref, dataset_ref, project_root, artifacts, project_id, route
):
    """Require a previous batch from a formally registered collect action."""
    from llm_materials.workflow.artifacts import ResearchArtifactType

    from .tabular_candidates import CandidateBatchV2

    batch = CandidateBatchV2.model_validate(_read_ref(ref, project_root))
    if batch.task_ref != task_ref or batch.dataset_ref != dataset_ref or batch.route == route:
        raise ValueError("previous candidate batch belongs to a different task, dataset, or route")
    batch.candidates_ref.resolve(project_root)
    batch.generation_ref.resolve(project_root)
    batch.execution_receipt_ref.resolve(project_root)
    reference = ref.model_dump(mode="json")
    for version in range(
        1, artifacts.next_version(project_id, ResearchArtifactType.MATERIAL_DESIGN)
    ):
        item = artifacts.read(project_id, ResearchArtifactType.MATERIAL_DESIGN, version)
        content = item.content if item is not None else {}
        if (
            content.get("schema_version") == "material-design-receipt/1.0"
            and content.get("action") == "collect"
            and content.get("status") == "ok"
            and reference in content.get("artifact_refs", ())
        ):
            return batch
    raise ValueError("previous candidate batch lacks successful standard collection provenance")


def check_candidate(candidate: dict[str, Any], task: Any) -> dict[str, Any]:
    if _tabular(task):
        return _check_tabular_candidate(candidate, task)
    reasons = []
    fractions = candidate.get("site_fractions", {})
    if set(fractions) != {s.site_id for s in task.sites}:
        reasons.append("site_identity_mismatch")
    for site in task.sites:
        values = fractions.get(site.site_id, {})
        if set(values) != set(site.species):
            reasons.append("species_identity_mismatch")
            continue
        if any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in values.values()):
            reasons.append("nonfinite_composition")
            continue
        if abs(sum(values.values()) - 1) > 1e-10 or any(
            not lo - 1e-10 <= values[e] <= hi + 1e-10
            for e, lo, hi in zip(site.species, site.lower, site.upper, strict=True)
        ):
            reasons.append("composition_outside_task")
    if candidate.get("domain") != task.objective.target_domain:
        reasons.append("prediction_domain_mismatch")
    conditions = candidate.get("conditions", {})
    if conditions.get("temperature_K") not in task.objective.temperatures_K:
        reasons.append("temperature_outside_objective")
    if any(conditions.get(k) != v for k, v in task.fixed_conditions.items()):
        reasons.append("fixed_conditions_mismatch")
    if reasons:
        return dict(feasibility="failed", validation_state="needs_input", reasons=reasons)
    return dict(
        feasibility="unknown",
        validation_state="insufficient_evidence",
        reasons=["physical_stability_not_verified"],
    )


def objective_score(value, objective):
    if not math.isfinite(value):
        raise ValueError("nonfinite prediction")
    if objective.direction == "min":
        return value
    if objective.direction == "max":
        return -value
    return max(objective.lower - value, 0, value - objective.upper)


def candidate_identity(row):
    coordinates = (
        ("composition", "composition_basis") if "composition" in row else ("site_fractions",)
    )
    return canonical_sha256({key: row.get(key) for key in (*coordinates, "domain", "conditions")})


def select_candidates(
    candidates,
    *,
    performance_slots,
    exploration_slots,
    task,
    protected_groups=(),
    calibration_qualified=None,
):
    if (
        any(type(n) is not int or n < 0 for n in (performance_slots, exploration_slots))
        or not 1 <= performance_slots + exploration_slots <= 4
    ):
        raise ValueError("selection budget must be 1..4")
    pool = []
    seen = set()
    excluded = []
    for row in candidates:
        identity = candidate_identity(row)
        if (
            row.get("feasibility") == "failed"
            or row.get("pending_action_refs")
            or row.get("group_id") in protected_groups
            or identity in seen
            or check_candidate(row, task)["feasibility"] == "failed"
        ):
            excluded.append(row["candidate_id"])
            continue
        objective_score(row["predicted_mean"], task.objective)
        seen.add(identity)
        pool.append(row)
    pool.sort(
        key=lambda r: (objective_score(r["predicted_mean"], task.objective), r["candidate_id"])
    )
    selected = pool[:performance_slots]
    rest = pool[performance_slots:]

    def qualified(row):
        if _tabular(task):
            return bool(calibration_qualified and calibration_qualified(row))
        return (
            row.get("uncertainty_kind") == "conformal_interval"
            and row.get("interval") is not None
            and row.get("conditions", {}).get("temperature_K") == 1000
        )

    interval_exploration = any(qualified(row) for row in rest)
    # This first-release calibration applies only to the independent 1000 K groups.
    # Outside that scope use explicitly labelled space coverage, not a probability.
    for _ in range(exploration_slots):
        if not rest:
            break

        def coordinates(row):
            if _tabular(task):
                spec = _representation(task)["composition_spec"]
                return [
                    row["composition"][key] / spec["total"] for key in spec["ordered_components"]
                ]
            return [row["site_fractions"][s.site_id][s.species[-1]] for s in task.sites]

        def distance(row):
            x = coordinates(row)
            return min(
                (
                    sum(
                        (a - b) ** 2
                        for a, b in zip(
                            x,
                            coordinates(old),
                            strict=True,
                        )
                    )
                    for old in selected
                ),
                default=1,
            )

        def priority(row):
            width = row["interval"][1] - row["interval"][0] if qualified(row) else -1
            if interval_exploration:
                return (width, distance(row), row["training_distance"], row["candidate_id"])
            return (distance(row), row["training_distance"], row["candidate_id"])

        chosen = max(rest, key=priority)
        selected.append(chosen)
        rest.remove(chosen)
    return dict(
        candidate_ids=[r["candidate_id"] for r in selected],
        exploration_kind="calibrated_interval_then_diversity"
        if interval_exploration
        else "space_coverage",
        excluded_candidate_ids=excluded,
        requested=performance_slots + exploration_slots,
        returned=len(selected),
    )


def _collect_tabular_candidates(entry, request, response, *, root, destination, artifacts):
    from llm_materials.knowledge.contracts import ArtifactRef
    from llm_materials.workflow.artifacts import ResearchArtifactType

    from .contracts import parse_task
    from .data import artifact_ref
    from .tabular_candidates import CandidateBatchV2, CandidateV2, ProposalCounts, ProposalSpecV2
    from .worker.protocol import write_json

    task_ref = ArtifactRef.model_validate(request["task_ref"])
    dataset_ref = ArtifactRef.model_validate(request["dataset_ref"])
    task = parse_task(_read_ref(task_ref, root))
    dataset = _read_ref(dataset_ref, root)
    proposal = ProposalSpecV2.model_validate(_read_ref(request["proposal_ref"], root))
    generation = _read_ref(response["metrics_ref"], destination)
    counts = ProposalCounts.model_validate(generation["proposal_counts"])
    rows = [
        CandidateV2.model_validate(raw)
        for raw in _read_ref(generation["candidates_ref"], destination)
    ]
    raw_rows = _read_ref(generation["raw_proposals_ref"], destination)
    status_counts = Counter()
    proposal_compositions = set()
    statuses = {
        "accepted",
        "known_coordinate",
        "duplicate_within_route",
        "duplicate_cross_route",
        "nonfinite",
        "outside_raw_bounds",
        "invalid_composition",
    }
    for index, raw in enumerate(raw_rows):
        status = raw.get("status")
        if raw.get("proposal_index") != index or status not in statuses:
            raise ValueError("unexpected raw proposal index or screening status")
        status_counts[status] += 1
        if status == "accepted" and status_counts["accepted"] <= counts.scored:
            proposal_compositions.add(canonical_sha256(raw["composition"]))
    rejected = sum(
        status_counts[status]
        for status in ("nonfinite", "outside_raw_bounds", "invalid_composition")
    )
    if (
        counts.known_coordinate != status_counts["known_coordinate"]
        or counts.duplicate_within_route != status_counts["duplicate_within_route"]
        or (counts.duplicate_cross_route or 0) != status_counts["duplicate_cross_route"]
        or (counts.duplicate_cross_route is None) != (proposal.previous_candidates_ref is None)
        or counts.legal_new != status_counts["accepted"]
        or counts.raw - counts.legal != rejected
        or counts.raw - counts.legal_new != generation["rejected_count"]
        or counts.scored != min(counts.legal_new, proposal.max_proxy_evaluations)
        or counts.retained != min(counts.scored, proposal.max_candidates)
    ):
        raise ValueError("collected proposal counts do not match raw screening data")
    if (
        generation["schema_version"] != "material-design-generation/2.0"
        or generation["domain"] != proposal.domain
        or generation["route"] != proposal.route
        or generation["seed"] != proposal.seed
        or generation["proposal_limit"] != proposal.max_proposals
        or counts.raw != generation["raw_proposals"]
        or counts.raw != len(raw_rows)
        or counts.retained != generation["candidate_count"]
        or counts.retained != len(rows)
        or counts.retained > proposal.max_candidates
        or counts.scored != generation["proxy_calls"]
        or counts.scored > proposal.max_proxy_evaluations
        or counts.raw > proposal.max_proposals
    ):
        raise ValueError("tabular candidate output exceeds or differs from the frozen proposal")
    model = _read_ref(proposal.model_ref, root)
    conditions = {**proposal.conditions, **task.fixed_conditions}
    refs = [ArtifactRef.model_validate(x) for x in request["model_refs"]]
    if refs != [proposal.model_ref]:
        raise ValueError("tabular candidate model binding differs")
    if len({row.candidate_id for row in rows}) != len(rows):
        raise ValueError("collected tabular candidates have duplicate identities")
    training_ids = set(_read_ref(dataset["split_ref"], root)["row_ids"]["train"])
    training = {
        row["row_id"]: row
        for row in _read_ref(dataset["rows_ref"], root)
        if row["row_id"] in training_ids
    }
    for row in rows:
        candidate = row.model_dump(mode="json")
        assessment = row.assessment
        near = assessment.nearest_training_record
        near_input = training.get(near.row_id)
        identity = canonical_sha256(
            {
                key: candidate[key]
                for key in ("composition", "composition_basis", "domain", "conditions")
            }
        )
        if (
            check_candidate(candidate, task)["feasibility"] == "failed"
            or row.candidate_id != identity
            or canonical_sha256(candidate["composition"]) not in proposal_compositions
            or assessment.task_sha256 != task_ref.sha256
            or row.domain != proposal.domain
            or row.conditions != conditions
            or row.route != proposal.route
            or row.model_refs != tuple(refs)
            or assessment.dataset_ref != dataset_ref
            or assessment.training_coverage_ref.model_dump(mode="json")
            != dataset["training_coverage_ref"]
            or assessment.search_constraints_ref.model_dump(mode="json")
            != dataset["search_constraints_ref"]
            or assessment.training_execution_ref.model_dump(mode="json") != model["collection_ref"]
            or assessment.execution_action_id != request["action_id"]
            or (
                assessment.evaluation_ref.model_dump(mode="json")
                if assessment.evaluation_ref
                else None
            )
            != model.get("evaluation_ref")
            or near_input is None
            or near.source_record_id != near_input["source_record_id"]
            or near.group_id != near_input["group_id"]
            or near.source_ref.model_dump(mode="json") != near_input["source_ref"]
            or near.locator != near_input["locator"]
        ):
            raise ValueError(
                "tabular candidate formula, proposal scope, or prediction evidence differs"
            )

    def local_ref(raw):
        original = ArtifactRef.model_validate(raw)
        path = original.resolve(destination)
        return artifact_ref(path, root).model_copy(update={"media_type": original.media_type})

    generator = generation.get("generator_manifest")
    generator_ref = None
    if proposal.route == "cvae":
        if generator is None or any(
            generator.get(key) != value
            for key, value in {
                "schema_version": "material-design-generator/2.0",
                "task_sha256": task_ref.sha256,
                "dataset_sha256": dataset_ref.sha256,
                "environment_sha256": request["environment_ref"]["sha256"],
                "training_domain": proposal.domain,
            }.items()
        ):
            raise ValueError("tabular generator manifest identity differs")
        if proposal.generator_ref is not None:
            if generator != _read_ref(proposal.generator_ref, root):
                raise ValueError("reused tabular generator changed")
            generator_ref = proposal.generator_ref
        else:
            if generator.get("status") != "uncollected":
                raise ValueError("unregistered tabular generator")
            generator = {
                **generator,
                "status": "collected",
                "model_ref": local_ref(generator["model_ref"]).model_dump(mode="json"),
            }
            generator_ref = artifact_ref(
                write_json(destination / "generator-collected.json", generator), root
            )
            content = dict(
                schema_version="material-design-collected-generator/1.0",
                manifest_sha256=generator_ref.sha256,
                generator=generator,
                execution_manifest=entry,
            )
            item_type = ResearchArtifactType.MATERIAL_DESIGN
            if not any(
                artifacts.read(entry["project_id"], item_type, v).content == content
                for v in range(1, artifacts.next_version(entry["project_id"], item_type))
            ):
                artifacts.write_next(entry["project_id"], item_type, content)
    elif generator is not None:
        raise ValueError("Sobol proposal contains an unexpected generator")
    feasibility = artifact_ref(
        write_json(
            destination / "feasibility.json",
            [
                dict(
                    candidate_id=row.candidate_id,
                    **check_candidate(row.model_dump(mode="json"), task),
                )
                for row in rows
            ],
        ),
        root,
    )
    execution_receipt = artifact_ref(destination / "execution-receipt.json", root)
    receipt = _read_ref(execution_receipt, root)
    if (
        receipt.get("schema_version") != "material-design-collected-execution/1.0"
        or receipt.get("manifest_hash") != entry["manifest_hash"]
        or receipt.get("action_id") != request["action_id"]
        or receipt.get("response") != response
    ):
        raise ValueError("tabular candidate execution receipt differs")
    batch = CandidateBatchV2(
        task_ref=task_ref,
        dataset_ref=dataset_ref,
        model_refs=tuple(refs),
        generator_ref=generator_ref,
        candidates_ref=local_ref(generation["candidates_ref"]),
        raw_proposals_ref=local_ref(generation["raw_proposals_ref"]),
        generation_ref=local_ref(response["metrics_ref"]),
        feasibility_ref=feasibility,
        execution_receipt_ref=execution_receipt,
        domain=proposal.domain,
        conditions=conditions,
        route=proposal.route,
        seed=proposal.seed,
        proposal_counts=counts,
    )
    return artifact_ref(
        write_json(destination / "candidate-batch.json", batch.model_dump(mode="json")), root
    )


def collect_candidate_results(entries, result, *, project_root, service, artifacts):
    """Promote only outputs already validated by the common execution collector."""
    import json
    from pathlib import Path

    from llm_materials.workflow.artifacts import ResearchArtifactType

    from .contracts import Candidate, CandidateBatch
    from .data import artifact_ref
    from .worker.protocol import write_json

    root = Path(project_root)
    promoted = []
    for entry, response in zip(entries, result.payload["responses"], strict=True):
        manifest = artifacts.read(
            entry["project_id"], ResearchArtifactType.SUBMISSION, entry["manifest_version"]
        )
        if manifest is None or manifest.content_hash != entry["manifest_hash"]:
            raise ValueError("candidate execution manifest mismatch")
        work = (
            service.execution_context(entry["project_id"]).adapter.workspace_root
            / manifest.content["tasks"][0]["work_path"]
        )
        request = json.loads((work / "inputs/request.json").read_text(encoding="utf8"))
        if request["operation"] != "propose":
            continue
        destination = root / "design/collected" / manifest.content_hash
        if request["schema_version"] == "material-design-worker-request/2.0":
            promoted.append(
                _collect_tabular_candidates(
                    entry,
                    request,
                    response,
                    root=root,
                    destination=destination,
                    artifacts=artifacts,
                )
            )
            continue
        data = _read_ref(response["metrics_ref"], destination)
        candidates = [
            Candidate.model_validate(row) for row in _read_ref(data["candidates_ref"], destination)
        ]
        task = _read_ref(request["task_ref"], root)
        from .contracts import DesignTask

        task = DesignTask.model_validate(task)
        if (
            len(candidates) != data["candidate_count"]
            or data["proxy_calls"] > data["proposal_limit"]
        ):
            raise ValueError("candidate output budget mismatch")
        for row in candidates:
            if check_candidate(row.model_dump(mode="json"), task)["feasibility"] == "failed":
                raise ValueError("candidate violates common constraints")

        def local_ref(original, destination=destination):
            ref = artifact_ref(destination / original["relative_path"], root)
            if ref.sha256 != original["sha256"] or ref.size_bytes != original["size_bytes"]:
                raise ValueError("copied candidate output differs")
            return ref

        generator_ref = None
        generator = data.get("generator_manifest")
        if generator is not None:
            # Existing collected generators remain immutable, new ones bind this receipt.
            if generator.get("status") == "collected":
                proposal = _read_ref(request["proposal_ref"], work)
                from llm_materials.knowledge.contracts import ArtifactRef

                generator_ref = ArtifactRef.model_validate(proposal["generator_ref"])
            else:
                generator = {
                    **generator,
                    "status": "collected",
                    "model_ref": local_ref(generator["model_ref"]).model_dump(mode="json"),
                }
                generator_ref = artifact_ref(
                    write_json(destination / "generator-collected.json", generator), root
                )
                content = dict(
                    schema_version="material-design-collected-generator/1.0",
                    manifest_sha256=generator_ref.sha256,
                    generator=generator,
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
                if not any(a.content == content for a in old):
                    artifacts.write_next(
                        entry["project_id"], ResearchArtifactType.MATERIAL_DESIGN, content
                    )
        feasibility = artifact_ref(
            write_json(
                destination / "feasibility.json",
                [
                    dict(
                        candidate_id=c.candidate_id,
                        **check_candidate(c.model_dump(mode="json"), task),
                    )
                    for c in candidates
                ],
            ),
            root,
        )
        from llm_materials.knowledge.contracts import ArtifactRef

        batch = CandidateBatch(
            task_ref=ArtifactRef.model_validate(request["task_ref"]),
            dataset_ref=ArtifactRef.model_validate(request["dataset_ref"]),
            model_refs=tuple(ArtifactRef.model_validate(x) for x in request["model_refs"]),
            generator_ref=generator_ref,
            candidates_ref=local_ref(data["candidates_ref"]),
            feasibility_ref=feasibility,
            domain=data["domain"],
            temperature_spec={
                "temperature_K": _read_ref(request["proposal_ref"], work)["temperature_K"]
            },
            seed=data["seed"],
            proposal_count=data["raw_proposals"],
            rejected_count=data["rejected_count"],
        )
        promoted.append(
            artifact_ref(
                write_json(destination / "candidate-batch.json", batch.model_dump(mode="json")),
                root,
            )
        )
    return promoted


def select_batch(batch_ref, selection_spec, *, project_root):
    from pathlib import Path

    from .contracts import parse_task
    from .data import artifact_ref
    from .tabular_candidates import parse_candidate, parse_candidate_batch
    from .worker.protocol import write_json

    root = Path(project_root)
    batch = parse_candidate_batch(_read_ref(batch_ref, root))
    task = parse_task(_read_ref(batch.task_ref, root))
    objective = type(task.objective).model_validate(_read_ref(selection_spec.objective_ref, root))
    if objective != task.objective:
        raise ValueError("selection objective differs from bound task")
    costs = _read_ref(selection_spec.cost_ref, root)
    rows = [
        parse_candidate(row).model_dump(mode="json")
        for row in _read_ref(batch.candidates_ref, root)
    ]
    dataset = _read_ref(batch.dataset_ref, root)
    split = _read_ref(dataset["split_ref"], root)
    protected = {
        str(group)
        for role in ("validation", "calibration", "test")
        for group in split["groups"][role]
    }
    # Match physical coordinates as well as declared group IDs, including endmembers.
    raw = _read_ref(dataset["rows_ref"], root)
    locked = [
        r
        for r in raw
        if str(r["group_id"]) in protected
        or r["origin"] == "experiment"
        or r.get("source_origin") == "experiment"
    ]
    excluded_ids = set(costs.get("pending_candidate_ids", [])) | set(
        costs.get("previous_candidate_ids", [])
    )
    safe = []
    locked_ids = []
    if _tabular(task):
        from .worker.tabular_generation import comparable_composition

        representation = _representation(task)
        components = representation["composition_spec"]["ordered_components"]
        tolerance = representation["composition_spec"]["tolerance"]
        comparable = [comparable_composition(r, representation) for r in locked]

        def matches(row):
            return any(
                all(
                    previous.get(component) is not None
                    and abs(previous[component] - row["composition"][component]) <= tolerance
                    for component in components
                )
                for previous in comparable
            )
    else:

        def matches(row):
            return any(
                all(
                    abs(r["site_fractions"][s.site_id][e] - row["site_fractions"][s.site_id][e])
                    <= 1e-10
                    for s in task.sites
                    for e in s.species
                )
                for r in locked
            )

    for row in rows:
        if matches(row) or row["candidate_id"] in excluded_ids:
            locked_ids.append(row["candidate_id"])
        else:
            safe.append(row)

    def qualified(row):
        ref = row["assessment"].get("uncertainty_ref")
        if ref is None:
            return False
        model = _read_ref(row["assessment"]["model_ref"], root)
        if model.get("calibration_ref") != ref:
            return False
        return tabular_calibration_applies(
            row,
            _read_ref(ref, root),
            task_ref=batch.task_ref.model_dump(mode="json"),
            dataset_ref=batch.dataset_ref.model_dump(mode="json"),
        )

    selected = select_candidates(
        safe,
        performance_slots=selection_spec.performance_slots,
        exploration_slots=selection_spec.exploration_slots,
        task=task,
        protected_groups=protected,
        calibration_qualified=qualified if _tabular(task) else None,
    )
    selected.update(
        schema_version=(
            "material-design-selection/2.0" if _tabular(task) else "material-design-selection/1.0"
        ),
        batch_ref=batch_ref.model_dump(mode="json"),
        objective_ref=selection_spec.objective_ref.model_dump(mode="json"),
        cost_ref=selection_spec.cost_ref.model_dump(mode="json"),
        costs=costs,
        excluded_coordinate_or_history_ids=locked_ids,
        excluded_coordinate_roles=[
            "known_experimental_observations",
            "validation",
            "calibration",
            "test",
        ],
        task_ref=batch.task_ref.model_dump(mode="json"),
    )
    path = root / "design/selections" / (canonical_sha256(selected) + ".json")
    return artifact_ref(write_json(path, selected), root)
