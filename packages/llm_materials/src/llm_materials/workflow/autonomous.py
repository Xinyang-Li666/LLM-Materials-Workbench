"""Explicitly delegated rolling windows. One controller, immutable child decisions."""

from __future__ import annotations

import json

from filelock import FileLock

from ..contracts.execution import ApprovalStage
from ..execution.dispatcher import execution_task_hash
from ..execution.models import ExecutionTask
from . import rolling_trial as r
from .additional_batches import AdditionalPackage, artifacts, project_limit
from .approval import content_hash as H
from .artifacts import ResearchArtifactType as K
from .states import WorkflowPhase


class DerivedPackage(AdditionalPackage):
    scope_hash: str


def events(workflow, project, kind=None):
    for row in artifacts(workflow, project, K.AUTONOMY_EVENT):
        r.require(row.content_hash == H(row.content), "changed autonomy record")
        if kind is None or row.content["kind"] == kind:
            yield row.content


def record(service, project, kind, key, data):
    # Caller holds the scope lock.
    prior = [x for x in events(service.workflow, project, kind) if x["key"] == key]
    entry = dict(kind=kind, key=key, data=data)
    if prior:
        r.require(prior == [entry], "conflicting autonomous decision")
    else:
        service.artifacts.write_next(project, K.AUTONOMY_EVENT, entry)
    return data


def log_binding(service, project, parent, plan, raw):
    from .prepared_package import prepared_package_hash

    with service._lock(project):
        digest = prepared_package_hash(raw)
        r.require(
            plan.content["prepared_execution_package_hash"] == digest,
            "plan no longer binds this package",
        )
        record(
            service,
            project,
            "binding",
            plan.content_hash,
            dict(
                actor="rolling:" + parent,
                package=digest,
                tasks=H(raw["tasks"]),
                reason="由已批准计划逐项绑定已核验的执行包",
            ),
        )


def approvals(workflow, project):
    return {e["key"]: e["data"]["decision"] for e in events(workflow, project, "reserve")}


def reservations(service, project, hashes):
    rows = []
    for entry in events(service.workflow, project, "reserve"):
        data = entry["data"]
        u = data["usage"]
        if u["scope_hash"] not in hashes:
            continue
        m = r.artifact(service, project, K.SUBMISSION, u["manifest_version"], entry["key"])
        r.require(
            u["manifest_hash"] == entry["key"]
            and m.content["request_hash"] == data["package"]
            and m.content["additional_batch"]["parent_manifest_hash"] == data["parent"]
            and {t["task_id"]: t["input_hash"] for t in m.content["tasks"]} == u["input_hashes"]
            and len(m.content["tasks"]) == len(u["input_hashes"]) == u["task_count"],
            "child reservation changed",
        )
        rows.append(u)
    return rows


def _lineage(service, project, scope_hash, ctx, usage):
    task = usage["retry_of"]
    prior = [
        e["data"]["usage"]
        for e in events(service.workflow, project, "reserve")
        if e["data"]["usage"]["scope_hash"] == scope_hash
    ]
    seen = set()
    while task:
        r.require(task not in seen, "cyclic retry")
        seen.add(task)
        failed_attempt(ctx.ledger, task)
        parents = [x["retry_of"] for x in prior if task in x["input_hashes"]]
        task = parents[0] if parents else None
    return len(seen)


def failed_attempt(ledger, task):
    (attempt,) = ledger.attempts_for_task(task)
    intent = ledger.get_submission_intent(attempt.attempt_id)
    last = ledger.events(attempt.attempt_id)[-1]
    r.require(
        attempt.retry_index == 0
        and attempt.scheduler_job_id
        and intent.phase.value == "RECEIVED"
        and intent.scheduler_job_id == attempt.scheduler_job_id
        and last.normalized_state.value == attempt.normalized_state.value == "FAILED"
        and last.retry_allowed
        and last.event_kind.value == "reconciliation"
        and last.reason in ("NODE_FAIL", "PREEMPTED", "BOOT_FAIL")
        and last.evidence_refs,
        "no reconciled scheduler infrastructure failure",
    )
    return attempt


def guard(service, project, parent, manifest, ctx):
    from .additional_batches import decisions
    from .gk_fill import check_reservation

    (u,) = [
        x
        for x in reservations(service, project, {parent})
        if x["manifest_hash"] == manifest.content_hash
    ]
    scope = service.active(project)
    r.require(
        scope and scope[0].content_hash == parent and scope[1].trial_window.rolling.autonomy,
        "stale delegation",
    )
    policy = scope[1]
    (stage,) = policy.stages
    r.require(
        manifest.content["bindings"] == stage.bindings
        and _lineage(service, project, parent, ctx, u)
        <= policy.trial_window.rolling.autonomy.max_engineering_retries,
        "changed policy or retry lineage",
    )
    states = decisions(service.workflow, project)
    for x in reservations(service, project, {parent}):
        r.require(states[x["manifest_hash"]]["state"] == "approved", "child revoked")
    for ref, t in zip(manifest.content["attempts"], manifest.content["tasks"], strict=True):
        (a,) = ctx.ledger.attempts_for_task(t["task_id"])
        task = ctx.ledger.get_task(t["task_id"])
        check_reservation(a, stage.cost_per_task.model_dump())
        binding = ctx.adapter.prepared(a.attempt_id).binding
        r.require(
            a.attempt_id == ref["attempt_id"]
            and ref["task_id"] == task.task_id
            and task.approval_hash == manifest.content["request_hash"]
            and dict(task.model_dump(mode="json"), execution_input_hash=task.input_hash) == t
            and task.run_id == project
            and binding.input_hash == task.input_hash
            and binding.profile_hash == stage.bindings["profile_hash"]
            and binding.task_hash == execution_task_hash(task)
            and binding.resources_hash == manifest.content["bindings"]["resources_hash"],
            "derived task changed",
        )


def check_pilot(options, used, n, route):
    if route is not None:
        r.require(isinstance(route, dict) and bool(route), "invalid pilot")
        r.require(
            0 < n <= options.pilot_limit
            and n + sum(x["task_count"] for x in used if x.get("route"))
            <= options.exploration_limit,
            "exploration limit",
        )
        r.require(
            all(
                isinstance(route.get(k), str) and route[k].strip()
                for k in ("hypothesis", "control", "expand_if", "stop_if")
            ),
            "missing pilot criteria",
        )


def retry_match(ctx, old, new):
    # Only identity labels may change. Never normalize seeds or numerical parameters.
    r.require(
        old["task_id"] != new["task_id"]
        and old["work_path"] != new["work_path"]
        and all(
            old[k] == v
            for k, v in new.items()
            if k not in {"task_id", "work_path", "input_hash", "approval_hash"}
        ),
        "retry contract changed",
    )
    left, right = r.task_dir(ctx, old), r.task_dir(ctx, new)
    for name in new["forward_files"]:
        a, b = (left / name).read_bytes(), (right / name).read_bytes()
        if name == "task-manifest.json":
            obj = json.loads(a)
            r.require(
                obj["task_id"] == old["task_id"]
                and dict(obj, task_id=new["task_id"]) == json.loads(b),
                "retry metadata changed",
            )
        elif name == "in.lammps":
            import re

            r.require(
                re.fullmatch(r"[A-Za-z0-9_.-]+", new["task_id"])
                and a.replace(
                    ("APPROVED_MD_COMPLETE " + old["task_id"] + '"').encode(),
                    ("APPROVED_MD_COMPLETE " + new["task_id"] + '"').encode(),
                )
                == b,
                "retry script changed",
            )
        else:
            r.require(a == b, "retry input changed")


def followup(service, project, ctx, trial, stage, tasks, used):
    _, frozen, example = r.template(service, project, trial.rolling.followup)
    _, primary, _ = r.template(service, project, trial.rolling.primary)
    r.require(
        stage.bindings["recipe_hash"] == frozen["bindings"]["recipe_hash"],
        "only accepted downstream inputs may be dynamically added",
    )
    sources, proofs = {}, {}
    for t in tasks:
        work = r.task_dir(ctx, t)
        p = json.loads((work / "cte-parent-acceptance.json").read_bytes())
        tid = p["parent_task_id"]
        (u,) = [
            x
            for x in used
            if x["manifest_hash"] == p["cte_manifest_hash"] and tid in x["input_hashes"]
        ]
        parent = r.artifact(
            service, project, K.SUBMISSION, u["manifest_version"], u["manifest_hash"]
        )
        _, done = r._completion(service, project, u["scope_hash"], u, ctx)
        digest = r.file_hash(work / "init_conf.lmp")
        r.require(
            parent.content["bindings"]["recipe_hash"] == primary["bindings"]["recipe_hash"]
            and done["outputs"].get(tid) == digest
            and tid not in proofs,
            "unverified parent",
        )
        proofs[tid] = p
        sources[json.loads((work / "task-manifest.json").read_bytes())["material_id"]] = digest
    r.check_package(
        ctx,
        tasks,
        example,
        sources,
        False,
        ({}, {}),
        project=project,
        bindings=stage.bindings,
        historical=proofs,
    )


def derive(
    service, project, parent, raw, *, reason, evidence, route=None, retry_of=None, apply=False
):
    """Owner invokes after design. No submit, remote execution or permission promotion."""
    from .additional_batches import decisions
    from .gk_fill import check_reservation
    from .prepared_package import _freeze, _trial_bindings, prepared_package_hash

    base = service.layout.project_dir(project)
    wf = service.workflow
    with (
        FileLock(base / ".execution-runtime.lock", timeout=5),
        FileLock(base / ".prepared-execution-package.lock", timeout=5),
        service._lock(project),
    ):
        scope, ctx = r.current(service, project, parent)
        trial = scope.trial_window
        opts = trial.rolling.autonomy
        (stage,) = scope.stages
        digest = prepared_package_hash(raw)
        main = wf.current_approval(project, ApprovalStage.SUBMISSION)
        r.require(
            opts
            and main
            and main.actor == "research-authorization:" + parent
            and main.artifact_hash == stage.fixed_parameters["manifest_hash"]
            and wf.status(project).phase == WorkflowPhase.EXECUTING,
            "no executing delegation",
        )
        r.require(
            isinstance(reason, str)
            and reason.strip()
            and isinstance(evidence, str)
            and evidence.strip(),
            "missing decision evidence",
        )
        _, used = r.history(service, project, trial)
        states = decisions(wf, project)
        for e in events(wf, project, "reserve"):
            d = e["data"]
            if d["package"] == digest:
                r.require(
                    d["usage"]["scope_hash"] == parent
                    and states[e["key"]]["state"] == "approved"
                    and retry_of == d["usage"]["retry_of"]
                    and route == d["usage"]["route"]
                    and reason == d["reason"]
                    and evidence == d["evidence"],
                    "conflicting replay",
                )
                return d
        current = [x for x in used if x["scope_hash"] == parent]
        r.require(
            any(u["manifest_hash"] == main.artifact_hash for u in current)
            and all(
                states[x["manifest_hash"]]["state"] == "approved"
                for x in current
                if x.get("derived")
            ),
            "missing reservation or revoked package",
        )
        r.require(
            not any(
                x["state"] != "approved"
                for k, x in states.items()
                if any(y["manifest_hash"] == k for y in current)
            ),
            "prior child revoked",
        )
        limit = project_limit(wf, project)
        n = len(raw["tasks"])
        r.require(
            limit and all(stage.bindings[k] == v for k, v in _trial_bindings(raw).items()),
            "missing project limit or changed resources",
        )
        r.check_window(service, project, trial, raw["execution_strategy"], stage.model_dump(), n)
        tasks = []
        for item in raw["tasks"]:
            t = ExecutionTask.model_validate(item)
            r.require(
                not t.dependencies
                and t.run_id == project
                and t.execution_profile_hash == stage.bindings["profile_hash"]
                and t.approval_hash in ("0" * 64, digest),
                "unexpected task",
            )
            tasks.append(dict(t.model_dump(mode="json"), approval_hash=digest))
        original = r.artifact(
            service, project, K.SUBMISSION, main.artifact_version, main.artifact_hash
        )
        sample = original.content["tasks"][0]
        r.require(
            all(
                all(
                    t[k] == sample[k]
                    for k in (
                        "command",
                        "forward_files",
                        "backward_files",
                        "expected_outputs",
                        "execution_profile_id",
                        "execution_profile_hash",
                    )
                )
                for t in tasks
            ),
            "changed task command or transfer contract",
        )
        inputs = {t["task_id"]: t["input_hash"] for t in tasks}
        r.require(
            len(inputs) == len(set(inputs.values())) == n
            and not any(set(inputs) & set(u["input_hashes"]) for u in used),
            "duplicate task",
        )
        check_pilot(opts, used, n, route)
        if retry_of is not None:
            r.require(isinstance(retry_of, str) and retry_of.strip(), "invalid retry reference")
        u = dict(
            scope_hash=parent,
            fill=True,
            derived=True,
            manifest_hash=digest,
            stage_id=stage.stage_id,
            input_hashes=inputs,
            task_count=n,
            recipe=stage.bindings["recipe_hash"],
            retry_of=retry_of,
            route=route,
            cost={k: n * v for k, v in stage.cost_per_task.model_dump().items()},
        )
        if retry_of is not None:
            r.require(
                n == 1
                and not route
                and any(retry_of in x["input_hashes"] for x in current)
                and not any(x.get("retry_of") == retry_of for x in current)
                and _lineage(service, project, parent, ctx, u) <= opts.max_engineering_retries,
                "retry not authorized",
            )
            retry_match(ctx, ctx.ledger.get_task(retry_of).model_dump(mode="json"), tasks[0])
        else:
            r.require(
                not any(set(inputs.values()) & set(x["input_hashes"].values()) for x in used),
                "input already charged",
            )
            if digest not in opts.packages:
                r.require(opts.accepted_followups, "package not delegated")
                r.require(
                    all(
                        "cte-parent-acceptance.json" in t["forward_files"]
                        and "init_conf.lmp" in t["forward_files"]
                        for t in tasks
                    ),
                    "verified parent inputs required",
                )
                followup(service, project, ctx, trial, stage, tasks, used)
            for t in tasks:
                work = r.task_dir(ctx, t)
                if "cte-parent-acceptance.json" in t["forward_files"]:
                    key = r.file_hash(work / "init_conf.lmp")
                    for m in artifacts(wf, project, K.SUBMISSION):
                        if m.content.get("request_hash") == digest:
                            continue
                        for old in m.content.get("tasks", []):
                            if "cte-parent-acceptance.json" in old.get("forward_files", []):
                                r.require(
                                    r.file_hash(r.task_dir(ctx, old) / "init_conf.lmp") != key,
                                    "duplicate historical input",
                                )
        r.quota(service, project, trial, used, [u])
        bound = service.active(project)[0]
        r.require(bound.content_hash == parent, "stale parent")
        service.check_trial(project, bound, scope, ctx.adapter, reserve=n)
        summary = dict(
            package=digest, parent=main.artifact_hash, reason=reason, evidence=evidence, usage=u
        )
        if not apply:
            return dict(
                preview=summary,
                occupied=ctx.ledger.occupied_slots(project),
                limit=min(limit, trial.slot_limit),
                reserved=sum(x["task_count"] for x in used),
            )
        addition = DerivedPackage(
            package=dict(raw, tasks=tasks),
            package_hash=digest,
            scope_hash=parent,
            parent_manifest_hash=main.artifact_hash,
            project_max_unfinished=limit,
        )
        result = _freeze(
            wf, service.artifacts, service.layout, project, scopes=service, addition=addition
        )
        r.require(result and result.get("manifest_hash"), "preparation incomplete")
        m = r.artifact(
            service, project, K.SUBMISSION, result["manifest_version"], result["manifest_hash"]
        )
        r.require(
            m.content["bindings"] == stage.bindings
            and m.content["request_hash"] == digest
            and m.content["tasks"]
            == [dict(t, execution_input_hash=t["input_hash"]) for t in tasks],
            "frozen package changed",
        )
        for ref in m.content["attempts"]:
            (a,) = ctx.ledger.attempts_for_task(ref["task_id"])
            check_reservation(a, stage.cost_per_task.model_dump())
            r.require(
                a.attempt_id == ref["attempt_id"]
                and a.normalized_state.value == "UNSUBMITTED"
                and not a.scheduler_job_id
                and not any(i.attempt_id == a.attempt_id for i in ctx.ledger.submission_intents()),
                "reconcile attempt first",
            )
        service.check_trial(project, bound, scope, ctx.adapter, reserve=n)
        u.update(manifest_hash=m.content_hash, manifest_version=m.version)
        summary["decision"] = dict(
            actor="rolling:" + parent,
            state="approved",
            manifest_hash=m.content_hash,
            manifest_version=m.version,
        )
        return record(service, project, "reserve", m.content_hash, summary)


def replacements(service, project, parent, ctx):
    result = {}
    from .additional_batches import decisions

    states = decisions(service.workflow, project)
    for u in reservations(service, project, {parent}):
        old = u.get("retry_of")
        if old:
            r.require(
                old not in result and states[u["manifest_hash"]]["state"] == "approved",
                "duplicate or revoked retry",
            )
            _lineage(service, project, parent, ctx, u)
            (new,) = u["input_hashes"]
            result[old] = new
    return result


def effective_tasks(service, project, parent, usage, ctx):
    ids = set(usage["input_hashes"])
    if not any(
        e["data"]["usage"].get("retry_of") and e["data"]["usage"]["scope_hash"] == parent
        for e in events(service.workflow, project, "reserve")
    ):
        return ids
    return ids - replacements(service, project, parent, ctx).keys()


def check_runtime(service, project, parent, ctx):
    from .additional_batches import decisions

    states = decisions(service.workflow, project)
    replaced = replacements(service, project, parent, ctx)
    for u in service.completion_usages(project, parent):
        if u.get("derived"):
            r.require(states[u["manifest_hash"]]["state"] == "approved", "revoked child")
        for tid in u["input_hashes"]:
            (a,) = ctx.ledger.attempts_for_task(tid)
            state = a.normalized_state.value
            r.require(
                state not in ("SUBMISSION_UNCERTAIN", "NEEDS_ATTENTION", "TERMINATED")
                and (state != "FAILED" or tid in replaced),
                "prior attempt needs reconciliation",
            )
            if state == "UNSUBMITTED":
                r.require(
                    not a.scheduler_job_id
                    and not any(
                        x.attempt_id == a.attempt_id for x in ctx.ledger.submission_intents()
                    ),
                    "submission already in progress",
                )
