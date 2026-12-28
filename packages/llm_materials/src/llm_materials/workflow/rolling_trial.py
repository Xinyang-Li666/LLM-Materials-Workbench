"""Optional, scope-bound delegation for successive reviewed execution packages."""

from __future__ import annotations

import hashlib
import json
import re

from pydantic import Field

from llm_materials.contracts.common import Sha256Hex, StrictContract
from llm_materials.contracts.execution import ApprovalStage
from llm_materials.execution.dispatcher import execution_input_hash

from .approval import ApprovalError, content_hash
from .artifacts import ResearchArtifactType as K


class Template(StrictContract):
    scope_version: int = Field(strict=True, ge=1)
    scope_hash: Sha256Hex
    manifest_version: int = Field(strict=True, ge=1)
    manifest_hash: Sha256Hex


class AutonomousOptions(StrictContract):
    """Only present on new, explicitly reviewed root windows."""
    pinned_hto: bool = Field(default=False, strict=True)
    bind_reviewed_tasks: bool = Field(default=False, strict=True)
    packages: tuple[Sha256Hex, ...] = ()
    accepted_followups: bool = Field(default=False, strict=True)
    max_engineering_retries: int = Field(default=0, strict=True, ge=0, le=3)
    pilot_limit: int = Field(default=1, strict=True, ge=1)
    exploration_limit: int = Field(default=0, strict=True, ge=0)
    report_path: str | None = None


class RollingPolicy(StrictContract):
    autonomy: AutonomousOptions | None = Field(default=None, exclude_if=lambda v: v is None)
    not_before_epoch: int = Field(strict=True, ge=1)
    rounds: int = Field(strict=True, ge=1)
    compositions: int = Field(strict=True, ge=1)
    primary: Template
    followup: Template
    workflow_ref: str = Field(min_length=1)
    reference_hash: Sha256Hex


def require(ok, message):
    if not ok:
        raise ApprovalError("rolling trial: " + message)


def artifact(service, project, kind, version, digest):
    row = service.artifacts.read(project, kind, version)
    require(row and row.content_hash == digest == content_hash(row.content), "artifact changed")
    return row


def template(service, project, ref):
    scope = artifact(
        service, project, K.RESEARCH_AUTHORIZATION, ref.scope_version, ref.scope_hash
    ).content
    manifest = artifact(
        service, project, K.SUBMISSION, ref.manifest_version, ref.manifest_hash
    ).content
    (rule,) = scope["stages"]
    require(
        rule["fixed_parameters"]["manifest_hash"] == ref.manifest_hash
        and rule["bindings"] == manifest["bindings"],
        "template mismatch",
    )
    return scope, rule, manifest


def same_design(service, project, policy, design):
    original, _, _ = template(service, project, policy.primary)
    base = artifact(
        service, project, K.DESIGN, original["design_version"], original["design_hash"]
    ).content
    require(
        all(design.get(k) == v for k, v in base.items() if k not in ("system", "evidence_refs")),
        "design boundaries changed",
    )
    require(design.get("system") and design.get("evidence_refs"), "missing design evidence")


def verify_chain(decisions, trial):
    """Require contiguous decisions beginning at one explicit user approval."""
    start = next(
        (i for i, r in enumerate(decisions) if r.content.get("trial_id") == trial.trial_id), None
    )
    require(start is not None, "no root decision")
    root = decisions[start].content
    previous = None
    seen = set()
    for row in decisions[start:]:
        d = row.content
        require(
            d.get("status") == "approved"
            and d.get("trial_id") == trial.trial_id
            and d.get("trial_policy_hash") == content_hash(trial.model_dump(mode="json"))
            and d.get("activated_epoch") == root["activated_epoch"]
            and d.get("deadline_epoch") == root["activated_epoch"] + trial.duration_seconds
            and d.get("parent_scope_hash") == previous
            and d["actor"] == ("user" if previous is None else "rolling:" + previous)
            and d["scope_hash"] not in seen,
            "broken delegation chain",
        )
        previous = d["scope_hash"]
        seen.add(previous)


def history(service, project, trial):
    records = service._all(project, K.RESEARCH_AUTHORIZATION_DECISION)
    members = [d.content for d in records if d.content.get("trial_id") == trial.trial_id]
    hashes = {d["scope_hash"] for d in members}
    used = [
        u.content
        for u in service._all(project, K.RESEARCH_AUTHORIZATION_USAGE)
        if u.content["scope_hash"] in hashes
    ]
    from .gk_fill import usages
    for parent in sorted(hashes):
        used.extend(usages(service,project,parent))
    if getattr(trial.rolling, "autonomy", None):
        from .autonomous import reservations
        used.extend(reservations(service, project, hashes))
    return members, used


def quota(service, project, trial, used, extra=()):
    from fractions import Fraction

    # All templates have identical reservation per task. Count a reservation even
    # if execution never starts. No additive child approvals in this mode.
    policy = trial.rolling
    _, primary, _ = template(service, project, policy.primary)
    _, followup, _ = template(service, project, policy.followup)
    cost = primary["cost_per_task"]
    require(cost == followup["cost_per_task"], "inconsistent task cost")
    count = rounds = compositions = 0
    seen = set()
    # Accumulate exact multiples of each frozen unit cost, not the rounded
    # batch products. The stored products still have to match exactly.
    unit_cost = {k: Fraction(v) for k, v in cost.items()}
    totals = dict.fromkeys(cost, Fraction(0))
    for item in [*used, *extra]:
        require(item["manifest_hash"] not in seen, "duplicate reservation")
        seen.add(item["manifest_hash"])
        n = item["task_count"]
        require(type(n) is int and n > 0, "invalid task count")
        count += n
        for k, v in cost.items():
            require(item["cost"][k] == n * v, "cost mismatch")
            totals[k] += n * unit_cost[k]
            require(totals[k] <= trial.task_limit * unit_cost[k], "cumulative budget exceeded")
        kind = item.get("recipe")
        if kind is None:
            manifest = artifact(
                service, project, K.SUBMISSION, item["manifest_version"], item["manifest_hash"]
            ).content
            kind = manifest["bindings"]["recipe_hash"]
            require(len(manifest["tasks"]) == n, "task count mismatch")
        if kind == primary["bindings"]["recipe_hash"]:
            rounds += int(not item.get("derived"))
            compositions += 0 if item.get("retry_of") else n
        else:
            require(kind == followup["bindings"]["recipe_hash"], "unknown recipe")
    require(
        count <= trial.task_limit
        and rounds <= policy.rounds
        and compositions <= policy.compositions,
        "cumulative quota exceeded",
    )
    return rounds, compositions


def verify_binding(service, project, policy):
    from types import SimpleNamespace

    from .prepared_package import _review_binding, _within_project

    root = service.layout.project_dir(project)
    binding_file = policy.workflow_ref.split("#")[0]
    row = json.loads(_within_project(root, binding_file).read_bytes())["bindings"][-1]
    _, ref = _review_binding(
        root, project, SimpleNamespace(**row["scope"], binding_revision=row["revision"])
    )
    require(ref == policy.workflow_ref, "workflow reassigned")


def check_window(service, project, trial, strategy, frozen, n):
    from .additional_batches import project_limit
    # The template's actual task count is not a concurrency policy.
    window = strategy.get("max_unfinished")
    require(type(n) is int and 0 < n <= trial.task_limit
            and type(window) is int and 0 < window <= trial.slot_limit
            and strategy.get("mode") == "sliding_window"
            and strategy == dict(frozen["execution_strategy"], max_unfinished=window),
            "invalid rolling batch or strategy")
    limit = project_limit(service.workflow, project)
    if window != frozen["execution_strategy"]["max_unfinished"]:
        require(window <= (limit if limit is not None else frozen["execution_strategy"]["max_unfinished"]),
                "window exceeds project decision")


def preview_plan(service, project, plan, scope, ctx, prior, used):
    from .prepared_package import _trial_bindings, _within_project, prepared_package_hash

    trial = scope.trial_window
    policy = trial.rolling
    digest = plan.content["prepared_execution_package_hash"]
    refs = [
        r.split("#")[0] for r in plan.content["evidence_refs"] if r.endswith("#sha256=" + digest)
    ]
    require(len(refs) == 1, "ambiguous execution package")
    raw = json.loads(_within_project(service.layout.project_dir(project), refs[0]).read_bytes())
    require(prepared_package_hash(raw) == digest, "package changed")
    bindings = _trial_bindings(raw)
    _, first, _ = template(service, project, policy.primary)
    primary = bindings["recipe_hash"] == first["bindings"]["recipe_hash"]
    _, frozen, sample = template(service, project, policy.primary if primary else policy.followup)
    tasks = raw["tasks"]
    n = len(tasks)
    check_window(service, project, trial, raw["execution_strategy"], frozen, n)
    require(
        all(v == frozen["bindings"][k] for k, v in bindings.items()),
        "package resources or method changed",
    )
    sources = {}
    for t in tasks:
        work = task_dir(ctx, t)
        meta = json.loads((work / "task-manifest.json").read_bytes())
        sources[meta["material_id"]] = (
            meta["source_native_export_sha256"] if primary else file_hash(work / "init_conf.lmp")
        )
    historical = None
    if not primary:
        from .historical_gk import parents
        historical = parents(service,project,trial,ctx,tasks,prior,used)
    check_package(ctx, tasks, sample, sources, primary, prior, project=project,
                  bindings=frozen["bindings"], historical=historical)
    quota(
        service,
        project,
        trial,
        used,
        [
            dict(
                manifest_hash=digest,
                task_count=n,
                cost={k: n * v for k, v in frozen["cost_per_task"].items()},
                recipe=bindings["recipe_hash"],
            )
        ],
    )
    return historical


def current(service, project, parent):
    from .research_authorization import ResearchAuthorization

    decisions = service._all(project, K.RESEARCH_AUTHORIZATION_DECISION)
    require(decisions, "no decision")
    last = decisions[-1].content
    require(last["status"] == "approved" and last["scope_hash"] == parent, "stale parent")
    row = artifact(service, project, K.RESEARCH_AUTHORIZATION, last["scope_version"], parent)
    scope = ResearchAuthorization.model_validate(row.content)
    require(scope.trial_window and scope.trial_window.rolling, "no rolling authority")
    ctx = service.execution_context(project)
    require(
        ctx.adapter.profile.remote_root == scope.remote_root
        and ctx.adapter.profile.config_hash == scope.stages[0].bindings["profile_hash"],
        "execution context changed",
    )
    service.check_trial(project, row, scope, ctx.adapter)
    return scope, ctx


def completed(service, project, parent, used, ctx):
    prior = [u for u in used if u["scope_hash"] == parent and not u.get("fill")]
    for child in used:
        if child.get("fill") and child["scope_hash"]==parent:
            _completion(service,project,parent,child,ctx)
    require(len(prior) == 1, "previous package has no unique reservation")
    return _completion(service,project,parent,prior[0],ctx)


def _completion(service,project,parent,usage,ctx):
    ids=set(usage["input_hashes"])
    if any(x.get("retry_of") for x in getattr(service,"completion_usages",lambda *_: [])(project,parent)):
        from .autonomous import effective_tasks
        ids=effective_tasks(service,project,parent,usage,ctx)
        if not ids:
            return usage,dict(outputs={})
    matches = [
        c.content
        for c in service._all(project, K.STAGE_COMPLETION)
        if c.content["manifest_hash"] == usage["manifest_hash"]
    ]
    require(len(matches) == 1, "previous package lacks acceptance")
    done = matches[0]
    if usage.get("fill"):
        require(set(done["outputs"])==ids, "incomplete GK child")
    receipt = service._check(project, done["check_id"])
    deps = receipt.dependency_hashes
    parent_scope = next(
        a.content
        for a in service._all(project, K.RESEARCH_AUTHORIZATION)
        if a.content_hash == parent
    )
    (rule,) = parent_scope["stages"]
    require(
        receipt.check_name == rule["completion_checker"]
        and receipt.checker_version == rule["completion_checker_version"],
        "wrong checker",
    )
    require(
        deps["scope"] == parent
        and deps["manifest"] == usage["manifest_hash"]
        and deps["outputs"] == content_hash(done["outputs"]),
        "acceptance changed",
    )
    if ids != set(usage["input_hashes"]):
        require(set(done["outputs"])<=ids,"outputs outside successful tasks")
    for task_id in ids:
        attempts = ctx.ledger.attempts_for_task(task_id)
        require(
            len(attempts) == 1 and attempts[0].normalized_state.value == "FINISHED",
            "previous execution not successful",
        )
    return usage, done


def task_dir(ctx, task):
    root = ctx.adapter.workspace_root.resolve()
    work = (root / task["work_path"]).resolve()
    require(
        work.is_relative_to(root)
        and work != root
        and all((work / f).resolve().parent == work for f in task["forward_files"])
        and execution_input_hash(work, task["forward_files"]) == task["input_hash"],
        "task files changed",
    )
    return work


def script(work, task):
    text = (work / "in.lammps").read_text(encoding="utf-8")
    require(re.fullmatch(r"[A-Za-z0-9_.-]+", task["task_id"]), "unsafe task id")
    return re.sub(
        r"(?m)^variable seed equal [1-9][0-9]{0,8}$", "variable seed equal SEED", text
    ).replace("APPROVED_MD_COMPLETE " + task["task_id"] + '"', 'APPROVED_MD_COMPLETE TASK_ID"')


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_package(ctx, tasks, example, sources, primary, previous=None, *, project=None, bindings=None, historical=None):
    from . import hto_v1 as hto

    fast = any(t.get("command") == hto.COMMAND for t in tasks)
    if fast:
        require(project == hto.PROJECT and bindings and bindings["recipe_hash"] in hto.RECIPES
                and all(bindings.get(k)==v for k,v in hto.BINDINGS.items())
                and ctx.adapter.profile.config_hash == hto.PROFILE, "invalid HTO binding")
    reference = example["tasks"][0]
    base = task_dir(ctx, reference)
    original = json.loads((base / "task-manifest.json").read_bytes())

    if fast:
        if reference["command"] == hto.COMMAND:
            require("hto-v1.sh" in reference["forward_files"] and (base/"hto-v1.sh").read_bytes()==hto.SCRIPT,
                    "invalid accelerated template")
        else:
            reference = hto.variant(reference)
        require(file_hash(base / "potential.mod")==hto.ORIG_MOD
                and file_hash(base / "site-specific-disabled.pb")==hto.BINDINGS["potential_hash"], "HTO original changed")

    def constants(meta):
        return {
            k: v
            for k, v in meta["scientific_contract"].items()
            if k not in {"counts", "counts_by_sublattice", "A_vacancies", "B_vacancies"}
        }

    matched = {}
    parents = set()
    for task in tasks:
        require(
            all(
                task[k] == v
                for k, v in reference.items()
                if k
                not in {
                    "task_id",
                    "work_path",
                    "approval_hash",
                    "input_hash",
                    "execution_input_hash",
                }
            ),
            "task command, profile or file list changed",
        )
        work = task_dir(ctx, task)
        if fast:
            require((work / "hto-v1.sh").read_bytes() == hto.SCRIPT
                    and work != base, "HTO launcher changed")
        require(script(work, task) == script(base, reference), "simulation script changed")
        for name in ("potential.mod", "site-specific-disabled.pb", "llm-mc-lammps.sh", "reference.lmp"):
            require(file_hash(work / name) == file_hash(base / name), "fixed input changed")
        meta = json.loads((work / "task-manifest.json").read_bytes())
        require(
            meta["task_id"] == task["task_id"] and constants(meta) == constants(original),
            "task scientific contract changed",
        )
        if primary:
            digest = meta["source_native_export_sha256"]
        else:
            usage, done = previous
            parent = json.loads((work / "cte-parent-acceptance.json").read_bytes())
            name = parent["parent_task_id"]
            digest = file_hash(work / "init_conf.lmp")
            require(
                parent["accepted"] is True
                and name not in parents
                and ((historical is not None and historical.get(name)==parent)
                     or (historical is None and parent["cte_manifest_hash"] == usage["manifest_hash"]
                         and name in usage["input_hashes"] and done["outputs"].get(name) == digest))
                and parent["parent_data_sha256"] == digest,
                "unaccepted or repeated parent",
            )
            parents.add(name)
        counts = meta["scientific_contract"]["counts"]
        charges = dict(
            Ca=2, Sr=2, Ba=2, Ti=4, Zr=4, Hf=4, Sc=3, Y=3, La=3, Yb=3, Lu=3, In=3, Ta=5, O=-2
        )
        require(
            counts["O"] == 3000
            and counts.get("La", 0) <= 100
            and all(k in charges and type(v) is int and v >= 0 for k, v in counts.items())
            and sum(charges[k] * v for k, v in counts.items()) == 0,
            "composition outside scope",
        )
        matched[meta["material_id"]] = digest
    require(
        matched == sources and len(set(matched.values())) == len(tasks), "source lineage mismatch"
    )


def validate(service, scope, ctx, previous=None):
    project = scope.project_id
    trial = scope.trial_window
    policy = trial.rolling
    verify_binding(service, project, policy)
    (rule,) = scope.stages
    base, first, _ = template(service, project, policy.primary)
    primary = rule.bindings["recipe_hash"] == first["bindings"]["recipe_hash"]
    original, frozen, example = template(
        service, project, policy.primary if primary else policy.followup
    )
    require(
        scope.remote_root == original["remote_root"] == ctx.adapter.profile.remote_root
        and ctx.adapter.profile.config_hash == rule.bindings["profile_hash"],
        "changed remote profile",
    )
    design = artifact(service, project, K.DESIGN, scope.design_version, scope.design_hash)
    same_design(service, project, policy, design.content)
    plan = artifact(service, project, K.PLAN, scope.plan_version, scope.plan_hash)
    require(policy.workflow_ref in plan.content["evidence_refs"], "workflow binding changed")
    manifest = service._all(project, K.SUBMISSION)[-1]
    mc = manifest.content
    params = rule.fixed_parameters
    require(
        manifest.content_hash == params["manifest_hash"]
        and mc["request_hash"]
        == params["package_hash"]
        == plan.content["prepared_execution_package_hash"]
        and mc["bindings"]
        == rule.bindings
        == dict(frozen["bindings"], design_hash=scope.design_hash, plan_hash=scope.plan_hash)
        and mc["execution_strategy"] == rule.execution_strategy.model_dump(mode="json")
        and "additional_batch" not in mc
        and mc["stage"] == rule.stage_id,
        "manifest binding changed",
    )
    n = len(mc["tasks"])
    check_window(service, project, trial, mc["execution_strategy"], frozen, n)
    require(
        n == rule.max_tasks == scope.max_tasks
        and set(params) == set(frozen["fixed_parameters"])
        and params["input_set"]
        == content_hash({t["task_id"]: t["input_hash"] for t in mc["tasks"]}),
        "batch size or input set mismatch",
    )
    require(
        rule.model_dump(mode="json")
        == dict(
            frozen,
            bindings=rule.bindings,
            max_tasks=n,
            execution_strategy=mc["execution_strategy"],
            fixed_parameters=params,
            source_hashes=rule.source_hashes,
        )
        and rule.cost_per_task.model_dump() == first["cost_per_task"]
        and all(v == n * first["cost_per_task"][k] for k, v in scope.budget.model_dump().items()),
        "changed rule or cost",
    )
    require(
        file_hash(task_dir(ctx, example["tasks"][0]) / "reference.lmp") == policy.reference_hash,
        "changed reference",
    )
    historical = None
    if previous and not primary:
        from .historical_gk import parents
        historical = parents(service,project,trial,ctx,mc["tasks"],previous,None,current=manifest.content_hash)
        if historical:
            from .gk_binding import verify
            from .prepared_package import _within_project
            digest = mc["request_hash"]
            ref, = [v.split("#")[0] for v in plan.content["evidence_refs"] if v.endswith("#sha256="+digest)]
            raw = json.loads(_within_project(service.layout.project_dir(project),ref).read_bytes())
            verify(service,project,plan,raw,ctx)
            require([dict(t,approval_hash=plan.content_hash,execution_input_hash=t["input_hash"])
                     for t in raw["tasks"]]==mc["tasks"],"historical task set changed")
    if not previous:
        require(
            scope.model_dump(mode="json") == dict(base, trial_window=trial.model_dump(mode="json")),
            "initial package differs from reviewed scope",
        )
    elif not primary and not historical:
        require(
            previous[0]["manifest_hash"]
            and artifact(
                service,
                project,
                K.SUBMISSION,
                previous[0]["manifest_version"],
                previous[0]["manifest_hash"],
            ).content["bindings"]["recipe_hash"]
            == first["bindings"]["recipe_hash"],
            "followup requires primary parent",
        )
    check_package(ctx, mc["tasks"], example, rule.source_hashes, primary, previous, project=project, bindings=rule.bindings,historical=historical)
    _, used = history(service, project, trial)
    quota(
        service,
        project,
        trial,
        used,
        [
            dict(
                manifest_hash=manifest.content_hash,
                task_count=n,
                cost=scope.budget.model_dump(),
                recipe=rule.bindings["recipe_hash"],
            )
        ],
    )


def decision(service, scope, parent, actor, *, record=None, confirmation=None):
    from .research_authorization import execution_epoch

    project = scope.project_id
    trial = scope.trial_window
    records, used = history(service, project, trial)
    if not records:
        _, second, example = template(service, project, trial.rolling.followup)
        require(
            second["bindings"]["recipe_hash"] != scope.stages[0].bindings["recipe_hash"],
            "identical recipes",
        )
        require(not parent and actor == "user", "explicit root approval required")
        ctx = service.execution_context(project)
        task_dir(ctx, example["tasks"][0])
        validate(service, scope, ctx)
        opts = trial.rolling.autonomy
        if opts and opts.pinned_hto:
            from . import hto_v1 as hto
            require(project==hto.PROJECT and trial.trial_id!=hto.WINDOW, "wrong accelerated window")
            for ref in (trial.rolling.primary,trial.rolling.followup):
                _, _, sample=template(service,project,ref)
                require(all(sample["bindings"].get(k)==v for k,v in hto.BINDINGS.items()) and
                        sample["bindings"]["recipe_hash"] in hto.RECIPES and
                        all(t["command"]==hto.COMMAND and "hto-v1.sh" in t["forward_files"] and
                            (task_dir(ctx,t)/"hto-v1.sh").read_bytes()==hto.SCRIPT for t in sample["tasks"]),
                        "both reviewed HTO templates required")
        require(execution_epoch(ctx.adapter) >= trial.rolling.not_before_epoch, "too early")
        return actor
    require(parent and parent == records[-1]["scope_hash"], "explicit current parent required")
    old, ctx = current(service, project, parent)
    require(old.trial_window == trial, "changed window")
    prior = completed(service, project, parent, used, ctx)
    validate(service, scope, ctx, prior)
    service.check_trial(
        project,
        artifact(service, project, K.RESEARCH_AUTHORIZATION, records[-1]["scope_version"], parent),
        old,
        ctx.adapter,
        reserve=scope.max_tasks,
    )
    from . import hto_v1 as hto

    fast = service._all(project, K.SUBMISSION)[-1].content["tasks"][0].get("command") == hto.COMMAND
    if project == hto.PROJECT and trial.trial_id == hto.WINDOW:
        require(fast, "new PVK child requires HTO approval, no legacy fallback")
    if trial.rolling.autonomy and trial.rolling.autonomy.pinned_hto:
        require(fast and project==hto.PROJECT and confirmation is None, "changed pinned HTO route")
        return "rolling:"+parent
    if fast:
        require(trial.trial_id == hto.WINDOW, "HTO outside reviewed window")
    hto.check_switch(records, fast, project, parent, actor, record, confirmation)
    return "rolling:" + parent


def delegate(service, project, parent, items):
    from .approval_bundle import ApprovalBundleItem
    from .prepared_package import _original_requests, check_model_sources
    from .research_authorization import ResearchAuthorizationService

    auth = ResearchAuthorizationService(service)
    with auth._lock(project):
        scope, ctx = current(auth, project, parent)
        trial = scope.trial_window
        _, used = history(auth, project, trial)
        prior = completed(auth, project, parent, used, ctx)
        rounds, count = quota(auth, project, trial, used)
        gates = [ApprovalBundleItem.model_validate(i) for i in items]
        stages = [g.stage for g in gates]
        require(
            stages in ([ApprovalStage.DESIGN], [ApprovalStage.PLAN, ApprovalStage.START]),
            "only design or plan/start gates",
        )
        gate = gates[0]
        require(
            all(
                g.artifact_hash == gate.artifact_hash
                and g.artifact_version == gate.artifact_version
                for g in gates
            ),
            "mixed gates",
        )
        row = artifact(
            auth, project, K(gate.stage.value), gate.artifact_version, gate.artifact_hash
        )
        policy = trial.rolling
        if gate.stage == ApprovalStage.DESIGN:
            same_design(auth, project, policy, row.content)
        else:
            design = service.current_approval(project, ApprovalStage.DESIGN)
            same_design(
                auth,
                project,
                policy,
                artifact(
                    auth, project, K.DESIGN, design.artifact_version, design.artifact_hash
                ).content,
            )
            refs = row.content["evidence_refs"]
            require(
                policy.workflow_ref in refs
                and "approved-design#sha256=" + design.artifact_hash in refs,
                "plan lineage",
            )
            if row.content.get("structure_operations"):
                root = auth.layout.project_dir(project)
                operations = _original_requests(root, row)
                check_model_sources(root, row)
                require(
                    rounds < policy.rounds
                    and count + len(operations) <= policy.compositions
                    and len([x for x in refs if x.startswith("model-source:")]) >= 1
                    and all(
                        x.endswith("#sha256=" + policy.reference_hash)
                        for x in refs
                        if x.startswith("model-source:")
                    ),
                    "modeling limit",
                )
                for op in operations.values():
                    require(
                        op["max_total_structures"] <= 32 and len(op["steps"]) <= 34,
                        "oversize modeling operation",
                    )
                    for step in op["steps"]:
                        require(
                            step["kind"] in ("import", "generate", "check")
                            and not step["material_ids"]
                            and all(
                                "model-source:" + x + "#sha256=" + policy.reference_hash in refs
                                for x in step["source_refs"]
                            ),
                            "unapproved model source",
                        )
                        request = step.get("request")
                        if request:
                            require(
                                request["generator"] in ("solid_solution", "vacancy")
                                and request["formats"] == ["lammps-data"]
                                and content_hash(request["lammps_type_map"])
                                == scope.stages[0].bindings["mapping_hash"]
                                and "O" not in request["parameters"].get("target_elements", [])
                                and request["parameters"].get("target_element") != "O"
                                and "O" not in request["parameters"].get("substituents", {})
                                and request["max_atoms"] <= 5000
                                and request["max_structures"] == 1
                                and all(i.startswith("@step:") for i in request["input_refs"]),
                                "modeling outside delegation",
                            )
            else:
                require(row.content.get("prepared_execution_package_hash"), "missing package")
                preview_plan(auth, project, row, scope, ctx, prior, used)
        result=service.approve_bundle(project, gates, "rolling:" + parent)
        if policy.autonomy:
            from .autonomous import record
            record(auth,project,"delegation",content_hash([parent,stages,gate.artifact_hash]),dict(
                parent=parent,stages=[s.value for s in stages],artifact=gate.artifact_hash,
                evidence=row.content.get("evidence_refs",[]),actor="rolling:"+parent,
                reason="在原窗口内沿用已核验方法与研究范围，后续提交仍须逐项核验"))
        return result


def guard_local(workflow, project):
    from .research_authorization import ResearchAuthorizationService

    approval = workflow.current_approval(project, ApprovalStage.START)
    if approval and approval.actor.startswith("rolling:"):
        return current(ResearchAuthorizationService(workflow), project, approval.actor.split(":")[1])
