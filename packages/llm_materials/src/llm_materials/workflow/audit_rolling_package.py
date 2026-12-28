"""Offline rolling package audit. Never prepares, binds, approves or submits."""
import argparse
import json
import sqlite3
import time
from pathlib import Path
from types import SimpleNamespace

from llm_materials.storage.event_store import EventStore
from llm_materials.storage.layout import StorageLayout
from llm_materials.execution.ledger import ExecutionLedger
from llm_materials.execution.models import ExecutionProfile, ExecutionTask
from . import rolling_trial as r
from .prepared_package import PACKAGE_FILENAME, prepared_package_hash, _within_project, _trial_bindings
from .research_authorization import ResearchAuthorization, ResearchAuthorizationService
from .service import WorkflowService
from .states import WorkflowPhase


class SnapshotLedger(ExecutionLedger):
    def __init__(self, path):
        self.path = path.resolve(strict=True)

    def _connect(self):
        for suffix in ("-wal", "-journal"):
            r.require(not Path(str(self.path)+suffix).exists(), "snapshot requires a settled ledger")
        return sqlite3.connect(self.path.as_uri()+"?mode=ro&immutable=1", uri=True)


def inspect_tasks(project, ctx, reviewed, current, plan_hash):
    r.require(prepared_package_hash(current) == prepared_package_hash(reviewed),
              "reviewed and staged packages differ")
    rows = []
    ids, paths = set(), set()
    for src, raw in zip(reviewed["tasks"], current["tasks"], strict=True):
        task = ExecutionTask.model_validate(raw)
        ExecutionTask.model_validate(src)
        profile = ctx.adapter.profile
        work = r.task_dir(ctx, raw)
        r.require(task.run_id == project and task.execution_profile_hash == profile.config_hash
                  and task.execution_profile_id == profile.profile_id, "task identity mismatch")
        r.require(task.task_id not in ids and work not in paths, "duplicate task or directory")
        ids.add(task.task_id)
        paths.add(work)
        rows.append(dict(task_id=task.task_id, input_hash=task.input_hash,
                         matches_plan=task.approval_hash == plan_hash,
                         matches_reviewed_reference=task.approval_hash == src["approval_hash"]))
    r.require(rows, "empty package")
    return rows


def verify_parents(ledger, project, manifest, usage):
    tasks = manifest["tasks"]
    attempts = manifest["attempts"]
    ids = {row["task_id"]:row["attempt_id"] for row in attempts}
    r.require(len(tasks)==len(attempts)==len(ids)==len(set(ids.values()))
              and set(ids)==set(usage["input_hashes"])=={t["task_id"] for t in tasks},
              "parent membership mismatch")
    for row in tasks:
        name = row["task_id"]
        registered = ledger.get_task(name)
        attempt, = ledger.attempts_for_task(name)
        r.require(registered.run_id == project and registered.task_id == name
                  and registered.input_hash == row["input_hash"] == usage["input_hashes"][name]
                  and attempt.attempt_id == ids[name] and attempt.task_id == name,
                  "parent identity mismatch")


def audit(root, project, revision, plan_version, parent_version, *, for_binding=False):
    workflow = WorkflowService(EventStore(StorageLayout(root)))
    auth = ResearchAuthorizationService(workflow)
    base = auth.layout.project_dir(project)
    state = workflow.status(project)
    r.require(state.revision == revision and state.phase in (WorkflowPhase.READY, WorkflowPhase.PREPARING),
              "unexpected revision or phase")
    design, plan, start = [workflow.current_approval(project, k)
                           for k in (r.ApprovalStage.DESIGN, r.ApprovalStage.PLAN, r.ApprovalStage.START)]
    decisions = auth._all(project, r.K.RESEARCH_AUTHORIZATION_DECISION)
    last = decisions[-1].content
    parent = last["scope_hash"]
    actor = "rolling:" + parent
    r.require(design and plan and start and plan.actor == start.actor == actor
              and plan.artifact_version == start.artifact_version == plan_version
              and plan.artifact_hash == start.artifact_hash, "rolling approvals mismatch")
    scope = ResearchAuthorization.model_validate(r.artifact(
        auth, project, r.K.RESEARCH_AUTHORIZATION, last["scope_version"], parent).content)
    trial = scope.trial_window
    r.require(scope.project_id == project and trial and trial.rolling, "rolling scope required")
    r.verify_chain(decisions, trial)
    r.require(last["activated_epoch"] <= time.time() < last["deadline_epoch"], "local deadline check failed")
    policy = trial.rolling
    r.verify_binding(auth,project,policy)
    d = r.artifact(auth,project,r.K.DESIGN,design.artifact_version,design.artifact_hash)
    r.same_design(auth,project,policy,d.content)
    plan = r.artifact(auth,project,r.K.PLAN,plan_version,plan.artifact_hash)
    refs = plan.content["evidence_refs"]
    digest = plan.content["prepared_execution_package_hash"]
    r.require(policy.workflow_ref in refs and "approved-design#sha256="+d.content_hash in refs,
              "plan lineage mismatch")
    ref, = [v.split("#")[0] for v in refs if v.endswith("#sha256="+digest)]
    reviewed = json.loads(_within_project(base,ref).read_bytes())
    raw = json.loads(_within_project(base,PACKAGE_FILENAME).read_bytes())
    r.require(prepared_package_hash(reviewed)==digest, "plan package mismatch")
    config = json.loads((base/"execution-context.json").read_bytes())
    profile = ExecutionProfile.model_validate_json((base/config["profile_path"]).read_bytes())
    r.require(profile.config_hash == scope.stages[0].bindings["profile_hash"]
              and profile.remote_root == scope.remote_root, "profile changed")
    ctx = SimpleNamespace(adapter=SimpleNamespace(profile=profile,workspace_root=base/config["workspace_root"]),
                          ledger=SnapshotLedger(base/config["ledger_path"]))
    rows = inspect_tasks(project,ctx,reviewed,raw,plan.content_hash)
    _, used = r.history(auth,project,trial)
    prior = r.completed(auth,project,parent,used,ctx)
    usage, done = prior
    manifest = r.artifact(auth,project,r.K.SUBMISSION,parent_version,usage["manifest_hash"])
    _, primary, _ = r.template(auth,project,policy.primary)
    _, follow, _ = r.template(auth,project,policy.followup)
    r.require(usage["manifest_version"] == parent_version
              and _trial_bindings(raw)["recipe_hash"] == follow["bindings"]["recipe_hash"]
              and set(done["outputs"]) <= set(usage["input_hashes"]), "wrong parent or outputs")
    verify_parents(ctx.ledger,project,manifest.content,usage)
    historical = r.preview_plan(auth,project,plan,scope,ctx,prior,used)
    r.require(historical or manifest.content["bindings"]["recipe_hash"]==primary["bindings"]["recipe_hash"],
              "followup requires primary parent")
    for row, task in zip(rows,raw["tasks"],strict=True):
        receipt = json.loads((r.task_dir(ctx,task)/"cte-parent-acceptance.json").read_bytes())
        row["parent_task_id"] = receipt["parent_task_id"]
        parent_attempt, = ctx.ledger.attempts_for_task(row["parent_task_id"])
        if "parent_job_id" in receipt:
            r.require(bool(parent_attempt.scheduler_job_id)
                      and str(receipt["parent_job_id"]) == parent_attempt.scheduler_job_id,
                      "parent scheduler identity mismatch")
        r.require(not ctx.ledger.attempts_for_task(row["task_id"]), "existing attempt requires reconciliation")
    r.require(workflow.status(project).revision == revision
              and auth._all(project,r.K.RESEARCH_AUTHORIZATION_DECISION)[-1] == decisions[-1]
              and json.loads((base/PACKAGE_FILENAME).read_bytes()) == raw, "snapshot changed")
    if for_binding:
        from .hto_v1 import PROJECT
        r.require(project == PROJECT,
                  "wrong project")
        from .gk_binding import scope_of, bound_tasks
        r.require(raw==reviewed, "reviewed task references changed")
        bound_tasks([ExecutionTask.model_validate(t) for t in raw["tasks"]],plan.content_hash)
        return scope_of(base,plan,r.artifact(auth,project,r.K.RESEARCH_AUTHORIZATION,
                        last["scope_version"],parent),last,raw,ctx,workflow)
    return dict(mode="offline_audit_only", authorized_to_submit=False, clock="local_only",
                deadline_epoch=last["deadline_epoch"], parent_manifest=parent_version,
                accepted_parent_outputs=sorted(done["outputs"]), tasks=rows,
                references_match=all(row["matches_plan"] for row in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("project")
    for arg in ("revision","plan-version","parent-version"):
        parser.add_argument("--"+arg,type=int,required=True)
    print(json.dumps(audit(**vars(parser.parse_args())),ensure_ascii=False,indent=2))
