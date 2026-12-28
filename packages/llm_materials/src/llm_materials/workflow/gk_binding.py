"""Exact owner-approved rolling GK task binding. No scheduler or submission action."""
import argparse
import json
import os
from datetime import datetime, UTC
from pathlib import Path
from filelock import FileLock
from . import rolling_trial as r, hto_v1 as h
from .audit_rolling_package import audit
from .approval import content_hash
from .prepared_package import PACKAGE_FILENAME, prepared_package_hash, _within_project
from ..storage.layout import StorageLayout


def prompt(scope):
    if scope.get("kind") == "pvk-fill-v1":
        from .gk_fill import prompt as fill_prompt
        return fill_prompt(scope)
    group = scope["group"]
    label = f"历史 GK 第{group}组，确认逐项补充科学判断及在原周内补算" if group else "原 GK 仅绑定已批计划"
    return (f"{h.PROJECT} | {label} | 计划 v{scope['version']} | {len(scope['pairs'])} 项\n"
            + "\n".join(f"{t} ← {p}" for t,p in scope["pairs"])
            + f"\n计划 {scope['plan']}\n包 {scope['package']}\n"
            + f"HTO 单任务 1 DCU，批次窗口 {scope['window']}，仍受项目和周限制。"
            + f"截止 {datetime.fromtimestamp(scope['deadline'],UTC).isoformat()}。不修改原包或旧验收，不代替提交审批。\n"
            + f"确认绑定 GK {content_hash(scope)[:16]}")


def proof_check(base,scope,proof):
    from harness.webapp.workflow_owner_handoff import human_confirmation
    from harness.webapp.workflow_handoff import _native_root
    assignment = json.loads(_within_project(base,"routing/assignments/"+scope["task_ref"]+".json").read_bytes())
    thread = assignment["thread"]
    from types import SimpleNamespace
    from harness.webapp.workflow_assignment import active_assignment
    pin = SimpleNamespace(state_root=base.parent.parent, project_id=h.PROJECT,
                          ownership_version=scope["ownership"])
    active = active_assignment(pin,thread)
    r.require(active and active["task_ref"]==scope["task_ref"] and not assignment.get("branch_id"),
              "active owner assignment required")
    text = prompt(scope)
    r.require(assignment["project_id"]==h.PROJECT and assignment["task_ref"]==scope["task_ref"]
              and assignment["ownership_version"]==scope["ownership"]
              and proof["prompt_turn"]!=proof["approval_turn"],"wrong approval context")
    reply = human_confirmation(_native_root(),thread,proof["approval_turn"],proof["approval_id"],
        dict(turn=proof["prompt_turn"], message_id=proof["prompt_id"]),
        phrase=text.splitlines()[-1],expected_prompt=text)
    r.require(scope["activated"] <= datetime.fromisoformat(reply["observed_at"]).timestamp()
              <= datetime.now(UTC).timestamp() < scope["deadline"], "expired confirmation")
    return reply


def scope_of(base,plan,parent,decision,raw,ctx,workflow):
    from .historical_gk import MARK
    from .research_authorization import ResearchAuthorization
    policy = ResearchAuthorization.model_validate(parent.content).trial_window
    r.require(policy.trial_id==h.WINDOW and decision["scope_hash"]==parent.content_hash,
              "unexpected trial")
    binding = json.loads(_within_project(base,policy.rolling.workflow_ref.split("#")[0]).read_bytes())["bindings"][-1]["scope"]
    approvals = [workflow.current_approval(h.PROJECT,k) for k in (r.ApprovalStage.PLAN,r.ApprovalStage.START)]
    r.require(all(a and a.project_id==h.PROJECT and a.artifact_hash==plan.content_hash
                  and a.artifact_version==plan.version and a.actor=="rolling:"+parent.content_hash
                  for a in approvals), "stale plan or start")
    refs = [json.loads((r.task_dir(ctx,t)/"cte-parent-acceptance.json").read_bytes()) for t in raw["tasks"]]
    group = refs[0].get(MARK)
    r.require(raw["execution_strategy"]["max_unfinished"] <= 15
              and policy.slot_limit <= 15, "batch exceeds owner limit")
    r.require((group in (1,2) or (group is None and plan.version==18 and len(refs)==2))
              and all(x.get(MARK)==group for x in refs)
              and all(t["command"]==h.COMMAND and t["run_id"]==h.PROJECT for t in raw["tasks"]),
              "unexpected package")
    digest = prepared_package_hash(raw)
    r.require(plan.content["prepared_execution_package_hash"]==digest, "plan digest changed")
    return dict(group=group,version=plan.version,plan=plan.content_hash,package=digest,
                raw_hash=content_hash(raw),parent=parent.content_hash,task_ref=binding["task_ref"],
                ownership=binding["ownership_version"], approvals=[a.approval_id for a in approvals],
                activated=max(decision["activated_epoch"],*(a.approved_at.timestamp() for a in approvals)),
                deadline=decision["deadline_epoch"],window=raw["execution_strategy"]["max_unfinished"],
                pairs=[[t["task_id"],x["parent_task_id"]] for t,x in zip(raw["tasks"],refs,strict=True)])


def bound_tasks(tasks,plan_hash):
    r.require(all(t.approval_hash in ("0"*64,plan_hash) for t in tasks),
              "unknown placeholder or conflicting approval")
    return tuple(t.model_copy(update={"approval_hash":plan_hash}) for t in tasks)


def verify(service,project,plan,raw,ctx):
    r.require(project==h.PROJECT,"wrong project")
    base = service.layout.project_dir(project)
    decision = service._all(project,r.K.RESEARCH_AUTHORIZATION_DECISION)[-1].content
    parent = r.artifact(service,project,r.K.RESEARCH_AUTHORIZATION,decision["scope_version"],decision["scope_hash"])
    scope = scope_of(base,plan,parent,decision,raw,ctx,service.workflow)
    record = json.loads(_within_project(base,"gk-binding-"+plan.content_hash+".json").read_bytes())
    r.require(record["scope"]==scope and proof_check(base,scope,record["proof"])==record["native"],
              "binding evidence changed")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["preview","bind"])
    parser.add_argument("root",type=Path)
    for name in ("revision","plan-version","parent-version"):
        parser.add_argument("--"+name,type=int,required=True)
    keys=("prompt_turn","prompt_id","approval_turn","approval_id")
    for k in keys:
        parser.add_argument("--"+k.replace("_","-"))
    a=parser.parse_args()
    base=StorageLayout(a.root).project_dir(h.PROJECT)
    def preview():
        return audit(a.root,h.PROJECT,a.revision,a.plan_version,a.parent_version,for_binding=True)
    scope=preview()
    if a.action=="preview":
        print(prompt(scope))
        return
    proof={k:getattr(a,k) for k in keys}
    r.require(all(proof.values()),"native reply required")
    with (FileLock(base/".execution-runtime.lock",timeout=0),
          FileLock(base/".prepared-execution-package.lock",timeout=0),
          FileLock(base/".research-authorization.lock",timeout=0)):
        r.require(preview()==scope,"approval target changed")
        record=dict(scope=scope,proof=proof,native=proof_check(base,scope,proof))
        r.require(record["native"]["child"]==os.environ.get("CODEX_THREAD_ID"),"owner thread required")
        path=_within_project(base,"gk-binding-"+scope["plan"]+".json")
        if path.exists():
            r.require(json.loads(path.read_bytes())==record,"binding conflict")
        else:
            with path.open("x",encoding="utf8") as f:
                json.dump(record,f,ensure_ascii=False)
                f.flush()
                os.fsync(f.fileno())
        print(json.dumps(dict(bound=scope["plan"],submitted=0)))


if __name__=="__main__":
    main()
