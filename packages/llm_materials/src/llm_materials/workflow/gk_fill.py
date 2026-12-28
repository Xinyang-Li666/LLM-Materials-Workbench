"""Opt-in, one owner-confirmed set of historical GK child batches for PVK v16."""
import argparse
import json
import os
import time
from datetime import datetime, UTC
from pathlib import Path
from types import SimpleNamespace
from typing import Literal
from filelock import FileLock

from . import rolling_trial as r, hto_v1 as h
from .additional_batches import AdditionalPackage, artifacts, slot_limit_decision
from .approval import content_hash
from .artifacts import ResearchArtifactType as K
from .historical_gk import selected, verify_source, INDEX
from .states import WorkflowPhase
from ..contracts.execution import ApprovalStage
from ..execution.models import ExecutionTask
from ..execution.dispatcher import execution_task_hash

P = h.PROJECT
SIZES = (10,3,6)


class FillPackage(AdditionalPackage):
    project: Literal[h.PROJECT] = P


def accepted_parent(service,ctx,parent,main):
    usage,=[x.content for x in service._all(P,K.RESEARCH_AUTHORIZATION_USAGE)
            if x.content["scope_hash"]==parent and x.content["manifest_hash"]==main.content_hash]
    inputs={t["task_id"]:t.get("execution_input_hash") or t["input_hash"] for t in main.content["tasks"]}
    r.require(len(inputs)==2 and usage["manifest_version"]==main.version==16
              and usage["input_hashes"]==inputs,"v16 reservation changed")
    _,done=r._completion(service,P,parent,usage,ctx)
    receipt,=[x for x in service._all(P,K.STAGE_COMPLETION)
              if x.content["manifest_hash"]==main.content_hash]
    r.require(receipt.content_hash==content_hash(done) and set(done["outputs"])==set(inputs),
              "v16 full acceptance required")
    return dict(version=receipt.version,digest=receipt.content_hash)


def require_completed_fill(project,addition,verified):
    r.require(project==P and type(addition) is FillPackage and verified
              and verified["project"]==P and verified["trial"]==h.WINDOW
              and verified.get("completed_parent") and verified["manifest"]==addition.parent_manifest_hash
              and addition.package_hash in verified["packages"],"verified completed v16 fill required")


def combined_prompt(scope):
    r.require(len(scope["rows"])==sum(SIZES) and len(scope["packages"])==
              len(scope["task_sets"])==len(SIZES), "incomplete combined scope")
    total=sum(SIZES)
    lines=[
        f"{P} | 本周授权 v8 · 计划18 · 清单16 | 一次批准历史 GK 三包 10+3+6",
        f"负责人委托 {scope['task_ref']} | 所有权 {scope['ownership']} | 项目并行决定 v{scope['slot_version']}",
        f"原授权摘要 {scope['parent']} | 原清单摘要 {scope['manifest']}",
        "保留原两项。确认以下逐项补充判断，允许跨历史父态补位，无需等待前15项完成。",
        "HTO 每项1 DCU，原执行器按实时空位提交，项目和授权取严，最多15项在途。未知先对账。",
        f"本周任务 {scope['used']} → {scope['used']+total}/{scope['limit']}。本次按原预算计入 "
        + json.dumps({k:v*total for k,v in scope["unit_cost"].items()},sort_keys=True),
        f"总预算不变，截止 {datetime.fromtimestamp(scope['deadline'],UTC).isoformat()}。",
        "仅批准下列三包各任务一次，分别留存回执、独立验收，可逐包撤销未提交部分。不重试、不改旧审批。"]
    if "completed_parent" in scope:
        done=scope["completed_parent"]
        lines.insert(3,f"清单16两项已验收，阶段回执 v{done['version']} {done['digest']}。只接续三包，不再提交父包。")
    start=0
    for i,n in enumerate(SIZES):
        lines.extend([f"第{i+1}包 · {n}项 · 包摘要 {scope['packages'][i]}",
                      f"任务集摘要 {scope['task_sets'][i]}"])
        for j in range(start,start+n):
            row=scope["rows"][j]
            lines.append(f"{j+1}. {row['material']} ← {row['task']}")
        start+=n
    lines.extend(["请单独原样回复最后一行。",f"确认补位 GK 三包 {content_hash(scope)[:16]}"])
    return "\n".join(lines)


def prompt(scope):
    if scope.get("part")=="all":
        return combined_prompt(scope)
    r.require("completed_parent" not in scope,"completed parent requires --all")
    part=scope["part"]
    offset=sum(SIZES[:part-1])
    subset=scope["rows"][offset:offset+SIZES[part-1]]
    return (f"{P} | 计划18 清单16 | 本周补算19项 GK（10+3+6），本次批准第{part}包，共{len(subset)}项\n"
            "保留原两项，允许跨历史父态同步补位，不等待前15项完成。HTO 单项1 DCU，项目和授权取严，最多15项在途。\n"
            + "\n".join(f"{i+1}. {x['material']} ← {x['task']}" for i,x in enumerate(subset))
            + f"\n本周任务 {scope['used']} → {scope['used']+19}/{scope['limit']}，按原单项预算扣减。"
            + f"截止 {datetime.fromtimestamp(scope['deadline'],UTC).isoformat()}。\n"
            + "确认逐项补充判断，三包均获批后授权原执行器仅提交本包一次，不重试、不改旧审批，可撤销未提交部分。\n"
            + "本包摘要 " + scope["packages"][part-1]
            + f"\n确认补位 GK {content_hash(scope)[:16]}")


def replies(base,scope,proofs):
    from .gk_binding import proof_check
    if isinstance(proofs,dict):
        combined=dict(scope,part="all")
        reply=proof_check(base,combined,proofs)
        phrase=prompt(combined).splitlines()[-1]
        r.require(reply["body"] in (phrase, phrase+"\n", phrase+"\r\n"),
                  "exact combined reply required")
        return [reply]
    r.require(isinstance(proofs,list) and len(proofs)==3 and
              len({p["approval_id"] for p in proofs})==3,"three distinct replies required")
    return [proof_check(base,dict(scope,part=i),p) for i,p in enumerate(proofs,1)]


def derived_receipt(scope,i,child,reply):
    return dict(mode="combined-v1",part=i+1,count=SIZES[i],package=scope["packages"][i],
                tasks=scope["task_sets"][i],manifest=child["manifest_hash"],
                version=child["manifest_version"],scope_hash=content_hash(dict(scope,part="all")),
                approval_id=reply["message_id"],native_hash=content_hash(reply))


def grant(workflow,project):
    if project!=P:
        return None
    rows=list(artifacts(workflow,P,K.GK_FILL))
    if not rows:
        return None
    saved,=rows
    record=saved.content
    scope=record["scope"]
    r.require(saved.content_hash==content_hash(record) and scope["kind"]=="pvk-fill-v1"
              and scope["project"]==P and scope["index"]==INDEX and scope["trial"]==h.WINDOW
              and len(record["children"])==len(scope["packages"])==3
              and len(set(scope["packages"]))==3,"invalid fill grant")
    if isinstance(record.get("proof"),dict):
        native,=record["native"]
        for i,child in enumerate(record["children"]):
            r.require(child.get("derived")==derived_receipt(scope,i,child,native),
                      "combined child receipt mismatch")
    return record


def approved(workflow,project):
    record=grant(workflow,project)
    return {x["manifest_hash"]:x for x in record["children"]} if record else {}


def usages(service,project,parent):
    record=grant(service.workflow,project)
    if not record or record["scope"]["parent"]!=parent:
        return []
    scope=record["scope"]
    result=[]
    for i,child in enumerate(record["children"]):
        m=r.artifact(service,P,K.SUBMISSION,child["manifest_version"],child["manifest_hash"])
        tasks=m.content["tasks"]
        inputs={t["task_id"]:t["input_hash"] for t in tasks}
        r.require(len(inputs)==len(tasks)==SIZES[i] and
                  m.content["request_hash"]==scope["packages"][i] and
                  m.content["additional_batch"]["parent_manifest_hash"]==scope["manifest"]
                  and content_hash(tasks)==scope["task_sets"][i]
                  and m.content["execution_strategy"]==scope["strategies"][i]
                  and m.content["bindings"]==scope["bindings"],"fill manifest changed")
        result.append(dict(scope_hash=parent,fill=True,manifest_version=m.version,
                           manifest_hash=m.content_hash,stage_id=m.content["stage"],
                           task_count=len(tasks),input_hashes=inputs,
                           cost={k:v*len(tasks) for k,v in scope["unit_cost"].items()}))
    return result


def check_reservation(attempt,unit):
    r.require(attempt.retry_index==0 and all(
        0 <= getattr(attempt.reserved_budget,k) <= unit[k] for k in ("cpu_hours","gpu_hours")
    ), "fill resource reservation or retry exceeds grant")


def guard(service,project,parent,manifest,ctx):
    record=grant(service.workflow,project)
    r.require(record and any(x["manifest_hash"]==manifest.content_hash
                              for x in usages(service,project,parent)), "no exact fill grant")
    scope=record["scope"]
    r.require(replies(service.layout.project_dir(project),scope,record["proof"])==record["native"],
              "fill approval changed")
    r.require(service.workflow.current_approval(P,ApprovalStage.SUBMISSION).approval_id==scope["approval"],"changed parent approval")
    if "completed_parent" in scope:
        main=r.artifact(service,P,K.SUBMISSION,16,scope["manifest"])
        r.require(service.workflow.status(P).phase==WorkflowPhase.EXECUTION_COMPLETED
                  and accepted_parent(service,ctx,parent,main)==scope["completed_parent"],
                  "completed parent changed")
    for ref,t in zip(manifest.content["attempts"],manifest.content["tasks"],strict=True):
        task=ctx.ledger.get_task(t["task_id"])
        a,=ctx.ledger.attempts_for_task(t["task_id"])
        check_reservation(a,scope["unit_cost"])
        binding=ctx.adapter.prepared(a.attempt_id).binding
        r.require(a.attempt_id==ref["attempt_id"] and ref["task_id"]==task.task_id
                  and task.approval_hash==manifest.content["request_hash"]
                  and dict(task.model_dump(mode="json"),execution_input_hash=task.input_hash)==t
                  and task.run_id==P and binding.input_hash==task.input_hash
                  and task.execution_profile_hash==binding.profile_hash==h.PROFILE
                  and binding.task_hash==execution_task_hash(task)
                  and binding.resources_hash==scope["bindings"]["resources_hash"], "fill task changed")


def build(service,ctx,raws):
    from .prepared_package import prepared_package_hash,_trial_bindings,_within_project
    workflow=service.workflow
    base=service.layout.project_dir(P)
    active=service.active(P)
    phase=workflow.status(P).phase
    r.require(active and phase in (WorkflowPhase.EXECUTING,WorkflowPhase.EXECUTION_COMPLETED),
              "v16 not executing or completed")
    bound,policy=active
    trial=policy.trial_window
    a=workflow.current_approval(P,ApprovalStage.SUBMISSION)
    limit=slot_limit_decision(workflow,P)
    r.require(bound.version==8 and policy.plan_version==18 and a and a.artifact_version==16
              and a.actor=="research-authorization:"+bound.content_hash
              and trial.trial_id==h.WINDOW and trial.slot_limit==15 and limit
              and limit.content["max_unfinished"]==15 and ctx.adapter.profile.config_hash==h.PROFILE
              and ctx.adapter.profile.remote_root==policy.remote_root,"different authorization or profile")
    main=r.artifact(service,P,K.SUBMISSION,16,a.artifact_hash)
    stage,=policy.stages
    r.require(len(main.content["tasks"])==2 and all(t["command"]==h.COMMAND for t in main.content["tasks"])
              and stage.completion_checker=="gk-1ns-heatflux"
              and stage.fixed_parameters["manifest_hash"]==main.content_hash,"wrong active manifest")
    decisions=service._all(P,K.RESEARCH_AUTHORIZATION_DECISION)
    r.verify_chain(decisions,trial)
    r.verify_binding(service,P,trial.rolling)
    last=decisions[-1].content
    r.require(last["scope_hash"]==bound.content_hash and last["activated_epoch"]<=time.time()<last["deadline_epoch"],
              "inactive trial")
    _,used=r.history(service,P,trial)
    r.require(any(x["scope_hash"]==bound.content_hash and x["manifest_hash"]==main.content_hash for x in used),
              "v16 not reserved")
    _,rule,example=r.template(service,P,trial.rolling.followup)
    unit=rule["cost_per_task"]
    r.require(unit==stage.cost_per_task.model_dump() and
              stage.bindings["recipe_hash"]==rule["bindings"]["recipe_hash"],"changed resource cost")
    rows=selected(service.layout.root.parent,1)+selected(service.layout.root.parent,2)
    r.require(tuple(len(raw["tasks"]) for raw in raws)==SIZES,"expected 10+3+6")
    packages=[]
    sets=[]
    seen=set()
    directories=set()
    offset=0
    for raw,n in zip(raws,SIZES,strict=True):
        digest=prepared_package_hash(raw)
        r.require(raw["execution_strategy"]==dict(mode="sliding_window",max_unfinished=n,max_running=None)
                  and all(rule["bindings"][k]==v for k,v in _trial_bindings(raw).items()),"invalid fill resources")
        tasks=[]
        sources={}
        proofs={}
        for row,t in zip(rows[offset:offset+n],raw["tasks"],strict=True):
            obj=ExecutionTask.model_validate(t)
            r.require(obj.task_id not in seen and obj.run_id==P and obj.command==h.COMMAND
                      and obj.approval_hash in ("0"*64,digest) and not obj.dependencies,"invalid fill task")
            path=(ctx.adapter.workspace_root/obj.work_path).resolve()
            r.require(all(not path.is_relative_to(d) and not d.is_relative_to(path) for d in directories),
                      "overlapping fill directories")
            directories.add(path)
            seen.add(obj.task_id)
            t=obj.model_copy(update={"approval_hash":digest}).model_dump(mode="json")
            proofs[row["task"]]=verify_source(service,ctx,row,t)
            sources[row["material"]]=row["parent_sha256"]
            tasks.append(t)
        r.check_package(ctx,tasks,example,sources,False,({},{}),project=P,
                        bindings=rule["bindings"],historical=proofs)
        offset+=n
        sets.append(content_hash([dict(t,execution_input_hash=t["input_hash"]) for t in tasks]))
        packages.append(FillPackage(package=dict(raw,tasks=tasks),package_hash=digest,
                                    parent_manifest_hash=main.content_hash,project_max_unfinished=15))
    hashes=[x.package_hash for x in packages]
    wanted={x["parent_sha256"] for x in rows}
    for old in service._all(P,K.SUBMISSION):
        if old.content.get("additional_batch",{}).get("parent_manifest_hash")==main.content_hash:
            r.require(old.content["request_hash"] in hashes,"unrelated child")
            continue
        for t in old.content["tasks"]:
            r.require(t["task_id"] not in seen,"duplicate task")
            if "cte-parent-acceptance.json" in t.get("forward_files",[]):
                r.require(r.file_hash(r.task_dir(ctx,t)/"init_conf.lmp") not in wanted,"already staged parent")
    r.quota(service,P,trial,used,[dict(manifest_hash=d,recipe=rule["bindings"]["recipe_hash"],
            task_count=n,cost={k:v*n for k,v in unit.items()}) for d,n in zip(hashes,SIZES)])
    binding=json.loads(_within_project(base,trial.rolling.workflow_ref.split("#")[0]).read_bytes())["bindings"][-1]["scope"]
    extra={}
    if phase==WorkflowPhase.EXECUTION_COMPLETED:
        extra["completed_parent"]=accepted_parent(service,ctx,bound.content_hash,main)
    return dict(**extra,kind="pvk-fill-v1",project=P,index=INDEX,trial=h.WINDOW,parent=bound.content_hash,
                manifest=main.content_hash,approval=a.approval_id,bindings=main.content["bindings"],
                task_ref=binding["task_ref"],ownership=binding["ownership_version"],
                activated=max(last["activated_epoch"],a.approved_at.timestamp()),deadline=last["deadline_epoch"],
                slot_version=limit.version,packages=hashes,task_sets=sets,unit_cost=unit,
                strategies=[x.package["execution_strategy"] for x in packages],
                used=sum(x["task_count"] for x in used),limit=trial.task_limit,
                rows=[dict(material=x["material"],task=x["task"]) for x in rows]),packages


def load_proofs(path,combined=False):
    proof=json.loads(path.read_bytes())
    fields=("prompt_turn","prompt_id","approval_turn","approval_id")
    if combined:
        r.require(isinstance(proof,dict) and set(proof)==set(fields) and all(
            isinstance(v,str) and v.strip() for v in proof.values()),"one direct reply required")
        return proof
    r.require(isinstance(proof,list) and len(proof)==3 and all(
        isinstance(p,dict) and all(isinstance(p.get(k),str) and p[k].strip() for k in fields)
        for p in proof), "three direct user replies required")
    return proof


def main():
    from .service import WorkflowService
    from ..storage.layout import StorageLayout
    from ..storage.event_store import EventStore
    from .research_authorization import ResearchAuthorizationService,ExecutionProfile
    from .audit_rolling_package import SnapshotLedger
    from .prepared_package import _freeze
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["preview","approve"])
    parser.add_argument("root",type=Path)
    parser.add_argument("packages",type=Path,nargs=3)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--part",type=int,choices=[1,2,3])
    mode.add_argument("--all",action="store_true",help="one exact confirmation for all three packages")
    parser.add_argument("--proofs",type=Path)
    args=parser.parse_args()
    workflow=WorkflowService(EventStore(StorageLayout(args.root)))
    service=ResearchAuthorizationService(workflow)
    base=service.layout.project_dir(P)
    existing=grant(workflow,P)
    if existing:
        print(json.dumps(dict(already_registered=True,children=existing["children"])))
        return
    raws=[json.loads(p.read_bytes()) for p in args.packages]
    if args.action=="preview":
        cfg=json.loads((base/"execution-context.json").read_bytes())
        ctx=SimpleNamespace(ledger=SnapshotLedger(base/cfg["ledger_path"]),
            adapter=SimpleNamespace(workspace_root=base/cfg["workspace_root"],
                profile=ExecutionProfile.model_validate_json((base/cfg["profile_path"]).read_bytes())))
        r.require(args.part or args.all, "select --part or --all")
        print(prompt(dict(build(service,ctx,raws)[0],part="all" if args.all else args.part)))
        return
    r.require(args.proofs and not args.part,"provide all three proofs")
    proof=load_proofs(args.proofs,args.all)
    with (FileLock(base/".execution-runtime.lock",timeout=0),
          FileLock(base/".prepared-execution-package.lock",timeout=0),service._lock(P)):
        r.require(not grant(workflow,P),"already registered")
        r.require(raws==[json.loads(p.read_bytes()) for p in args.packages],"package changed before lock")
        ctx=service.execution_context(P)
        scope,packages=build(service,ctx,raws)
        r.require(args.all or "completed_parent" not in scope,"completed parent requires --all")
        reply=replies(base,scope,proof)
        r.require(all(x["child"]==os.environ.get("CODEX_THREAD_ID") for x in reply),"wrong owner")
        bound,policy=service.active(P)
        service.check_trial(P,bound,policy,ctx.adapter,reserve=19)
        children=[]
        for i,addition in enumerate(packages):
            result=_freeze(workflow,service.artifacts,service.layout,P,scopes=service,addition=addition,verified_fill=scope)
            r.require(result and result.get("manifest_hash"),"freeze incomplete, no grant")
            m=r.artifact(service,P,K.SUBMISSION,result["manifest_version"],result["manifest_hash"])
            r.require(m.content["bindings"]==scope["bindings"] and
                      content_hash(m.content["tasks"])==scope["task_sets"][i],"frozen package mismatch")
            for ref in m.content["attempts"]:
                a,=ctx.ledger.attempts_for_task(ref["task_id"])
                check_reservation(a,scope["unit_cost"])
                r.require(a.attempt_id==ref["attempt_id"] and a.normalized_state.value=="UNSUBMITTED"
                          and not a.scheduler_job_id and all(x.attempt_id!=a.attempt_id for x in ctx.ledger.submission_intents()),
                          "existing attempt requires reconciliation")
            children.append(dict(manifest_hash=m.content_hash,manifest_version=m.version,
                                 actor="user",state="approved"))
            if args.all:
                children[-1]["derived"]=derived_receipt(scope,i,children[-1],reply[0])
        r.require(build(service,ctx,[json.loads(p.read_bytes()) for p in args.packages])[0]==scope
                  and replies(base,scope,proof)==reply,
                  "scope changed during preparation")
        r.require(len({x["manifest_hash"] for x in children})==3,"duplicate children")
        service.check_trial(P,bound,policy,ctx.adapter,reserve=19)
        workflow.artifacts.write_next(P,K.GK_FILL,dict(scope=scope,children=children,proof=proof,native=reply))
        print(json.dumps(dict(children=children,submitted_by_command=0)))


if __name__=="__main__":
    from .gk_fill import main as run
    run()
