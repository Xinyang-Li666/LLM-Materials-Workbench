"""PVK-only, independently reviewed historical CTE inputs. No submission API."""
from collections import Counter
import json
from . import rolling_trial as r, hto_v1 as h

INDEX = "!private-site-disabled!"
ORDER = "!private-site-disabled!"
MARK = "historical_gk_group"


def selected(root, group):
    from ..execution.gk_acceptance import inside, read
    r.require(type(group) is int and group in (1,2), "invalid historical group")
    folder = inside(root,"private-disabled/补算19项")
    index = inside(folder,"父态核对.json")
    r.require(r.file_hash(index)==INDEX and r.file_hash(inside(folder,"补算顺序.csv"))==ORDER,
              "historical order changed")
    data = read(index)
    r.require(data["project"]==h.PROJECT and
              r.file_hash(inside(root,"private-disabled/骨架初筛.csv"))==data["screen_hash"],
              "screen changed")
    rows = [x for x in data["rows"] if x["group"]==group]
    r.require(len(rows)==(15 if group==1 else 4)
              and all(len({x[k] for x in data["rows"]})==19
                      for k in ("task","attempt","parent_sha256","material")), "duplicate historical source")
    return rows


def verify_source(service,ctx,row,task):
    from ..execution.gk_acceptance import inside, read, atoms
    base = service.layout.project_dir(h.PROJECT)
    source = r.artifact(service,h.PROJECT,r.K.SUBMISSION,row["manifest_version"],row["manifest_hash"])
    original, = [x for x in source.content["tasks"] if x["task_id"]==row["task"]]
    ref, = [x for x in source.content["attempts"] if x["task_id"]==row["task"]]
    parent, = ctx.ledger.attempts_for_task(row["task"])
    r.require("npt_1500.data" in original["backward_files"]
              and "cte-parent-acceptance.json" in task["forward_files"]
              and "task-manifest.json" in task["forward_files"]
              and "init_conf.lmp" in task["forward_files"], "missing frozen identity files")
    registered = ctx.ledger.get_task(row["task"])
    r.require(registered.run_id==original["run_id"]==h.PROJECT and
              registered.task_id==parent.task_id==row["task"] and
              registered.input_hash==original["input_hash"]==row["input_hash"] and
              parent.attempt_id==ref["attempt_id"]==row["attempt"] and
              parent.normalized_state.value=="FINISHED" and parent.scheduler_job_id==row["job"],
              "historical task identity mismatch")
    path = inside(base,row["collection"])
    record = service.artifacts.read(h.PROJECT,r.K.EXECUTION_COLLECTION,int(path.stem[1:]))
    c = record.content
    archive = c["archive"]
    r.require(record.path.resolve()==path and record.content_hash==r.content_hash(c)==row["collection_hash"]
              and c["submission_hash"]==source.content_hash and not c.get("diagnostics_only",False)
              and not c.get("missing_files") and c["scheduler_state"]=="FINISHED"
              and archive["archive_completed"] is True and archive["attempt_id"]==parent.attempt_id,
              "historical collection mismatch")
    folder = inside(base/"outputs",archive["server_root"])
    final, = [a for a in archive["artifacts"] if a["relative_path"]=="npt_1500.data"]
    data = inside(folder,"npt_1500.data")
    work = r.task_dir(ctx,task)
    meta = read(work/"task-manifest.json")
    receipt = read(work/"cte-parent-acceptance.json")
    evidence = inside(base.parent.parent.parent,receipt["scientific_parent_acceptance_ref"])
    review = read(evidence)
    digest = row["parent_sha256"]
    r.require(r.file_hash(path)==review["collection_file_sha256"] and (folder/"archive-completed.json").is_file() and
              r.file_hash(data)==final["sha256"]==digest==r.file_hash(work/"init_conf.lmp")
              and receipt["accepted"] is True and receipt["parent_task_id"]==row["task"]==review["task"]
              and receipt["parent_job_id"]==row["job"]==review["job"]
              and receipt["cte_manifest_hash"]==source.content_hash
              and receipt["parent_data_sha256"]==review["hashes"]["npt_1500.data"]==digest
              and r.file_hash(evidence)==receipt["scientific_parent_acceptance_sha256"]
              and review["accepted"] is True and review["historical_index_sha256"]==INDEX
              and all(isinstance(review[k],str) and review[k].strip() for k in ("reason","criterion"))
              and review["material"]==row["material"] and review["attempt"]==row["attempt"]
              and review["manifest_hash"]==row["manifest_hash"]
              and meta["material_id"]==row["material"]
              and all(receipt[k]==v for k,v in meta["parent"].items()),"supplemental review mismatch")
    ids = atoms(data)
    contract = meta["scientific_contract"]
    r.require(len(ids)==row["atoms"] and
              Counter(contract["type_map"][i] for i in ids.values())==contract["counts"],
              "historical stoichiometry mismatch")
    return receipt


def parents(service,project,trial,ctx,tasks,prior,used,*,current=None):
    if project!=h.PROJECT or trial.trial_id!=h.WINDOW:
        return None
    refs = [json.loads((r.task_dir(ctx,t)/"cte-parent-acceptance.json").read_bytes()) for t in tasks]
    if not any(MARK in x for x in refs):
        return None
    group = refs[0][MARK]
    r.require(trial.slot_limit <= 15, "historical project ceiling changed")
    root = service.layout.root.parent
    rows = selected(root,group)
    r.require([x["parent_task_id"] for x in refs]==[x["task"] for x in rows]
              and all(x[MARK]==group for x in refs)
              and all(t["command"]==h.COMMAND and t["run_id"]==project for t in tasks)
              and len({t["task_id"] for t in tasks})==len(rows), "wrong historical group")
    previous = r.artifact(service,project,r.K.SUBMISSION,prior[0]["manifest_version"],prior[0]["manifest_hash"])
    r.require(set(prior[1]["outputs"])==set(prior[0]["input_hashes"]), "prior group incomplete")
    r.require(all(t["task_id"] not in prior[0]["input_hashes"] for t in tasks),
              "historical task identity reused")
    if group==1:
        plan = service.artifacts.read(project,r.K.PLAN,18)
        r.require(plan and previous.content["bindings"]["plan_hash"]==plan.content_hash
                  and len(previous.content["tasks"])==2,"finish GK18 first")
    else:
        first = selected(root,1)
        old = [json.loads((r.task_dir(ctx,t)/"cte-parent-acceptance.json").read_bytes())
               for t in previous.content["tasks"]]
        r.require([(x[MARK],x["parent_task_id"]) for x in old]==[(1,x["task"]) for x in first],
                  "first group not accepted")
    wanted = {x["parent_sha256"] for x in rows}
    for batch in service._all(project,r.K.SUBMISSION):
        if batch.content_hash==current:
            continue
        for task in batch.content.get("tasks",[]):
            r.require(task["task_id"] not in {t["task_id"] for t in tasks}, "existing task identity")
            if "cte-parent-acceptance.json" in task.get("forward_files",[]):
                work = r.task_dir(ctx,task)
                r.require(r.file_hash(work/"init_conf.lmp") not in wanted,"historical GK already staged")
    return {row["task"]:verify_source(service,ctx,row,task) for row,task in zip(rows,tasks,strict=True)}
