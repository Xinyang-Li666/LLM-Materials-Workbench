"""Branch delivery. Only the authenticated owner host may authorize a replacement."""
from datetime import datetime, UTC
from hashlib import sha256
from pathlib import Path

from filelock import FileLock
from llm_materials.workflow.approval import content_hash
from llm_materials.design.reporting import _links
from harness.services.mcp import atomic_json, atomic_write, read_json, scoped_path
from .research_branches import branch_for_task, report_path, _rows


def _hash(body):
    return sha256(body).hexdigest() if body is not None else None


def _read(path):
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None


def _dir(project, item):
    key = content_hash([item["task_ref"], item["round_id"], item["binding_revision"]])
    return scoped_path(project / "routing/branches/deliveries" / key, project)


def _path(project, target):
    root = project.parents[2]
    if project.parent.name != "projects" or project.parent.parent.name != ".llm-materials":
        raise ValueError("BRANCH_STATE_ROOT")
    return report_path(root, target["report_relpath"])


def freeze(project, item):
    target = branch_for_task(project, item["task_ref"])
    if target:
        if any(item[k] != target[k] for k in ("project_id", "ownership_version")):
            raise ValueError("BRANCH_BINDING_MISMATCH")
        before = _read(_path(project,target))
        if before is None:
            row = next(row for row in _rows(project,target["ownership_version"])
                       if row["branch_id"] == target["branch_id"])
            marker = scoped_path(project/"routing/branches/deliveries"/(target["branch_id"]+".written"),project)
            if row.get("existing_at_registration") or marker.exists():
                raise ValueError("REPORT_BASELINE_MISSING")
        item["delivery"] = dict(branch_id=target["branch_id"], target_digest=target["target_digest"],
                                before_sha256=_hash(before))


def _scope(project, item, acceptance):
    target = branch_for_task(project, item["task_ref"])
    if not target and "delivery" not in item:
        return None
    if not target or any(item.get("delivery", {}).get(k) != target[k]
                         for k in ("branch_id", "target_digest")):
        raise ValueError("BRANCH_BINDING_MISMATCH")
    key = {k:item[k] for k in ("project_id","ownership_version","task_ref","round_id","binding_revision")}
    if any(key[k] != target[k] for k in ("project_id","ownership_version")):
        raise ValueError("BRANCH_BINDING_MISMATCH")
    return dict(**key, **item["delivery"], acceptance_ref=acceptance, after_sha256=acceptance["sha256"])


def snapshot_path(project, receipt):
    return scoped_path(_dir(project, receipt) / "candidate.md", project)


def _verified(project, item, key):
    row = read_json(scoped_path(_dir(project,item) / "receipt.json", project))
    if row is None:
        return None
    intent = read_json(scoped_path(_dir(project,item)/"intent.json",project))
    if (not intent or intent["key"] != key or intent["decision"]["decision_ref"] != row.get("decision_ref")
            or row.get("status") != "verified" or any(row.get(k) != v for k,v in key.items())
            or row.get("delivery_ref") != "branch-report:" + content_hash(key)
            or _hash(_read(snapshot_path(project,row))) != key["after_sha256"]
            or item.get("delivery_ref",row["delivery_ref"]) != row["delivery_ref"]):
        raise ValueError("REPORT_DELIVERY_CONFLICT")
    return row


def require_verified_delivery(project_dir, item, acceptance):
    key = _scope(project_dir,item,acceptance)
    if not key:
        return None
    row = _verified(project_dir,item,key)
    if not row:
        raise ValueError("REPORT_DELIVERY_REQUIRED")
    if item["state"] != "closed":
        path = _path(project_dir,branch_for_task(project_dir,item["task_ref"]))
        if _hash(_read(path)) != row["after_sha256"]:
            raise ValueError("REPORT_DELIVERY_CONFLICT")
    return row


def delivery_status(project, item, acceptance):
    key = _scope(project,item,acceptance)
    if not key:
        raise ValueError("BRANCH_REQUIRED")
    row = _verified(project,item,key)
    if row:
        return row
    pending = read_json(scoped_path(_dir(project,item)/"intent.json",project))
    actual = _hash(_read(_path(project,branch_for_task(project,item["task_ref"]))))
    if actual != key["before_sha256"] and (not pending or actual != key["after_sha256"]):
        return dict(**key,status="conflict")
    return dict(**key,status="reconciling" if pending else "candidate",
                approval_phrase="确认更新分支报告 " + content_hash(key))


def publish(project: Path, item: dict, acceptance: dict, markdown: str, *, authorize, recover=False):
    """Trusted host callback must verify decision, live authority and acceptance against key."""
    key = _scope(project,item,acceptance)
    body = markdown.encode("utf-8")
    if not key or _hash(body) != key["after_sha256"] or not markdown.lstrip().startswith("# "):
        raise ValueError("REPORT_CANDIDATE_MISMATCH")
    if item["state"] != "open":
        raise ValueError("WORKFLOW_ROUND_CLOSED")
    directory = _dir(project,item)
    directory.mkdir(parents=True,exist_ok=True)
    lock = scoped_path(directory.parent / (key["branch_id"] + ".lock"), project)
    with FileLock(lock):
        if _scope(project,item,acceptance) != key:
            raise ValueError("BRANCH_BINDING_MISMATCH")
        prior = _verified(project,item,key)
        if prior:
            return prior
        target = branch_for_task(project,item["task_ref"])
        path = _path(project,target)
        intent = scoped_path(directory/"intent.json",project)
        old = read_json(intent)
        if old and old["key"] != key:
            raise ValueError("REPORT_DELIVERY_CONFLICT")
        if recover and not old:
            raise ValueError("REPORT_NO_PENDING_DELIVERY")
        decision = authorize(key, old["decision"] if old else None)
        if not isinstance(decision,dict) or not decision.get("decision_ref") or (old and decision != old["decision"]):
            raise ValueError("REPORT_DECISION_REQUIRED")
        snapshot = snapshot_path(project,key)
        if snapshot.exists() and _hash(snapshot.read_bytes()) != key["after_sha256"]:
            raise ValueError("REPORT_DELIVERY_CONFLICT")
        if not snapshot.exists():
            atomic_write(snapshot,body)
        current = _read(path)
        if _hash(current) == key["before_sha256"]:
            _links(markdown,path,project.parents[2])
            if current is not None:
                baseline = scoped_path(directory/"baseline.md",project)
                if baseline.exists() and _read(baseline) != current:
                    raise ValueError("REPORT_BASELINE_CONFLICT")
                if not baseline.exists():
                    atomic_write(baseline,current)
            if not old:
                atomic_json(intent,dict(key=key,decision=decision))
            path.parent.mkdir(parents=True,exist_ok=True)
            if (_path(project,target) != path or _read(path) != current
                    or branch_for_task(project,item["task_ref"]) != target):
                raise ValueError("REPORT_DELIVERY_CONFLICT")
            if current != body:
                atomic_write(path,body)
        elif not old or current != body:
            raise ValueError("REPORT_DELIVERY_CONFLICT")
        if _read(_path(project,target)) != body:
            raise ValueError("REPORT_RECONCILIATION_REQUIRED")
        row = dict(**key, delivery_ref="branch-report:" + content_hash(key),
                   verified_at=datetime.now(UTC).isoformat(),status="verified",
                   decision_ref=decision["decision_ref"])
        marker = scoped_path(directory.parent/(key["branch_id"]+".written"),project)
        if not marker.exists():
            atomic_json(marker,dict(first_delivery=row["delivery_ref"]))
        atomic_json(scoped_path(directory/"receipt.json",project),row)
        return require_verified_delivery(project,item,acceptance)
