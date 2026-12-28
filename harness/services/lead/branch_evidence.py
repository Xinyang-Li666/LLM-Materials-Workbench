"""Verified branch labels for authorized evidence. Never use a label to grant access."""

import json
import re
from hashlib import sha256
from pathlib import Path
from filelock import FileLock

from ..mcp import scoped_path, read_json, atomic_json, Rejection
from .research_branches import branch_for_task, list_branches, project_dir

PROJECTION_ERRORS = (KeyError, ValueError, OSError, TypeError, AttributeError, Rejection)


def _origin_file(pin, stage):
    if stage not in {"submission", "memory", "acceptance"}:
        raise ValueError("BRANCH_ORIGIN_STAGE")
    root = project_dir(pin)
    return scoped_path(root/"routing"/"branches"/"origins"/(stage+".json"), root)


def record_origin(pin, *, task_ref, round_id, source_ref, source_sha256, stage):
    """Called by trusted receipt importers only, with a verified creating task."""
    from harness.webapp.local_tls import local_principal, path_owner
    from harness.webapp.project_files import checked_parts
    project = project_dir(pin)
    target = branch_for_task(project, task_ref)
    if (path_owner(project) != local_principal() or not target
            or target["ownership_version"] != pin.ownership_version
            or not re.fullmatch(r"round-[1-9][0-9]*", round_id)):
        raise ValueError("BRANCH_ORIGIN_SCOPE")
    base = project if stage == "submission" else Path(pin.state_root).parent
    if stage == "submission" and not re.fullmatch(r"artifacts/submission/v[0-9]{4,}\.json", source_ref):
        raise ValueError("BRANCH_MANIFEST")
    source = scoped_path(base.joinpath(*checked_parts(source_ref)), base)
    if sha256(source.read_bytes()).hexdigest() != source_sha256:
        raise ValueError("BRANCH_SOURCE_CHANGED")
    row = dict(task_ref=task_ref, round_id=round_id, branch_id=target["branch_id"],
               version=pin.ownership_version, source_ref=source_ref, sha256=source_sha256)
    path = _origin_file(pin, stage)
    path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(path)+".lock"):
        rows = read_json(path) if path.exists() else {"entries":[]}
        if row not in rows["entries"]:
            rows["entries"].append(row)
            atomic_json(path, rows)
    return row


def _entries(pin, stage):
    path = _origin_file(pin, stage)
    cache = {}
    for row in (read_json(path) or {}).get("entries", ()):
        if row["version"] != pin.ownership_version:
            continue
        task = row["task_ref"]
        if task not in cache:
            cache[task] = branch_for_task(project_dir(pin), task)
        target = cache[task]
        if target and target["branch_id"] == row["branch_id"] and target["ownership_version"] == row["version"]:
            yield row


def annotate_hits(pin, hits):
    """Only project-local hits can match local paths. Unresolved hits stay unlabelled."""
    try:
        branches = list_branches(pin)
        if not branches:
            return
        names = {b["branch_id"]: b["name"] for b in branches}
        by_file = {b["report_relpath"]:{b["branch_id"]} for b in branches}
        references = {loc.rsplit(":", 1)[0] for h in hits for loc in h["locations"]}
        root = Path(pin.state_root).parent
        for stage in ("memory","acceptance"):
            for row in _entries(pin, stage):
                ref = row["source_ref"]
                if ref in references:
                    path = scoped_path(root/ref, root)
                    if path.is_file() and sha256(path.read_bytes()).hexdigest() == row["sha256"]:
                        by_file.setdefault(ref,set()).add(row["branch_id"])
        for hit in hits:
            choices = set()
            for loc in hit["locations"]:
                choices.update(by_file.get(loc.rsplit(":",1)[0], ()))
            if len(choices)==1:
                key = choices.pop()
                hit.update(branch_id=key, branch_label=names[key])
    except PROJECTION_ERRORS:
        return


def job_origins(pin, data):
    """Join approved manifest bytes from the same jobs snapshot, never filenames alone."""
    sources = data["snapshot"].get("sources", {})
    found = {}
    for row in _entries(pin, "submission"):
        ref = row["source_ref"]
        if not re.fullmatch(r"artifacts/submission/v[0-9]{4,}\.json",ref) or sources.get(ref) != row["sha256"]:
            continue
        root = project_dir(pin)
        body = scoped_path(root/ref,root).read_bytes()
        if sha256(body).hexdigest() != row["sha256"]:
            continue
        manifest = json.loads(body)
        if manifest["project_id"] != pin.project_id:
            continue
        for task in manifest["content"]["tasks"]:
            found.setdefault(task["task_id"], set()).add(row["branch_id"])
    return {k: next(iter(ids)) for k,ids in found.items() if len(ids)==1}


def discussion_evidence(pin, branch_id):
    """Only expose closed, immutable snapshots from the verified chat ledger."""
    from harness.webapp.workflow_branch import history
    from .research_branches import target_for
    from .branch_delivery import require_verified_delivery
    from .workflows import Scope
    target_for(pin, branch_id)
    rows = []
    for record, items in history(pin, branch_id):
        task = Scope(project_id=pin.project_id, ownership_version=pin.ownership_version,
                     task_ref=record["task_ref"])
        for item in items:
            if item["state"] != "closed" or not item.get("delivery_ref"):
                continue
            receipt = require_verified_delivery(project_dir(pin), item, item["report"])
            if not receipt or receipt["branch_id"] != branch_id:
                raise ValueError("BRANCH_RECEIPT_MISMATCH")
            rows.append((task, item, receipt))
    return rows


def annotate_jobs(pin, data):
    try:
        names = {b["branch_id"]: b["name"] for b in list_branches(pin)}
        if names:
            mapping = job_origins(pin, data)
            data["branches"] = names
            for task in data["tasks"]:
                key = mapping.get(task["logical_task_id"])
                if key in names:
                    task.update(branch_id=key, branch_label=names[key])
    except PROJECTION_ERRORS:
        return
