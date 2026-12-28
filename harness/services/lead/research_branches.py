"""Project-local research branches. Browsing never selects a write target."""

import json
import re
import unicodedata
from datetime import UTC, datetime
from pathlib import Path

from filelock import FileLock
from llm_materials.routing.dispatch import _atomic_json
from llm_materials.storage.layout import StorageLayout
from llm_materials.workflow.approval import content_hash

from harness.services.mcp import Rejection, scoped_path

ID = re.compile(r"[a-z][a-z0-9-]{0,47}")
TASK = re.compile(r"workflow-task-[0-9a-f]{32}")


def project_dir(pin):
    root = Path(pin.state_root)
    return scoped_path(StorageLayout(root).project_dir(pin.project_id), root)


def _normal(value):
    return unicodedata.normalize("NFKC", value).strip().casefold()


def report_path(root, relative):
    from harness.webapp.project_files import Fault, checked_parts

    try:
        if not isinstance(relative, str) or not relative.lower().endswith(".md"):
            raise ValueError("BRANCH_PATH")
        parts = relative.split("/")
        if any(
            not part
            or part.startswith(".")
            or part.endswith((" ", "."))
            or re.search(r'[\\:*?"<>|\x00-\x1f]', part)
            or re.fullmatch(r"(?i)(con|aux|prn|nul|com[1-9]|lpt[1-9])", part.split(".")[0])
            for part in parts
        ):
            raise ValueError("BRANCH_PATH")
        checked_parts(relative)
        path = root
        for part in parts:
            path = path / part
            if path.is_symlink() or (
                path.exists() and getattr(path.lstat(), "st_file_attributes", 0) & 1024
            ):
                raise ValueError("BRANCH_PATH")
        path = scoped_path(path, root)
        if path.exists() and (not path.is_file() or path.stat().st_nlink != 1):
            raise ValueError("BRANCH_PATH")
        return path
    except (OSError, Fault, Rejection) as exc:
        raise ValueError("BRANCH_PATH") from exc


def _registry(project):
    return scoped_path(project / "routing/branches/registry.json", project)


def _rows(project, version):
    path = _registry(project)
    if not path.exists():
        return []
    rows = json.loads(path.read_bytes())
    if not isinstance(rows, list):
        raise ValueError("BRANCH_REGISTRY")
    seen = set()
    for row in rows:
        if (
            row["project_id"] != project.name
            or row["ownership_version"] != version
            or row["schema_version"] != 1
            or not ID.fullmatch(row["branch_id"])
            or row["status"] not in {"active", "archived"}
        ):
            raise ValueError("BRANCH_REGISTRY")
        for k in ("branch_id", "name", "report_relpath"):
            key = (k, _normal(row[k]))
            if key in seen:
                raise ValueError("BRANCH_CONFLICT")
            seen.add(key)
    return rows


def list_branches(pin):
    return _rows(project_dir(pin), pin.ownership_version)


def _check_report(pin, relative):
    root = Path(pin.state_root).parent
    docs = getattr(pin, "as_dict", lambda: {})().get("documents") or {}
    if Path(docs.get("root", root)).resolve() != root.resolve():
        raise ValueError("BRANCH_EXTERNAL_DOCUMENT_ROOT")
    from llm_materials.workflow.report_targets import targets
    reserved = [
        *(row["path"] for row in targets(pin.state_root).values()),
        "研究主报告.md",
        docs.get("main", "研究主报告.md"),
        *docs.get("historical_paths", []),
    ]
    if _normal(relative) in {_normal(p) for p in reserved}:
        raise ValueError("BRANCH_MAIN_RESERVED")
    path = report_path(root, relative)
    if any(path == (root / p).resolve() for p in reserved):
        raise ValueError("BRANCH_MAIN_RESERVED")
    return path


def register_branch(pin, *, branch_id, name, report_relpath):
    from harness.webapp.local_tls import local_principal, path_owner

    project = project_dir(pin)
    if path_owner(project) != local_principal():
        raise ValueError("WORKFLOW_OWNER_MISMATCH")
    if not ID.fullmatch(branch_id) or not name.strip() or len(name) > 100 or not name.isprintable():
        raise ValueError("BRANCH_INVALID")
    path = _registry(project)
    path.parent.mkdir(parents=True, exist_ok=True)
    from llm_materials.workflow.report_targets import target_lock
    with target_lock(pin.state_root), FileLock(str(path) + ".lock"):
        rows = list_branches(pin)
        target = _check_report(pin, report_relpath)
        fields = dict(branch_id=branch_id, name=name.strip(), report_relpath=report_relpath)
        for row in rows:
            if all(row[k] == v for k, v in fields.items()):
                return row
            if (
                any(_normal(row[k]) == _normal(v) for k, v in fields.items())
                or _check_report(pin, row["report_relpath"]) == target
            ):
                raise ValueError("BRANCH_CONFLICT")
        row = dict(
            **fields,
            existing_at_registration=target.exists(),
            schema_version=1,
            revision=1,
            status="active",
            project_id=pin.project_id,
            ownership_version=pin.ownership_version,
            created_at=datetime.now(UTC).isoformat(),
        )
        _atomic_json(path, rows + [row])
        return row


def _target(rows, branch_id):
    for row in rows:
        if row["branch_id"] == branch_id and row["status"] == "active":
            fields = {
                k: row[k]
                for k in (
                    "project_id",
                    "ownership_version",
                    "branch_id",
                    "revision",
                    "report_relpath",
                )
            }
            return dict(**fields, target_digest=content_hash(fields))
    raise ValueError("BRANCH_UNAVAILABLE")


def target_for(pin, branch_id):
    target = _target(list_branches(pin), branch_id)
    _check_report(pin, target["report_relpath"])
    return target


def _index(project, task):
    if not TASK.fullmatch(task):
        raise ValueError("BRANCH_TASK")
    return scoped_path(project / "routing/branches/tasks" / (task + ".json"), project)


def remember_target(project, task, target):
    path = _index(project, task)
    if path.exists():
        if json.loads(path.read_bytes()) != target:
            raise ValueError("BRANCH_BINDING_MISMATCH")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_json(path, target)


def branch_for_task(project_dir, task_ref):
    project = Path(project_dir)
    if not TASK.fullmatch(task_ref):
        return None
    index = _index(project, task_ref)
    path = scoped_path(project / "routing/assignments" / (task_ref + ".json"), project)
    record = json.loads(path.read_bytes()) if path.exists() else {}
    if not index.exists() and "branch_id" not in record and "branch_target" not in record:
        return None
    if not index.exists() or not record.get("branch_id") or record.get("task_ref") != task_ref:
        raise ValueError("BRANCH_BINDING_MISMATCH")
    target = _target(_rows(project, record["ownership_version"]), record["branch_id"])
    identity = {
        k: record[k]
        for k in ("project_id", "ownership_version", "thread", "owner", "assignment_id")
    }
    if (
        target != record.get("branch_target")
        or target != json.loads(index.read_bytes())
        or identity["project_id"] != project.name
        or "workflow-task-" + content_hash(identity)[:32] != task_ref
    ):
        raise ValueError("BRANCH_BINDING_MISMATCH")
    return target


def resolve_target(pin, assignment):
    target = branch_for_task(project_dir(pin), assignment["task_ref"])
    if target != assignment.get("branch_target") or (target or {}).get(
        "branch_id"
    ) != assignment.get("branch_id"):
        raise ValueError("BRANCH_BINDING_MISMATCH")
    if target and target != target_for(pin, assignment["branch_id"]):
        raise ValueError("BRANCH_BINDING_MISMATCH")
    return target
