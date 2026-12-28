"""Read-only Markdown browsing under the project that owns an S3 state directory."""

import heapq
from pathlib import Path, PureWindowsPath

from .contracts import Fault
from .project_files import SIZE_LIMIT, checked_parts, project_files, read_bytes
from .references import path_id

MAIN = "研究主报告.md"
GROUPS = ("主报告", "看板说明", "专题")
ITEM_LIMIT = 5000


def project_root(pin):
    state = pin.state_root
    if (
        not state.is_absolute()
        or state.name != ".llm-materials"
        or state.parent == Path(state.anchor)
    ):
        # Older bindings have only the registered W4 report reader.
        raise Fault(404, "READ_FAILED")
    return state.parent


def document_root(pin):
    entry = pin.as_dict().get("documents")
    if not isinstance(entry, dict) or "root" not in entry:
        return project_root(pin)
    raw = entry["root"]
    if not isinstance(raw, str):
        raise Fault(503, "schema_mismatch")
    root = Path(raw)
    if not root.is_absolute() or root.parent == root or ".." in root.parts or PureWindowsPath(raw).drive.startswith("\\"):
        raise Fault(503, "schema_mismatch")
    return root


def access(pin, legacy_documents):
    config = pin.as_dict()
    from llm_materials.workflow.report_targets import targets
    try:
        rows = targets(pin.state_root)
        binding = rows.get(pin.project_id)
        if not binding and "documents" not in config and any(
            row["path"].casefold() == MAIN.casefold() for row in rows.values()
        ):
            return MAIN, frozenset()
        if binding:
            main = binding["path"]
            checked_parts(main)
            if binding["ownership"] != pin.ownership_version:
                raise Fault(503, "schema_mismatch")
            if "documents" not in config:
                return main, None if legacy_documents else frozenset([main])
            if config["documents"].get("main") != main or document_root(pin).resolve()!=project_root(pin).resolve():
                raise Fault(503, "schema_mismatch")
    except (KeyError, ValueError, TypeError, OSError, AttributeError) as exc:
        raise Fault(503, "schema_mismatch") from exc
    if "documents" not in config:
        return MAIN, None if legacy_documents else frozenset()
    entry = config["documents"]
    if (
        not isinstance(entry, dict)
        or set(entry) - {"main", "paths", "root", "historical_paths"}
        or not {"main", "paths"} <= entry.keys()
        or not isinstance(entry["main"], str)
        or Path(entry["main"]).suffix.casefold() != ".md"
        or not isinstance(entry["paths"], list)
        or any(not isinstance(path, str) for path in entry["paths"])
        or entry["main"] not in entry["paths"]
    ):
        raise Fault(503, "schema_mismatch")
    for path in entry["paths"]:
        checked_parts(path)
    return entry["main"], frozenset(entry["paths"])


def historical_documents(pin):
    entry = pin.as_dict().get("documents", {})
    paths = entry.get("historical_paths", [])
    if not isinstance(paths, list) or len(paths) > 100:
        raise Fault(503, "schema_mismatch")
    for path in paths:
        checked_parts(path)
        if Path(path).suffix.casefold() != ".md" or path in entry["paths"]:
            raise Fault(503, "schema_mismatch")
    return frozenset(paths)


def _entries(root, main, allowed):
    for path, info in project_files(root):
        if allowed is not None and path not in allowed:
            continue
        name = Path(path).name.casefold()
        if Path(name).suffix != ".md":
            continue
        group = 0 if path == main else 1 if name == "readme.md" or "说明" in name else 2
        yield (
            (group, -info.st_mtime_ns, path),
            {
                "doc_id": path_id(path),
                "path": path,
                "size": info.st_size,
                "mtime": info.st_mtime,
                "group": GROUPS[group],
                "too_large": info.st_size > SIZE_LIMIT,
            },
        )


def registered_branches(pin):
    from harness.services.lead.research_branches import list_branches
    from harness.services.mcp import Rejection
    try:
        return list_branches(pin)
    except (OSError, ValueError, RuntimeError, Rejection, KeyError, TypeError, AttributeError):
        raise Fault(409, "BINDING_CHANGED") from None


def list_documents(root, main=MAIN, allowed=None, branches=(), active_branch=None):
    priority = {row["report_relpath"] for row in branches}

    def rank(entry):
        key, item = entry
        return (item["path"] != main, item["path"] not in priority, key)

    ranked = heapq.nsmallest(ITEM_LIMIT + 1, _entries(root, main, allowed), key=rank)
    items = [item for _, item in ranked[:ITEM_LIMIT]]
    data = {
        "items": items,
        "default": items[0]["path"] if items else None,
        "truncated": len(ranked) > ITEM_LIMIT,
    }

    if branches:
        available = {item["path"]: item["doc_id"] for item in items}
        reports = []
        data.update(default=None, active_branch_id=active_branch, active_target_label=None, reports=reports)
        for row in [dict(report_relpath=main, branch_id=None, name="项目主报告"), *branches]:
            path, branch = row["report_relpath"], row["branch_id"]
            doc_id = available.get(path)
            state = "unbound" if allowed is not None and path not in allowed else "missing"
            reports.append(dict(label=row["name"], kind="branch" if branch else "main",
                                doc_id=doc_id, branch_id=branch,
                                availability="readable" if doc_id else state))
            if branch == active_branch:
                data["default"] = path if doc_id else None
                if branch:
                    data["active_target_label"] = row["name"]
        if active_branch and not data["active_target_label"]:
            raise Fault(409, "BINDING_CHANGED")
    return data


def read_document(root, relpath):
    parts = checked_parts(relpath)
    if Path(parts[-1]).suffix.casefold() != ".md":
        raise Fault(403, "not_markdown")
    try:
        text = read_bytes(root, relpath, error_code="document_read_failed").decode("utf-8")
    except UnicodeDecodeError:
        raise Fault(415, "unsupported_encoding") from None
    return {"path": relpath, "text": text}
