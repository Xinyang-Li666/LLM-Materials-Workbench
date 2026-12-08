"""Read-only Markdown browsing under the project that owns an S3 state directory."""

import heapq
from pathlib import Path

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


def access(pin, legacy_documents):
    config = pin.as_dict()
    if "documents" not in config:
        return MAIN, None if legacy_documents else frozenset()
    entry = config["documents"]
    if (
        not isinstance(entry, dict)
        or set(entry) != {"main", "paths"}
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


def list_documents(root, main=MAIN, allowed=None):
    ranked = heapq.nsmallest(ITEM_LIMIT + 1, _entries(root, main, allowed), key=lambda entry: entry[0])
    items = [item for _, item in ranked[:ITEM_LIMIT]]
    return {
        "items": items,
        "default": items[0]["path"] if items else None,
        "truncated": len(ranked) > ITEM_LIMIT,
    }


def read_document(root, relpath):
    parts = checked_parts(relpath)
    if Path(parts[-1]).suffix.casefold() != ".md":
        raise Fault(403, "not_markdown")
    try:
        text = read_bytes(root, relpath, error_code="document_read_failed").decode("utf-8")
    except UnicodeDecodeError:
        raise Fault(415, "unsupported_encoding") from None
    return {"path": relpath, "text": text}
