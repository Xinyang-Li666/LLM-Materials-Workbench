"""Bind the private snapshot's Wiki and literature index to a local read-only root."""

import json
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path, PureWindowsPath

from harness.webapp.contracts import Fault
from harness.webapp.project_files import SIZE_LIMIT, checked_parts


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate knowledge JSON key")
    return result


def validate(root: Path, read: Callable[[str], bytes]) -> dict:
    """Read only via the package verifier. Never resolve the template's root."""
    if not root.is_absolute() or ".." in root.parts or PureWindowsPath(root).drive.startswith("\\\\"):
        raise ValueError("Invalid knowledge root")
    catalog = json.loads(read("knowledge/knowledge-catalog.template.json"), object_pairs_hook=_unique)
    if (
        not isinstance(catalog, dict)
        or set(catalog) != {"workspace_id", "root", "wiki", "library"}
        or catalog["workspace_id"] != "llm-materials"
        or not isinstance(catalog["wiki"], list)
    ):
        raise ValueError("Invalid private knowledge catalog")
    ids, paths = set(), set()

    def verify(source, *, wiki):
        fields = {"id", "version", "path", "sha256"}
        if wiki:
            fields.add("topic_id")
        if not isinstance(source, dict) or set(source) != fields or not all(
            isinstance(value, str) and value.strip() for value in source.values()
        ):
            raise ValueError("Invalid knowledge descriptor")
        path = source["path"]
        try:
            parts = checked_parts(path)
        except Fault as exc:
            raise ValueError("Unsafe knowledge path") from exc
        if wiki:
            if (
                len(parts) != 4 or parts[0] != "wiki"
                or parts[2] not in {"literature", "concepts", "methods", "projects"}
                or not parts[-1].endswith(".md")
            ):
                raise ValueError("Invalid Wiki layout")
        elif path != "wiki/literature_index.json":
            raise ValueError("Invalid literature index path")
        if source["id"] in ids or path.casefold() in paths:
            raise ValueError("Duplicate knowledge source")
        ids.add(source["id"])
        paths.add(path.casefold())
        data = read("knowledge/" + path)
        if len(data) > SIZE_LIMIT or sha256(data).hexdigest() != source["sha256"]:
            raise ValueError("Invalid knowledge size or digest")
        return data.decode("utf-8-sig")

    index = json.loads(verify(catalog["library"], wiki=False), object_pairs_hook=_unique)
    if not isinstance(index, dict):
        raise ValueError("Invalid literature index")
    for key, row in index.items():
        if key in {"updated", "count", "metadata", "_meta", "schema_version"}:
            continue
        if not isinstance(row, dict) or not isinstance(row.get("title") or row.get("title_normalized"), str):
            raise ValueError("Invalid literature entry")
    for source in catalog["wiki"]:
        text = verify(source, wiki=True)
        if source["topic_id"] == "rsi-experience" or source["path"].startswith("wiki/科研经验/"):
            from .knowledge.private_experience import validate_note
            validate_note(source, text)
    return dict(catalog, root=str(root))
