"""One project-relative report per project in a shared state root."""

import json
import unicodedata
from pathlib import Path

from filelock import FileLock
from ..routing.dispatch import _atomic_json


def target_lock(base):
    return FileLock(str(Path(base) / "report-targets.lock"))


def norm(name):
    return unicodedata.normalize("NFKC", name).casefold()


def targets(base):
    path = Path(base) / "report-targets.json"
    if path.is_symlink() or path.resolve() != path.absolute():
        raise ValueError("unsafe report registry")
    if not path.exists():
        return {}
    rows = json.loads(path.read_bytes())
    if not isinstance(rows, dict) or len({norm(row["path"]) for row in rows.values()}) != len(rows):
        raise ValueError("invalid report registry")
    return rows


def check_target(base, project, name, *, version=None, proof=None, automatic=False):
    """Caller holds target_lock for registration. No binding inferred for shared roots."""
    base = Path(base)
    rows = targets(base)
    bound = rows.get(project)
    if bound and (bound["path"] != name or version is not None and bound["ownership"] != version):
        raise ValueError("project report binding changed")
    for other, row in rows.items():
        if other != project and norm(row["path"]) == norm(name):
            raise ValueError("another project owns this report")
    for folder in (base / "projects").glob("*"):
        if not folder.is_dir():
            continue
        if automatic and not bound and folder.name != project:
            raise ValueError("shared root requires explicit main report binding")
        branches = folder / "routing/branches/registry.json"
        if branches.exists() and any(
            norm(row["report_relpath"]) == norm(name) for row in json.loads(branches.read_bytes())
        ):
            raise ValueError("branch report reserved")
    if proof and not bound:
        rows[project] = dict(path=name, ownership=version, proof=proof)
        _atomic_json(base / "report-targets.json", rows)
