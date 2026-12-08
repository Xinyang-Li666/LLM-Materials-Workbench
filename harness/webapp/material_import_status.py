"""Read project-owned PDF extraction progress without exposing source folders."""
import json

from starlette.responses import JSONResponse

from harness.services.mcp import scoped_path
from .contracts import Fault, check_literals, check_public

COUNTS = ("pdf_count", "processed_count", "record_count", "needs_review_count")
SAMPLE = ("composition", "property", "value", "unit", "source")


def import_statuses(pin):
    root = scoped_path(pin.state_root / "material-imports", pin.state_root)
    items = []
    if not root.is_dir():
        return items
    for folder in root.iterdir():
        if not folder.is_dir():
            continue
        path = scoped_path(folder / "status.json", root)
        if not path.is_file():
            continue
        with path.open("rb") as stream:
            raw = stream.read(65537)
        if len(raw) > 65536:
            raise ValueError("oversized import status")
        data = json.loads(raw)
        if (data.get("project_id"), data.get("ownership_version")) != (pin.project_id, pin.ownership_version):
            continue
        phase = data["phase"]
        if phase not in {"scan", "sample", "extract", "published", "failed"}:
            raise ValueError("unknown import phase")
        if any(type(data.get(key)) is not int or data[key] < 0 for key in COUNTS):
            raise ValueError("invalid import counts")
        name = data["dataset_name"]
        if not isinstance(name, str) or not name.strip() or len(name) > 200:
            raise ValueError("invalid dataset name")
        sample = [{key: str(row.get(key, ""))[:512] for key in SAMPLE} for row in data.get("sample", [])[:3]]
        item = dict(dataset_name=name, phase=phase, sample=sample, **{key: data[key] for key in COUNTS})
        check_public(item)
        items.append((path.stat().st_mtime_ns, item))
    return [item for _, item in sorted(items, key=lambda pair: pair[0], reverse=True)]


def prepare_statuses(queries, session, pid, params):
    if params:
        raise Fault(400)
    state = queries.resolveSnapshot(session, pid, None, "materials")
    try:
        response = JSONResponse({"items": import_statuses(state.pin)})
    except (ValueError, KeyError, TypeError, OSError):
        raise Fault(503, "IMPORT_STATUS_UNAVAILABLE") from None
    check_literals(response.body, state.reads)

    def recheck():
        fresh = queries.resolveSnapshot(session, pid, None, "materials")
        if fresh.pin != state.pin:
            raise Fault(409, "BINDING_CHANGED")
        check_literals(response.body, fresh.reads)
    return response, recheck
