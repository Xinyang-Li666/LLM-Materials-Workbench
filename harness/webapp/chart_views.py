"""Save confirmed local chart settings and project them through the read-only workbench."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Literal

from filelock import FileLock, Timeout
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.responses import JSONResponse

from harness.services.mcp import Rejection, atomic_json, scoped_path

from .contracts import Fault, check_literals, check_public
from .dataset_adapters import browse_options, columns, identifier, parse, read_version, source_rows

MAX_VIEWS = 32
MAX_BYTES = 128 * 1024


class View(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    schema_version: Literal[1] = 1
    project_id: str
    ownership_version: int = Field(ge=1)
    view_id: str
    title: str = Field(min_length=1, max_length=100)
    topic_id: str
    dataset_id: str
    dataset_version: str
    chart_type: Literal["scatter"] = "scatter"
    x_field: str
    y_field: str
    filters: dict[Literal["temperature", "method", "source"], str] = Field(default_factory=dict)
    revision: int = Field(ge=0, lt=2**53 - 1)


def view_path(pin):
    from llm_materials.storage.layout import StorageLayout

    root = scoped_path(StorageLayout(pin.state_root).project_dir(pin.project_id), pin.state_root)
    return scoped_path(root / "workbench" / "chart-views.json", root)


def load_views(path):
    try:
        with path.open("rb") as stream:
            raw = stream.read(MAX_BYTES + 1)
    except FileNotFoundError:
        return {}, None
    if len(raw) > MAX_BYTES:
        raise ValueError("chart view store is too large")
    data = json.loads(raw)
    views = [View.model_validate(row) for row in data["items"]]
    items = {view.view_id: view for view in views}
    if len(items) != len(views) or len(items) > MAX_VIEWS or data["selected_view_id"] not in items:
        raise ValueError("invalid chart view store")
    return items, data["selected_view_id"]


def validate_view(view, pin, workspace_id, scopes):
    if (view.project_id, view.ownership_version) != (pin.project_id, pin.ownership_version):
        raise Fault(403, "ACCESS_DENIED")
    key = view.topic_id, view.dataset_id, view.dataset_version
    if (
        not all(
            map(
                identifier, (*key, view.view_id, view.x_field, view.y_field, *view.filters.values())
            )
        )
        or view.x_field == view.y_field
        or not view.title.strip()
    ):
        raise Fault(422, "INVALID_FIELDS")
    try:
        check_public({"title": view.title})
    except ValueError:
        raise Fault(422, "INVALID_FIELDS") from None
    row = source_rows(pin, SimpleNamespace(workspace_id=workspace_id), scopes).get(key)
    if row is None or "aggregate" not in row.get("actions", ("aggregate",)):
        raise Fault(409, "STALE_SOURCE")
    fields = columns(row)
    if not {view.x_field, view.y_field} <= {field.id for field in fields}:
        raise Fault(422, "INVALID_FIELDS")
    try:
        observations = parse(row, read_version(row), fields)
    except (Fault, OSError, Rejection, TypeError, ValueError):
        raise Fault(409, "STALE_SOURCE") from None
    available = browse_options(row, observations)
    if any(value not in available[name] for name, value in view.filters.items()):
        raise Fault(422, "INVALID_FIELDS")


def save_view(view, resolve):
    pin, workspace, scopes = resolve()
    validate_view(view, pin, workspace, scopes)
    path = view_path(pin)
    path.parent.mkdir(exist_ok=True)
    lock = scoped_path(path.with_suffix(".lock"), path.parent)
    with FileLock(lock, timeout=5):
        if resolve() != (pin, workspace, scopes) or view_path(pin) != path:
            raise Fault(403, "ACCESS_DENIED")
        items, _ = load_views(path)
        old = items.get(view.view_id)
        current = old.revision if old and old.ownership_version == view.ownership_version else 0
        if view.revision != current:
            raise Fault(409, "REVISION_CONFLICT", current_revision=current)
        if old is None and len(items) >= MAX_VIEWS:
            raise Fault(409, "VIEW_LIMIT")
        saved = view.model_copy(update={"revision": current + 1})
        # Last saved view is the default for its dataset.
        items.pop(view.view_id, None)
        items[view.view_id] = saved
        if resolve() != (pin, workspace, scopes):
            raise Fault(403, "ACCESS_DENIED")
        atomic_json(
            path,
            {
                "items": [item.model_dump() for item in items.values()],
                "selected_view_id": view.view_id,
            },
        )
        return saved


def prepare_views(queries, session, pid, params):
    if params:
        raise Fault(400)
    from .queries import effective_scopes

    state = queries.resolveSnapshot(session, pid, None, "materials")
    pin, workspace, scopes = state.pin, session.workspace_id, effective_scopes(session, state)
    try:
        items, selected = load_views(view_path(pin))
    except (OSError, ValueError, KeyError, Rejection, TypeError):
        raise Fault(503, "VIEW_STORE_UNAVAILABLE") from None
    public = []
    selected_invalid = False
    for key, view in items.items():
        if (view.project_id, view.ownership_version) != (pin.project_id, pin.ownership_version):
            continue
        try:
            validate_view(view, pin, workspace, scopes)
        except Fault:
            selected_invalid |= key == selected
            continue
        public.append(
            view.model_dump(exclude={"project_id", "ownership_version", "schema_version"})
        )
    response = JSONResponse(
        {
            "items": public,
            "selected_view_id": selected
            if any(item["view_id"] == selected for item in public)
            else None,
            "selected_invalid": selected_invalid,
        }
    )

    def recheck():
        fresh = queries.resolveSnapshot(session, pid, None, "materials")
        if fresh.pin != pin or effective_scopes(session, fresh) != scopes:
            raise Fault(409, "BINDING_CHANGED")
        check_literals(response.body, state.reads, fresh.reads)

    return response, recheck


def main():
    from .serve import formal_grant, workbench_registry

    parser = argparse.ArgumentParser(description="Store one user-confirmed local chart view")
    parser.add_argument("--confirmed-input", type=Path, required=True)
    args = parser.parse_args()
    try:
        with args.confirmed_input.open("rb") as stream:
            raw = stream.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            raise ValueError
        view = View.model_validate_json(raw)
        registry = workbench_registry()

        def resolve():
            authority = formal_grant(registry)
            grant = authority["grants"].get(view.project_id)
            if grant is None or grant.ownership_version != view.ownership_version:
                raise Fault(403, "ACCESS_DENIED")
            pin = registry.resolve(view.project_id, view.ownership_version)
            return pin, authority["workspace_id"], grant.scopes

        saved = save_view(view, resolve)
    except Fault as exc:
        print(json.dumps({"code": exc.code, **exc.public}))
        return 1
    except Timeout:
        print(json.dumps({"code": "VIEW_STORE_BUSY"}))
        return 1
    except Rejection:
        print(json.dumps({"code": "ACCESS_DENIED"}))
        return 1
    except (ValidationError, OSError, ValueError):
        print(json.dumps({"code": "INVALID_FIELDS"}))
        return 1
    print(json.dumps({"view_id": saved.view_id, "revision": saved.revision}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
