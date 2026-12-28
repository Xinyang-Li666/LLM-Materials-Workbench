"""Authorize local source projections before reading and again before disclosure."""

import json
from pathlib import Path

from starlette.responses import JSONResponse

from harness.services.mcp import Rejection, scoped_path
from harness.services.mcp.workbench_queries import EVIDENCE_QUERY
from harness.services.workbench_tools import _CatalogProblem, _normalize

from . import agents
from .contracts import JSON_LIMIT, Deposit, Fault, check_literals, check_public
from .documents import project_root
from .materials import PROJECT
from .project_files import registered_bytes, registered_catalog
from .queries import Delegation, effective_scopes
from .source_catalog import coverage, literature, tool_catalog
from .source_jobs import jobs

KINDS = {"literature", "tools", "jobs", "agents"}


def deposits(session, state):
    catalog = registered_catalog(state.pin, session.workspace_id, "deposit_catalog")
    if not catalog:
        return [], coverage("no_source", "unbound"), None
    if catalog.get("required_scope", "project:read") not in effective_scopes(session, state):
        if catalog.get("private"):
            return [], coverage("no_source", "unbound"), None
        return [], coverage("denied", "denied"), None
    try:
        raw = registered_bytes(catalog, catalog)
        records = json.loads(raw)
        if not isinstance(records, list):
            raise ValueError
        items, conflicts, partial = {}, set(), False
        for idx, record in enumerate(records):
            try:
                row = _normalize("deposit", record)
                if row is None:
                    continue
                if row["id"] in items:
                    conflicts.add(row["id"])
                    partial = True
                    continue
                if not isinstance(row["applicability"], str) or not row["applicability"].strip():
                    raise ValueError
                item = Deposit(
                    id=row["id"],
                    name=row["name"],
                    status="adopted",
                    version=row["version"],
                    adoption_ref=row["adoptionRef"],
                    applicability=row["applicability"],
                    mcp_ref=row.get("mcp_ref"),
                    source=dict(
                        source_id=catalog["id"],
                        version=catalog["version"],
                        sha256=catalog["sha256"],
                        locator=f"record:{idx}",
                    ),
                ).model_dump()
                check_public(item)
                items[row["id"]] = item
            except (_CatalogProblem, KeyError, TypeError, ValueError):
                partial = True
        status = coverage("partial", "unreadable") if partial else coverage()
        return (
            [item for key, item in items.items() if key not in conflicts],
            status,
            catalog["sha256"],
        )
    except Fault as exc:
        if exc.status == 403:
            return (
                [],
                coverage("no_source", "unbound")
                if catalog.get("private")
                else coverage("denied", "denied"),
                None,
            )
    except (ValueError, OSError, Rejection, KeyError, TypeError, _CatalogProblem):
        pass
    if catalog.get("private"):
        return [], coverage("no_source", "unbound"), None
    return [], coverage("partial", "unreadable"), None


def first_party_tools(session, state):
    if "scicrucible:read" not in effective_scopes(session, state):
        return [], coverage("no_source", "unbound")
    config = state.config.get("evidence")
    lease = session.grant.lease
    if not config or not isinstance(lease, Delegation):
        return [], coverage("no_source", "unbound")
    try:
        base = Path(config["root"])
        dataset = scoped_path(base / config["dataset"], base)
        if (
            lease.client.binding.root != base
            or dataset not in lease.source.datasets
            or not (dataset.is_dir() or dataset.is_file())
        ):
            return [], coverage("partial", "unreadable")
        if not any(tool["name"] == EVIDENCE_QUERY for tool in state.reads.server.list_tools()):
            return [], coverage("zero_match")
    except (Rejection, OSError, ValueError, KeyError, TypeError):
        return [], coverage("partial", "unreadable")
    # Project scope proves registration of its read route, independently of client MCP configuration.
    return [{"id": "scicrucible", "status": "registered"}], coverage()


def tools_projection(session, state):
    data = tool_catalog()
    items, status, digest = deposits(session, state)
    first_party, first_party_status = first_party_tools(session, state)
    data["section_coverage"]["deposits"] = status
    data["section_coverage"]["first_party"] = first_party_status
    return data | {
        "deposits": items,
        "deposit_coverage": status,
        "deposit_snapshot": digest,
        "first_party": first_party,
    }


def prepare_source(queries, session, pid, kind, params, view=None, *, workflow_catalog=None, assignment_row=None):
    graph = kind == "agents" and view in {"graph", "feed", "workflows"}
    if (
        not graph
        and kind in {"literature", "agents"}
        and (pid != PROJECT or session.workspace_id != "llm-materials")
    ):
        raise Fault(404)

    def resolve():
        state = queries.resolveSnapshot(session, pid, None, kind)
        if kind == "jobs":
            queries.scope(session, pid, "results", None)
            try:
                state.reads.project_read("results", "results")
            except Rejection as exc:
                if exc.error["code"] == "RESOURCE_NOT_FOUND":
                    raise Fault(503, "JOBS_UNAVAILABLE") from None
                raise
        return state

    state = resolve()
    if kind != "agents" and params.keys() - (
        {"doi", "property"} if kind == "literature" else set()
    ):
        raise Fault(400)
    try:
        if graph:
            from .run_graph import projection

            data = projection(session, state, view, params, workflow_catalog=workflow_catalog, assignment_row=assignment_row)
        elif kind == "agents":
            data = agents.projection(session, state.pin.revision, view, params)
        elif kind == "literature":
            data = literature(project_root(state.pin), params)
        elif kind == "tools":
            data = tools_projection(session, state)
        else:
            source = state.pin.as_dict().get("training_submission_receipt")
            data = jobs(state.reads.artifacts.root, pid, queries.clock, submission_receipt=source)
            from harness.services.lead.branch_evidence import annotate_jobs
            annotate_jobs(state.pin, data)
        response = JSONResponse(data)
        if (graph or kind == "tools") and len(response.body) > JSON_LIMIT:
            raise Fault(413)
    except Fault as exc:
        if kind == "agents" or exc.status == 413:
            raise
        raise Fault(503, f"{kind.upper()}_UNAVAILABLE") from None
    except Exception:
        # Path, parser and DB errors can contain absolute paths or configuration values.
        raise Fault(503, f"{kind.upper()}_UNAVAILABLE") from None

    def recheck():
        fresh = resolve()
        if (
            fresh.pin != state.pin
            or queries.registry.resolve(pid, session.grant.ownership_version) != state.pin
        ):
            raise Fault(409, "BINDING_CHANGED")
        if graph and projection(
            session, fresh, view, params, workflow_catalog=workflow_catalog, assignment_row=assignment_row
        ) != data:
            raise Fault(409)
        if kind == "tools" and tools_projection(session, fresh) != data:
            raise Fault(409)
        if graph or kind == "tools":
            final = resolve()
            if final.pin != fresh.pin or effective_scopes(session, final) != effective_scopes(
                session, fresh
            ):
                raise Fault(409)
            check_literals(response.body, final.reads)
        check_literals(response.body, state.reads, fresh.reads)

    try:
        check_public(data, literature_pointers=kind == "literature")
    except ValueError:
        raise Fault(503, f"{kind.upper()}_UNAVAILABLE") from None
    return response, recheck
