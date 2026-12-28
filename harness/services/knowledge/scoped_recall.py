"""Combine authorized TiMem readers without broadening their filters."""

import argparse
import json
import math
from dataclasses import dataclass, field
from itertools import islice, zip_longest
from pathlib import Path

from llm_materials.storage.layout import PROJECT_ID

from ..formal_read_registry import FormalReadPin
from ..mcp import Rejection
from .workbench_memory import _selector, safe_text

_LIMIT = 25
_READ_ERRORS = {
    "ACCESS_DENIED", "BACKEND_UNAVAILABLE", "MEMORY_NOT_FOUND",
    "MEMORY_POSTGRES_UNAVAILABLE", "MEMORY_PROJECTION_PENDING",
    "MEMORY_SCHEMA_INCOMPLETE", "MEMORY_SEARCH_UNAVAILABLE",
    "REVIEW_SNAPSHOT_EXPIRED", "SOURCE_TIMEOUT",
}


@dataclass(frozen=True, slots=True)
class MemoryAccess:
    """Resolved by the authenticated host on every call to its resolver."""

    pin: FormalReadPin = field(repr=False)
    registered_projects: frozenset[str]
    authority: tuple[str, ...] = field(default=(), repr=False)
    owner_sources: tuple[tuple[FormalReadPin, tuple[str, ...]], ...] = field(default=(), repr=False)
    principal: str | None = field(default=None, repr=False)


def _memory_sources(access, *, include_owner=True):
    from harness.webapp.knowledge import memory_source

    registration = access.pin.as_dict()
    config = registration.get("config", registration)
    project = access.pin.project_id
    ordinary = {name.casefold() for name in access.registered_projects}
    if project.casefold() not in ordinary or config.get("access_mode", "read_only") != "read_only":
        raise Rejection("ACCESS_DENIED", "memory:binding")

    def source(scope, source_id, project_id, version, options, python):
        if (
            not isinstance(options, dict)
            or not isinstance(options.get("postgres", {}), dict)
            or options.get("access_mode", "read_only") != "read_only"
            or (python is not None and (
                not isinstance(python, str) or not Path(python).is_absolute()
            ))
        ):
            raise Rejection("ACCESS_DENIED", "memory:source")
        public = {"scope": scope, "source_id": source_id, "source_project_id": project_id}
        return public, version, options, python

    sources = []
    pins = [("project", access.pin)]
    if include_owner:
        pins.extend(("owner", pin) for pin, _authority in access.owner_sources)
    for scope, pin in pins:
        options, python = memory_source(pin)
        if options is not None:
            sources.append(source(
                scope, pin.project_id, pin.project_id, pin.ownership_version,
                options, python,
            ))
    shared = config.get("shared_memory_sources", [])
    if not isinstance(shared, list):
        raise Rejection("ACCESS_DENIED", "memory:shared-registration")
    seen_ids = {project.casefold()}
    for row in shared:
        if not isinstance(row, dict) or set(row) - {
            "id", "project_id", "ownership_version", "options", "python"
        }:
            raise Rejection("ACCESS_DENIED", "memory:shared-registration")
        source_id, namespace, version = (
            row.get("id"), row.get("project_id"), row.get("ownership_version")
        )
        if (
            not isinstance(source_id, str) or not PROJECT_ID.fullmatch(source_id)
            or not isinstance(namespace, str) or not PROJECT_ID.fullmatch(namespace)
            or namespace.endswith(".")
            or source_id.casefold() in seen_ids or namespace.casefold() in ordinary
            or type(version) is not int or not 0 < version < 2**53
        ):
            raise Rejection("ACCESS_DENIED", "memory:shared-registration")
        sources.append(source(
            "shared", source_id, namespace, version, row.get("options"),
            row.get("python", registration.get("python")),
        ))
        seen_ids.add(source_id.casefold())
        ordinary.add(namespace.casefold())
    return sources


def _bounded_hits(reply, public, version, limit):
    if not isinstance(reply, dict):
        raise Rejection("NATIVE_FAILED", "memory:response")
    if "code" in reply:
        code = reply["code"]
        return [], {"status": "unavailable", "code": (
            code if isinstance(code, str) and code in _READ_ERRORS else "BACKEND_UNAVAILABLE"
        )}
    data = reply.get("data")
    if not isinstance(data, dict) or not isinstance(data.get("hits"), list):
        raise Rejection("NATIVE_FAILED", "memory:response")
    hits, seen = [], set()
    for row in data["hits"][:limit]:
        if not isinstance(row, dict):
            raise Rejection("NATIVE_FAILED", "memory:hit")
        memory_id, locations, score = row.get("id"), row.get("locations"), row.get("score")
        if (
            not isinstance(memory_id, str) or not PROJECT_ID.fullmatch(memory_id)
            or memory_id in seen
            or not isinstance(locations, list) or not locations or len(locations) > _LIMIT
            or any(not isinstance(loc, str) or len(loc) > 1024 for loc in locations)
            or type(score) not in (int, float) or abs(score) > 1.001 or not math.isfinite(score)
        ):
            raise Rejection("NATIVE_FAILED", "memory:hit")
        if any(not safe_text(loc) for loc in locations):
            raise Rejection("ACCESS_DENIED", "memory:disclosure")
        seen.add(memory_id)
        hits.append({
            **public, "source_ownership_version": version, "memory_id": memory_id,
            "locations": locations, "score": score,
        })
    return hits, {"status": "ok" if hits else "no_match"}


def merge_ranked_memory_hits(groups, limit, branch_id=None):
    """Compare scores within one vector deployment and interleave distinct deployments."""
    deployments = {}
    for index, (options, hits) in enumerate(groups):
        key = (options.get("qdrant_url"), options.get("embedding_snapshot"))
        if not all(isinstance(value, str) and value for value in key):
            key = index
        deployments.setdefault(key, []).append(hits)

    def interleave(batches):
        return (hit for batch in zip_longest(*batches) for hit in batch if hit is not None)

    # Stable ties retain the previous rank-wise source order.
    ranked = [sorted(interleave(batches), key=lambda hit: -hit["score"])
              for batches in deployments.values()]
    if branch_id is None:
        return list(islice(interleave(ranked), limit))
    for rank, hit in enumerate(interleave(ranked), 1):
        hit["original_rank"] = rank
    for deployment in ranked:
        deployment.sort(key=lambda hit: (-hit["score"], hit.get("branch_id") != branch_id,
                                         hit.get("scope") != "project"))
    out = list(islice(interleave(ranked), limit))
    for rank, hit in enumerate(out, 1):
        hit["rank"] = rank
    return out


def search_project_memory(query, *, resolve, limit=10, read=None, branch_id=None):
    """Search the selected project, the owner's authorized projects and shared sources.

    The host resolver checks the current session or authenticated CLI binding and
    registry on each invocation. It supplies identifiers of every ordinary project.
    The request body never supplies a backend, selector for a source, or project ID.
    """
    from harness.webapp.contracts import Fault, check_public
    from harness.webapp.knowledge import read_backend

    query = _selector(query).strip()
    if type(limit) is not int or not 1 <= limit <= _LIMIT:
        raise Rejection("INVALID_PARAMETER", "memory:limit")
    read = read if read is not None else read_backend
    access = resolve()
    sources = _memory_sources(access)

    if branch_id is not None:
        from ..lead.research_branches import list_branches
        if branch_id not in {b["branch_id"] for b in list_branches(access.pin)}:
            raise Rejection("ACCESS_DENIED", "memory:branch")

    def check_access():
        if resolve() != access or _memory_sources(access) != sources:
            raise Rejection("BINDING_CHANGED", "memory:binding")

    groups, observations, protected = [], [], set()
    for public, version, options, python in sources:
        check_access()
        try:
            reply = read(dict(
                project=public["source_project_id"], version=version, options=options,
                view="search", selector=query,
            ), python)
        except Fault as exc:
            reply = {"code": exc.code}
        hits, outcome = _bounded_hits(reply, public, version, min(_LIMIT, 2*limit) if branch_id else limit)
        if public["scope"] == "project":
            from ..lead.branch_evidence import annotate_hits
            annotate_hits(access.pin, hits)
        groups.append((options, hits))
        observations.append({**public, **outcome})
        postgres = options.get("postgres", {})
        protected.update(value for value in (
            options.get("root"), options.get("embedding_snapshot"), options.get("qdrant_url"),
            postgres.get("password"), python,
        ) if isinstance(value, str) and value)

    hits = merge_ranked_memory_hits(groups, limit, branch_id)
    unresolved = sum(row["status"] == "unavailable" for row in observations)
    if not observations or unresolved == len(observations):
        status = "unavailable"
    elif unresolved:
        status = "partial"
    else:
        status = "ok" if hits else "no_match"
    response = {"status": status, "hits": hits, "sources": observations}
    try:
        check_public(response)
        body = json.dumps(response, ensure_ascii=False, allow_nan=False)
        if any(word in body or json.dumps(word, ensure_ascii=False)[1:-1] in body
               for word in protected):
            raise ValueError("Protected backend value in projection")
    except ValueError:
        raise Rejection("ACCESS_DENIED", "memory:disclosure") from None
    check_access()
    return response


def read_project_memory_detail(memory_id, *, resolve, read=None):
    """Read one authoritative project-private hit through its current formal binding."""
    from harness.webapp.contracts import Fault, check_public
    from harness.webapp.knowledge import read_backend

    if not isinstance(memory_id, str) or not PROJECT_ID.fullmatch(memory_id) or memory_id.endswith("."):
        raise Rejection("INVALID_PARAMETER", "memory:id")
    read = read if read is not None else read_backend
    access = resolve()
    sources = _memory_sources(access, include_owner=False)
    source = next((entry for entry in sources if entry[0]["scope"] == "project"), None)
    if source is None:
        return {"status": "unavailable", "code": "BACKEND_UNAVAILABLE"}
    public, version, options, python = source
    try:
        reply = read(dict(project=public["source_project_id"], version=version, options=options,
                          view="detail", selector=memory_id), python)
    except Fault as exc:
        reply = {"code": exc.code}
    if resolve() != access or _memory_sources(access, include_owner=False) != sources:
        raise Rejection("BINDING_CHANGED", "memory:binding")
    if not isinstance(reply, dict):
        raise Rejection("NATIVE_FAILED", "memory:response")
    if "code" in reply:
        code = reply["code"]
        return {"status": "unavailable", "code": (
            code if isinstance(code, str) and code in _READ_ERRORS else "BACKEND_UNAVAILABLE"
        )}
    data = reply.get("data")
    if (not isinstance(data, dict) or data.get("memory_id") != memory_id
            or data.get("project_id") != public["source_project_id"]
            or data.get("ownership_version") != version):
        raise Rejection("NATIVE_FAILED", "memory:detail")
    if data.get("memory_status") != "authoritative" or not data.get("sources"):
        return {"status": "unavailable", "code": "MEMORY_NOT_FOUND"}
    details = {key: data[key] for key in ("title", "snippet", "sources", "omitted", "reason") if key in data}
    answer = {"status": "ok", **public, "source_ownership_version": version,
              "memory_id": memory_id, "detail": details}
    protected = (options.get("root"), options.get("embedding_snapshot"), options.get("qdrant_url"),
                 options.get("postgres", {}).get("password"), python)
    try:
        check_public(answer)
        body = json.dumps(answer, ensure_ascii=False, allow_nan=False)
        if any(word in body or json.dumps(word, ensure_ascii=False)[1:-1] in body
               for word in protected if isinstance(word, str) and word):
            raise ValueError("Protected backend value in detail")
    except ValueError:
        raise Rejection("ACCESS_DENIED", "memory:disclosure") from None
    return answer


def local_memory_access(project, *, registry=None):
    """Resolve a formal project under the current Windows owner's read grant."""
    from harness.webapp.serve import formal_grant, workbench_registry

    if not PROJECT_ID.fullmatch(project) or project.endswith("."):
        raise Rejection("INVALID_PARAMETER", "memory:project")
    registry = registry if registry is not None else workbench_registry()
    snapshot = registry.snapshot()
    registered = frozenset(pin.project_id for pin in snapshot.pins)
    if project not in registered:
        raise Rejection("ACCESS_DENIED", "memory:binding")
    authorization = formal_grant(registry)
    grants = authorization["grants"]
    grant = grants.get(project)
    if grant is None or "project:read" not in grant.scopes:
        raise Rejection("ACCESS_DENIED", "memory:binding")
    pin = snapshot.resolve(project, grant.ownership_version)
    owner_sources = tuple(
        (snapshot.resolve(name, other.ownership_version), other.authority)
        for name, other in sorted(grants.items())
        if name != project and "project:read" in other.scopes
    )
    if snapshot != registry.snapshot():
        raise Rejection("BINDING_CHANGED", "memory:binding")
    return MemoryAccess(pin, registered, grant.authority, owner_sources, authorization.get("principal"))


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Read approved memory for a registered materials research project.",
        allow_abbrev=False,
    )
    parser.add_argument("--project", required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--query")
    action.add_argument("--detail", metavar="MEMORY_ID")
    parser.add_argument("--branch-id")
    parser.add_argument("--limit", default="10")
    args, unknown = parser.parse_known_args(argv)
    if unknown:
        parser.error("unrecognized argument")
    try:
        limit = int(args.limit)
    except ValueError:
        parser.error("--limit requires an integer")

    exit_code = 0
    try:
        resolve = lambda: local_memory_access(args.project)
        if args.detail is not None:
            result = read_project_memory_detail(args.detail, resolve=resolve)
        else:
            result = search_project_memory(args.query, resolve=resolve, limit=limit,
                                           **({'branch_id': args.branch_id} if args.branch_id else {}))
    except Rejection as exc:
        result = {"status": "rejected", "code": exc.error["code"]}
        exit_code = 1
    except (OSError, ValueError, RuntimeError):
        result = {"status": "unavailable", "code": "BACKEND_UNAVAILABLE"}
        exit_code = 1
    print(json.dumps(result, ensure_ascii=True, allow_nan=False))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
