"""Authenticated TiMem reads for the paired browser."""

import base64
import hmac
import json
import os
import re
import subprocess
import sys
from dataclasses import replace
from itertools import islice, zip_longest
from pathlib import Path

from starlette.responses import JSONResponse

from harness.services.knowledge.workbench_memory import ZONES, _selector
from harness.services.mcp import Rejection, scoped_path
from harness.services.workbench_commands import _memory_capabilities

from .contracts import Fault, check_literals, check_public
from .knowledge_reader import read_result
from .queries import _encode

REPO = Path(__file__).resolve().parents[2]
PAGE_VIEWS = {"items", "review", "history"}
ERROR_STATUS = {
    "ACCESS_DENIED": 403,
    "MEMORY_NOT_FOUND": 404,
    "INVALID_PARAMETER": 400,
    "REVIEW_SNAPSHOT_EXPIRED": 409,
    "INVALID_CURSOR": 409,
    "RESPONSE_TOO_LARGE": 413,
}


def memory_source(pin):
    registration = pin.as_dict()
    config = registration.get("config", registration)
    if "memory" in config:
        python = registration.get("python")
        if python is not None and (not isinstance(python, str) or not Path(python).is_absolute()):
            raise Fault(503, "BACKEND_UNAVAILABLE")
        return config["memory"], python

    # The desktop deployment keeps config.memory in its own trusted launcher pin.
    path = Path(
        os.environ.get("MATERIALS_WORKBENCH_P1_BINDING", REPO / ".runtime/workbench-binding.json")
    )
    try:
        data = json.loads(scoped_path(path, Path(path.anchor)).read_bytes())
    except FileNotFoundError:
        return None, None
    config = data.get("config", {})
    if (
        data.get("project_id") != pin.project_id
        or type(data.get("ownership_version")) is not int
        or data["ownership_version"] != pin.ownership_version
        or config.get("access_mode") != "read_only"
        or Path(config.get("state_root", "")) != pin.state_root
    ):
        return None, None
    return config.get("memory"), data.get("python")


def _forward_memory_timing(stderr):
    if stderr:
        for line in stderr.splitlines():
            if re.fullmatch(rb"memory-phase (worker|local_connection_probe|postgres_connection|postgres_projection|embedding_load|embedding_encode|vector_query) (begin|[0-9]{1,9})", line):
                print(line.decode("ascii"), file=sys.stderr)


def read_backend(arguments, python):
    if not python or Path(python) == Path(sys.executable):
        return read_result(arguments)
    # Match the desktop's installed knowledge environment without importing its dependencies
    # into the ASGI process. Neither executable nor module is a browser selector.
    if not Path(python).is_absolute():
        raise Fault(503, "BACKEND_UNAVAILABLE")
    env = os.environ | {
        "PYTHONPATH": os.pathsep.join(
            map(
                str,
                (
                    REPO,
                    REPO / "packages/llm_materials/src",
                    REPO / "harness",
                ),
            )
        )
    }
    timing = env.get("MATERIALS_MEMORY_LOCAL_TIMING") == "1"
    try:
        run = subprocess.run(
            [python, "-B", "-m", "harness.webapp.knowledge_reader"],
            cwd=REPO,
            env=env,
            input=json.dumps(arguments).encode("ascii"),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE if timing else subprocess.DEVNULL,
            timeout=120,
            check=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        _forward_memory_timing(getattr(run, "stderr", None))
        return json.loads(run.stdout)
    except subprocess.TimeoutExpired as exc:
        _forward_memory_timing(exc.stderr)
        raise Fault(504, "SOURCE_TIMEOUT") from None
    except subprocess.CalledProcessError as exc:
        _forward_memory_timing(exc.stderr)
        raise Fault(503, "BACKEND_UNAVAILABLE") from None
    except (OSError, ValueError):
        raise Fault(503, "BACKEND_UNAVAILABLE") from None


def cursor_signature(session, scope, payload):
    return _encode(hmac.digest(session.cursor_key, scope + b"\0" + payload, "sha256"))


def encode_cursor(session, scope, version, after):
    payload = json.dumps([version, after]).encode()
    return _encode(payload) + "." + cursor_signature(session, scope, payload)


def decode_cursor(session, scope, token):
    try:
        encoded, signature = token.split(".")
        payload = base64.b64decode(
            encoded + "=" * (-len(encoded) % 4), altchars=b"-_", validate=True
        )
        if (
            len(token) > 2048
            or _encode(payload) != encoded
            or not hmac.compare_digest(signature, cursor_signature(session, scope, payload))
        ):
            raise ValueError
        version, after = json.loads(payload)
        return version, after
    except (ValueError, TypeError):
        raise Fault(400, "INVALID_CURSOR") from None


def prepare_recall(queries, session, current, query, limit, source_project=None):
    """Read from the current project and the live projects authorized by this pairing."""
    pid = session.project_id
    projects = [pid, *sorted(
        project for project, grant in session.grants.items()
        if project != pid and "project:read" in grant.scopes
    )]
    if source_project is not None:
        if source_project not in projects:
            raise Fault(404)
        projects = [source_project]
    sources, groups, outcomes, protected = [], [], [], set()
    for project in projects:
        scoped = session if project == pid else replace(session, project_id=project)
        if project == pid:
            state = current
        else:
            try:
                state = queries.resolveSnapshot(scoped, project, None, "knowledge")
            except (Fault, Rejection) as exc:
                if isinstance(exc, Fault) and exc.status >= 500:
                    outcomes.append("unavailable")
                continue
        options, python = memory_source(state.pin)
        sources.append((scoped, state, options, python))
        if options is None:
            continue
        if not isinstance(options, dict):
            outcomes.append("unavailable")
            continue
        postgres = options.get("postgres")
        protected.update(
            value.encode() for value in (
                options.get("root"), options.get("embedding_snapshot"), options.get("qdrant_url"),
                postgres.get("password") if isinstance(postgres, dict) else None, python,
            ) if isinstance(value, str) and value
        )
        caps = _memory_capabilities(
            project, {"memory": options}, phase=None, formal=True, review_authorized=False
        )
        if not caps["semantic_search"]:
            outcomes.append("unavailable")
            continue
        try:
            reply = read_backend(dict(
                project=project, version=state.pin.ownership_version, options=options,
                view="recall", selector=query, limit=limit,
            ), python)
        except Fault:
            outcomes.append("unavailable")
            continue
        data = reply.get("data", {})
        outcome = data.get("status")
        if outcome not in {"ok", "partial", "no_match"}:
            outcomes.append("unavailable")
            continue
        outcomes.append(outcome)
        groups.append([
            {**{key: hit[key] for key in ("memory_id", "score", "locations", "detail")},
             "source_project_id": project, "source_ownership_version": state.pin.ownership_version}
            for hit in data["hits"][:limit]
        ])

    ranked = (hit for batch in zip_longest(*groups) for hit in batch if hit is not None)
    hits = list(islice(ranked, limit))
    if not outcomes or all(outcome == "unavailable" for outcome in outcomes):
        status = "unavailable"
    elif any(outcome in {"partial", "unavailable"} for outcome in outcomes):
        status = "partial"
    else:
        status = "ok" if hits else "no_match"
    data = dict(schema_version=1, project_id=pid, ownership_version=current.pin.ownership_version,
                status=status, hits=hits)
    try:
        check_public(data)
    except ValueError:
        raise Fault(403) from None
    response = JSONResponse(data)

    def recheck():
        for scoped, state, options, python in sources:
            project = scoped.project_id
            try:
                fresh = queries.resolveSnapshot(scoped, project, None, "knowledge")
            except (Fault, Rejection):
                if project == pid:
                    raise
                raise Fault(409, "BINDING_CHANGED") from None
            if fresh.pin != state.pin or memory_source(fresh.pin) != (options, python):
                raise Fault(409, "BINDING_CHANGED")
            check_literals(response.body, state.reads, fresh.reads)
        snapshot = queries.registry.snapshot()
        for _scoped, state, options, python in sources:
            try:
                pin = snapshot.resolve(state.pin.project_id, state.pin.ownership_version)
            except Rejection:
                raise Fault(409, "BINDING_CHANGED") from None
            if pin != state.pin or memory_source(pin) != (options, python):
                raise Fault(409, "BINDING_CHANGED")
        for word in protected:
            escaped = json.dumps(word.decode(), ensure_ascii=False)[1:-1].encode()
            if word in response.body or escaped in response.body:
                raise Fault(403)

    return response, recheck


def prepare_knowledge(queries, session, pid, view, aid, params):
    def resolve():
        return queries.resolveSnapshot(session, pid, None, "knowledge")

    if view in {"categories", "entries", "entry", "original"}:
        from .knowledge_catalog import prepare_global_catalog, prepare_original

        if view == "original":
            return prepare_original(queries, session, params, resolve)
        return prepare_global_catalog(queries, session, view, params, resolve)

    state = resolve()
    allowed = {"cursor", "limit"} if view in PAGE_VIEWS else set()
    if view == "items":
        allowed.add("status")
    semantic = view in {"search", "recall"}
    if semantic:
        allowed.add("q")
    if view == "recall":
        allowed.update({"limit", "source_project"})
    if params.keys() - allowed:
        raise Fault(400)
    status = params.get("status")
    if status is not None and status not in ZONES:
        raise Fault(400)
    maximum = 5 if view == "recall" else 25
    raw_limit = params.get("limit", str(maximum))
    if not re.fullmatch(r"[1-9][0-9]?", raw_limit) or int(raw_limit) > maximum:
        raise Fault(400)
    if view == "detail":
        try:
            _selector(aid)
        except Rejection:
            raise Fault(404) from None
        if aid in (".", "..") or any(ch in aid for ch in "/\\\\?#"):
            raise Fault(404)
    selector = _selector(params.get("q")).strip() if semantic else aid
    if view == "recall":
        return prepare_recall(queries, session, state, selector, int(raw_limit), params.get("source_project"))
    options, python = memory_source(state.pin)
    caps = _memory_capabilities(
        pid, {"memory": options}, phase=None, formal=True, review_authorized=False
    )
    if not caps["overview"]:
        raise Fault(503, "MEMORY_UNBOUND", memory_capabilities=caps)
    if semantic and not caps["semantic_search"]:
        raise Fault(503, "MEMORY_SEARCH_UNAVAILABLE", memory_capabilities=caps)

    scope = json.dumps(
        [session.project_binding_id, session.generation, pid, state.pin.revision, view, status]
    ).encode()
    version, after = (
        decode_cursor(session, scope, params["cursor"]) if "cursor" in params else (None, None)
    )
    reply = read_backend(
        dict(
            project=pid,
            version=state.pin.ownership_version,
            options=options,
            view=view,
            selector=selector,
            status=status,
            after=after,
            limit=int(raw_limit),
        ),
        python,
    )
    if "code" in reply:
        code = reply["code"]
        if code == "MEMORY_SEARCH_UNAVAILABLE":
            caps["semantic_search"] = False
        raise Fault(ERROR_STATUS.get(code, 503), code, memory_capabilities=caps)
    data = reply["data"]
    if view in PAGE_VIEWS:
        current = data.pop("_page_version")
        if version is not None and version != current:
            raise Fault(409, "STALE_READ")
        key = data.pop("next_after")
        data["next_cursor"] = None
        if key is not None:
            data["next_cursor"] = encode_cursor(session, scope, current, key)
    if view == "overview":
        data["memory_capabilities"] = caps
    response = JSONResponse(data)

    def recheck():
        fresh = resolve()
        if (
            fresh.pin != state.pin
            or memory_source(fresh.pin) != (options, python)
            or queries.registry.resolve(pid, session.grant.ownership_version) != state.pin
        ):
            raise Fault(409, "BINDING_CHANGED")
        protected = set(state.reads.literals) | set(fresh.reads.literals)
        for value in (
            options["root"],
            options.get("embedding_snapshot"),
            options.get("qdrant_url"),
            options["postgres"].get("password"),
        ):
            if value:
                protected.add(value.encode())
        for word in filter(None, protected):
            # JSON escapes Windows separators and quotation marks on the wire.
            escaped = json.dumps(word.decode("utf-8", errors="replace"), ensure_ascii=False)[1:-1]
            if word in response.body or escaped.encode() in response.body:
                raise Fault(403)

    return response, recheck
