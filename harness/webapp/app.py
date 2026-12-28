"""Single-worker FastAPI application for the same-origin workbench UI."""

import ipaddress
import json
import logging
import multiprocessing
import os
import tempfile
import time
from collections.abc import Callable
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from hashlib import sha256
from html import escape
from pathlib import Path
from urllib.parse import parse_qsl, urlsplit

import click
from fastapi import FastAPI, Request
from filelock import FileLock, Timeout
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import MutableHeaders
from starlette.exceptions import HTTPException
from starlette.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from starlette.staticfiles import StaticFiles

from harness.services.formal_read_registry import FORMAL_BINDING
from harness.services.mcp import Rejection

from .contracts import Fault, mapped
from .knowledge import prepare_knowledge
from .materials import prepare_materials
from .queries import Queries, bound_reader
from .session import Session, Sessions, cookie_names
from .sources import KINDS, prepare_source

# Shared by access logging and cookie issuance, including the launcher's landing-page refresh.
WEB_DESTINATION: ContextVar[str | None] = ContextVar("workbench_fetch_dest", default=None)
CSP = (
    "default-src 'self'; img-src 'self' blob:; object-src 'none'; "
    "base-uri 'none'; form-action 'self'; "
    "frame-ancestors 'self' http://127.0.0.1:* http://localhost:*"
)


class WorkbenchAccessFilter(logging.Filter):
    def filter(self, record):
        return WEB_DESTINATION.get() is None


def _pairs(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise Fault(400)
    return result


async def payload(request, *, form=False):
    media = "application/x-www-form-urlencoded" if form else "application/json"
    if request.headers.get("content-type", "").split(";")[0].lower() != media:
        raise Fault(400)
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > 4096:
            raise Fault(413)
        body.extend(chunk)
    try:
        value = (
            _pairs(parse_qsl(body.decode(), strict_parsing=True, max_num_fields=4))
            if form
            else json.loads(body, object_pairs_hook=_pairs)
        )
    except (ValueError, UnicodeError, RecursionError):
        raise Fault(400) from None
    if not isinstance(value, dict):
        raise Fault(400)
    return value


def workers_check(workers):
    process = multiprocessing.current_process()
    # Uvicorn passes its actual Config to spawned workers, including CLI --workers.
    config = getattr(process, "_kwargs", {}).get("config")
    values = (
        workers,
        getattr(config, "workers", 1),
        os.getenv("WEB_CONCURRENCY", "1"),
        os.getenv("UVICORN_WORKERS", "1"),
    )
    if any(str(value) != "1" for value in values):
        raise RuntimeError("Workbench requires one worker")


def _check_uvicorn_cli():
    # The Uvicorn CLI imports the application in the parent before binding its socket.
    # The factory and lifespan run later, inside workers that the supervisor restarts.
    context = click.get_current_context(silent=True)
    if context is not None:
        from uvicorn import main

        if context.command is main:
            try:
                workers_check(context.params.get("workers") or 1)
            except RuntimeError as exc:
                raise click.UsageError(str(exc), ctx=context) from None


_check_uvicorn_cli()


def _cookie(response, name, value, *, embedded=None, **options):
    if embedded is None:
        embedded = WEB_DESTINATION.get() == "iframe"
    secure = name.startswith("__Host-")
    embedded = embedded and secure
    cookie = Response() if embedded else response
    cookie.set_cookie(
        name,
        value,
        path="/",
        secure=secure,
        httponly=True,
        samesite="none" if embedded else "strict",
        **options,
    )
    if embedded:
        # Python 3.11's cookie serializer lacks Partitioned. Scope this cookie to the parent site.
        response.headers.append("set-cookie", cookie.headers["set-cookie"] + "; Partitioned")


def _headers(response, session):
    if session:
        response.headers["X-Binding-Generation"] = str(session.generation)
        response.headers["X-Project-Binding-Id"] = session.project_binding_id


@dataclass
class Disclosure:
    sid: str
    session: Session
    recheck: Callable[[], None] | None = None
    object_read: bool = False
    aborted: bool = False

    async def authorize(self, store, status):
        fault = None
        if self.recheck is not None and store.lookup(self.sid) is self.session:
            try:
                await run_in_threadpool(self.recheck)
            except Exception as exc:
                fault = mapped(exc, object_read=self.object_read)

        # The authority call can outlast the lease. This lookup also supplies the
        # headers for the actual response, with no subsequent session lookup.
        current = store.lookup(self.sid)
        if current is None:
            fault = Fault(401)
        elif current is not self.session:
            fault = Fault(409, "BINDING_CHANGED")
        if (fault.status if fault else status) == 401:
            store.drop(self.sid)
            current = None
        self.aborted = fault is not None
        return current, fault


class Boundary:
    def __init__(self, app, origin, sessions):
        self.app = app
        self.origin = origin
        url = urlsplit(origin)
        self.host, self.scheme = url.netloc, url.scheme
        self.cookie_name, _ = cookie_names(url.scheme)
        self.sessions = sessions

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        request = Request(scope)
        token = WEB_DESTINATION.set(request.headers.get("sec-fetch-dest", ""))
        accepted = False
        started = False
        replaced = False

        async def send_secured(message):
            nonlocal started
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                if message["status"] != 200 or not scope["path"].startswith("/api/asset/"):
                    headers["Cache-Control"] = "private, no-store"
                headers["Content-Security-Policy"] = CSP
                headers["X-Content-Type-Options"] = "nosniff"
                # Native form POSTs need the pairing document to retain its same-origin Origin.
                pairing_form = (
                    request.method == "GET"
                    and scope["path"] == "/session/pair"
                    and message["status"] == 200
                )
                headers["Referrer-Policy"] = "same-origin" if pairing_form else "no-referrer"
                started = True
            await send(message)

        async def safe_send(message):
            nonlocal replaced
            if replaced:
                return
            if accepted and message["type"] == "http.response.start":
                disclosure = scope.get("workbench.disclosure")
                if disclosure is None:
                    current = self.sessions.lookup(request.cookies.get(self.cookie_name))
                else:
                    current, fault = await disclosure.authorize(self.sessions, message["status"])
                    if fault:
                        replaced = True
                        response = fault.response()
                        _headers(response, current)
                        await response(scope, receive, send_secured)
                        return
                if current:
                    headers = MutableHeaders(scope=message)
                    headers["X-Binding-Generation"] = str(current.generation)
                    headers["X-Project-Binding-Id"] = current.project_binding_id
            await send_secured(message)

        try:
            peer = scope.get("client")
            try:
                loopback = peer and ipaddress.ip_address(peer[0]).is_loopback
            except ValueError:
                loopback = False
            h = request.headers
            if (
                not loopback
                or scope["scheme"] != self.scheme
                or h.getlist("host") != [self.host]
                or any(k == "forwarded" or k.startswith("x-forwarded-") for k in h)
                or ("origin" in h and h.getlist("origin") != [self.origin])
                or (request.method == "POST" and h.getlist("origin") != [self.origin])
            ):
                raise Fault(403)
            accepted = True
            if scope["query_string"] and (
                len(scope["query_string"]) > 4096 or not request.url.path.startswith("/v1/p/")
            ):
                raise Fault(400)
            await self.app(scope, receive, safe_send)
        except Exception as exc:
            if started:
                raise
            await mapped(exc).response()(scope, receive, safe_send)
        finally:
            WEB_DESTINATION.reset(token)


class ReadResponse(Response):
    """Keep preparation interruptible. Serialize final authorization and ASGI handoff."""

    def __init__(self, sessions, sid, session, prepare, object_read):
        super().__init__()
        self.sessions, self.sid, self.session = sessions, sid, session
        self.prepare, self.object_read = prepare, object_read

    async def __call__(self, scope, receive, send):
        store = self.sessions
        try:
            try:
                response, check = await run_in_threadpool(self.prepare)
            except Exception as exc:
                response = mapped(exc, object_read=self.object_read).response()
                check = None
            disclosure = Disclosure(self.sid, self.session, check, self.object_read)
            async with store.lock:
                scope["workbench.disclosure"] = disclosure
                try:
                    await response(scope, receive, send)
                finally:
                    del scope["workbench.disclosure"]
                outcome = "success" if response.status_code < 400 else "rejected"
                store.audit["aborted" if disclosure.aborted else outcome] += 1
        finally:
            store.finish_read(self.sid)


def create_app(
    *,
    registry=FORMAL_BINDING,
    read_service=bound_reader,
    clock=time.time,
    origin="http://127.0.0.1:8443",
    workers=1,
    launcher_pair=None,
    workflow_control=None,
    workflow_chat=None,
    verify_card_owner=None,
    rsi_worker=None,
):
    workers_check(workers)
    url = urlsplit(origin)
    if (
        url.scheme not in {"http", "https"}
        or url.hostname not in {"localhost", "127.0.0.1", "::1"}
        or url.username is not None
        or url.port == 0
        or url.netloc
        != (
            ("[::1]" if url.hostname == "::1" else url.hostname)
            + (f":{url.port}" if url.port is not None else "")
        )
        or origin != f"{url.scheme}://{url.netloc}"
    ):
        raise ValueError("Expected an exact loopback HTTP or HTTPS origin")
    cookie_name, pre_cookie = cookie_names(url.scheme)
    sessions = Sessions(clock)
    queries = Queries(registry, read_service, clock)

    @asynccontextmanager
    async def lifespan(app):
        workers_check(workers)
        owner = FileLock(
            Path(tempfile.gettempdir())
            / ("workbench-" + sha256(origin.encode()).hexdigest() + ".lock")
        )
        try:
            owner.acquire(timeout=0)
        except Timeout:
            raise RuntimeError("Workbench origin already has a worker") from None
        logger = logging.getLogger("uvicorn.access")
        access_filter = WorkbenchAccessFilter()
        logger.addFilter(access_filter)
        try:
            if rsi_worker is None:
                yield
            else:
                async with rsi_worker():
                    yield
        finally:
            logger.removeFilter(access_filter)
            owner.release()

    app = FastAPI(
        openapi_url=None, docs_url=None, redoc_url=None, lifespan=lifespan, redirect_slashes=False
    )
    app.state.sessions = sessions
    app.add_middleware(Boundary, origin=origin, sessions=sessions)

    @app.exception_handler(HTTPException)
    async def http_error(request, exc):
        return Fault(
            exc.status_code if exc.status_code in {400, 401, 403, 404, 405, 416} else 503
        ).response()

    def validate(session):
        try:
            pin = registry.resolve(session.project_id, session.grant.ownership_version)
        except Exception:
            raise Fault(401) from None
        read_service(session, pin, "session")

    def visible_projects(session):
        visible = []
        for project in session.grants:
            try:
                candidate = session if project == session.project_id else replace(session, project_id=project)
                validate(candidate)
            except (Fault, Rejection):
                if project == session.project_id:
                    raise
                continue
            visible.append(project)
        return visible

    @app.get("/session/pair")
    async def pair(request: Request):
        if launcher_pair is None:
            key, challenge = sessions.begin(request.client.host)
            nonce, csrf = challenge.nonce, challenge.csrf
        else:
            key, nonce, csrf = launcher_pair(request.client.host, request.cookies.get(pre_cookie))
        response = HTMLResponse(
            '<!doctype html><html lang="zh"><meta charset="utf-8"><title>工作台配对</title>'
            "<p>在本机启动器中确认此配对编号</p><code>" + escape(nonce) + "</code>"
            '<form method="post" action="/session/exchange"><label>一次性短码 '
            '<input name="code" autocomplete="one-time-code" required></label>'
            '<input type="hidden" name="csrf" value="' + escape(csrf) + '">'
            "<button>进入工作台</button></form></html>"
        )
        _cookie(response, pre_cookie, key, max_age=120)
        return response

    @app.post("/session/exchange")
    async def exchange(request: Request):
        sessions.rate(sessions._exchange_times, request.client.host, 10)
        data = await payload(request, form=True)
        if set(data) != {"code", "csrf"}:
            raise Fault(400)
        async with sessions.lock:
            sid, session = sessions.exchange(
                request.cookies.get(pre_cookie),
                request.client.host,
                data["csrf"],
                data["code"],
                request.cookies.get(cookie_name),
                validate,
            )
            response = RedirectResponse("/", status_code=303)
            _cookie(response, cookie_name, sid)
            _cookie(response, pre_cookie, "", max_age=0)
            _headers(response, session)
            return response

    @app.get("/v1/session")
    async def session_info(request: Request):
        sid = request.cookies.get(cookie_name)
        session = sessions.require(sid)
        projects = await run_in_threadpool(visible_projects, session)

        def recheck_projects():
            if visible_projects(session) != projects:
                raise Fault(409, "BINDING_CHANGED")

        request.scope["workbench.disclosure"] = Disclosure(sid, session, recheck_projects)
        response = JSONResponse(session.public(projects))
        if len(response.body) > 256 * 1024:
            raise Fault(413)
        return response

    async def change(request, *, switch):
        sid = request.cookies.get(cookie_name)
        data = await payload(request) if switch or sessions.lookup(sid) else {}
        async with sessions.lock:
            if switch or sessions.lookup(sid):
                session = sessions.require(sid)
                if request.headers.get("x-csrf-token") != session.csrf:
                    raise Fault(403)
                sessions.expected(session, request.headers)
                if (
                    type(data.get("expected_generation")) is not int
                    or data["expected_generation"] != session.generation
                ):
                    raise Fault(409, "BINDING_CHANGED")
                if switch:
                    if set(data) != {"project_id", "expected_generation"} or not isinstance(
                        data["project_id"], str
                    ):
                        raise Fault(400)
                    if data["project_id"] not in session.grants:
                        raise Fault(404)
                    try:
                        sessions.switch(sid, session, data["project_id"], validate)
                    except Fault as exc:
                        if exc.status == 401:
                            raise Fault(404) from None
                        raise
                    return Response(status_code=204)
                sessions.drop(sid)
            response = Response(status_code=204)
            # The UI logs out via fetch, whose destination does not identify its frame.
            _cookie(response, cookie_name, "", max_age=0, embedded=False)
            if url.scheme == "https":
                _cookie(response, cookie_name, "", max_age=0, embedded=True)
            return response

    @app.post("/session/project")
    async def project(request: Request):
        return await change(request, switch=True)

    @app.post("/session/logout")
    async def logout(request: Request):
        return await change(request, switch=False)

    def card_state(session, pid):
        from harness.services.mcp import scoped_path

        state = queries.resolveSnapshot(session, pid, None, "agents")
        root = state.reads.artifacts.root
        return state, scoped_path(root / "routing" / "rsi" / f"ownership-{state.pin.ownership_version}.json", root)

    def read(request, pid, kind, aid=None, *, relpath=None):
        sid = request.cookies.get(cookie_name)
        session = sessions.require(sid)
        if kind == "asset" or (kind == "knowledge" and relpath == "original") or (
            kind == "materials" and relpath == "source-pdf"
        ):
            if pid is not None and pid != session.project_id:
                raise Fault(404)
            pid = session.project_id
            # A native img request carries the session cookie and no custom binding headers.
            if (
                "x-project-binding-id" in request.headers
                or "x-binding-generation" in request.headers
            ):
                sessions.expected(session, request.headers)
        else:
            sessions.expected(session, request.headers)
        params = _pairs(request.query_params.multi_items())

        def catalog(session, state, row):
            result = workflow_control.catalog(session, state, row) if workflow_control else {"can_apply": False, "current": None}
            return dict(result, can_configure=bool(workflow_chat
                        and workflow_chat.matches(session.project_id, row["id"])))

        def prepare_material(session, pid):
            if relpath == "table-sources":
                from .material_table import prepare_table_sources

                return prepare_table_sources(queries, session, pid, params)
            if relpath == "table":
                from .material_table import prepare_material_table

                return prepare_material_table(queries, session, pid, params)
            if relpath == "views":
                from .chart_views import prepare_views

                return prepare_views(queries, session, pid, params)
            if relpath:
                from .dataset_adapters import prepare_datasets

                return prepare_datasets(queries, session, pid, relpath, params)
            return prepare_materials(queries, session, pid, params)

        def prepare():
            if kind == "material-imports":
                from .material_import_status import prepare_statuses
                return prepare_statuses(queries, session, pid, params)
            if kind == "materials" and "source_project" in params:
                if session.project_id != pid or not relpath:
                    raise Fault(404)
                source = params.pop("source_project")
                if source not in session.grants:
                    raise Fault(404)
                scoped = replace(session, project_id=source)
                def check_source(action):
                    try:
                        return action()
                    except Fault as exc:
                        if exc.status == 401:
                            raise Fault(403) from None
                        raise
                validate(session)
                result, check = check_source(lambda: prepare_material(scoped, source))
                def recheck_material():
                    validate(session)
                    check_source(check)
                return result, recheck_material
            if kind in {"card-instances", "card-review"}:
                from harness.services.lead.card_review import cards
                from .contracts import check_literals, check_public

                if params:
                    raise Fault(400)
                state, path = card_state(session, pid)
                pending = kind == "card-review"
                if pending and verify_card_owner is None:
                    raise Fault(403)
                items = cards(path, pending=pending)
                check_public(items)
                response = JSONResponse({"items": items})
                check_literals(response.body, state.reads)

                def recheck():
                    fresh, current_path = card_state(session, pid)
                    if fresh.pin != state.pin or path != current_path or cards(path, pending=pending) != items:
                        raise Fault(409)
                    check_literals(response.body, fresh.reads)
                return response, recheck
            if kind == "knowledge":
                return prepare_knowledge(queries, session, pid, relpath, aid, params)
            if kind in KINDS:
                return prepare_source(
                    queries, session, pid, kind, params, relpath,
                    workflow_catalog=catalog if workflow_control or workflow_chat else None,
                    assignment_row=getattr(workflow_chat, 'assignment_row', None),
                )
            if kind == "materials":
                return prepare_material(session, pid)
            if kind == "documents" and relpath is None and not params:
                return queries.prepare_project_file(
                    session, pid, kind, None, getattr(workflow_chat, "document_branch", None)
                )
            return queries.prepare(
                session, pid, kind, aid, params, request.headers, relpath=relpath
            )

        sessions.start_read(sid)
        return ReadResponse(
            sessions,
            sid,
            session,
            prepare,
            aid is not None,
        )

    @app.get("/api/asset/{ref_id}")
    async def asset(request: Request, ref_id: str):
        return read(request, None, "asset", relpath=ref_id)

    @app.get("/v1/p/{pid}/documents")
    async def documents(request: Request, pid: str):
        return read(request, pid, "documents")

    @app.get("/v1/p/{pid}/documents/{relpath:path}")
    async def document(request: Request, pid: str, relpath: str):
        return read(request, pid, "documents", relpath=relpath)

    @app.get("/v1/p/{pid}/knowledge/categories")
    async def knowledge_categories(request: Request, pid: str):
        return read(request, pid, "knowledge", relpath="categories")

    @app.get("/v1/p/{pid}/knowledge/entries")
    async def knowledge_entries(request: Request, pid: str):
        return read(request, pid, "knowledge", relpath="entries")

    @app.get("/v1/p/{pid}/knowledge/entry")
    async def knowledge_entry(request: Request, pid: str):
        return read(request, pid, "knowledge", relpath="entry")

    @app.get("/v1/p/{pid}/knowledge/original")
    async def knowledge_original(request: Request, pid: str):
        return read(request, pid, "knowledge", relpath="original")

    @app.get("/v1/p/{pid}/knowledge/overview")
    async def knowledge_overview(request: Request, pid: str):
        return read(request, pid, "knowledge", relpath="overview")

    @app.get("/v1/p/{pid}/knowledge/items")
    async def knowledge_items(request: Request, pid: str):
        return read(request, pid, "knowledge", relpath="items")

    @app.get("/v1/p/{pid}/knowledge/items/{item_id}")
    async def knowledge_detail(request: Request, pid: str, item_id: str):
        return read(request, pid, "knowledge", item_id, relpath="detail")

    @app.get("/v1/p/{pid}/knowledge/search")
    async def knowledge_search(request: Request, pid: str):
        return read(request, pid, "knowledge", relpath="search")

    @app.get("/v1/p/{pid}/knowledge/recall")
    async def knowledge_recall(request: Request, pid: str):
        return read(request, pid, "knowledge", relpath="recall")

    @app.get("/v1/p/{pid}/review")
    async def review(request: Request, pid: str):
        return read(request, pid, "knowledge", relpath="review")

    @app.get("/v1/p/{pid}/review/history")
    async def review_history(request: Request, pid: str):
        return read(request, pid, "knowledge", relpath="history")

    @app.get("/v1/p/{pid}/agents/{view}")
    async def agents(request: Request, pid: str, view: str):
        return read(request, pid, "agents", relpath=view)

    @app.get("/v1/p/{pid}/material-imports")
    async def material_imports(request: Request, pid: str):
        return read(request, pid, "material-imports")

    @app.get("/v1/p/{pid}/workflows")
    async def workflows(request: Request, pid: str):
        return read(request, pid, "agents", relpath="workflows")

    @app.post("/v1/p/{pid}/workflow-configuration")
    @app.post("/v1/p/{pid}/workflow-bindings")
    async def apply_workflow(request: Request, pid: str):
        if workflow_control is None and not (workflow_chat and request.url.path.endswith("/workflow-configuration")):
            raise Fault(404)
        from hmac import compare_digest
        from pydantic import ValidationError

        from harness.services.lead.workflows import Switch
        from .run_graph import projection

        if request.headers.get("origin") != origin:
            raise Fault(403)
        data = await payload(request)
        configure = request.url.path.endswith("/workflow-configuration")
        field = "workflow_id" if configure else "switch"
        if set(data) != {"run_id", field} or not isinstance(data["run_id"], str):
            raise Fault(400)
        if configure:
            if not isinstance(data[field], str):
                raise Fault(400)
            if not workflow_chat or not workflow_chat.matches(pid, data["run_id"]):
                raise Fault(403)
        else:
            try:
                switch = Switch.model_validate(data["switch"])
            except ValidationError:
                raise Fault(400) from None
        async with sessions.lock:
            session = sessions.require(request.cookies.get(cookie_name))
            sessions.expected(session, request.headers)
            if session.project_id != pid or not compare_digest(
                request.headers.get("x-csrf-token", "").encode(), session.csrf.encode()
            ):
                raise Fault(403)
            state = queries.resolveSnapshot(session, pid, None, "agents")

            def apply(session, state, row):
                try:
                    if configure:
                        from uuid import UUID, uuid4
                        try:
                            request_id = str(UUID(request.headers["x-request-id"])) if "x-request-id" in request.headers else str(uuid4())
                        except ValueError:
                            raise Fault(400) from None

                        from harness.services.lead.workflows import WORKFLOWS
                        if data[field] == "design-new":
                            from llm_materials.routing.codex_policy import Persona
                            workflow_chat.queue(dict(request_id=request_id, action="design-new", project_id=pid,
                                historical_run=row["id"], roles=[role.value for role in Persona]))
                            return {"binding": {"status": "queued", "run_id": row["id"], field: data[field]}}
                        definition = WORKFLOWS.get(data[field])
                        if definition is None or data[field] == "dual-research":
                            raise Fault(400)
                        if workflow_control and workflow_control.catalog(session, state, row)["can_apply"]:
                            draft = workflow_control.draft_switch(session, state, row, data[field], request_id)
                        else:
                            # A paired owner can ask their chat to configure a new assignment.
                            # The archive supplies context only and confers no write grant.
                            draft = dict(project_id=pid, historical_run=row["id"], workflow=definition.label,
                                         seats=list(definition.model_seats), task_ref=row.get("task_ref"),
                                         instruction=("请按当前委托核对各角色的模型与宿主回执，列出仍缺失的路由。"
                                                      if row.get("task_ref") else
                                                      "请先建立或定位本对话的可写委托，列出可用模型。历史运行仅供参考。"))

                        from harness.services.lead.workflow_control import assignment_model_preferences
                        prefs = assignment_model_preferences(state.pin, row["id"])
                        if prefs:
                            draft["project_model_preferences"] = prefs
                        workflow_chat.queue(dict(draft, request_id=request_id))
                        return {"binding": {"status": "queued", "run_id": row["id"], field: data[field]}}
                    return {"binding": workflow_control.apply(session, state, row, switch)}
                except ValueError as exc:
                    code = str(exc)
                    if code == "WORKFLOW_NOT_AUTHORIZED":
                        raise Fault(403) from None
                    tag, _, seat = code.partition(":")
                    if tag == "MODEL_ROUTE_UNAVAILABLE" and seat:
                        raise Fault(409, tag) from None
                    if (
                        tag.startswith(("WORKFLOW_", "MODEL_"))
                        or tag in {"PEERS_REQUIRE_DIFFERENT_MODELS", "INDEPENDENCE_UNVERIFIED"}
                    ) and tag.isascii() and tag.isupper():
                        raise Fault(409, tag) from None
                    raise Fault(409, "WORKFLOW_APPLY_FAILED") from None

            result = await run_in_threadpool(
                lambda: projection(session, state, "workflows", {"run_id": data["run_id"]},
                                   workflow_catalog=apply, assignment_row=getattr(workflow_chat, "assignment_row", None))["binding"]
            )
        return JSONResponse(result)

    @app.post("/v1/p/{pid}/material-intake")
    async def material_intake(request: Request, pid: str):
        from hmac import compare_digest
        from uuid import UUID
        from subprocess import SubprocessError

        if request.headers.get("origin") != origin:
            raise Fault(403)
        if await payload(request) != {}:
            raise Fault(400)
        try:
            request_id = str(UUID(request.headers.get("x-request-id", "")))
        except ValueError:
            raise Fault(400) from None
        async with sessions.lock:
            session = sessions.require(request.cookies.get(cookie_name))
            sessions.expected(session, request.headers)
            if session.project_id != pid or not compare_digest(
                request.headers.get("x-csrf-token", "").encode(), session.csrf.encode()
            ):
                raise Fault(403)
            queries.resolveSnapshot(session, pid, None, "materials")
            if not workflow_chat or workflow_chat.project != pid:
                raise Fault(409, "CHAT_NOT_BOUND")
            try:
                await run_in_threadpool(workflow_chat.queue, dict(
                    request_id=request_id, project_id=pid, action="material-intake"))
            except (ValueError, RuntimeError, OSError, SubprocessError):
                raise Fault(503, "CHAT_DELIVERY_UNCONFIRMED") from None
        return JSONResponse(dict(status="queued", request_id=request_id))

    @app.get("/v1/p/{pid}/literature")
    async def literature(request: Request, pid: str):
        return read(request, pid, "literature")

    @app.get("/v1/p/{pid}/tools")
    async def tools(request: Request, pid: str):
        return read(request, pid, "tools")

    @app.get("/v1/p/{pid}/card-instances")
    async def card_instances(request: Request, pid: str):
        return read(request, pid, "card-instances")

    @app.get("/v1/p/{pid}/card-review")
    async def card_review(request: Request, pid: str):
        return read(request, pid, "card-review")

    @app.post("/v1/p/{pid}/card-supplements")
    @app.post("/v1/p/{pid}/card-review")
    async def decide_card(request: Request, pid: str):
        import re
        from hmac import compare_digest
        from harness.services.lead.card_review import cards, decide

        if verify_card_owner is None or request.headers.get("origin") != origin:
            raise Fault(403)
        data = await payload(request)
        supplement = request.url.path.endswith("/card-supplements")
        field = "note" if supplement else "outcome"
        if (set(data) != {"digest", field} or not isinstance(data["digest"], str)
                or not re.fullmatch("[0-9a-f]{64}", data["digest"])
                or not isinstance(data[field], str)
                or (not supplement and data[field] not in ("approved", "rejected"))
                or (supplement and not 1 <= len(data[field].strip()) <= 2000)):
            raise Fault(400)
        session = sessions.require(request.cookies.get(cookie_name))

        def current():
            if sessions.require(request.cookies.get(cookie_name)) is not session:
                raise Fault(409, "BINDING_CHANGED")
            sessions.expected(session, request.headers)
            if pid != session.project_id or not compare_digest(
                    request.headers.get("x-csrf-token", "").encode(), session.csrf.encode()):
                raise Fault(403)
            return card_state(session, pid)

        state, path = current()
        def reauthorize():
            fresh, fresh_path = current()
            if fresh.pin != state.pin or fresh_path != path:
                raise Fault(409, "BINDING_CHANGED")

        if supplement:
            from harness.services.lead.card_review import propose_note
            from .contracts import check_public, check_literals

            note = data["note"].strip()
            try:
                check_public(note)
                check_literals(note.encode(), state.reads)
                async with sessions.lock:
                    result = await run_in_threadpool(lambda: propose_note(path, data["digest"], note,
                        {"project_id": pid, "ownership_version": state.pin.ownership_version},
                        reauthorize=reauthorize))
            except ValueError:
                raise Fault(409, "CARD_CHANGED_OR_INVALID_NOTE") from None
            return JSONResponse(result)
        digest, outcome = data["digest"], data["outcome"]
        row = next((item["proposal"] for item in cards(path, pending=True)
                    if item["proposal"]["candidate_id"] == digest), None)
        if row is None:
            raise Fault(409, "CARD_NO_LONGER_PENDING")
        verb = "批准入库" if outcome == "approved" else "拒绝入库"
        message = f"{verb} · {pid} · 第{row['version']}版 · {digest}"
        if not await run_in_threadpool(verify_card_owner, session.principal, state.reads.artifacts.root, message):
            raise Fault(403, "HUMAN_VERIFICATION_REQUIRED")

        async with sessions.lock:
            try:
                receipt = await run_in_threadpool(lambda: decide(path, digest, outcome, session.principal,
                                                                 expected=row, reauthorize=reauthorize))
            except ValueError:
                raise Fault(409, "CARD_CHANGED") from None
        return JSONResponse(receipt)

    @app.get("/v1/p/{pid}/jobs")
    async def jobs(request: Request, pid: str):
        return read(request, pid, "jobs")

    @app.get("/v1/p/{pid}/materials/{view}")
    async def material_dataset(request: Request, pid: str, view: str):
        if view not in {"datasets", "describe", "chart", "point", "source-pdf", "views", "table", "table-sources"}:
            raise Fault(404)
        return read(request, pid, "materials", relpath=view)

    @app.get("/v1/p/{pid}/materials")
    async def materials(request: Request, pid: str):
        return read(request, pid, "materials")

    @app.get("/v1/p/{pid}/reports")
    async def reports(request: Request, pid: str):
        return read(request, pid, "report")

    @app.get("/v1/p/{pid}/results")
    async def results(request: Request, pid: str):
        return read(request, pid, "results")

    @app.get("/v1/p/{pid}/evidence/summary")
    async def evidence(request: Request, pid: str):
        return read(request, pid, "evidence")

    @app.get("/v1/p/{pid}/artifacts/{aid}")
    async def metadata(request: Request, pid: str, aid: str):
        return read(request, pid, "metadata", aid)

    @app.get("/v1/p/{pid}/artifacts/{aid}/content")
    async def content(request: Request, pid: str, aid: str):
        return read(request, pid, "content", aid)

    app.mount("/", StaticFiles(directory=Path(__file__).with_name("ui") / "dist", html=True))
    return app
