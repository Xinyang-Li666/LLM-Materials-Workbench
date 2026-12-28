"""Launch the S3 workbench under the registered project's local OS owner."""

import argparse
import json
import os
import secrets
import subprocess
import sys
import threading
import time
import webbrowser
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

import uvicorn
from llm_materials.config.models import KnowledgeConfig
from llm_materials.knowledge.scicrucible import (
    SciCrucibleBinding,
    SciCrucibleClient,
    resolve_scicrucible_binding,
)
from llm_materials.storage.index import SCICRUCIBLE_CREDENTIAL_PREFIX
from llm_materials.storage.layout import StorageLayout
from starlette.datastructures import MutableHeaders
from starlette.middleware import Middleware
from starlette.requests import Request
from starlette.responses import RedirectResponse, Response

from harness.services.formal_read_registry import FormalReadRegistry, _object, _snapshot
from harness.services.mcp import CallContext, ProjectAccess, Rejection, scoped_path
from harness.services.mcp.deployment_bindings import create_project_server
from harness.services.mcp.first_release_bound_read import BoundReadBinding
from harness.services.mcp.first_release_lead import LeadBinding
from harness.services.mcp.real_bindings import _check_read_inputs
from harness.services.mcp.scicrucible_tools import SourceScope
from harness.services.mcp.workbench_queries import WorkbenchReads

from .app import _cookie, create_app, workers_check
from .contracts import Fault
from .local_tls import HOST, certificate_paths, local_principal, path_owner
from .queries import Delegation
from .session import SESSION_LIFETIME, Grant, cookie_names

PROJECT = "workbench-example-project"
WORKSPACE = "llm-materials"
SCOPES = frozenset({"project:read", "scicrucible:read"})
WORKBENCH_BINDING = Path(__file__).resolve().parents[2] / ".runtime/workbench-binding.json"


class WorkbenchRegistry(FormalReadRegistry):
    """Read the desktop launcher's nested single pin as a formal registration."""

    def _read(self):
        try:
            data = self._checked_path().read_bytes()
            row = json.loads(data, object_pairs_hook=_object)
            config = row.get("config") if isinstance(row, dict) else None
            if not isinstance(config, dict) or "state_root" not in config:
                return data, _snapshot(row, source_bytes=data)

            # Identity belongs to the wrapper. Read policy and sources belong to config.
            metadata = {
                "project_id",
                "ownership_version",
                "config",
                "python",
                "repository",
                "session_id",
                "session_created_at",
                "session_cwd",
            }
            if (
                config.get("access_mode") != "read_only"
                or row.keys() - metadata
                or config.keys() & (metadata | {"revision", "bindings"})
            ):
                raise ValueError("Invalid workbench registration")
            # Keep the nested view for desktop-aware readers and expose the same
            # fields to formal readers. Validate the effective row on every read.
            return data, _snapshot(row | config)
        except (OSError, ValueError, RuntimeError, Rejection):
            raise Rejection("ACCESS_DENIED", "workbench:registry") from None


def workbench_registry():
    return WorkbenchRegistry(
        Path(os.environ.get("MATERIALS_FORMAL_READ_REGISTRY", WORKBENCH_BINDING))
    )


FORMAL_BINDING = workbench_registry()


class LocalOwner:
    """Check the OS owner and live S3 identity on each W4 authorization."""

    def __init__(self, registry, pin, principal, credential):
        self.registry, self.pin, self.principal = registry, pin, principal
        self.root = StorageLayout(pin.state_root).project_dir(pin.project_id)
        key = SCICRUCIBLE_CREDENTIAL_PREFIX + pin.project_id
        self.server = create_project_server(
            state_root=pin.state_root,
            project_id=pin.project_id,
            binding_version=pin.ownership_version,
            read_entry=lambda requested: credential if requested == key else None,
        )

    def resolve(self, selector):
        pin = self.pin
        expected = dict(
            schema_version=1,
            workspace_id=WORKSPACE,
            project_id=pin.project_id,
            expected_binding_version=pin.ownership_version,
        )
        root = scoped_path(self.root, pin.state_root)
        if (
            selector != expected
            or self.registry.resolve(pin.project_id, pin.ownership_version).as_dict() != pin.as_dict()
            or path_owner(root) != self.principal
        ):
            raise Rejection("ACCESS_DENIED", "workbench:local-owner")
        # The S3 reader checks the authoritative event chain and archived state.
        reads = WorkbenchReads(
            pin.project_id, pin.ownership_version, server=self.server, artifacts=None
        )
        identity = reads.project_read("identity", "local-owner")
        # OS volume and file ID identify this concrete local storage instance.
        info = pin.state_root.stat()
        return dict(
            schema_version=1,
            status="resolved",
            project_id=pin.project_id,
            workspace_id=WORKSPACE,
            binding_version=identity["version"],
            binding_ref=identity["resource_ref"],
            authoritative_project_root=str(root),
            owner_kernel="llm_materials",
            instance_id=f"local-{info.st_dev:x}-{info.st_ino:x}",
            access_mode="read_only",
        )


class LocalReadLease:
    """Issue a short-lived process-local credential against the live authority."""

    def __init__(self, owner, binding, scopes=SCOPES):
        self.owner, self.binding, self.scopes = owner, binding, scopes
        self.lock = threading.Lock()
        self.bearer = None
        self.context = None

    def read(self):
        with self.lock:
            if self.context is None or self.context.expires_at <= datetime.now(UTC):
                binding = self.binding
                binding.check_current(self.owner.resolve(binding.selector()))
                lead = binding.lead
                self.context = CallContext(
                    lead.workspace_id,
                    lead.project_id,
                    lead.instance_id,
                    lead.session_id,
                    lead.principal_role,
                    self.scopes,
                    datetime.now(UTC) + timedelta(minutes=15),
                )
                self.bearer = secrets.token_hex(32)
            return self.bearer

    def verify(self, value):
        with self.lock:
            if (
                self.context is not None
                and self.context.expires_at > datetime.now(UTC)
                and secrets.compare_digest(value, self.bearer)
            ):
                return self.context
            return None


def _project_grant(registry, pin, principal, instance):
    project = pin.project_id
    lead = LeadBinding(WORKSPACE, project, instance, str(uuid4()), "research_lead")
    bearer = secrets.token_hex(32)
    owner = LocalOwner(registry, pin, principal, bearer)
    current = owner.resolve(
        dict(
            schema_version=1,
            workspace_id=WORKSPACE,
            project_id=project,
            expected_binding_version=pin.ownership_version,
        )
    )
    binding = BoundReadBinding(
        lead,
        current["binding_ref"],
        pin.ownership_version,
        owner.root,
        current["owner_kernel"],
        current["instance_id"],
    )
    binding.check_current(current)
    config = pin.as_dict()
    evidence = config.get("evidence")
    scopes = frozenset({"project:read"})
    datasets = frozenset()
    scicrucible = SciCrucibleBinding(
        root=None, python=Path(sys.executable), source="offline", status="unavailable"
    )
    if evidence is not None:
        source_root = Path(evidence["root"])
        dataset = scoped_path(source_root / evidence["dataset"], source_root)
        knowledge = KnowledgeConfig(
            scicrucible_project_root=source_root, scicrucible_python=evidence.get("python")
        )
        scicrucible = resolve_scicrucible_binding(knowledge)
        datasets = frozenset({dataset})
        scopes = SCOPES
    client = SciCrucibleClient(scicrucible)
    read_lease = LocalReadLease(owner, binding, scopes)
    lease = Delegation(
        principal,
        binding,
        ProjectAccess(owner),
        client,
        SourceScope("workflow:source", datasets, check_read_inputs=_check_read_inputs),
        read_lease.read,
        read_lease.verify,
        protected_literals=(bearer.encode(),),
    )
    authority = (
        binding.owner_instance_id,
        str(binding.authoritative_root),
        binding.binding_ref,
        sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
    )
    label = config.get("project_label")
    return Grant(
        pin.ownership_version, scopes, frozenset(config.get("artifacts", {})), lease, authority,
        legacy_documents=project == PROJECT,
        project_label=(label["name"], label["group"]) if label is not None else None,
    )


def formal_grant(registry=FORMAL_BINDING):
    principal = local_principal()
    instance = str(uuid4())
    grants = {}
    for pin in registry.snapshot().pins:
        try:
            grants[pin.project_id] = _project_grant(registry, pin, principal, instance)
        except Rejection:
            continue
    if not grants:
        raise Rejection("ACCESS_DENIED", "workbench:local-owner")
    return dict(
        principal=principal,
        workspace_id=WORKSPACE,
        project_id=PROJECT if PROJECT in grants else next(iter(grants)),
        launcher=instance,
        grants=grants,
        expires_at=time.time() + SESSION_LIFETIME,
    )


class StartupPair:
    """A trusted launch offers one browser the pre-issued challenge on this origin."""

    def __init__(self):
        self.key = None
        self.claimed = False

    def issue(self, sessions, grant):
        key, challenge = sessions.begin(HOST)
        code = sessions.issue(challenge.nonce, **grant)
        self.key, self.nonce, self.csrf = key, challenge.nonce, challenge.csrf
        self.expires = challenge.expires
        return challenge.nonce, code

    def claim(self, source, cookie):
        # Synchronous handoff within the single ASGI loop (no await between test and claim).
        if (
            source != HOST
            or self.key is None
            or time.time() >= self.expires
            or self.claimed
            and cookie != self.key
        ):
            raise Fault(403, "RESTART_LAUNCHER_TO_PAIR")
        self.claimed = True
        return self.key, self.nonce, self.csrf


@contextmanager
def terminal():
    # Write directly to the controlling terminal, even when stdout/stderr go to a log.
    device = "CONOUT$" if os.name == "nt" else "/dev/tty"
    with open(device, "w", encoding="utf-8", buffering=1) as stream:
        yield stream


class WorkbenchServer(uvicorn.Server):
    async def startup(self, sockets=None):
        await super().startup(sockets=sockets)
        if self.started:
            self.on_ready()


class LauncherBrowser:
    """Handle the launcher's fixed URL inside the app's loopback and origin checks."""

    def __init__(self, app, sessions):
        self.app, self.sessions = app, sessions

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        request = Request(scope)
        landing = scope["path"] == "/" and request.method == "GET"
        exchange = scope["path"] == "/session/exchange" and request.method == "POST"
        if not (landing or exchange):
            return await self.app(scope, receive, send)
        cookie_name, _ = cookie_names(scope["scheme"])
        sid = request.cookies.get(cookie_name)
        if landing and self.sessions.lookup(sid) is None:
            return await RedirectResponse("/session/pair", status_code=303)(scope, receive, send)

        async def persistent_cookie(message):
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                if landing and message["status"] == 200:
                    # Refresh on visits for browsers which cap the cookie lifetime.
                    cookie = Response()
                    _cookie(cookie, cookie_name, sid, max_age=SESSION_LIFETIME)
                    headers.append("set-cookie", cookie.headers["set-cookie"])
                elif exchange and message["status"] == 303:
                    cookies = headers.getlist("set-cookie")
                    del headers["set-cookie"]
                    for cookie in cookies:
                        if cookie.startswith(cookie_name + "="):
                            cookie += f"; Max-Age={SESSION_LIFETIME}"
                        headers.append("set-cookie", cookie)
            await send(message)

        await self.app(scope, receive, persistent_cookie)


class WorkflowChat:
    """The owner binds one project/run to the originating desktop conversation."""

    def __init__(self, project, run, thread, registry=None, pin=None):
        from uuid import UUID
        self.project, self.initial_run, self.thread = project, run, str(UUID(thread))
        self.registry, self.pin = registry, pin

    def active(self):
        if self.pin is None:
            return None
        from .workflow_assignment import active_assignment
        if self.registry.resolve(self.project, self.pin.ownership_version) != self.pin:
            raise ValueError("WORKFLOW_BINDING_CHANGED")
        return active_assignment(self.pin, self.thread)

    @property
    def run(self):
        active = self.active()
        return active["task_ref"] if active else self.initial_run

    def matches(self, project, run):
        return (project, run) == (self.project, self.run)

    def document_branch(self, session, state):
        if session.project_id != self.project or self.pin is None:
            return None
        if self.pin != state.pin:
            raise ValueError("WORKFLOW_BINDING_CHANGED")
        from .workflow_assignment import assignment
        run = self.run
        if not run.startswith("workflow-task-"):
            return None
        record = assignment(state.pin, self.thread, task_ref=run)
        if not record or record["owner"] != session.principal:
            raise ValueError("WORKFLOW_OWNER_MISMATCH")
        return record.get("branch_id")

    def assignment_row(self, session, state):
        if session.project_id != self.project:
            return None
        active = self.active()
        run = active["task_ref"] if active else self.initial_run
        if not run.startswith("workflow-task-"):
            return None
        from .workflow_assignment import assignment
        record = assignment(state.pin, self.thread, task_ref=run)
        if not record or record["task_ref"] != run or record["owner"] != session.principal:
            return None
        from .workflow_handoff import read_handoffs
        from harness.services.lead.workflow_control import assignment_model_preferences
        from .workflow_round import rounds, select
        history=rounds(state.pin,record)
        def load_round(rid):
            return read_handoffs(state.pin,select(state.pin,record,rid))
        return dict(id=run, task_ref=run, label=record["objective"], round_rows=history, load_round=load_round, skip_review=bool(active and active["skip_review"]),
                    handoffs=[] if history else read_handoffs(state.pin, record), preferences=assignment_model_preferences(state.pin, run))

    def queue(self, draft):
        import shutil
        import subprocess
        executable = shutil.which("codex.exe" if os.name == "nt" else "codex")
        if not executable:
            raise RuntimeError("Codex CLI unavailable")
        message = ("工作台申请切换当前委托的工作流。请展示各 Agent 可选模型和推荐组合，"
                   "等我确认后用工作流绑定接口应用，并核对绑定回执。配置草稿如下。\n"
                   + json.dumps(draft, ensure_ascii=False))
        if draft.get("action") == "design-new":
            message = ("工作台发起新增工作流设计。先问我这套流程要解决什么、最终交付什么。"
                       "根据目标从以下现有角色中选择并排列，给出串行步骤、并行分工、交接内容和结束条件。"
                       "可选复盘单列。让我用自然语言调整顺序、增减角色和命名。"
                       "先交付我确认的流程草案；设计期间不绑定运行、不派工。\n"
                       + json.dumps(draft, ensure_ascii=False))
        if draft.get("action") == "material-intake":
            message = (
                f"工作台发起材料数据库建库讨论。当前项目为 {self.project}。"
                "请先问我要摄入的 PDF 文件夹路径、库名和目标物性，引导我把新文献集中到一个文件夹。"
                "按 docs/operations/material-dataset-intake.md 使用 scripts/dev/material_dataset_intake.py。"
                "清点 PDF 并去重，若与已有库重合，询问追加还是新建。"
                "使用项目已有 Forge Extract 提取代表性论文，给出带页码或表图出处的真实样表。"
                "等我在本对话确认字段，再批量提取并按现有材料记录标准整理；保留原值、单位和来源，"
                "未报告留空，按文献和观测去重，支持失败重试。按实际完成情况报告进度，"
                "验证后登记数据集供材料库读取，画图配置由本对话决定。"
            )
        import sqlite3
        from contextlib import closing
        from uuid import UUID
        request_id = str(UUID(draft["request_id"]))
        directory = Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "LLM-Materials" / "workflow-requests"
        directory.mkdir(parents=True, exist_ok=True)
        scope = json.dumps([self.project, self.run, self.thread, request_id])
        digest = sha256(message.encode()).hexdigest()
        with closing(sqlite3.connect(directory / "queue.sqlite3")) as db:
            with db:
                db.execute("CREATE TABLE IF NOT EXISTS requests (id TEXT PRIMARY KEY, digest TEXT, status TEXT)")
                inserted = db.execute("INSERT OR IGNORE INTO requests VALUES (?, ?, 'unknown')", (scope,digest))
                if not inserted.rowcount:
                    prior, status = db.execute("SELECT digest,status FROM requests WHERE id=?", (scope,)).fetchone()
                    if prior != digest:
                        raise ValueError("WORKFLOW_REPLAY_CONFLICT")
                    if status == "queued":
                        return
                    raise ValueError("WORKFLOW_DELIVERY_UNKNOWN")
            self._deliver(executable, message)
            with db:
                db.execute("UPDATE requests SET status='queued' WHERE id=?", (scope,))

    def _deliver(self, executable, message):
        import subprocess
        subprocess.run([executable, "queue", "--thread", self.thread, "--message", message, "--resume"],
                       timeout=20, check=True, capture_output=True)


def start_local_memory(registry, console):
    # Only the local developer binding owns these existing services and data roots.
    if os.name != "nt" or registry.path.resolve() != WORKBENCH_BINDING.resolve():
        return
    if not any(pin.as_dict().get("memory") for pin in registry.snapshot().pins):
        return
    repo = WORKBENCH_BINDING.parent.parent
    script = repo / "harness/ops/start-perovskite-memory.ps1"
    if not script.is_file():
        return
    powershell = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    try:
        subprocess.run(
            [str(powershell), "-NoProfile", "-NonInteractive", "-File", str(script)],
            cwd=repo, check=True, timeout=150,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError):
        print("记忆服务未就绪，工作台仍会启动。请查看 PostgreSQL 和 Qdrant 的启动日志。",
              file=console, flush=True)


def launch(
    port, cert, key, fingerprint, console, *,
    browser=True, reset_sessions=False, workflow_control=None, rsi_worker=None, workflow_chat=None,
    start_memory=False,
):
    """Start the reader and optionally mount an owner-supplied workflow controller.

    The formal read registry remains the authority for browser pairing. An
    in-process controller must independently resolve workflow write grants.
    """
    workers_check(1)
    if not 1 <= port <= 65535:
        raise ValueError("端口须在 1–65535 范围内")
    scheme, default_port = ("https", 443) if cert is not None else ("http", 80)
    origin = f"{scheme}://{HOST}" + (f":{port}" if port != default_port else "")
    url = origin + "/"
    registry = FORMAL_BINDING
    grant = formal_grant(registry)
    if start_memory:
        start_local_memory(registry, console)
    pair = StartupPair()
    def verify_card_owner(principal, root, message):
        from .card_verification import verify_owner
        return principal == local_principal() == path_owner(root) and verify_owner(message)

    app = create_app(
        registry=registry,
        origin=origin,
        launcher_pair=pair.claim,
        workflow_control=workflow_control,
        workflow_chat=workflow_chat,
        verify_card_owner=verify_card_owner if os.name == "nt" else None,
        **({"rsi_worker": rsi_worker} if rsi_worker is not None else {}),
    )
    app.user_middleware.append(Middleware(LauncherBrowser, sessions=app.state.sessions))
    server = WorkbenchServer(
        uvicorn.Config(
            app,
            host=HOST,
            port=port,
            workers=1,
            ssl_certfile=str(cert) if cert else None,
            ssl_keyfile=str(key) if key else None,
            proxy_headers=False,
            access_log=False,
            ws="none",
        )
    )

    def ready():
        app.state.sessions.restore(origin, grant, reset=reset_sessions)
        nonce, code = pair.issue(app.state.sessions, grant)
        certificate_note = f"请核对证书 SHA-256 {fingerprint}\n" if cert else ""
        print(
            f"正式只读绑定 {grant['project_id']}\n{certificate_note}"
            f"打开工作台（首次访问时核对配对编号并输入短码）\n{url}\n"
            f"配对编号 {nonce}\n一次性短码 {code}（120 秒内有效）\n"
            "需要重新配对时按 Ctrl+C 后重新启动。",
            file=console,
            flush=True,
        )
        if browser:
            try:
                webbrowser.open(url)
            except (OSError, webbrowser.Error):
                print("请在浏览器中手动打开上述地址。", file=console)

    server.on_ready = ready
    server.run()
    if not server.started:
        raise RuntimeError("工作台启动失败，请检查端口与单 worker 配置")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8443)
    parser.add_argument("--https", action="store_true", help="使用本机 TLS 证书启动 HTTPS")
    parser.add_argument("--cert-dir", type=Path)
    parser.add_argument("--cert", type=Path)
    parser.add_argument("--key", type=Path)
    parser.add_argument("--workflow-chat", nargs=2, metavar=("PROJECT", "RUN"),
                        help="将指定项目和运行的模型配置请求发回启动此工作台的 Codex 对话")
    parser.add_argument("--workflow-hosts", type=Path, help="Owner-verified CLI receipt manifest for this assignment")
    parser.add_argument("--private-pin", type=Path, help="启动时按独立的本机可信配置同步已批准的私有快照")
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--reset-sessions", action="store_true", help="启动时撤销此地址的所有配对")
    args = parser.parse_args(argv)
    try:
        workers_check(1)
        if args.https or args.cert_dir or args.cert or args.key:
            cert, key, fingerprint = certificate_paths(args.cert_dir, args.cert, args.key)
        else:
            cert = key = fingerprint = None
        if args.private_pin:
            from harness.services.private_release import sync_local
            if FORMAL_BINDING.path.resolve() == WORKBENCH_BINDING.resolve():
                raise ValueError("私有快照接入需要显式指定独立的只读登记表")
            try:
                result = sync_local(FORMAL_BINDING, args.private_pin)
            except (KeyError, TypeError, ValueError, OSError, Rejection) as exc:
                raise ValueError("私有快照核验失败，请检查批准状态、文件摘要、项目和当前登记版本") from exc
            print("私有资料已核验", result["version"], result["sha256"][:12])
        workflow_chat = None
        if args.workflow_chat:
            thread = os.environ.get("CODEX_THREAD_ID")
            if not thread:
                raise ValueError("工作台必须从目标 Codex 对话启动")
            workflow_chat = WorkflowChat(*args.workflow_chat, thread)
        control = None
        if workflow_chat and workflow_chat.run.startswith("workflow-task-"):
            pin = next((p for p in FORMAL_BINDING.snapshot().pins if p.project_id == workflow_chat.project), None)
            if pin is None:
                raise ValueError("WORKFLOW_PROJECT_UNKNOWN")
            workflow_chat = WorkflowChat(workflow_chat.project, workflow_chat.run, workflow_chat.thread,
                                         registry=FORMAL_BINDING, pin=pin)
            from .owner_workflow import ActiveWorkflowControl
            control = ActiveWorkflowControl(FORMAL_BINDING, pin, workflow_chat, args.workflow_hosts)
        elif args.workflow_hosts:
            raise ValueError("WORKFLOW_ASSIGNMENT_REQUIRED")
        with terminal() as console:
            launch(
                args.port,
                cert,
                key,
                fingerprint,
                console,
                browser=not args.no_browser,
                workflow_chat=workflow_chat, workflow_control=control,
                reset_sessions=args.reset_sessions,
                start_memory=True,
            )
    except Rejection:
        parser.exit(1, "无法核实 S3 正式只读绑定。请用登记项目的本机所有者账户启动。\n")
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(1, f"启动失败：{exc}\n")


if __name__ == "__main__":
    main()
