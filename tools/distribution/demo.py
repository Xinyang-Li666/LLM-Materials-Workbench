"""Launch and verify a synthetic workbench project in an isolated instance."""

import argparse
from contextlib import contextmanager
from hashlib import sha256
from http.cookiejar import CookieJar
import json
import os
from pathlib import Path
from queue import Empty, Queue
import re
import subprocess
import sys
from threading import Thread
from urllib.parse import quote, urlencode
from urllib.request import build_opener, HTTPCookieProcessor, ProxyHandler, Request

ROOT = Path(__file__).resolve().parents[2]
PROJECT = "release-demo"
REPORT = "研究主报告.md"
SOURCE = "数据出处.md"
VALUE = "DEMO-001 | 3.25 W/(m·K)"
REPORT_TEXT = (
    "# 材料科研工作台演示\n\n"
    "本课题只使用合成数据，用于检查部署和来源回查。\n\n"
    "| 记录 | 合成热导率 | 出处 |\n"
    "| --- | --- | --- |\n"
    "| DEMO-001 | 3.25 W/(m·K) | [打开数据出处](数据出处.md#L3) |\n"
)
SOURCE_TEXT = "# 合成数据出处\n\nDEMO-001 | 3.25 W/(m·K)\n"


def inside(root, name):
    path = root / name
    if path.resolve() != path or (path.is_file() and path.stat().st_nlink != 1):
        raise ValueError("演示目录包含重解析路径或共享文件")
    return path


def install_file(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("xb") as stream:
            stream.write(data)
    except FileExistsError:
        if path.read_bytes() != data:
            raise ValueError("既有演示文件不同，保留原文件，请另选实例目录") from None


def initialize(root):
    from llm_materials.storage.event_store import EventStore
    from llm_materials.storage.layout import StorageLayout
    from llm_materials.workflow.service import WorkflowService

    demo = inside(root, "demo")
    state = inside(demo, ".llm-materials")
    project_state = inside(state, f"projects/{PROJECT}")
    for name in ("events.jsonl", ".project.lock"):
        inside(project_state, name)
    inside(state, "state-index.sqlite3")
    install_file(inside(demo, REPORT), REPORT_TEXT.encode())
    install_file(inside(demo, SOURCE), SOURCE_TEXT.encode())
    workflow = WorkflowService(EventStore(StorageLayout(state)))
    existing = workflow.event_store.read(PROJECT)
    if existing and (len(existing) != 1 or existing[0].actor != PROJECT):
        raise ValueError("既有演示状态不同，请另选实例目录")
    workflow.create_project(PROJECT, PROJECT)
    registry = {
        "project_id": PROJECT,
        "ownership_version": 1,
        "state_root": str(state),
        "access_mode": "read_only",
        "project_label": {"name": "材料科研工作台演示", "group": "理论"},
        "documents": {"main": REPORT, "paths": [REPORT, SOURCE]},
    }
    path = inside(demo, "registry.json")
    install_file(path, (json.dumps(registry, ensure_ascii=False) + "\n").encode())
    return path


def provision_environment(root, verification):
    registry = initialize(root)
    appdata = inside(root, "verify-session" if verification else "session")
    inside(appdata, "LLM-Materials/workbench-sessions")
    appdata.mkdir(parents=True, exist_ok=True)
    os.environ["MATERIALS_FORMAL_READ_REGISTRY"] = str(registry)
    os.environ["LOCALAPPDATA"] = str(appdata)


def start(root, port, *, browser, verification=False):
    provision_environment(root, verification)
    from harness.webapp import serve

    if serve.FORMAL_BINDING.path != root / "demo/registry.json":
        raise RuntimeError("演示工作台未加载本次实例的登记")
    serve.launch(port, None, None, None, sys.stdout, browser=browser)


@contextmanager
def verification_process(root, port):
    args = [
        sys.executable, "-B", "-X", "utf8", __file__, "_verify-server",
        "--instance-root", str(root), "--port", str(port),
    ]
    with subprocess.Popen(
        args, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        text=True, encoding="utf-8", errors="replace",
    ) as child:
        messages = Queue()

        def read_ready():
            for line in child.stdout:
                match = re.search(r"一次性短码\s*(\d{6,})", line)
                if match:
                    messages.put(match[1])
                    return
            messages.put(None)

        reader = Thread(target=read_ready, daemon=True)
        reader.start()
        try:
            try:
                code = messages.get(timeout=25)
            except Empty:
                raise RuntimeError("隔离验收进程启动超时") from None
            if code is None:
                raise RuntimeError("隔离验收进程未就绪，请检查端口和依赖")
            yield code
        finally:
            if child.poll() is None:
                child.terminate()
                child.wait(timeout=10)
            reader.join(timeout=5)


def verify(root, port):
    base = f"http://127.0.0.1:{port}"
    client = build_opener(ProxyHandler({}), HTTPCookieProcessor(CookieJar()))

    def request(path, *, form=None, headers=None):
        options = {} if headers is None else dict(headers)
        data = None
        if form is not None:
            data = urlencode(form).encode()
            options.update({"Origin": base, "Content-Type": "application/x-www-form-urlencoded"})
        with client.open(Request(base + path, data=data, headers=options), timeout=10) as result:
            return result.read()

    def read_project():
        session = json.loads(request("/v1/session"))
        if session["project_id"] != PROJECT:
            raise RuntimeError("验收没有接入指定演示课题")
        headers = {
            "X-Project-Binding-Id": session["project_binding_id"],
            "X-Binding-Generation": str(session["generation"]),
        }

        def read(path):
            return json.loads(request(f"/v1/p/{PROJECT}/documents{path}", headers=headers))

        listing = read("")
        found = {item["path"]: item["doc_id"] for item in listing["items"]}
        if listing["default"] != REPORT or found.keys() != {REPORT, SOURCE}:
            raise RuntimeError("演示报告登记核验失败")
        document = read("/" + quote(REPORT))
        report = document["text"]
        if report != REPORT_TEXT:
            raise RuntimeError("演示报告正文核验失败")
        link = re.search(r"\[打开数据出处\]\(([^)#]+)#L(\d+)\)", report)
        if not link or link[1] != SOURCE or int(link[2]) != 3:
            raise RuntimeError("演示报告来源链接无效")
        links = document["links"]
        if not any(row.get("kind") == "doc" and row.get("doc_id") == found[SOURCE] for row in links):
            raise RuntimeError("工作台未生成可打开的来源链接")
        source = read("/" + quote(link[1]))["text"]
        if source != SOURCE_TEXT or source.splitlines()[int(link[2]) - 1] != VALUE:
            raise RuntimeError("演示数据来源核验失败")
        return sha256(report.encode()).hexdigest(), sha256(source.encode()).hexdigest()

    with verification_process(root, port) as code:
        page = request("/session/pair")
        csrf = re.search(rb'name="csrf" value="([^"]+)"', page)
        if not csrf:
            raise RuntimeError("无法获得工作台配对页")
        request("/session/exchange", form={"code": code, "csrf": csrf[1].decode()})
        page = request("/")
        asset = re.search(rb'src="[.]?(/assets/[^"]+\.js)"', page)
        if not asset or not request(asset[1].decode()):
            raise RuntimeError("预构建工作台界面未加载")
        before = read_project()
    with verification_process(root, port):
        after = read_project()
    if before != after:
        raise RuntimeError("重启后报告或来源内容改变")
    print(json.dumps({
        "status": "passed", "project_id": PROJECT, "url": base,
        "checks": ["pairing", "ui_asset", "report", "source", "restart"],
        "report_sha256": before[0], "source_sha256": before[1],
    }, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("init", "serve", "verify", "_verify-server"))
    parser.add_argument("--instance-root", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8767)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    root = args.instance_root.absolute()
    if root.resolve() != root or root.is_relative_to(ROOT):
        parser.error("实例目录须为源码包之外的本机普通路径")
    if not 1 <= args.port <= 65535:
        parser.error("端口需要介于 1 到 65535")
    sys.path.insert(0, str(ROOT))
    try:
        if args.command == "init":
            initialize(root)
            print(json.dumps({"status": "initialized", "project_id": PROJECT}))
        elif args.command == "verify":
            verify(root, args.port)
        else:
            start(root, args.port, browser=args.command == "serve" and not args.no_browser,
                  verification=args.command == "_verify-server")
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        parser.exit(1, f"演示工作台 {args.command} 失败。{exc}\n")


if __name__ == "__main__":
    main()
