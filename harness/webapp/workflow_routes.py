"""Publish verified model routes and bind the originating local owner's assignment."""
import argparse
import json
import os
import shutil
import sqlite3
import subprocess
from contextlib import closing
from hashlib import file_digest, sha256
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

from filelock import FileLock
from llm_materials.config.models import ReasoningEffort
from llm_materials.contracts.common import NonEmptyStr, Sha256Hex, StrictContract
from llm_materials.routing.co_research_policy import CliBinding
from llm_materials.routing.dispatch import _atomic_json
from llm_materials.workflow.approval import content_hash
from harness.services.lead.cli_hosts import NativeIdentity
from harness.services.mcp import scoped_path
from .local_tls import local_principal, path_owner
from .workflow_assignment import assignment
from .workflow_handoff import native_turn


class RequestedRouteReceipt(StrictContract):
    dispatch_id: NonEmptyStr
    output_hash: Sha256Hex
    invocation_id: NonEmptyStr
    agent_id: NonEmptyStr
    actual_model: NonEmptyStr
    requested_effort: ReasoningEffort
    actual_host_id: NonEmptyStr
    host_identity_sha256: Sha256Hex
    identity_source_ref: NonEmptyStr


def codex_routes(directory, thread, turns):
    root = Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex").resolve()
    binary = Path(shutil.which("codex.exe" if os.name == "nt" else "codex") or "").resolve(strict=True)
    version = subprocess.check_output([str(binary), "--version"], text=True, timeout=10).strip().split()[-1]
    with binary.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    host = "local-codex-desktop"
    identity = content_hash([host, str(binary), digest, version])
    routes = []
    with closing(sqlite3.connect((root / "state_5.sqlite").as_uri() + "?mode=ro", uri=True)) as db:
        for child, turn in turns:
            seen = native_turn(root, thread, child, turn)
            rollout = db.execute("SELECT rollout_path FROM threads WHERE id=?", (child,)).fetchone()[0]
            with scoped_path(Path(rollout), root).open(encoding="utf8") as f:
                meta = json.loads(next(f))["payload"]
            if meta["cli_version"] != version or meta["originator"] != "Codex Desktop":
                raise ValueError("WORKFLOW_DESKTOP_VERSION_CHANGED")
            ref = seen["native_call_id"] + ".receipt.json"
            receipt = NativeIdentity(dispatch_id=turn, output_hash=sha256(seen["body"].encode()).hexdigest(),
                invocation_id=seen["native_call_id"], agent_id=child, actual_model=seen["model"],
                actual_effort=seen["effort"], actual_host_id=host, host_identity_sha256=identity,
                identity_source_ref=ref)
            cli = CliBinding(model=seen["model"], host_id=host, host_identity_sha256=identity,
                channel="codex-native", cli_version=version, executable_sha256=digest,
                effort=seen["effort"], verification_ref=ref)
            _atomic_json(directory / ref, receipt.model_dump(mode="json"))
            routes.append(dict(binding=cli.model_dump(mode="json"), receipt=ref, executable=str(binary)))
    return routes


def main():
    from .owner_workflow import build_controller
    from .serve import WorkflowChat, workbench_registry
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project")
    parser.add_argument("ownership_version", type=int)
    parser.add_argument("task_ref")
    parser.add_argument("--codex-turn", nargs=2, action="append", required=True)
    parser.add_argument("--claude-route", required=True)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    reg = workbench_registry()
    pin = reg.resolve(args.project, args.ownership_version)
    thread = os.environ["CODEX_THREAD_ID"]
    record = assignment(pin, thread, task_ref=args.task_ref)
    if not record:
        raise ValueError("WORKFLOW_ASSIGNMENT_REQUIRED")
    scope = {key:record[key] for key in ("project_id","ownership_version","task_ref")}
    base = pin.state_root / "projects" / pin.project_id
    directory = scoped_path(base / "routing" / "assignments" / (args.task_ref + ".hosts"), base)
    directory.mkdir(parents=True, exist_ok=True)
    manifest = directory / "manifest.json"
    with FileLock(str(manifest) + ".lock"):
        routes = codex_routes(directory, thread, args.codex_turn)
        claude = scoped_path(directory / args.claude_route, directory)
        if path_owner(claude) != local_principal():
            raise ValueError("WORKFLOW_HOST_CATALOG_OWNER_MISMATCH")
        routes.append(json.loads(claude.read_text("utf8")))
        data = dict(scope=scope, hosts=routes)
        # Validate the candidate through the same controller used by the workbench before publishing.
        candidate = directory / ("candidate-" + str(uuid4()) + ".json")
        _atomic_json(candidate, data)
        try:
            chat = WorkflowChat(pin.project_id, record["task_ref"], thread)
            control = build_controller(reg, pin, chat, candidate)
            session = SimpleNamespace(principal=local_principal(), project_id=pin.project_id, grant=pin)
            state = SimpleNamespace(pin=pin)
            row = chat.assignment_row(session, state)
            overview = control.catalog(session, state, row)
            if not overview["can_apply"]:
                raise ValueError("WORKFLOW_ROUTES_INCOMPLETE:" + ",".join(seat["seat"] for seat in
                    overview["model_catalog"]["research-loop"]["seats"] if seat["recommended_route_id"] is None))
            if args.apply:
                control = build_controller(reg, pin, chat, manifest)
                _atomic_json(manifest, data)
                draft = control.draft_switch(session, state, row, "research-loop", str(uuid4()))
                from harness.services.lead.workflows import Scope
                current = control.store.current(Scope.model_validate(scope))
                command = draft["command"]
                if current is None or any(current[k] != command[k] for k in ("models","policy_hash","workflow_id","workflow_version")):
                    control.confirm_switch(session, state, row, draft, {})
                overview = control.catalog(session, state, row)
            print(json.dumps(dict(scope=scope, can_apply=overview["can_apply"], current=overview["current"])))
        finally:
            candidate.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
