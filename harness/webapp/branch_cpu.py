"""Owner-only, manually approved, ordinary branch CPU attempts and bounded batches."""

import argparse
import json
import os
import re
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path

from filelock import FileLock
from llm_materials.execution.models import ExecutionProfile
from llm_materials.routing.dispatch import _atomic_json
from llm_materials.storage.event_store import EventStore
from llm_materials.storage.layout import StorageLayout
from llm_materials.workflow.approval import content_hash
from llm_materials.workflow.service import WorkflowService

from harness.services.lead.branch_cpu import BranchCPU
from harness.services.mcp import scoped_path

from .local_tls import local_principal, path_owner
from .workflow_assignment import active_assignment, assignment
from .workflow_claude import _binding, _controller, _scope
from .workflow_handoff import _native_root
from .workflow_owner_handoff import human_confirmation
from .workflow_round import select

LABEL = dict(
    repair="有限工程修复",
    batch="分支批次",
    claim="登记分支目录",
    prepare="准备分支输入（不提交）",
    submit="提交单项分支CPU作业",
    reconcile="仅对账（不提交）",
)


def _date(text):
    dt = datetime.fromisoformat(text)
    if dt.utcoffset() is None:
        raise ValueError("BRANCH_TIMEZONE_REQUIRED")
    return dt.astimezone(UTC)


def _key(value):
    if not re.fullmatch("[a-f0-9]{64}", value or ""):
        raise ValueError("BRANCH_DIGEST_REQUIRED")
    return value


def _read(path):
    if path_owner(path) != local_principal():
        raise ValueError("BRANCH_RECEIPT_OWNER")
    return json.loads(path.read_bytes())


def _store(path, body):
    if path.exists():
        if _read(path) != body:
            raise ValueError("BRANCH_RECEIPT_CONFLICT")
    else:
        _atomic_json(path, body)


def _live(a, thread, pin, rec, workflow):
    from .serve import workbench_registry

    reg = workbench_registry()
    current = reg.resolve(a.project, a.ownership_version)
    if (
        current.state_root != pin.state_root
        or assignment(current, thread, task_ref=a.task_ref) != rec
        or (active_assignment(current, thread) or {}).get("task_ref") != a.task_ref
    ):
        raise ValueError("BRANCH_INACTIVE_ASSIGNMENT")
    _binding(_controller(reg, current, rec), _scope(rec), a.binding_revision)
    item = select(current, rec, a.round, a.binding_revision).get("discussion", {})
    if a.action != "reconcile":
        if item.get("trial") or item.get("state", "open") not in {"open", "closed"}:
            raise ValueError("BRANCH_MANUAL_ROUND_REQUIRED")
        if workflow.status(a.project).phase.value in {"failed", "cancelled", "archived"}:
            raise ValueError("BRANCH_PROJECT_INACTIVE")
    return item.get("evidence_hash")


def execute(a):
    from .serve import workbench_registry

    thread = os.environ["CODEX_THREAD_ID"]
    pin = workbench_registry().resolve(a.project, a.ownership_version)
    rec = assignment(pin, thread, task_ref=a.task_ref)
    if not rec or not rec.get("branch_id"):
        raise ValueError("BRANCH_REQUIRED")
    layout = StorageLayout(pin.state_root)
    project = layout.project_dir(a.project)
    base = scoped_path(project / "routing" / "branch-cpu" / a.task_ref, project)

    def path(group, key):
        return scoped_path(base / group / (_key(key) + ".json"), project)

    if a.mode == "revoke":
        # Revocation only stops this exact grant. No live model, server or active round required.
        target = path("revoked", a.grant)
        with FileLock(project / ".branch-cpu-revoke.lock", timeout=10):
            if not target.exists():
                _atomic_json(
                    target, dict(grant=a.grant, thread=thread, at=datetime.now(UTC).isoformat())
                )
        return dict(revoked=a.grant)
    workflow = WorkflowService(EventStore(layout))
    evidence = _live(a, thread, pin, rec, workflow)
    expires = _date(a.until)
    profile = ExecutionProfile.model_validate_json(a.profile.read_bytes())

    if a.action in {"repair", "batch"}:
        from .branch_cpu_batch import execute_batch

        return execute_batch(a, pin, rec, workflow, profile, evidence, path)

    def verify(action, scope, digest):
        if (
            action != a.action
            or scope != request["scope"]
            or digest != request["digest"]
            or _live(a, thread, pin, rec, workflow) != evidence
        ):
            raise ValueError("BRANCH_SCOPE_CHANGED")
        check()
        if _read(path("approvals", grant)) != receipt:
            raise ValueError("BRANCH_RECEIPT_CHANGED")
        return request["digest"]

    cpu = BranchCPU(pin, rec, profile, workflow=workflow, verify=verify)
    if a.action == "claim":
        request = cpu.decision_request("claim", {})
    elif a.action == "prepare":
        inputs = json.loads(a.inputs.read_text("utf-8-sig"))
        request = cpu.prepare_request(**inputs)
    else:
        saved = _read(path("packages", a.package))
        if content_hash(saved) != a.package:
            raise ValueError("BRANCH_PACKAGE_CHANGED")
        package = saved["package"]
        prior = _read(path("approvals", saved["grant"]))
        if (
            content_hash(prior["decision"]) != saved["grant"]
            or prior["decision"]["thread"] != thread
            or package["scope"] != cpu.scope
            or prior["decision"]["action"] != "prepare"
            or prior["decision"]["digest"] != package["preparation"]
            or cpu.prepare_request(**package["inputs"])["digest"] != package["preparation"]
            or (
                a.action == "submit"
                and (
                    prior["decision"]["revision"] != a.binding_revision
                    or prior["decision"]["round"] != a.round
                    or prior["decision"]["evidence"] != evidence
                )
            )
        ):
            raise ValueError("BRANCH_PACKAGE_MISMATCH")
        request = cpu.decision_request(a.action, package)
    decision = dict(
        action=a.action,
        digest=request["digest"],
        thread=thread,
        revision=a.binding_revision,
        round=a.round,
        evidence=evidence,
        until=expires.isoformat(),
        package=a.package,
        environment=(_key(a.environment) if a.action == "submit" else None),
    )
    grant = content_hash(decision)

    def check():
        if a.action == "submit":
            if sha256(a.environment_path.read_bytes()).hexdigest() != decision["environment"]:
                raise ValueError("BRANCH_ENVIRONMENT_CHANGED")
            if (
                _read(path("packages", a.package)) != saved
                or _read(path("approvals", saved["grant"])) != prior
            ):
                raise ValueError("BRANCH_PREPARATION_CHANGED")
        now = datetime.now(UTC)
        if not now < expires <= now + timedelta(hours=24):
            raise ValueError("BRANCH_APPROVAL_EXPIRED_OR_TOO_LONG")
        if path("revoked", grant).exists() or (
            a.action == "submit" and path("revoked", saved["grant"]).exists()
        ):
            raise ValueError("BRANCH_APPROVAL_REVOKED")

    check()
    phrase = f"确认{LABEL[a.action]} {grant}"
    summary = [
        f"仅允许{LABEL[a.action]}，批准有效至 {decision['until']}。",
        f"{a.project} / {rec['branch_id']} / {a.task_ref} / {a.round} / 绑定 {a.binding_revision}",
        f"{cpu.scope['root']['server_id']} {profile.remote_root}",
    ]
    if a.action != "claim":
        data = request["payload"] if a.action == "prepare" else package["inputs"]
        task = data["tasks"][0]
        r = data["resources"]
        summary.append(
            f"{task['task_id']} · {r['queue']} · "
            f"{r['nodes']} 节点 × {r['cpu_per_node']} 核 · "
            f"每节点 {r['memory_gb']} GB · {r['walltime_minutes']} 分钟 · GPU 0"
        )
        summary.append(f"输入 {task['input_hash']} · 计划 {task['approval_hash']}")
    if a.package:
        summary.append(f"准备包 {a.package}")
    if decision["environment"]:
        summary.append(f"环境证据 {decision['environment']}")
    prompt = "\n".join([*summary, "同意请单独回复下一行。", phrase])
    if any(not c.isprintable() for line in summary for c in line):
        raise ValueError("BRANCH_UNSAFE_PROMPT")
    if a.mode == "preview":
        return dict(prompt=prompt, grant=grant, decision=decision)
    ids = [a.prompt_turn, a.prompt_id, a.approval_turn, a.approval_id]
    if not all(ids) or a.prompt_turn == a.approval_turn:
        raise ValueError("BRANCH_DIRECT_REPLY_REQUIRED")
    answer = human_confirmation(
        _native_root(),
        thread,
        a.approval_turn,
        a.approval_id,
        dict(turn=a.prompt_turn, message_id=a.prompt_id),
        phrase=phrase,
        expected_prompt=prompt,
    )
    observed = _date(answer["observed_at"])
    if not expires - timedelta(hours=24) <= observed <= datetime.now(UTC) or observed >= expires:
        raise ValueError("BRANCH_REPLY_OUTSIDE_WINDOW")
    receipt = dict(decision=decision, native=answer, prompt=prompt, prompt_turn=a.prompt_turn)
    with FileLock(project / ".branch-cpu.lock", timeout=10):
        check()
        _store(path("approvals", grant), receipt)
        if a.action == "claim":
            cpu.claim()
            return dict(claimed=cpu.scope["root"], grant=grant)
        if a.action == "prepare":
            result = cpu.prepare(**request["payload"])
            saved = dict(package=result, grant=grant)
            key = content_hash(saved)
            _store(path("packages", key), saved)
            return dict(package=key, grant=grant, attempts=result["attempts"])
        status = cpu.run_cycle(package, reconcile_only=a.action == "reconcile")
        return dict(status=asdict(status), grant=grant, attempts=package["attempts"])


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("mode", choices=["preview", "apply", "resume", "revoke"])
    p.add_argument("project")
    p.add_argument("task_ref")
    p.add_argument("--ownership-version", type=int, required=True)
    p.add_argument("--grant")
    p.add_argument("--prompt-only", action="store_true")
    p.add_argument("--action", choices=LABEL)
    p.add_argument("--round")
    p.add_argument("--binding-revision", type=int)
    p.add_argument("--until")
    p.add_argument("--profile", type=Path)
    p.add_argument("--batch", type=Path)
    p.add_argument("--watch", type=int, default=0)
    p.add_argument("--before-submit", action="store_true")
    p.add_argument("--after-submit", action="store_true")
    p.add_argument("--check-only", action="store_true")
    p.add_argument("--spacing", type=int, default=0)
    p.add_argument("--inputs", type=Path)
    p.add_argument("--package")
    p.add_argument("--environment", type=Path)
    for name in ("prompt-turn", "prompt-id", "approval-turn", "approval-id"):
        p.add_argument("--" + name)
    a = p.parse_args()
    if a.after_submit and (a.before_submit or a.mode != "resume" or a.action != "batch"):
        p.error("--after-submit requires resume --action batch without --before-submit")
    if a.check_only and (not (a.before_submit or a.after_submit) or a.watch):
        p.error("--check-only requires --before-submit or --after-submit without --watch")
    if a.before_submit and (a.mode != "resume" or a.action != "batch"):
        p.error("--before-submit requires resume --action batch")
    if not 0 <= a.spacing <= 60:
        p.error("--spacing must be 0 to 60 seconds")
    if a.mode == "resume" and (not a.grant or a.action not in {"batch", "repair"}):
        p.error("resume requires --action batch or repair and --grant")
    if a.watch and (
        a.action not in {"batch", "repair"} or a.watch < 15 or a.mode not in ("apply", "resume")
    ):
        p.error("--watch requires a batch and at least 15 seconds")
    if a.mode != "revoke":
        if not all([a.action, a.round, a.binding_revision, a.until, a.profile]):
            p.error("require --action --round --binding-revision --until --profile")
        if (
            bool(a.batch) != (a.action in {"batch", "repair"})
            or bool(a.inputs) != (a.action == "prepare")
            or bool(a.package) != (a.action in {"submit", "reconcile"})
            or bool(a.environment) != (a.action in {"submit", "batch", "repair"})
        ):
            p.error(
                "batch requires --batch and --environment, prepare requires --inputs, "
                "submit requires --package and --environment, reconcile requires --package"
            )
        if a.environment:
            a.environment_path = a.environment
            body = a.environment.read_bytes()
            if not body.strip():
                p.error("empty environment evidence")
            a.environment = sha256(body).hexdigest()
    result = execute(a)
    if a.mode == "preview" and a.prompt_only:
        print(result["prompt"])
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
