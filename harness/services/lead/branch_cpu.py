"""Owner-host API for ordinary branch CPU tasks. Never borrow main submission approvals."""

import json
import time
from contextlib import contextmanager

from filelock import FileLock
from llm_materials.execution.dispatcher import (
    DPDispatcherAdapter,
    RemoteRootRegistry,
    execution_input_hash,
    execution_task_hash,
    execution_resources_hash,
)
from llm_materials.execution.dpdispatcher_backend import DPDispatcherExecutionBackend
from llm_materials.execution.ledger import ExecutionLedger
from llm_materials.execution.models import ExecutionProfile, ExecutionTask, ResourceRequest
from llm_materials.execution.worker import ExecutionWorker, BackendStatusUnavailableError
from llm_materials.execution.window import SlidingWindowController
from llm_materials.workflow.approval import content_hash
from llm_materials.workflow.additional_batches import project_limit
from llm_materials.workflow.prepared_package import prepare_execution_package
from llm_materials.workflow.research_authorization import ResearchExecutionContext
from harness.services.mcp import scoped_path
from .research_branches import project_dir, resolve_target


class _ReceiptBackend(DPDispatcherExecutionBackend):
    def reconcile(self, attempt):
        try:
            return super().reconcile(attempt)
        except BackendStatusUnavailableError as exc:
            # A transport failure is not a scheduler observation. Stop this pass.
            from paramiko.ssh_exception import SSHException

            if isinstance(exc.__cause__, SSHException):
                raise exc.__cause__
            raise


@contextmanager
def managed_session(cpu, ctx):
    """Limit one batch operation to one live dispatcher context."""
    spacing = getattr(cpu, "spacing", 0)
    if spacing:
        time.sleep(max(0, getattr(cpu, "_next_connection", 0) - time.monotonic()))
    try:
        yield
    finally:
        prepared = getattr(ctx.adapter, "_prepared", None)
        if isinstance(prepared, dict):
            sessions = {id(p.machine.context): p.machine.context for p in prepared.values()}
            prepared.clear()
            for session in sessions.values():
                session.close()
        if spacing:
            cpu._next_connection = time.monotonic() + spacing


class BranchCPU:
    """Use a trusted host decision verifier, never a request-provided approval flag.

    verify(action, scope, digest) must resolve the exact, live, independent decision
    including scope, budget, environment evidence and pause/revocation checks.
    It returns the approved digest, or raises. No default authority.
    """

    def __init__(self, pin, record, profile, *, workflow, verify):
        self.pin, self.record, self.workflow, self.verify = pin, record, workflow, verify
        self.project = project_dir(pin)
        self.pid = pin.project_id
        if workflow.event_store.layout.project_dir(self.pid).resolve() != self.project:
            raise ValueError("BRANCH_PROJECT_MISMATCH")
        if record["project_id"] != self.pid or record["ownership_version"] != pin.ownership_version:
            raise ValueError("BRANCH_ASSIGNMENT_MISMATCH")
        self.target = resolve_target(pin, record)
        if not self.target:
            raise ValueError("BRANCH_REQUIRED")
        self.profile = ExecutionProfile.model_validate_json(profile.model_dump_json())
        self.raw = self._read_context()
        self.registry = RemoteRootRegistry(
            self.raw["root_registry_path"], branch_id=self.target["branch_id"]
        )
        self.scope = dict(
            project_id=self.pid,
            ownership_version=pin.ownership_version,
            branch_id=self.target["branch_id"],
            task_ref=record["task_ref"],
            profile_hash=self.profile.config_hash,
            target_digest=self.target["target_digest"],
            root=self.registry.registration(self.pid, self.profile),
            context_hash=content_hash({k: str(v) for k, v in self.raw.items()}),
        )

    def _read_context(self):
        raw = json.loads((self.project / "execution-context.json").read_bytes())
        paths = {
            k: (self.project / raw[k]).resolve()
            for k in ("workspace_root", "profile_path", "ledger_path", "root_registry_path")
        }
        if not paths["ledger_path"].is_file() or not paths["workspace_root"].is_dir():
            raise ValueError("BRANCH_SHARED_CONTEXT_REQUIRED")
        main = ExecutionProfile.model_validate_json(paths["profile_path"].read_bytes())
        registry = RemoteRootRegistry(paths["root_registry_path"])
        registry.require_claim(self.pid, main)
        p = self.profile
        if (
            p.context_type.value != "SSHContext"
            or p.batch_type.value != "Slurm"
            or p.cluster_id != main.cluster_id
            or registry._server_id(p) != registry._server_id(main)
            or p.backend_options.get("username") != main.backend_options.get("username")
            or p.remote_root == main.remote_root
            or p.profile_id == main.profile_id
        ):
            raise ValueError("BRANCH_CPU_PROFILE_MISMATCH")
        return paths

    def _check(self):
        if (
            self._read_context() != self.raw
            or resolve_target(self.pin, self.record) != self.target
            or ExecutionProfile.model_validate_json(self.profile.model_dump_json()).config_hash
            != self.scope["profile_hash"]
        ):
            raise ValueError("BRANCH_CONTEXT_CHANGED")

    def decision_request(self, action, payload):
        self._check()
        if action not in ("claim", "prepare", "submit", "reconcile"):
            raise ValueError("BRANCH_UNKNOWN_ACTION")
        request = dict(action=action, scope=dict(self.scope), payload=payload)
        return dict(**request, digest=content_hash(request))

    def _approve(self, action, payload):
        digest = self.decision_request(action, payload)["digest"]
        if self.verify(action, dict(self.scope), digest) != digest:
            raise ValueError("BRANCH_DECISION_REQUIRED")
        return digest

    def claim(self):
        self._approve("claim", {})
        self.registry.claim(self.pid, self.profile)

    def _context(self):
        self._check()
        self.registry.require_claim(self.pid, self.profile)
        return ResearchExecutionContext(
            ExecutionLedger(self.raw["ledger_path"]),
            DPDispatcherAdapter(
                self.raw["workspace_root"],
                self.profile,
                project_id=self.pid,
                root_registry=self.registry,
            ),
        )

    def _validate(self, tasks, resources):
        req = ResourceRequest.model_validate(resources)
        if (
            req.gpu_per_node
            or req.group_size != 1
            or req.parallel_degree != 1
            or req.queue not in self.profile.queue_allowlist
        ):
            raise ValueError("BRANCH_ORDINARY_CPU_ONLY")
        rows = [ExecutionTask.model_validate(row) for row in tasks]
        root = self.raw["workspace_root"]
        work = scoped_path(
            root / "branches" / self.target["branch_id"] / self.record["task_ref"], root
        )
        if len(rows) != 1:
            raise ValueError("BRANCH_TASK_REQUIRED")
        for t in rows:
            path = scoped_path(root / t.work_path, work)
            if (
                path == work
                or t.run_id != self.pid
                or t.execution_profile_hash != self.profile.config_hash
                or t.execution_profile_id != self.profile.profile_id
                or t.dependencies
                or not t.task_id.startswith(self.target["branch_id"] + "-")
            ):
                raise ValueError("BRANCH_TASK_MISMATCH")
        return rows, req

    def prepare_request(self, tasks, resources):
        rows, req = self._validate(tasks, resources)
        payload = dict(
            tasks=[t.model_dump(mode="json") for t in rows], resources=req.model_dump(mode="json")
        )
        return self.decision_request("prepare", payload)

    def prepare(self, tasks, resources):
        payload = self.prepare_request(tasks, resources)["payload"]
        plan = payload["tasks"][0]["approval_hash"]
        with FileLock(self.project / ".execution-runtime.lock", timeout=10):
            self._approve("prepare", payload)
            ctx = self._context()
            with managed_session(self, ctx):
                decision = self._approve("prepare", payload)
                result = prepare_execution_package(
                    payload["tasks"], payload["resources"], ctx, approval_hash=plan
                )
                return dict(
                    scope=self.scope,
                    preparation=decision,
                    inputs=payload,
                    attempts=result["attempts"],
                )

    def run_cycle(self, package, *, reconcile_only=True):
        if package["scope"] != self.scope:
            raise ValueError("BRANCH_SCOPE_MISMATCH")
        payload = package["inputs"]
        if (
            content_hash(dict(action="prepare", scope=self.scope, payload=payload))
            != package["preparation"]
        ):
            raise ValueError("BRANCH_PACKAGE_CHANGED")
        tasks, req = self._validate(**payload)
        with FileLock(self.project / ".execution-runtime.lock", timeout=10):
            self._approve("reconcile" if reconcile_only else "submit", package)
            ctx = self._context()
            with managed_session(self, ctx):
                self._approve("reconcile" if reconcile_only else "submit", package)
                refs = package["attempts"]
                ids = [r["attempt_id"] for r in refs]
                if len(refs) != len(tasks) or len(set(ids)) != len(ids):
                    raise ValueError("BRANCH_ATTEMPT_MISMATCH")
                for t, r in zip(tasks, refs, strict=True):
                    a = ctx.ledger.get_attempt(r["attempt_id"])
                    if (
                        a.task_id != t.task_id
                        or r["task_id"] != t.task_id
                        or a.retry_index
                        or ctx.ledger.get_task(t.task_id) != t
                    ):
                        raise ValueError("BRANCH_ATTEMPT_MISMATCH")
                    ctx.adapter.validate_prepared(a.attempt_id)
                    bound = ctx.adapter.prepared(a.attempt_id).binding
                    if (
                        bound.task_hash != execution_task_hash(t)
                        or bound.resources_hash != execution_resources_hash(req)
                        or bound.profile_hash != self.profile.config_hash
                        or bound.approval_hash != t.approval_hash
                    ):
                        raise ValueError("BRANCH_PREPARATION_CHANGED")
                worker = ExecutionWorker(
                    "branch-" + content_hash(package)[:16],
                    ctx.ledger,
                    _ReceiptBackend(ctx.adapter),
                )

                def can_submit(attempt_id):
                    self._approve("submit", package)
                    limit = project_limit(self.workflow, self.pid)
                    if not limit or ctx.ledger.occupied_slots(self.pid) >= limit:
                        return False
                    t = tasks[ids.index(attempt_id)]
                    if (
                        execution_input_hash(
                            ctx.adapter.workspace_root / t.work_path, t.forward_files
                        )
                        != t.input_hash
                    ):
                        raise ValueError("BRANCH_INPUT_CHANGED")
                    return True

                controller = SlidingWindowController(
                    worker,
                    max_unfinished=1,
                    can_submit=can_submit,
                    lock_path=self.project / "execution-cycle.lock",
                )
                return controller.run_cycle(ids, reconcile_only=reconcile_only)
