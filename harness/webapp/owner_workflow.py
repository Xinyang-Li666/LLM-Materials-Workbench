"""Owner-side workflow binding for a single explicitly launched chat assignment."""
import json
from datetime import UTC, datetime
from hashlib import file_digest, sha256
from pathlib import Path

from llm_materials.config.models import CodexConfig
from llm_materials.routing.codex_policy import CodexModelPolicy
from llm_materials.routing.co_research_policy import CliBinding, CoResearchPolicy, V2_MODELS, V2_POOL
from llm_materials.routing.recommendations import explicit_extensions
from llm_materials.workflow.approval import content_hash
from harness.services.lead.cli_hosts import NativeIdentity
from harness.services.lead.workflow_control import WorkflowAccess, WorkflowControl, assignment_model_preferences
from harness.services.lead.workflow_roles import WorkflowRoleCatalog
from harness.services.lead.workflows import Scope, WorkflowStore
from harness.services.mcp import scoped_path
from .local_tls import local_principal, path_owner
from .workflow_assignment import assignment


class ActiveWorkflowControl:
    def __init__(self, registry, pin, chat, hosts_path=None):
        self.registry, self.pin, self.chat, self.hosts_path = registry, pin, chat, hosts_path

    def _controller(self, row):
        from .serve import WorkflowChat

        ref = row["id"]
        if not self.chat.matches(self.pin.project_id, ref):
            raise ValueError("WORKFLOW_BINDING_CHANGED")
        pinned_chat = WorkflowChat(self.pin.project_id, ref, self.chat.thread)
        hosts = self.hosts_path if ref == self.chat.initial_run else None
        return build_controller(self.registry, self.pin, pinned_chat, hosts)

    def catalog(self, session, state, row):
        if not self.chat.matches(session.project_id, row["id"]):
            return {"can_apply": False, "current": None}
        return self._controller(row).catalog(session, state, row)

    def draft_switch(self, session, state, row, *args):
        return self._controller(row).draft_switch(session, state, row, *args)

    def apply(self, session, state, row, *args):
        return self._controller(row).apply(session, state, row, *args)


def build_controller(registry, pin, chat, hosts_path=None, *, execution=False, execution_seat=None):
    principal = local_principal()
    record = assignment(pin, chat.thread, task_ref=chat.run)
    if not record or chat.run != record["task_ref"]:
        raise ValueError("WORKFLOW_ASSIGNMENT_MISMATCH")
    scope = Scope(project_id=pin.project_id, ownership_version=pin.ownership_version,
                  task_ref=record["task_ref"])

    def check(candidate):
        if (candidate != scope or registry.resolve(pin.project_id, pin.ownership_version) != pin
                or assignment(pin, chat.thread, task_ref=chat.run) != record):
            raise ValueError("WORKFLOW_BINDING_CHANGED")

    default_manifest = pin.state_root / "projects" / pin.project_id / "routing" / "assignments" / (scope.task_ref + ".hosts") / "manifest.json"

    def catalog(executables=None, selected=None):
        bindings = []
        execution_cli = selected
        if hosts_path is not None or default_manifest.exists():
            manifest = Path(hosts_path).resolve(strict=True) if hosts_path else scoped_path(default_manifest, pin.state_root)
            digests = {}
            if path_owner(manifest) != principal:
                raise ValueError("WORKFLOW_HOST_CATALOG_OWNER_MISMATCH")
            data = json.loads(manifest.read_text("utf-8"))
            if data["scope"] != scope.model_dump(mode="json"):
                raise ValueError("WORKFLOW_HOST_CATALOG_SCOPE_MISMATCH")
            for item in data["hosts"]:
                cli = CliBinding.model_validate(item["binding"])
                # Retain every frozen route in the policy hash. Only the requested
                # binding may contribute a verified executable to this dispatch.
                bindings.append(cli)
                if selected is not None and cli != selected:
                    continue
                receipt_path = scoped_path(manifest.parent / item["receipt"], manifest.parent)
                if path_owner(receipt_path) != principal:
                    raise ValueError("WORKFLOW_HOST_RECEIPT_OWNER_MISMATCH")
                raw = json.loads(receipt_path.read_text("utf-8"))
                if raw.get("effort_evidence") == "request_only":
                    if cli.channel != "claude" or "actual_effort" in raw:
                        raise ValueError("WORKFLOW_HOST_EFFORT_MISMATCH")
                    probe_path = scoped_path(manifest.parent / raw["request_evidence_ref"], manifest.parent)
                    if path_owner(probe_path) != principal:
                        raise ValueError("WORKFLOW_HOST_RECEIPT_OWNER_MISMATCH")
                    probe = json.loads(probe_path.read_text("utf-8"))
                    argv = probe["argv"]
                    if (probe.get("per_turn_effort_active") is not True
                            or argv.count("--effort") != 1 or argv[argv.index("--effort") + 1] != cli.effort
                            or argv.count("--model") != 1 or argv[argv.index("--model") + 1] != cli.model
                            or (probe["actual_model"], probe["invocation_id"], probe["requested_effort"],
                                content_hash(probe["output"]), probe["endpoint"], argv[0]) !=
                                (cli.model, raw["invocation_id"], cli.effort, raw["output_hash"], cli.endpoint, item["executable"])):
                        raise ValueError("WORKFLOW_HOST_RECEIPT_MISMATCH")
                    # This attests the requested route only. No actual reasoning-effort claim.
                    checked = {key: value for key, value in raw.items()
                               if key not in {"requested_effort", "request_evidence_ref", "effort_evidence"}}
                    from .workflow_routes import RequestedRouteReceipt
                    receipt = RequestedRouteReceipt.model_validate(checked | {"requested_effort": raw["requested_effort"]})
                    route_effort = receipt.requested_effort
                else:
                    receipt = NativeIdentity.model_validate(raw)
                    route_effort = receipt.actual_effort
                binary = Path(item["executable"]).resolve(strict=True)
                if binary not in digests:
                    with binary.open("rb") as stream:
                        digests[binary] = file_digest(stream, "sha256").hexdigest()
                digest = digests[binary]
                if ((cli.model, cli.effort, cli.host_id, cli.host_identity_sha256, cli.verification_ref)
                        != (receipt.actual_model, route_effort, receipt.actual_host_id,
                            receipt.host_identity_sha256, receipt.identity_source_ref)):
                    raise ValueError("WORKFLOW_HOST_RECEIPT_MISMATCH")
                if digest != cli.executable_sha256:
                    if selected is None or cli.channel != "claude":
                        raise ValueError("WORKFLOW_HOST_RECEIPT_MISMATCH")
                    # Verify the installed successor separately from the frozen probe.
                    from .claude_client import approved_client
                    execution_cli = approved_client(cli, binary, digest)
                if executables is not None:
                    key = content_hash(cli.model_dump(mode="json"))
                    if key in executables:
                        raise ValueError("WORKFLOW_HOST_CATALOG_DUPLICATE")
                    executables[key] = binary
        prefs = assignment_model_preferences(pin, scope.task_ref)
        approved = {seat: [cli for cli in bindings if (cli.channel, cli.model, cli.effort, cli.endpoint)
                    == (pref["channel"], pref["model"], pref["effort"], pref.get("endpoint"))]
                    for seat, pref in prefs.items()}
        routes = [cli for cli in bindings if any(cli in options for options in approved.values())]
        extensions = explicit_extensions(routes)
        policy = CoResearchPolicy(policy_version=2, role_models={**V2_MODELS, **extensions},
                                  research_pool=(*V2_POOL, "claude-opus-5-5", *extensions),
                                  cli_bindings=tuple(routes))
        if selected is not None:
            if selected not in approved.get(execution_seat, ()) or not executables:
                raise ValueError("WORKFLOW_CLI_ROUTE_UNAVAILABLE")
            approved = {execution_seat: [selected]}
            routes = [selected]
        catalog_view = WorkflowRoleCatalog(policy, CodexModelPolicy(CodexConfig()), {cli.host_id for cli in routes}, approved)
        catalog_view.execution_cli = execution_cli
        return catalog_view

    def denied(*args):
        raise ValueError("WORKFLOW_EXECUTOR_REQUIRED")

    store = WorkflowStore(pin.state_root / "projects", authorize=check, require_idle=check,
                          validate_models=denied, verify_closure=denied)

    def access(session, state, row):
        if (session.principal != principal or session.project_id != pin.project_id or state.pin != pin
                or row.get("id") != scope.task_ref or row.get("task_ref") != scope.task_ref):
            return None
        check(scope)
        return WorkflowAccess(scope, "workflow:assignment/" + scope.task_ref, catalog())

    def snapshot(candidate, round_id):
        check(candidate)
        path = store._path(candidate).with_name("workflow-round-" + content_hash([candidate.model_dump(mode="json"), round_id]) + ".json")
        return store._read(path) if path.is_file() else None

    from harness.services.lead.rsi import RSIService, RSIScope

    def rsi_status(candidate):
        check(candidate)
        scope = RSIScope(project_id=pin.project_id, ownership_version=pin.ownership_version)
        return rsi.status(scope, datetime.now(UTC))

    def authorize_rsi(candidate):
        check(scope)
        if (candidate.project_id, candidate.ownership_version) != (scope.project_id, scope.ownership_version):
            raise ValueError("WORKFLOW_BINDING_CHANGED")

    rsi = RSIService(pin.state_root / "projects", authorize=authorize_rsi, read_snapshot=denied, scan=denied)
    control = WorkflowControl(store, access, round_reader=snapshot, rsi_status=rsi_status)
    if execution:
        executables = {}
        selected = None
        if execution_seat is not None:
            current = store.current(scope)
            if not current or execution_seat not in current["routes"]:
                raise ValueError("WORKFLOW_CLI_ROUTE_UNAVAILABLE")
            selected = CliBinding.model_validate(current["routes"][execution_seat]["cli"])
        return control, catalog(executables, selected), executables
    return control
