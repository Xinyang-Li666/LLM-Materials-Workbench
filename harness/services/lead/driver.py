"""Run a frozen engineering plan and reconcile candidate handoffs."""

from __future__ import annotations

import os
import re
import subprocess
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal, Protocol, Self, TypeVar

from filelock import FileLock
from llm_materials.config.models import ReasoningEffort
from llm_materials.contracts.common import NonEmptyStr, Sha256Hex, StrictContract
from llm_materials.routing.co_research import (
    DiscussionPacket,
    ResearchSynthesis,
    ScientificProposal,
)
from llm_materials.routing.co_research_policy import FrozenModelBinding
from llm_materials.routing.codex_policy import ScientificRole
from llm_materials.routing.dispatch import (
    CodexDispatchRequest,
    DispatchLedger,
    DispatchPlan,
    _atomic_json,
)
from llm_materials.routing.host_bridge import CoResearchHostBridge
from llm_materials.workflow.approval import canonical_json, content_hash
from pydantic import Field, JsonValue, StrictBool, model_validator

ENGINEER_MODEL = "gpt-6.2-sol"
PUBLIC_PILOT_MODEL = "deepseek-flash"
ENGINEER_EFFORT = ReasoningEffort.XHIGH
ENGINEER_CONTRACT = "lead-engineering-output-v1"
PROPOSAL_CONTRACT = "scientific-proposal-v1"
Status = Literal["advance", "needs_evidence", "budget_paused"]


class CoResearchSpec(StrictContract):
    question: NonEmptyStr
    trigger: NonEmptyStr
    choices: tuple[tuple[NonEmptyStr, ReasoningEffort], tuple[NonEmptyStr, ReasoningEffort]]

    frozen_bindings: tuple[FrozenModelBinding, FrozenModelBinding] | None = Field(
        default=None, exclude_if=lambda value: value is None,
    )

    @model_validator(mode="after")
    def distinct_models(self) -> Self:
        if self.choices[0][0] == self.choices[1][0]:
            raise ValueError("two different requested models required")
        if self.frozen_bindings is not None and tuple(
            (binding.cli.model, binding.cli.effort) for binding in self.frozen_bindings
        ) != self.choices:
            raise ValueError("frozen peer routes do not match selected models and efforts")
        return self


class LeadTask(StrictContract):
    task_id: NonEmptyStr
    objective: NonEmptyStr
    input_refs: dict[NonEmptyStr, Sha256Hex]
    outputs: tuple[NonEmptyStr, ...] = Field(min_length=1)
    acceptance_criteria: tuple[NonEmptyStr, ...] = Field(min_length=1)
    role: ScientificRole
    read_only: bool = True
    allowed_paths: tuple[NonEmptyStr, ...] = ()
    co_research: CoResearchSpec | None = None


class LeadPlan(StrictContract):
    project_id: NonEmptyStr = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
    plan_id: NonEmptyStr
    tasks: tuple[LeadTask, ...] = Field(min_length=1)
    public_pilot: Literal["deepseek-flash"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @model_validator(mode="after")
    def unique_tasks(self) -> Self:
        if len({task.task_id for task in self.tasks}) != len(self.tasks):
            raise ValueError("duplicate Lead task ID")
        return self


class EngineeringOutput(StrictContract):
    artifacts: dict[NonEmptyStr, Sha256Hex]
    checks: dict[NonEmptyStr, StrictBool]


class HostReceipts(StrictContract):
    requested_model: NonEmptyStr
    requested_effort: ReasoningEffort
    actual_model: NonEmptyStr | None = None
    actual_effort: ReasoningEffort | None = None
    effort_evidence: Literal["request_only"] | None = Field(default=None, exclude_if=lambda value: value is None)
    identity_source_ref: NonEmptyStr | None = None
    agent_id: NonEmptyStr | None = None
    provider_model: NonEmptyStr | None = Field(default=None, exclude_if=lambda value: value is None)
    provider_request_id: NonEmptyStr | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    actual_host_id: NonEmptyStr | None = Field(default=None, exclude_if=lambda value: value is None)
    host_identity_sha256: Sha256Hex | None = Field(default=None, exclude_if=lambda value: value is None)
    invocation_id: NonEmptyStr | None = Field(default=None, exclude_if=lambda value: value is None)
    independence: Literal["verified", "unverified"] | None = Field(
        default=None, exclude_if=lambda value: value is None,
    )
    simulated: bool = False


class HostResult(StrictContract):
    dispatch_id: NonEmptyStr = Field(pattern=r"^dispatch-[0-9a-f]{24}$")
    output: dict[str, JsonValue]
    receipts: HostReceipts


class Host(Protocol):
    def dispatch(self, task: CodexDispatchRequest) -> HostResult: ...


class HostDispatchError(RuntimeError):
    """The host did not deliver a usable candidate. Its outcome may be unknown."""


class CodexCliHost:
    def __init__(
        self, cwd: Path, *, executable: str | Path | None = None, timeout_seconds: float = 1800
    ):
        self.cwd = cwd.resolve(strict=True)
        self.executable = str(executable or ("codex.exe" if os.name == "nt" else "codex"))
        if not self.cwd.is_dir():
            raise ValueError("Codex working directory must be a directory")
        if os.name == "nt" and Path(self.executable).suffix.lower() != ".exe":
            raise ValueError("configure a native Codex executable (.exe) on Windows")
        if not isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("Codex timeout must be finite and positive")
        self.timeout_seconds = timeout_seconds

    def dispatch(self, task: CodexDispatchRequest) -> HostResult:
        if (task.model, task.reasoning_effort) != (ENGINEER_MODEL, ENGINEER_EFFORT):
            raise ValueError("CodexCliHost requires the fixed engineer route")
        if (
            not task.cannot_approve_or_submit
            or task.execution_scope_ref is not None
            or task.expected_contract != ENGINEER_CONTRACT
        ):
            raise ValueError("CodexCliHost accepts candidate work only")
        prompt = (
            "Return one JSON object for the frozen task below. The engineering output contract "
            "has exactly two fields: artifacts (requested output reference to SHA-256 digest) "
            "and checks (acceptance criterion to JSON boolean). Limit writes to allowed_paths "
            "and respect read_only. Do not approve, run or submit scientific computation, "
            "cancel jobs, publish results, or access credentials.\n\n" + canonical_json(task)
        )
        with TemporaryDirectory(prefix="lead-codex-") as directory:
            answer = Path(directory) / "answer.json"
            # --approve-for-me selects workspace-write and conflicts with --sandbox.
            sandbox_args = (
                ["--sandbox", "read-only", "-c", 'approval_policy="never"']
                if task.read_only
                else ["--approve-for-me"]
            )
            command = [
                self.executable,
                "exec",
                *sandbox_args,
                "-m",
                ENGINEER_MODEL,
                "-c",
                f'model_reasoning_effort="{ENGINEER_EFFORT.value}"',
                "-C",
                str(self.cwd),
                "--output-last-message",
                str(answer),
                "-",
            ]
            try:
                subprocess.run(
                    command,
                    input=prompt,
                    encoding="utf-8",
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=self.timeout_seconds,
                    check=True,
                    shell=False,
                )
                output = EngineeringOutput.model_validate_json(answer.read_text(encoding="utf-8"))
            except (OSError, ValueError, subprocess.SubprocessError):
                raise HostDispatchError("Codex CLI did not deliver a valid candidate") from None
        return HostResult(
            dispatch_id=task.dispatch_id,
            output=output.model_dump(mode="json"),
            receipts=HostReceipts(
                requested_model=task.model, requested_effort=task.reasoning_effort
            ),
        )


class StubHost:
    """Synthetic host whose unfinished requests may be replayed once by the driver."""

    def __init__(self, respond: Callable[[CodexDispatchRequest], Mapping[str, object]]):
        self.respond = respond
        self.calls: list[CodexDispatchRequest] = []
        self._identities: dict[str, dict[str, object]] = {}

    def dispatch(self, task: CodexDispatchRequest) -> HostResult:
        self.calls.append(task)
        source = f"fixture://lead-host/{task.dispatch_id}"
        agent = f"fixture-agent-{task.dispatch_id}"
        result = HostResult.model_validate(
            {
                "dispatch_id": task.dispatch_id,
                "output": dict(self.respond(task)),
                "receipts": HostReceipts(
                    requested_model=task.model,
                    requested_effort=task.reasoning_effort,
                    actual_model=task.model,
                    actual_effort=task.reasoning_effort,
                    identity_source_ref=source,
                    agent_id=agent,
                    simulated=True,
                ),
            }
        )
        self._identities[source] = {
            "dispatch_id": task.dispatch_id,
            "invocation_id": f"fixture-invocation-{task.dispatch_id}",
            "agent_id": agent,
            "actual_model": task.model,
            "actual_effort": task.reasoning_effort.value,
            "output_hash": content_hash(result.output),
            "simulated": True,
        }
        return result

    def read_identity(self, source_ref: str) -> dict[str, object]:
        return self._identities[source_ref].copy()


class Review(StrictContract):
    status: Status
    rationale: NonEmptyStr


class LeadDecision(Review):
    task_id: NonEmptyStr
    dispatch_id: NonEmptyStr
    discussion_id: str | None = None
    synthesis: ResearchSynthesis | None = None
    resumable: bool = False


def review_engineering(task: LeadTask, output: EngineeringOutput) -> Review:
    missing = sorted(set(task.outputs) - output.artifacts.keys())
    unmet = [
        criterion for criterion in task.acceptance_criteria if not output.checks.get(criterion)
    ]
    if missing or unmet:
        return Review(
            status="needs_evidence", rationale="缺少产出或验收未通过：" + "、".join(missing + unmet)
        )
    return Review(status="advance", rationale="产出引用完整，验收项均通过离线规则。")


class _Handoff(StrictContract):
    request: CodexDispatchRequest
    attempts: Literal[1, 2]
    stub_replay: bool
    result: HostResult | None = None


class _Pause(Exception):
    def __init__(self, status: Status, rationale: str):
        self.status, self.rationale = status, rationale


@dataclass
class _CallBudget:
    remaining: int | None

    def reserve(self) -> None:
        if self.remaining == 0:
            raise _Pause("budget_paused", "本轮宿主调用额度已用完。")
        if self.remaining is not None:
            self.remaining -= 1


Contract = TypeVar("Contract", bound=StrictContract)


def _read(path: Path, contract: type[Contract]) -> Contract | None:
    return (
        contract.model_validate_json(path.read_text(encoding="utf-8")) if path.is_file() else None
    )


def _write(path: Path, contract: StrictContract) -> None:
    _atomic_json(path, contract.model_dump(mode="json"))


def _comparison_path(path: Path) -> Path:
    # Windows resolve() can return different aliases while ancestors are being created.
    if path.drive.startswith("\\\\?\\"):
        value = path.as_posix()
        if value[:8].lower() == "//?/unc/":
            return Path("//" + value[8:])
        if path.drive.endswith(":"):
            return Path(value[4:])
    return path


class LeadDriver:
    def __init__(
        self,
        root: Path,
        host: Host,
        *,
        reviewer: Callable[[LeadTask, EngineeringOutput], Review] = review_engineering,
        bridge: CoResearchHostBridge | None = None,
        research_hosts: Mapping[str, Host] | None = None,
    ):
        self.root = root.resolve()
        self.ledger = DispatchLedger(self.root)
        self.host, self.reviewer, self.bridge = host, reviewer, bridge
        self.research_hosts = dict(research_hosts or {})
        if bridge is not None and _comparison_path(bridge.root.resolve()) != _comparison_path(
            self.root
        ):
            raise ValueError("LeadDriver and co-research bridge must share the ledger root")

    @staticmethod
    def dispatch_plan(plan: LeadPlan) -> DispatchPlan:
        model = plan.public_pilot or ENGINEER_MODEL
        effort = ReasoningEffort.NONE if plan.public_pilot else ENGINEER_EFFORT
        pilot_binding = {"public_pilot_run": plan.plan_id} if plan.public_pilot else {}
        requests = []
        for task in plan.tasks:
            task_content = task.model_dump(mode="json")
            prompt = canonical_json(task_content)
            if len(prompt) > 4000:
                raise ValueError("PROMPT_BUDGET_EXCEEDED")
            identity = content_hash(
                {
                    "project_id": plan.project_id,
                    "task": task_content,
                    "model": model,
                    "effort": effort.value,
                    "contract": ENGINEER_CONTRACT,
                    **pilot_binding,
                }
            )
            requests.append(
                CodexDispatchRequest(
                    dispatch_id=f"dispatch-{identity[:24]}",
                    task_id=task.task_id,
                    role=task.role,
                    model=model,
                    reasoning_effort=effort,
                    bounded_prompt=prompt,
                    allowed_paths=task.allowed_paths,
                    read_only=task.read_only,
                    expected_contract=ENGINEER_CONTRACT,
                    parent_artifact_refs=tuple(sorted(task.input_refs)),
                )
            )
        return DispatchPlan(root_task_ids=(), batches=tuple((request,) for request in requests))

    def run(self, plan: LeadPlan, *, max_calls: int | None = None) -> tuple[LeadDecision, ...]:
        if max_calls is not None and (type(max_calls) is not int or max_calls < 0):
            raise ValueError("max_calls must be a nonnegative integer")
        # Capture nested values before recording and using the immutable plan.
        plan = LeadPlan.model_validate_json(plan.model_dump_json())
        project = plan.project_id
        directory = self._directory(project)
        plan_dir = directory / "plans" / content_hash(plan.plan_id)
        budget = _CallBudget(max_calls)
        decisions = []
        with FileLock(directory / "lead.lock"):
            path = plan_dir / "plan.json"
            frozen = _read(path, LeadPlan)
            if frozen is not None and frozen != plan:
                raise ValueError("LEAD_PLAN_CONFLICT")
            dispatches = self.dispatch_plan(plan)
            if frozen is None:
                _write(path, plan)
            for task, batch in zip(plan.tasks, dispatches.batches, strict=True):
                (request,) = batch
                path = plan_dir / f"{request.dispatch_id}.json"
                previous = _read(path, LeadDecision)
                if previous is None or previous.resumable:
                    self.ledger.record_plan(
                        project, DispatchPlan(root_task_ids=(), batches=(batch,))
                    )
                    review_path = plan_dir / f"{request.dispatch_id}.review.json"
                    decision = self._decide(project, task, request, budget, review_path)
                    if decision != previous:
                        _write(path, decision)
                else:
                    decision = previous
                    self.ledger.require_frozen_request(project, request)
                decisions.append(decision)
                if decision.status != "advance":
                    break
        return tuple(decisions)

    def collect(self, project_id: str, result: HostResult) -> bool:
        """Persist a late receipt for an already attempted request. Return true once."""
        result = HostResult.model_validate_json(result.model_dump_json())
        directory = self._directory(project_id)
        with FileLock(directory / "lead.lock"):
            path = self._handoff_path(project_id, result.dispatch_id)
            handoff = _read(path, _Handoff)
            if handoff is None:
                raise ValueError("LEAD_DISPATCH_INTENT_MISSING")
            self.ledger.require_frozen_request(project_id, handoff.request)
            adopted = self._accept(path, handoff, result)
            if handoff.request.expected_contract == ENGINEER_CONTRACT:
                self._observe_engineering(project_id, handoff.request, result)
            return adopted

    def _directory(self, project: str) -> Path:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", project):
            raise ValueError("invalid project identifier")
        directory = self.root / project / "routing" / "lead"
        if not _comparison_path(directory.resolve()).is_relative_to(_comparison_path(self.root)):
            raise ValueError("project path escapes ledger root")
        directory.mkdir(parents=True, exist_ok=True)
        return directory

    def _handoff_path(self, project: str, dispatch: str) -> Path:
        return self._directory(project) / "handoffs" / f"{dispatch}.json"

    @staticmethod
    def verifies_host_identity(request: CodexDispatchRequest, receipt: HostReceipts) -> bool:
        if request.model_binding is not None and receipt.actual_model is not None:
            cli = request.model_binding.cli
            if (receipt.actual_host_id, receipt.host_identity_sha256) != (
                cli.host_id, cli.host_identity_sha256,
            ) or not receipt.invocation_id or not receipt.agent_id:
                return False
        if receipt.effort_evidence is not None:
            return bool(request.model_binding and not receipt.simulated
                        and receipt.actual_model == request.model and receipt.identity_source_ref
                        and receipt.provider_model is None and receipt.provider_request_id is None
                        and request.model_binding.cli.matches_effort(
                            receipt.actual_effort, receipt.requested_effort, receipt.effort_evidence))
        if request.model == PUBLIC_PILOT_MODEL and request.reasoning_effort == ReasoningEffort.NONE:
            return receipt.actual_effort is None and (
                receipt.actual_model is None
                or (
                    receipt.actual_model == receipt.provider_model == request.model
                    and receipt.provider_request_id is not None
                    and receipt.identity_source_ref == "provider:deepseek-official"
                    and not receipt.simulated
                )
            )
        return (
            (receipt.actual_model, receipt.actual_effort)
            in {(None, None), (request.model, request.reasoning_effort)}
            and (receipt.actual_model is None or receipt.identity_source_ref is not None)
            and receipt.provider_model is None
            and receipt.provider_request_id is None
        )

    @staticmethod
    def _accept(path: Path, handoff: _Handoff, result: HostResult) -> bool:
        if handoff.result is not None:
            if handoff.result != result:
                raise ValueError("LEAD_RECEIPT_CONFLICT")
            return False
        request, receipt = handoff.request, result.receipts
        if (
            result.dispatch_id != request.dispatch_id
            or (receipt.requested_model, receipt.requested_effort)
            != (request.model, request.reasoning_effort)
            or not LeadDriver.verifies_host_identity(request, receipt)
        ):
            raise ValueError("LEAD_RECEIPT_BINDING_INVALID")
        if request.expected_contract == PROPOSAL_CONTRACT:
            ScientificProposal.model_validate(result.output)
        else:
            EngineeringOutput.model_validate(result.output)
        _write(path, handoff.model_copy(update={"result": result}))
        return True

    def _handoff(
        self,
        project: str,
        request: CodexDispatchRequest,
        host: Host | None,
        budget: _CallBudget,
        before_call: Callable[[], object] | None = None,
        *,
        prepared: bool = True,
    ) -> HostResult:
        self.ledger.require_frozen_request(project, request)
        path = self._handoff_path(project, request.dispatch_id)
        prior = _read(path, _Handoff)
        if prior is not None:
            if prior.request != request:
                raise ValueError("LEAD_HANDOFF_CONFLICT")
            if prior.result is not None:
                return prior.result
        if host is None:
            raise _Pause("needs_evidence", f"缺少宿主接线：{request.model}。")
        stub_host = isinstance(host, StubHost)
        can_launch = (
            stub_host and prior.stub_replay and prior.attempts == 1
            if prior is not None
            else prepared and request in self.ledger.pending(project)
        )
        if not can_launch:
            raise _Pause("needs_evidence", f"派发结果待对账：{request.dispatch_id}。")
        budget.reserve()
        handoff = _Handoff(request=request, attempts=2 if prior else 1, stub_replay=stub_host)
        _write(path, handoff)
        if before_call is not None:
            before_call()
        try:
            result = host.dispatch(request)
        except HostDispatchError as exc:
            raise _Pause("needs_evidence", f"宿主回执待对账：{request.dispatch_id}。") from exc
        self._accept(path, handoff, result)
        return result

    def _observe_engineering(
        self, project: str, request: CodexDispatchRequest, result: HostResult | None = None
    ) -> None:
        observation: dict[str, object] = {
            "request": request.model_dump(mode="json"),
            "status": "response_unknown",
        }
        if result is not None:
            observation.update(
                result.model_dump(mode="json"),
                status="returned_unverified",
                output_hash=content_hash(result.output),
            )
        self.ledger.observe_host(project, request.dispatch_id, observation)

    def _decide(
        self,
        project: str,
        task: LeadTask,
        request: CodexDispatchRequest,
        budget: _CallBudget,
        review_path: Path,
    ) -> LeadDecision:
        discussion_id = None
        try:
            result = self._handoff(
                project,
                request,
                self.host,
                budget,
                partial(self._observe_engineering, project, request),
            )
            self._observe_engineering(project, request, result)
            review = _read(review_path, Review)
            if review is None:
                review = self.reviewer(
                    task.model_copy(deep=True), EngineeringOutput.model_validate(result.output)
                )
                if review.status != "budget_paused":
                    _write(review_path, review)
            if review.status != "advance" or task.co_research is None:
                return LeadDecision(
                    task_id=task.task_id,
                    dispatch_id=request.dispatch_id,
                    status=review.status,
                    rationale=review.rationale,
                    resumable=review.status == "budget_paused",
                )
            packet = self._prepare_discussion(project, task, task.co_research, result)
            discussion_id = packet.discussion_id
            synthesis = self._research(project, packet, budget)
            status = (
                "advance"
                if synthesis.decision_status == "can_advance"
                else synthesis.decision_status
            )
            return LeadDecision(
                task_id=task.task_id,
                dispatch_id=request.dispatch_id,
                status=status,
                rationale=synthesis.rationale,
                discussion_id=discussion_id,
                synthesis=synthesis,
            )
        except _Pause as pause:
            return LeadDecision(
                task_id=task.task_id,
                dispatch_id=request.dispatch_id,
                status=pause.status,
                rationale=pause.rationale,
                discussion_id=discussion_id,
                resumable=True,
            )

    def _prepare_discussion(
        self, project: str, task: LeadTask, spec: CoResearchSpec, result: HostResult
    ) -> DiscussionPacket:
        if self.bridge is None:
            raise _Pause("needs_evidence", "关键节点缺少共研桥接线。")
        if result.receipts.simulated != self.bridge.simulation:
            raise ValueError("Lead candidate and co-research simulation modes differ")
        evidence = {
            **task.input_refs,
            f"lead-candidate:{result.dispatch_id}": content_hash(result.output),
        }
        choices = [(model, effort.value) for model, effort in spec.choices]
        prepared = self.bridge.prepare(
            project,
            question=spec.question,
            trigger=spec.trigger,
            evidence=evidence,
            **({"frozen_bindings": spec.frozen_bindings} if spec.frozen_bindings is not None
               else {"choices": choices}),
        )
        packet = DiscussionPacket.model_validate(
            self.bridge.resume(project, prepared["discussion_id"])
        )
        first_pair = [
            (entry["request"]["model"], entry["request"]["reasoning_effort"])
            for entry in packet.dispatches[:2]
        ]
        if first_pair != choices or packet.trigger != spec.trigger:
            raise ValueError("LEAD_DISCUSSION_CONFLICT")
        return packet

    def _research(
        self, project: str, packet: DiscussionPacket, budget: _CallBudget
    ) -> ResearchSynthesis:
        bridge = self.bridge
        assert bridge is not None
        if packet.synthesis is not None:
            return packet.synthesis
        def collect_proposal(entry, call_budget):
            request = CodexDispatchRequest.model_validate(entry["request"])
            args = (project, packet.discussion_id, request.dispatch_id)
            if not entry["status"].startswith("verified"):
                prepared = entry["status"] == "prepared"
                result = self._handoff(
                    project,
                    request,
                    self.research_hosts.get(
                        request.model_binding.cli.host_id if request.model_binding else request.model
                    ),
                    call_budget,
                    partial(bridge.claim, *args) if prepared else None,
                    prepared=prepared,
                )
                receipt = result.receipts
                if receipt.simulated != bridge.simulation:
                    raise ValueError("peer receipt and co-research simulation modes differ")
                if receipt.agent_id is None or receipt.identity_source_ref is None:
                    raise _Pause("needs_evidence", f"提案缺少宿主身份回执：{request.dispatch_id}。")
                if entry["status"] != "returned_unverified":
                    bridge.attach(*args, agent_id=receipt.agent_id)
                entry = bridge.complete(
                    *args, output=result.output, source_ref=receipt.identity_source_ref
                )
                if not entry["status"].startswith("verified"):
                    raise _Pause("needs_evidence", f"提案宿主身份待核对：{request.dispatch_id}。")
            return ScientificProposal.model_validate(entry["output"])

        active = [entry for entry in packet.dispatches if entry["status"] != "not_started"]
        can_run_together = (
            len(active) == 2
            and all(entry["status"] == "prepared" for entry in active)
            and (budget.remaining is None or budget.remaining >= len(active))
        )
        if can_run_together:
            # Reserve up front. Each worker owns one attempt and an isolated input.
            for _ in active:
                budget.reserve()
            with ThreadPoolExecutor(max_workers=2) as pool:
                proposals = list(pool.map(
                    lambda entry: collect_proposal(entry, _CallBudget(1)), active,
                ))
        else:
            proposals = [collect_proposal(entry, budget) for entry in active]

        positions = list(dict.fromkeys(proposal.proposal for proposal in proposals))
        disagreements = positions if len(positions) > 1 else []
        unresolved = list(
            dict.fromkeys(item for proposal in proposals for item in proposal.unresolved)
        )
        checks = list(
            dict.fromkeys(
                item for proposal in proposals for item in proposal.discriminating_next_steps
            )
        )
        missing = bool(disagreements or unresolved)
        synthesis = bridge.synthesize(
            project,
            packet.discussion_id,
            decision="补充能区分提案的证据" if missing else "推进下一项候选工作",
            rationale="提案存在分歧或未解决的问题。"
            if missing
            else "提案结论一致，未报告未决问题。",
            disagreements=disagreements,
            unresolved=unresolved,
            adopted=checks,
            decision_status="needs_evidence" if missing else "can_advance",
        )
        return ResearchSynthesis.model_validate(synthesis)
