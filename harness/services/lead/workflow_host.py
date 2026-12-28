"""Translate authorized workflow stages to native host dispatches."""

from dataclasses import dataclass
from typing import Callable, Mapping

from llm_materials.routing.co_research_policy import ProducerIdentity
from llm_materials.routing.dispatch import CodexDispatchRequest
from llm_materials.workflow.approval import canonical_json

from .cli_hosts import ResearchCliHost, ResearchHostResult
from .driver import HostDispatchError
from .workflow_runner import StageReceipt, StageRequest


_EVIDENCE_GUIDANCE = """先阅读本次正式记忆查询的结果，核对哪些历史决定、方法和适用条件与当前研究有关。
若已有查询回执，不要重复发起同一查询。保留查询词、状态、相关记忆 ID 和出处。
有工具时可按 ID 展开相关详情，有明确缺项时最多补查两次。无匹配、不可用、拒绝或详情不足时如实交接，继续其他取证。
按待核实问题查 Wiki、原件或数据库，记录真实来源和适用条件。历史记忆用于恢复上下文，新增执行依当前授权。
"""


def _recall_for_evidence(stage, *, include_details):
    from ..knowledge.scoped_recall import (
        local_memory_access, read_project_memory_detail, search_project_memory,
    )
    from ..mcp import Rejection

    if not stage.evidence_objective:
        return {"status": "unavailable", "code": "NO_CONFIRMED_OBJECTIVE"}

    query = " ".join(stage.evidence_objective.split()).encode("utf-8")[:256].decode("utf-8", errors="ignore")

    def resolve():
        access = local_memory_access(stage.scope.project_id)
        if access.pin.ownership_version != stage.scope.ownership_version:
            raise Rejection("BINDING_CHANGED", "memory:binding")
        return access

    try:
        from .research_branches import branch_for_task, project_dir
        pin = resolve().pin
        target = branch_for_task(project_dir(pin), stage.scope.task_ref)
        if target and target["ownership_version"] != pin.ownership_version:
            raise Rejection("BINDING_CHANGED", "memory:branch")
        result = search_project_memory(query, resolve=resolve, limit=5,
                                       branch_id=target["branch_id"] if target else None)
    except Rejection as exc:
        return {"query": query, "status": exc.status, "code": exc.error["code"]}

    if include_details:
        local_hits = [hit for hit in result["hits"] if hit["scope"] == "project"]
        for hit in local_hits[:2]:
            try:
                hit["record"] = read_project_memory_detail(hit["memory_id"], resolve=resolve)
            except Rejection as exc:
                hit["record"] = {"status": exc.status, "code": exc.error["code"]}
    return {"query": query, **result}


@dataclass(frozen=True)
class StageHandler:
    contract: str
    prepare: Callable[[StageRequest], str]
    adopt: Callable[[StageRequest, ResearchHostResult], StageReceipt]


class WorkflowHostDispatcher:
    """Only the deployer supplies handlers, bounded inputs and authoritative adoption."""

    def __init__(
        self, *,
        hosts: Mapping[tuple[str, str, str], ResearchCliHost],
        handlers: Mapping[str, StageHandler],
        confirm: Callable[[StageRequest], StageReceipt],
        owner: Callable[[StageRequest], StageReceipt] | None = None,
    ):
        self.hosts = dict(hosts)
        self.handlers = dict(handlers)
        self.confirm = confirm
        self.owner = owner

    def __call__(self, stage: StageRequest) -> StageReceipt:
        binding = stage.model
        if stage.owner_stage:
            if binding is not None or self.owner is None or stage.stage not in {"lead", "synthesis"}:
                raise HostDispatchError("workflow stage has no bound main conversation")
            return self.owner(stage)
        if binding is None:
            if stage.stage != "confirmation":
                raise HostDispatchError("workflow stage has no verified delegate")
            return self.confirm(stage)
        cli = binding.cli
        host = self.hosts.get((cli.host_id, cli.model, cli.effort.value))
        handler = self.handlers.get(stage.stage)
        if host is None or handler is None:
            raise HostDispatchError("workflow stage has no registered host or contract")
        # The reviewer may see supporting context, but the reviewed producer list
        # names exactly the artifacts for which an independent verdict is issued.
        parents = (
            tuple(item.artifact_ref for item in binding.reviewed)
            if binding.reviewed else tuple(artifact.ref for artifact in stage.sources.values())
        )
        prompt = handler.prepare(stage)
        if stage.stage == "evidence":
            memory = _recall_for_evidence(stage, include_details=cli.channel == "codex-native")
            prompt = f"{prompt}\n当前项目 ID：{stage.scope.project_id}\n{_EVIDENCE_GUIDANCE}\n{canonical_json(memory)}"
        request = CodexDispatchRequest(
            dispatch_id="dispatch-" + stage.dispatch_id[:24],
            task_id=stage.round_id + ":" + stage.stage,
            role=binding.delegation.role,
            model_binding=binding,
            model=cli.model,
            reasoning_effort=cli.effort,
            bounded_prompt=prompt + "\n" + canonical_json({
                "sources": {key: ref.model_dump(mode="json") for key, ref in stage.sources.items()},
            }),
            allowed_paths=(),
            read_only=True,
            expected_contract=handler.contract,
            parent_artifact_refs=parents,
        )
        result = host.dispatch(request)
        proof = result.receipts
        if (
            result.dispatch_id != request.dispatch_id
            or proof.simulated
            or not cli.matches_effort(proof.actual_effort, proof.requested_effort, proof.effort_evidence)
            or (proof.actual_model, proof.actual_host_id,
                proof.host_identity_sha256)
            != (cli.model, cli.host_id, cli.host_identity_sha256)
            or not proof.invocation_id or not proof.agent_id or not proof.identity_source_ref
        ):
            raise HostDispatchError("unverified workflow host result")
        adopted = handler.adopt(stage, result)
        if adopted.dispatch_id != stage.dispatch_id or adopted.receipt_ref != proof.identity_source_ref:
            raise ValueError("WORKFLOW_RECIPIENT_RECEIPT_MISMATCH")
        return adopted.model_copy(update={
            "actual_effort": proof.actual_effort,
            "effort_evidence": proof.effort_evidence,
            "native_call_id": proof.invocation_id,
            "producer": ProducerIdentity(
                artifact_ref=adopted.artifact.ref if adopted.artifact else adopted.receipt_ref,
                actual_model=proof.actual_model,
                actual_host_id=proof.actual_host_id,
                host_identity_sha256=proof.host_identity_sha256,
                receipt_ref=proof.identity_source_ref,
            ),
        })

