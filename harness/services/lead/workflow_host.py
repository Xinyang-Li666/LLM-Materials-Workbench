"""Translate authorized workflow stages to native host dispatches."""

from dataclasses import dataclass
from typing import Callable, Mapping

from llm_materials.routing.co_research_policy import ProducerIdentity
from llm_materials.routing.dispatch import CodexDispatchRequest
from llm_materials.workflow.approval import canonical_json

from .cli_hosts import ResearchCliHost, ResearchHostResult
from .driver import HostDispatchError
from .workflow_runner import StageReceipt, StageRequest


_EVIDENCE_GUIDANCE = """按当前委托拆出要核实的事实。涉及历史项目时，先以记忆分发职责查正式项目记忆，保留首次命中顺序，按 ID 核对正式详情；有具体缺项时最多补查两轮。再按工具分发职责处理仍需原件、数据库或计算工具的事项。按本阶段原交付合同登记查到的内容、适用条件、出处和待查项，区分超时、拒绝、无匹配和详情不足；回查补得的信息单独标记。只有真实读取或工具回执才能标记完成。历史授权文字仅供定位，新增执行依当前授权。"""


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
            prompt = f"{prompt}\n{_EVIDENCE_GUIDANCE}"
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

