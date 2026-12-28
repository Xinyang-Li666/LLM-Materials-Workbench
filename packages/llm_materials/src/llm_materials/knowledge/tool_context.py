"""Bound capability cards and concise, versioned research evidence for agent inputs."""

from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import model_validator

from llm_materials.contracts.common import NonEmptyStr, Sha256Hex, StrictContract
from llm_materials.workflow.research_context import ResearchContext

from .contracts import canonical_sha256
from .scicrucible import CapabilitySnapshot


class ToolCard(StrictContract):
    tool_id: NonEmptyStr
    purpose: NonEmptyStr
    use_when: NonEmptyStr
    required_inputs: tuple[NonEmptyStr, ...]
    returns: NonEmptyStr
    availability: Literal["available", "unavailable"]
    side_effect: NonEmptyStr
    authorization: NonEmptyStr
    invocation: dict[str, Any]
    skill_ref: str | None = None


class ToolDecisionContext(StrictContract):
    schema_version: Literal["llm-mc-tool-context/1.0"] = "llm-mc-tool-context/1.0"
    tools: tuple[ToolCard, ...]
    reusable_results: tuple[dict[str, Any], ...] = ()
    evidence_gaps: tuple[str, ...] = ()
    context_hash: Sha256Hex

    @model_validator(mode="after")
    def valid_budget_and_hash(self):
        if len(self.model_dump_json()) > 6000:
            raise ValueError("tool context exceeds 6000 characters")
        if (
            canonical_sha256(self.model_dump(mode="json", exclude={"context_hash"}))
            != self.context_hash
        ):
            raise ValueError("tool context hash mismatch")
        return self


def _evidence_cards(project_id: str, capability_snapshot: CapabilitySnapshot) -> list[ToolCard]:
    specs = (
        (
            "probe",
            "发现证据来源",
            "相关知识问题先轻量定位",
            ("query: str", "limit: 1..5"),
            {"query": "<question>"},
        ),
        (
            "expand",
            "展开来源证据",
            "需要读取probe命中的记录",
            ("source_id: str", "record_ids: list[str]", "columns/where/limit: optional"),
            {"source_id": "<source-id>", "record_ids": ["<record-id>"]},
        ),
        (
            "query",
            "查询材料记录",
            "已知数据集和筛选条件",
            (
                "dataset: path",
                "record_ids/property_ids/where OR summary_only",
                "columns/limit/max_chars: optional",
            ),
            {"dataset": "<dataset>", "where": {"<field>": "<value>"}},
        ),
        (
            "export",
            "导出完整分析输入",
            "统计或数据分析需要完整数据",
            (
                "route: dataset|task_compile|task_view",
                "route-specific ArtifactRef inputs",
                "output_dir; artifact_root",
            ),
            {
                "route": "dataset",
                "dataset": "<dataset>",
                "requirements_ref": {
                    "relative_path": "requirements.json",
                    "sha256": "<sha256>",
                    "size_bytes": 0,
                    "media_type": "application/json",
                },
                "output_dir": "<project-output>",
            },
        ),
    )
    cards = []
    for action, purpose, when, inputs, payload in specs:
        available = (
            capability_snapshot.status == "available"
            and capability_snapshot.capabilities.get(action) == "available"
        )
        if action == "expand" and capability_snapshot.capabilities.get("wiki_window") == "available":
            inputs = (*inputs, "Wiki 定位用 line + expected_sha256（取候选 fingerprint），不混用记录选择器")
            when = "按候选定位读原文和条件，来源变化时重新 probe；区分原始证据、作者解释与限制"
        request: dict[str, Any] = {"action": action, "payload": payload}
        if action == "export":
            request["artifact_root"] = "<project-artifacts>"
        cards.append(
            ToolCard(
                tool_id=f"scicrucible.{action}",
                purpose=purpose,
                use_when=when,
                required_inputs=inputs,
                returns="summary操作及数据状态、原生引用",
                availability="available" if available else "unavailable",
                side_effect="本项目目录写导出" if action == "export" else "只读",
                authorization="按已确认研究范围；只读不伪造批准",
                invocation={"kind": "scicrucible", "project_id": project_id, "payload": request},
                skill_ref="bound-scicrucible:forge-think/forge-writing"
                if capability_snapshot.skill_readable
                else None,
            )
        )
    return cards


def _additional_scicrucible_cards(
    project_id: str, capability_snapshot: CapabilitySnapshot
) -> list[ToolCard]:
    cards = []
    publication = (
        (
            "prepare_calculation",
            "准备计算入库候选",
            "已有可追溯计算结果需要入库",
            {
                "feedback_package": "<feedback-package>",
                "profile_ref": "<ArtifactRef>",
                "dataset": "<registered-dataset>",
                "expected_catalog_sha256": "<catalog-hash>",
                "output_dir": "<proposal-directory>",
            },
        ),
        (
            "stage_calculation",
            "核对确认并暂存",
            "精确候选已获得宿主确认",
            {
                "prepared_dir": "<proposal-directory>",
                "confirmation_ref": "<ArtifactRef>",
                "output_dir": "<staged-directory>",
            },
        ),
        (
            "publish_calculation",
            "发布并对账计算记录",
            "已有已确认暂存批次；一般继续不授权入库",
            {
                "batch_ref": "<ArtifactRef>",
                "dataset": "<registered-dataset>",
                "expected_catalog_sha256": "<catalog-hash>",
            },
        ),
    )
    for action, purpose, when, payload in publication:
        available = capability_snapshot.capabilities.get(action) == "available"
        cards.append(
            ToolCard(
                tool_id=f"scicrucible.{action}",
                purpose=purpose,
                use_when=when,
                required_inputs=tuple(payload) + ("artifact_root; actor;真实ArtifactRef",),
                returns="候选/暂存/发布回执，保留计算来源",
                availability="available" if available else "unavailable",
                side_effect="候选工件" if action != "publish_calculation" else "正式数据库写入",
                authorization="精确确认绑定目标、来源、记录和性质；不自造用户批准",
                invocation={
                    "kind": "scicrucible",
                    "project_id": project_id,
                    "actor": "<actor>",
                    "payload": {
                        "action": action,
                        "artifact_root": "<artifact-root>",
                        "payload": payload,
                    },
                },
            )
        )
    for name, purpose, when in (
        ("forge-think", "知识锚定研究讨论", "解释机制、比较假设或讨论材料设计"),
        ("forge-writing", "证据锚定学术写作", "按已知研究背景与主报告起草论证"),
    ):
        relative = f".agents/skills/{name}/SKILL.md"
        cards.append(
            ToolCard(
                tool_id=f"scicrucible.{name}",
                purpose=purpose,
                use_when=when,
                required_inputs=("用户科学问题；已有项目背景/证据引用",),
                returns="根Agent按绑定技能执行讨论或写作；不构成查库回执",
                availability="available"
                if name in capability_snapshot.source_identity.get("readable_skills", ())
                else "unavailable",
                side_effect="读取绑定技能说明",
                authorization="遵守已确认研究范围",
                invocation={
                    "operation": "read_skill",
                    "binding": "configured-scicrucible",
                    "relative_path": relative,
                },
                skill_ref=f"bound-scicrucible:{relative}",
            )
        )
    return cards


def build_tool_context(
    project_id: str,
    *,
    capability_snapshot: CapabilitySnapshot,
    research_context: ResearchContext | None,
    design_capabilities: dict[str, Any] | None = None,
    evidence_only: bool = False,
) -> ToolDecisionContext:
    """Use inspected capabilities only; no database reads or scientific ranking."""
    cards = _evidence_cards(project_id, capability_snapshot)
    if not evidence_only:
        cards.extend(_additional_scicrucible_cards(project_id, capability_snapshot))
    if not evidence_only and design_capabilities is not None:
        cards.append(
            ToolCard(
                tool_id="material_design.index",
                purpose="材料设计能力索引",
                use_when="提取训练数据、预测、设计候选或接收观察",
                required_inputs=("action",),
                returns="动作参数、真实可用性及工件引用",
                availability="available",
                side_effect="按动作说明",
                authorization="已确认范围；执行另核预算授权",
                invocation={
                    "kind": "material_design",
                    "project_id": project_id,
                    "payload": {"action": "capabilities", "action_id": "discover"},
                },
                skill_ref=".agents/skills/llm-materials-research/references/inverse-design.md",
            )
        )
    data: dict[str, Any] = dict(
        schema_version="llm-mc-tool-context/1.0",
        tools=[c.model_dump(mode="json") for c in cards],
        reusable_results=[],
        evidence_gaps=[],
    )
    # Keep action selection and authorization visible. Long IDs can be filled
    # from the current project when the same ID repeats across invocation examples.
    if len(json.dumps(data, ensure_ascii=False, separators=(",", ":"))) + 350 > 6000:
        for card in data["tools"]:
            invocation = card["invocation"]
            if invocation.get("project_id") == project_id:
                invocation["project_id"] = "<当前项目ID>"
        data["evidence_gaps"].append("调用示例中的 <当前项目ID> 用当前课题 ID 填写")
    if capability_snapshot.status != "available":
        data["evidence_gaps"].append("SciCrucible绑定不可用；不能据此声称查库零匹配")
    if not evidence_only and (
        capability_snapshot.capabilities.get("publish_calculation") != "available"
    ):
        data["evidence_gaps"].append("计算发布动作尚不可用")
    data["evidence_gaps"].append("probe仅定位来源；学习数据用完整export，不使用query窗口")
    if not evidence_only and research_context and research_context.design_refs:
        for ref in research_context.design_refs:
            item = {
                "design_ref": ref,
                "outcome": "receipt_reference",
                "expand": "material_design.resume",
            }
            candidate = {**data, "reusable_results": [*data["reusable_results"], item]}
            if len(json.dumps(candidate, ensure_ascii=False, separators=(",", ":"))) + 180 < 6000:
                data = candidate
            else:
                data["evidence_gaps"].append("设计引用超出预算；从research_context展开design_refs")
                break
    uses = research_context.tool_uses if research_context else ()
    for use in uses:
        if use.outcome in ("used", "reused"):
            item = use.model_dump(mode="json")
            candidate = {**data, "reusable_results": [*data["reusable_results"], item]}
            # Reserve room to report omitted results without dropping executable tool cards.
            if len(json.dumps(candidate, ensure_ascii=False, separators=(",", ":"))) + 220 < 6000:
                data = candidate
            else:
                data["evidence_gaps"].append(
                    "已有结果摘要超出预算；可从项目research_context展开剩余tool_uses"
                )
                break
    return ToolDecisionContext(**data, context_hash=canonical_sha256(data))
