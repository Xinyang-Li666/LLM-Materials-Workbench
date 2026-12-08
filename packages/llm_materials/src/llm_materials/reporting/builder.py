"""Build a canonical Markdown research report from validated claims."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Annotated

from pydantic import Field, field_validator

from ..contracts.common import NonEmptyStr, Sha256Hex, StrictContract
from .models import (
    ClaimCategory,
    ReportClaim,
    ReportManifest,
    ReportPackage,
    ReproducibilityLevel,
)


_CATEGORY_LABELS = {
    ClaimCategory.OBSERVATION: "观察结果",
    ClaimCategory.DERIVED: "计算结果",
    ClaimCategory.SUPPORTED_INTERPRETATION: "有证据支持的解释",
    ClaimCategory.HYPOTHESIS: "待验证假设",
    ClaimCategory.RECOMMENDATION: "研究建议",
    ClaimCategory.LIMITATION: "局限性",
}


class ReportRequest(StrictContract):
    report_id: NonEmptyStr
    project_id: NonEmptyStr
    title: NonEmptyStr
    research_contract_hash: Sha256Hex
    claims: Annotated[tuple[ReportClaim, ...], Field(min_length=1)]
    narrative_markdown: NonEmptyStr | None = None
    decision_ids: tuple[NonEmptyStr, ...]
    artifact_refs: tuple[NonEmptyStr, ...]
    reproducibility_level: ReproducibilityLevel

    @field_validator("claims")
    @classmethod
    def require_unique_claim_ids(
        cls, values: tuple[ReportClaim, ...]
    ) -> tuple[ReportClaim, ...]:
        identifiers = tuple(item.claim_id for item in values)
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("report claim IDs must be unique")
        return values


class ReportBuilder:
    def build(self, request: ReportRequest) -> ReportPackage:
        analysis_ids = _unique(
            item.analysis_id for item in request.claims if item.analysis_id is not None
        )
        claim_artifacts = (
            reference
            for item in request.claims
            for reference in (
                *item.evidence_refs,
                *((item.structure_ref,) if item.structure_ref else ()),
                *((item.dp_model_ref,) if item.dp_model_ref else ()),
            )
        )
        artifacts = _unique((*request.artifact_refs, *claim_artifacts))
        manifest = ReportManifest.create(
            report_id=request.report_id,
            project_id=request.project_id,
            research_contract_hash=request.research_contract_hash,
            analysis_ids=analysis_ids,
            decision_ids=_unique(request.decision_ids),
            claim_ids=tuple(item.claim_id for item in request.claims),
            artifact_refs=artifacts,
            reproducibility_level=request.reproducibility_level,
        )
        markdown = self._render(request, manifest)
        return ReportPackage(manifest=manifest, claims=request.claims, markdown=markdown)

    @staticmethod
    def _render(request: ReportRequest, manifest: ReportManifest) -> str:
        lines = [f"# {request.title}", ""]
        if request.narrative_markdown is not None:
            lines.extend(
                (
                    "## 科学分析与讨论",
                    "",
                    request.narrative_markdown.strip(),
                    "",
                )
            )
        lines.extend(("## 研究摘要", ""))
        summary = tuple(
            item
            for item in request.claims
            if item.formal_conclusion
            or item.category in {ClaimCategory.RECOMMENDATION, ClaimCategory.LIMITATION}
        )
        for item in summary or request.claims[:1]:
            lines.append(_claim_line(item))

        lines.extend(("", "## 结果与结论依据", ""))
        for category in ClaimCategory:
            grouped = tuple(item for item in request.claims if item.category is category)
            if not grouped:
                continue
            lines.extend((f"### {_CATEGORY_LABELS[category]}", ""))
            for item in grouped:
                lines.append(_claim_line(item))
                if item.formal_conclusion:
                    lines.extend(
                        (
                            f"  - 计算条件：`{item.conditions}`",
                            f"  - 结构：`{item.structure_ref}`",
                            f"  - 势函数模型：`{item.dp_model_ref}`",
                            f"  - 分析记录：`{item.analysis_id}`",
                        )
                    )
            lines.append("")

        lines.extend(
            (
                "## 证据与溯源附录",
                "",
                "| 结论编号 | 类别 | 证据来源 | 分析记录 |",
                "|---|---|---|---|",
            )
        )
        for item in request.claims:
            evidence = "<br>".join(_escape_table(value) for value in item.evidence_refs)
            analysis = _escape_table(item.analysis_id or "不适用")
            lines.append(
                f"| {_escape_table(item.claim_id)} | {_CATEGORY_LABELS[item.category]} | "
                f"{evidence} | {analysis} |"
            )
        lines.extend(("", f"溯源清单哈希：`{manifest.content_hash}`", ""))
        return "\n".join(lines)


def _claim_line(claim: ReportClaim) -> str:
    prefix = f"- [{_CATEGORY_LABELS[claim.category]}] {claim.statement}"
    if not claim.formal_conclusion:
        return prefix
    return f"{prefix} ({claim.value} ± {claim.uncertainty} {claim.unit}; {claim.analysis_id})"


def _unique(values: Iterable[str | None]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(value for value in values if value is not None))


def _escape_table(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", " ")
