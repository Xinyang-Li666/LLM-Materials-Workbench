"""Deterministic evidence-use authorization."""

from __future__ import annotations

from .models import (
    AccessScope,
    ContentKind,
    EvidenceAuthorization,
    EvidenceRef,
    EvidenceUse,
    KnowledgeScope,
    PublicationScope,
    RedistributionPolicy,
)


def authorize_evidence_use(
    evidence: EvidenceRef,
    scope: KnowledgeScope,
    use: EvidenceUse,
) -> EvidenceAuthorization:
    failures: list[str] = []
    if evidence.project_id is not None and evidence.project_id != scope.project_id:
        failures.append("PROJECT_SCOPE_MISMATCH")
        return _decision(evidence, use, failures)
    if evidence.source_type not in scope.allowed_source_types:
        failures.append("SOURCE_TYPE_NOT_ALLOWED")
        return _decision(evidence, use, failures)

    if use is EvidenceUse.EXTERNAL_LLM:
        if not scope.allow_external_llm:
            failures.append("EXTERNAL_LLM_NOT_ALLOWED")
        if evidence.content_kind is ContentKind.FULL_TEXT and not scope.allow_full_text_external:
            failures.append("FULL_TEXT_EXTERNAL_NOT_ALLOWED")
        if not evidence.allow_external_processing:
            failures.append("EVIDENCE_EXTERNAL_PROCESSING_PROHIBITED")
    elif use is EvidenceUse.PUBLICATION:
        if scope.publication_scope is not PublicationScope.PUBLIC_RELEASE:
            failures.append("PUBLICATION_SCOPE_PRIVATE")
        if evidence.license.redistribution in {
            RedistributionPolicy.PROHIBITED,
            RedistributionPolicy.UNKNOWN,
        }:
            failures.append("REDISTRIBUTION_PROHIBITED")
        if evidence.access_scope is not AccessScope.PUBLIC:
            failures.append("EVIDENCE_NOT_PUBLIC")
    return _decision(evidence, use, failures)


def _decision(
    evidence: EvidenceRef, use: EvidenceUse, failures: list[str]
) -> EvidenceAuthorization:
    return EvidenceAuthorization(
        evidence_id=evidence.evidence_id,
        use=use,
        allowed=not failures,
        failure_codes=tuple(failures),
    )
