"""Explicit conversion of deterministic analysis claims into report claims."""

from __future__ import annotations

from ..analysis.models import ClaimLevel, ScientificClaim
from .models import ClaimCategory, ReportClaim

_CATEGORY_BY_LEVEL = {
    ClaimLevel.VERIFIED: ClaimCategory.DERIVED,
    ClaimLevel.PROVISIONAL: ClaimCategory.DERIVED,
    ClaimLevel.DIAGNOSTIC: ClaimCategory.OBSERVATION,
    ClaimLevel.HYPOTHESIS: ClaimCategory.HYPOTHESIS,
}


def analysis_claim_to_report_claim(
    claim: ScientificClaim,
    *,
    analysis_id: str,
    structure_ref: str,
    dp_model_ref: str,
    formal_conclusion: bool,
) -> ReportClaim:
    return ReportClaim(
        claim_id=claim.claim_id,
        category=_CATEGORY_BY_LEVEL[claim.level],
        statement=claim.statement,
        value=claim.value,
        unit=claim.unit,
        uncertainty=claim.uncertainty,
        conditions=claim.conditions,
        structure_ref=structure_ref,
        dp_model_ref=dp_model_ref,
        analysis_id=analysis_id,
        evidence_refs=claim.evidence_refs,
        limitations=claim.limitations,
        formal_conclusion=formal_conclusion,
    )
