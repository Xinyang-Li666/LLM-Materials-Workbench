"""One explicit confirmation for a sequence of already frozen approval gates."""

from typing import Literal

from pydantic import Field

from llm_materials.contracts.common import Sha256Hex, StrictContract
from llm_materials.contracts.execution import ApprovalStage


class ApprovalBundleItem(StrictContract):
    stage: Literal[
        ApprovalStage.DESIGN, ApprovalStage.PLAN, ApprovalStage.START, ApprovalStage.SUBMISSION
    ]
    artifact_version: int = Field(ge=1)
    artifact_hash: Sha256Hex
