"""Identity matching for reusable first-use MD environment receipts."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from llm_materials.contracts.common import Sha256Hex, StrictContract
from llm_materials.validation.capabilities import LammpsRuntimeProfile
from llm_materials.workflow.approval import content_hash
from llm_materials.workflow.artifacts import CheckReceipt

from .models import ExecutionProfile, ResourceRequest


class MDEnvironmentIdentity(StrictContract):
    cluster_id: str
    batch_type: str
    context_type: str
    scheduler_queue: str
    node_class: str
    accelerator_class: str | None = None
    container_image_digest: str | None = None
    launcher_environment_hash: Sha256Hex | None = None
    runtime_libraries_hash: Sha256Hex
    launcher: tuple[str, ...] = Field(min_length=1)
    configured_lammps_executable: str | None = None
    container_launcher_hash: Sha256Hex | None = None
    lammps_version: str
    deepmd_version: str
    executable_hash: Sha256Hex
    software_content_hash: Sha256Hex


class EnvironmentCheckDecision(StrictContract):
    status: Literal["reusable", "verification_required"]
    reason_codes: tuple[str, ...]
    receipt_ref: str | None = None
    identity_hash: Sha256Hex | None = None


def declared_md_environment_key(
    profile: ExecutionProfile, resources: ResourceRequest
) -> Sha256Hex:
    """Stable lookup selector used only to locate a receipt before node identity is known."""
    return content_hash(
        {
            "cluster_id": profile.cluster_id,
            "batch_type": profile.batch_type.value,
            "context_type": profile.context_type.value,
            "scheduler_queue": resources.queue,
            "configured_lammps_executable": profile.lammps_executable,
            "container_launcher": (
                content_hash(profile.container_launcher)
                if profile.container_launcher is not None
                else None
            ),
        }
    )


def resolve_md_environment_check(
    profile: ExecutionProfile,
    observed: LammpsRuntimeProfile | None,
    receipts: tuple[CheckReceipt, ...],
    *,
    resources: ResourceRequest,
    evidence_resolver=None,
) -> EnvironmentCheckDecision:
    """Reuse only a passed node-level record bound to actual launcher/software identity.

    Resource count, walltime, composition, temperature and timestep are deliberately
    absent from this key; they do not change the site runtime being verified.
    """
    if observed is None:
        return EnvironmentCheckDecision(
            status="verification_required", reason_codes=("runtime_identity_unobserved",)
        )
    # Project/profile labels are provenance, not software identity. The complete
    # site/queue/launcher/runtime identity and live evidence are checked below.
    if (
        not observed.node_class
        or observed.node_class.lower() == "unknown"
        or not observed.runtime_libraries_hash
        or observed.lammps_version.lower() == "unknown"
        or observed.deepmd_version.lower() in {"unknown", "unavailable"}
    ):
        return EnvironmentCheckDecision(
            status="verification_required", reason_codes=("runtime_identity_incomplete",)
        )
    if resources.gpu_per_node > 0 and observed.accelerator_class in (None, "unknown"):
        return EnvironmentCheckDecision(
            status="verification_required", reason_codes=("accelerator_identity_missing",)
        )
    if evidence_resolver is None:
        return EnvironmentCheckDecision(
            status="verification_required", reason_codes=("evidence_resolver_unavailable",)
        )
    uses_container = any(
        token.rsplit("/", 1)[-1].lower() in {"apptainer", "singularity", "docker", "podman"}
        for token in observed.command_argv
    )
    if (uses_container or profile.container_launcher is not None) and not (
        observed.container_image_digest
    ):
        return EnvironmentCheckDecision(
            status="verification_required", reason_codes=("container_image_identity_missing",)
        )
    identity = MDEnvironmentIdentity(
        cluster_id=profile.cluster_id,
        batch_type=profile.batch_type.value,
        context_type=profile.context_type.value,
        scheduler_queue=resources.queue,
        node_class=observed.node_class,
        accelerator_class=observed.accelerator_class,
        container_image_digest=observed.container_image_digest,
        launcher_environment_hash=observed.launcher_environment_hash,
        runtime_libraries_hash=observed.runtime_libraries_hash,
        launcher=observed.command_argv,
        configured_lammps_executable=profile.lammps_executable,
        container_launcher_hash=(
            content_hash(profile.container_launcher)
            if profile.container_launcher is not None
            else None
        ),
        lammps_version=observed.lammps_version,
        deepmd_version=observed.deepmd_version,
        executable_hash=observed.executable_hash,
        software_content_hash=content_hash(
            {
                "lammps_version": observed.lammps_version,
                "deepmd_version": observed.deepmd_version,
                "executable_hash": observed.executable_hash,
                "capabilities": observed.capabilities,
            }
        ),
    )
    identity_hash = content_hash(identity)
    matching = [
        receipt
        for receipt in receipts
        if receipt.check_name == "md-environment-node"
        and receipt.dependency_hashes.get("environment_identity") == identity_hash
    ]
    # The caller supplies authoritative newest-first order. Do not fall back to
    # an older pass when the newest matching result failed or its evidence is gone.
    for receipt in matching[:1]:
        if receipt.status == "passed" and receipt.evidence_refs and all(
            evidence_resolver(ref) for ref in receipt.evidence_refs
        ):
            return EnvironmentCheckDecision(
                status="reusable",
                reason_codes=("same_node_runtime_identity",),
                receipt_ref=receipt.check_id,
                identity_hash=identity_hash,
            )
        reason = (
            "latest_receipt_failed"
            if receipt.status != "passed"
            else "receipt_evidence_unavailable"
        )
        return EnvironmentCheckDecision(
            status="verification_required", reason_codes=(reason,), identity_hash=identity_hash
        )
    return EnvironmentCheckDecision(
        status="verification_required",
        reason_codes=("matching_node_receipt_missing",),
        identity_hash=identity_hash,
    )
