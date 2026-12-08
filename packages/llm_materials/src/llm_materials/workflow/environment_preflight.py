"""Thin first-use MD environment preflight adapters over existing execution paths."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath

from llm_materials.execution.collection import ExecutionArtifactManifest
from llm_materials.execution.environment_cache import (
    EnvironmentCheckDecision,
    declared_md_environment_key,
    resolve_md_environment_check,
)
from llm_materials.execution.models import ExecutionProfile, ResourceRequest
from llm_materials.validation.capabilities import LammpsRuntimeProfile
from llm_materials.validation.preflight import (
    PreflightDiagnosticRule,
    PreflightOutputBundle,
    PreflightPackage,
    PreflightRequest,
    ValidationReport,
    evaluate_preflight_outputs,
    materialize_preflight_task,
)

from .approval import content_hash
from .artifacts import CheckOutcome, CheckReceipt, ResearchArtifactStore, ResearchArtifactType
from .prepared_package import prepare_execution_package


def prepare_md_environment_preflight(
    context,
    *,
    request: PreflightRequest,
    setup_input: str,
    potential_mod: str,
    model_path: Path,
    resources: ResourceRequest,
    approval_hash: str,
) -> tuple[PreflightPackage, dict]:
    """Materialize one bounded probe and prepare it through the existing adapter/ledger."""
    profile: ExecutionProfile = context.adapter.profile
    package = materialize_preflight_task(
        workspace_root=context.adapter.workspace_root,
        request=request,
        setup_input=setup_input,
        potential_mod=potential_mod,
        model_path=model_path,
        resources=resources,
        approval_hash=approval_hash,
        execution_profile=profile,
    )
    batch = prepare_execution_package(
        [package.task], resources, context, approval_hash=approval_hash
    )
    return package, batch


def finalize_md_environment_preflight(
    *,
    package: PreflightPackage,
    attempt_id: str,
    collected_manifest: ExecutionArtifactManifest,
    artifacts: ResearchArtifactStore,
    project_id: str,
    execution_profile: ExecutionProfile,
    scheduler_succeeded: bool,
    reviewed_diagnostic_rules: tuple[PreflightDiagnosticRule, ...] = (),
) -> tuple[ValidationReport, CheckReceipt]:
    """Validate collected bytes, then persist and index a real passed/failed node receipt."""
    if not collected_manifest.archive_completed or collected_manifest.attempt_id != attempt_id:
        raise ValueError("environment preflight collection does not match the attempt")
    archive_root = Path(collected_manifest.server_root).resolve()
    files: dict[str, bytes] = {}
    hashes: dict[str, str] = {}
    for item in collected_manifest.artifacts:
        relative = PurePosixPath(item.relative_path)
        path = (archive_root / Path(*relative.parts)).resolve()
        if not path.is_relative_to(archive_root) or not path.is_file():
            raise ValueError("collected environment evidence is missing or escapes its archive")
        content = path.read_bytes()
        digest = hashlib.sha256(content).hexdigest()
        if digest != item.sha256 or len(content) != item.size_bytes:
            raise ValueError("collected environment evidence differs from its manifest")
        files[item.relative_path] = content
        hashes[item.relative_path] = digest

    required = {"log.lammps", "preflight.dump", "stdout.log", "stderr.log"}
    if not required.issubset(files):
        raise ValueError("collected environment preflight lacks required outputs")
    runtime_text = files.get("runtime-observation.json")
    runtime_profile = None
    if runtime_text is not None:
        runtime_profile = LammpsRuntimeProfile.create(**json.loads(runtime_text))
    exit_code = None
    if "preflight.exit-code" in files:
        try:
            exit_code = int(files["preflight.exit-code"].decode("utf-8").strip())
        except (UnicodeDecodeError, ValueError):
            exit_code = 255
    text = {key: files[key].decode("utf-8", errors="replace") for key in required}
    outputs = PreflightOutputBundle(
        scheduler_succeeded=scheduler_succeeded,
        exit_code=exit_code,
        log_text=text["log.lammps"],
        dump_text=text["preflight.dump"],
        stdout_text=text["stdout.log"],
        stderr_text=text["stderr.log"],
        artifact_hashes=hashes,
        observed_runtime_profile=runtime_profile,
        runtime_observation_text=(
            runtime_text.decode("utf-8", errors="strict") if runtime_text is not None else None
        ),
    )
    report = evaluate_preflight_outputs(
        package=package,
        attempt_id=attempt_id,
        outputs=outputs,
        reviewed_diagnostic_rules=reviewed_diagnostic_rules,
    )
    if runtime_profile is None:
        # No identity exists to cache; the collected diagnostics remain available
        # through the execution collection artifact and the caller's failure result.
        raise ValueError("node runtime observation is unavailable; no reusable receipt created")
    identity = resolve_md_environment_check(
        execution_profile,
        runtime_profile,
        (),
        resources=package.resources,
        evidence_resolver=lambda _ref: False,
    )
    if identity.identity_hash is None:
        raise ValueError("collected node runtime could not form an environment identity")

    evidence_ok = _collected_evidence_resolver(collected_manifest)
    checker_version = "md-environment-node-v2"
    if reviewed_diagnostic_rules:
        # A post-run interpretation is separately versioned, never a mutation of
        # frozen inputs or an overwrite of the original unreviewed failure.
        checker_version += "-review-" + content_hash([
            rule.model_dump(mode="json") for rule in reviewed_diagnostic_rules
        ])
    check_id = content_hash(
        {
            "check_name": "md-environment-node",
            "dependency_hashes": {"environment_identity": identity.identity_hash},
            "checker_version": checker_version,
        }
    )
    latest = artifacts.read_latest_check(project_id, check_id)
    same_attempt = latest is not None and any(
        reference.startswith(f"artifact://{attempt_id}/")
        for reference in latest.evidence_refs
    )
    receipt = artifacts.run_check_once(
        project_id,
        "md-environment-node",
        dependency_hashes={"environment_identity": identity.identity_hash},
        checker_version=checker_version,
        checker=lambda: CheckOutcome(
            status="passed" if report.status.value == "passed" else "failed",
            evidence_refs=report.evidence_refs,
            failure_codes=report.failure_codes,
        ),
        evidence_available=evidence_ok,
        force_new_version=latest is not None and not same_attempt,
    )
    artifacts.register_environment_check(
        project_id,
        receipt,
        declared_identity_hash=declared_md_environment_key(execution_profile, package.resources),
    )
    return report, receipt


def _collected_evidence_resolver(manifest: ExecutionArtifactManifest):
    root = Path(manifest.server_root).resolve()
    verified = {item.relative_path: item.sha256 for item in manifest.artifacts}

    def available(reference: str) -> bool:
        if not reference.startswith(f"artifact://{manifest.attempt_id}/"):
            return False
        try:
            relative, expected = reference.split("/", 3)[-1].split("#sha256=", 1)
        except ValueError:
            return False
        if verified.get(relative) != expected:
            return False
        path = (root / Path(*PurePosixPath(relative).parts)).resolve()
        return (
            path.is_relative_to(root)
            and path.is_file()
            and hashlib.sha256(path.read_bytes()).hexdigest() == expected
        )

    return available


def project_evidence_available(
    *, project_id: str, references: tuple[str, ...], artifacts: ResearchArtifactStore
) -> bool:
    """Resolve only collected execution artifacts and verify archived bytes by SHA-256."""
    manifests = []
    for version in range(
        1, artifacts.next_version(project_id, ResearchArtifactType.EXECUTION_COLLECTION)
    ):
        record = artifacts.read(project_id, ResearchArtifactType.EXECUTION_COLLECTION, version)
        if record is None:
            continue
        raw = record.content.get("archive")
        if isinstance(raw, dict):
            manifests.append(ExecutionArtifactManifest.model_validate(raw))
    for reference in references:
        if not reference.startswith("artifact://") or "#sha256=" not in reference:
            return False
        prefix, expected = reference.split("#sha256=", 1)
        marker = prefix.removeprefix("artifact://")
        attempt_id, separator, relative = marker.partition("/")
        if not separator or not attempt_id or not relative:
            return False
        if ".." in PurePosixPath(relative).parts or "\\" in relative:
            return False
        matched = False
        for manifest in manifests:
            if manifest.attempt_id != attempt_id or not manifest.archive_completed:
                continue
            item = next(
                (item for item in manifest.artifacts if item.relative_path == relative), None
            )
            if item is None or item.sha256 != expected:
                continue
            root = Path(manifest.server_root).resolve()
            path = (root / Path(*PurePosixPath(relative).parts)).resolve()
            if (
                path.is_relative_to(root)
                and path.is_file()
                and hashlib.sha256(path.read_bytes()).hexdigest() == expected
            ):
                matched = True
                break
        if not matched:
            return False
    return bool(references)


def find_reusable_md_environment(
    *,
    profile: ExecutionProfile,
    resources: ResourceRequest,
    artifacts: ResearchArtifactStore,
) -> tuple[LammpsRuntimeProfile | None, str | None, EnvironmentCheckDecision | None]:
    """Resolve a selector candidate, then require exact runtime identity and live evidence."""
    selector = declared_md_environment_key(profile, resources)
    source = artifacts.read_environment_check_for_declared_source(selector)
    if source is None:
        return None, None, None
    owner_project, receipt = source
    if receipt.status != "passed":
        return (
            None,
            owner_project,
            EnvironmentCheckDecision(
                status="verification_required",
                reason_codes=("latest_receipt_failed",),
                identity_hash=receipt.dependency_hashes.get("environment_identity"),
            ),
        )
    observation_ref = next(
        (
            reference
            for reference in receipt.evidence_refs
            if reference.startswith("artifact://")
            and "/runtime-observation.json#sha256=" in reference
        ),
        None,
    )
    if observation_ref is None or not project_evidence_available(
        project_id=owner_project,
        references=receipt.evidence_refs,
        artifacts=artifacts,
    ):
        return None, owner_project, None
    prefix, expected = observation_ref.split("#sha256=", 1)
    marker = prefix.removeprefix("artifact://")
    attempt_id, _, relative = marker.partition("/")
    runtime_text = None
    for version in range(
        1, artifacts.next_version(owner_project, ResearchArtifactType.EXECUTION_COLLECTION)
    ):
        record = artifacts.read(
            owner_project, ResearchArtifactType.EXECUTION_COLLECTION, version
        )
        archive = record.content.get("archive") if record is not None else None
        if not isinstance(archive, dict):
            continue
        manifest = ExecutionArtifactManifest.model_validate(archive)
        if manifest.attempt_id != attempt_id:
            continue
        root = Path(manifest.server_root).resolve()
        path = (root / Path(*PurePosixPath(relative).parts)).resolve()
        if path.is_relative_to(root) and path.is_file():
            content = path.read_bytes()
            if hashlib.sha256(content).hexdigest() == expected:
                runtime_text = content.decode("utf-8")
                break
    if runtime_text is None:
        return None, owner_project, None
    try:
        observed = LammpsRuntimeProfile.create(**json.loads(runtime_text))
    except (json.JSONDecodeError, TypeError, ValueError):
        return None, owner_project, None
    decision = resolve_md_environment_check(
        profile,
        observed,
        (receipt,),
        resources=resources,
        evidence_resolver=lambda ref: project_evidence_available(
            project_id=owner_project, references=(ref,), artifacts=artifacts
        ),
    )
    return observed, owner_project, decision
