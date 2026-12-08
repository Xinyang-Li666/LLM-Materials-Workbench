"""Bounded LAMMPS dynamic preflight generation and result evaluation."""

from __future__ import annotations

import hashlib
import json
import math
import re
import shlex
import shutil
from enum import StrEnum
from pathlib import Path, PurePosixPath
from typing import Annotated, Literal

from pydantic import ConfigDict, Field, JsonValue, field_validator, model_validator

from ..contracts.common import NonEmptyStr, Sha256Hex, StrictContract
from ..execution.dispatcher import execution_input_hash
from ..execution.models import ExecutionProfile, ExecutionTask, ResourceRequest
from ..potentials.dp import DPModelBinding
from ..workflow.approval import content_hash
from .capabilities import LammpsRuntimeProfile
from .static import (
    StaticIssue,
    StaticValidationReport,
    StaticValidationRequest,
    validate_lammps_static,
)

PREFLIGHT_VALIDATOR_VERSION = "lammps-dynamic-preflight-v3"
_FORBIDDEN_SETUP_COMMAND = re.compile(r"^\s*(?:run|minimize|shell|quit)\b", re.MULTILINE | re.I)


class PreflightBuildError(RuntimeError):
    """Raised before an invalid or unbounded preflight task can be materialized."""


class StalePreflightError(RuntimeError):
    """Raised when a passed report no longer matches current inputs or runtime."""


class PreflightKind(StrEnum):
    RUN_ZERO = "run_zero"
    SHORT_INTEGRATION = "short_integration"


class PreflightStatus(StrEnum):
    PASSED = "passed"
    FAILED = "failed"


class PreflightDiagnosticRule(StrictContract):
    """An exact, run/input-scoped exception for a reviewed launcher diagnostic."""

    rule_id: NonEmptyStr
    stderr_sha256: Sha256Hex
    signature_mode: Literal["exact", "pmix_pid_v1"] = "exact"
    software_hash: Sha256Hex
    model_hash: Sha256Hex
    run_id: NonEmptyStr
    input_id: NonEmptyStr | None = None
    input_ids: tuple[NonEmptyStr, ...] = ()
    attempt_ids: tuple[NonEmptyStr, ...] = ()
    evidence_ref: NonEmptyStr

    @model_validator(mode="after")
    def require_input_scope(self) -> PreflightDiagnosticRule:
        if self.input_id is None and not self.input_ids:
            raise ValueError("diagnostic rule requires explicit input scope")
        return self


def diagnostic_signature(text: str, mode: str = "exact") -> str:
    """Hash exact stderr, optionally masking only PMIx host-prefix numeric PIDs.

    Hostnames and all remaining bytes stay significant. This intentionally does
    not normalize timestamps, source locations, error codes or arbitrary text.
    Original bytes remain independently bound by the collected artifact hashes.
    """
    if mode == "pmix_pid_v1":
        text = re.sub(
            r"^(\[[A-Za-z0-9_.-]+:)\d+(\](?:[ \t]+|[ \t]*\*\*\*[ \t]*)PMIX\b)",
            r"\g<1><PID>\2",
            text,
            flags=re.M,
        )
    elif mode != "exact":
        raise ValueError("unknown diagnostic signature mode")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class PreflightRequest(StrictContract):
    input_id: NonEmptyStr
    recipe_id: NonEmptyStr
    run_id: NonEmptyStr
    work_path: NonEmptyStr
    source_input_hash: Sha256Hex
    model_binding: DPModelBinding
    runtime_profile: LammpsRuntimeProfile | None = None
    declared_command_argv: tuple[NonEmptyStr, ...] = ()
    static_report: StaticValidationReport
    kind: PreflightKind = PreflightKind.RUN_ZERO
    required_capabilities: tuple[NonEmptyStr, ...]
    short_steps: Annotated[int, Field(ge=0, le=100)] = 0
    temperature_K: Annotated[float, Field(ge=0)] | None = None
    velocity_seed: Annotated[int, Field(gt=0, le=2_147_483_647)] | None = None
    timestep_ps: Annotated[float, Field(gt=0, le=0.005)] = 0.001
    diagnostic_rules: tuple[PreflightDiagnosticRule, ...] = ()

    @field_validator("work_path")
    @classmethod
    def require_relative_work_path(cls, value: str) -> str:
        path = PurePosixPath(value)
        if path.is_absolute() or ".." in path.parts or "\\" in value:
            raise ValueError("preflight work_path must be a relative POSIX path")
        return value

    @field_validator("required_capabilities")
    @classmethod
    def require_unique_capabilities(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        if len(values) != len(set(values)):
            raise ValueError("required capabilities must be unique")
        return values

    @model_validator(mode="after")
    def validate_kind_parameters(self) -> PreflightRequest:
        if self.kind is PreflightKind.RUN_ZERO:
            has_short_parameters = (
                self.short_steps != 0
                or self.temperature_K is not None
                or self.velocity_seed is not None
            )
            if has_short_parameters:
                raise ValueError("run_zero must not define short-integration parameters")
        elif self.short_steps == 0 or self.temperature_K is None or self.velocity_seed is None:
            raise ValueError("short_integration requires steps, temperature and velocity seed")
        return self


class PreflightBinding(StrictContract):
    source_input_hash: Sha256Hex
    preflight_input_hash: Sha256Hex
    model_hash: Sha256Hex
    software_hash: Sha256Hex | None = None
    static_report_hash: Sha256Hex
    binding_hash: Sha256Hex

    @model_validator(mode="after")
    def validate_binding_hash(self) -> PreflightBinding:
        expected = content_hash(self, ignored_fields={"binding_hash"})
        if self.binding_hash != expected:
            raise ValueError("binding_hash does not match preflight binding")
        return self

    @classmethod
    def create(
        cls,
        *,
        source_input_hash: str,
        preflight_input_hash: str,
        model_hash: str,
        software_hash: str | None,
        static_report_hash: str,
    ) -> PreflightBinding:
        payload = {
            "source_input_hash": source_input_hash,
            "preflight_input_hash": preflight_input_hash,
            "model_hash": model_hash,
            "software_hash": software_hash,
            "static_report_hash": static_report_hash,
        }
        return cls.model_validate({**payload, "binding_hash": content_hash(payload)})


class PreflightPackage(StrictContract):
    request: PreflightRequest
    task: ExecutionTask
    resources: ResourceRequest
    binding: PreflightBinding
    preflight_static_report: StaticValidationReport
    container_expected: bool = False


class PreflightOutputBundle(StrictContract):
    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=False)

    scheduler_succeeded: bool
    exit_code: int | None = None
    log_text: str
    dump_text: str
    stdout_text: str
    stderr_text: str
    artifact_hashes: dict[NonEmptyStr, Sha256Hex]
    observed_runtime_profile: LammpsRuntimeProfile | None = None
    runtime_observation_text: str | None = None

    @model_validator(mode="after")
    def require_output_hashes(self) -> PreflightOutputBundle:
        required = {"log.lammps", "preflight.dump", "stdout.log", "stderr.log"}
        missing = sorted(required - set(self.artifact_hashes))
        if missing:
            raise ValueError(f"preflight artifact hashes are missing: {missing}")
        if self.observed_runtime_profile is not None and (
            "runtime-observation.json" not in self.artifact_hashes
            or self.runtime_observation_text is None
        ):
            raise ValueError(
                "observed runtime profile must be bound to its collected JSON artifact"
            )
        return self


class ValidationReport(StrictContract):
    report_id: Sha256Hex
    input_id: NonEmptyStr
    validator_version: NonEmptyStr
    static_issues: tuple[StaticIssue, ...]
    preflight_attempt_id: NonEmptyStr
    binding: PreflightBinding
    observed_capabilities: tuple[NonEmptyStr, ...]
    observed_runtime_profile: LammpsRuntimeProfile | None = None
    metrics: dict[NonEmptyStr, JsonValue]
    status: PreflightStatus
    failure_codes: tuple[NonEmptyStr, ...]
    evidence_refs: tuple[NonEmptyStr, ...]
    artifact_hashes: dict[NonEmptyStr, Sha256Hex]
    permits_production_submission: bool
    scientific_conclusion_allowed: Literal[False] = False

    @model_validator(mode="after")
    def validate_report(self) -> ValidationReport:
        expected_gate = self.status is PreflightStatus.PASSED and not self.failure_codes
        if self.permits_production_submission is not expected_gate:
            raise ValueError("production gate does not match preflight status")
        expected_id = content_hash(self, ignored_fields={"report_id"})
        if self.report_id != expected_id:
            raise ValueError("report_id does not match validation report content")
        return self


def render_preflight_input(
    setup_input: str,
    *,
    kind: PreflightKind,
    short_steps: int = 0,
    temperature_K: float | None = None,
    velocity_seed: int | None = None,
    timestep_ps: float = 0.001,
) -> str:
    """Append a bounded diagnostic run to a setup-only LAMMPS input."""
    if _FORBIDDEN_SETUP_COMMAND.search(setup_input):
        raise PreflightBuildError("setup input already contains an execution command")
    if kind is PreflightKind.RUN_ZERO:
        if short_steps != 0 or temperature_K is not None or velocity_seed is not None:
            raise PreflightBuildError("run_zero cannot use integration parameters")
    else:
        if not 1 <= short_steps <= 100:
            raise PreflightBuildError("short integration is limited to 1..100 steps")
        if temperature_K is None or not math.isfinite(temperature_K) or temperature_K < 0:
            raise PreflightBuildError("short integration requires a finite temperature")
        if velocity_seed is None or not 0 < velocity_seed <= 2_147_483_647:
            raise PreflightBuildError("short integration requires a valid velocity seed")
        if not math.isfinite(timestep_ps) or not 0 < timestep_ps <= 0.005:
            raise PreflightBuildError("short integration timestep is outside the bounded range")

    lines = [
        setup_input.rstrip(),
        "compute preflight_pe all pe/atom",
        "compute preflight_virial all centroid/stress/atom NULL virial",
        "thermo 1",
        "thermo_style custom step atoms temp pe etotal press pxx pyy pzz pxy pxz pyz",
        (
            "dump preflight all custom 1 preflight.dump id type x y z fx fy fz "
            "c_preflight_pe c_preflight_virial[1] c_preflight_virial[2] "
            "c_preflight_virial[3] c_preflight_virial[4] "
            "c_preflight_virial[5] c_preflight_virial[6]"
        ),
        "dump_modify preflight sort id",
    ]
    if kind is PreflightKind.RUN_ZERO:
        lines.append("run 0 post no")
    else:
        lines.extend(
            [
                f"timestep {timestep_ps:g}",
                (
                    f"velocity all create {temperature_K:g} {velocity_seed} "
                    "mom yes rot yes dist gaussian"
                ),
                "fix preflight_integrator all nve",
                f"run {short_steps}",
                "unfix preflight_integrator",
            ]
        )
    return "\n".join(lines) + "\n"


def materialize_preflight_task(
    *,
    workspace_root: Path,
    request: PreflightRequest,
    setup_input: str,
    potential_mod: str,
    model_path: Path,
    resources: ResourceRequest,
    approval_hash: str,
    execution_profile: ExecutionProfile | None = None,
) -> PreflightPackage:
    """Verify, write and convert a bounded preflight into an ExecutionTask."""
    if not request.static_report.can_generate_preflight:
        raise PreflightBuildError("static validation did not authorize preflight generation")
    _validate_resources(resources)
    required = {
        "lammps:pair_style/deepmd",
        "lammps:compute/centroid-stress-atom",
        *request.required_capabilities,
    }
    if request.runtime_profile is not None:
        missing = sorted(required - set(request.runtime_profile.capabilities))
        if missing:
            raise PreflightBuildError(f"runtime capabilities are missing: {missing}")
        command_argv = request.runtime_profile.command_argv
        execution_profile_id = request.runtime_profile.execution_profile_id
        execution_profile_hash = request.runtime_profile.execution_profile_hash
        software_hash = request.runtime_profile.content_hash
    else:
        command_argv = request.declared_command_argv
        if not command_argv and execution_profile is not None:
            command_argv = (execution_profile.lammps_executable or "lmp",)
        if not command_argv:
            raise PreflightBuildError(
                "declared LAMMPS command is required before runtime observation"
            )
        if execution_profile is None:
            raise PreflightBuildError("execution profile is required before runtime observation")
        if (
            execution_profile.lammps_executable is not None
            and command_argv[0] != execution_profile.lammps_executable
        ):
            raise PreflightBuildError(
                "declared LAMMPS command differs from the execution profile executable"
            )
        execution_profile_id = execution_profile.profile_id
        execution_profile_hash = execution_profile.config_hash
        software_hash = None
    if not model_path.is_file():
        raise PreflightBuildError(f"model file is missing: {model_path}")
    actual_model_hash = _file_hash(model_path)
    if actual_model_hash != request.model_binding.model_hash:
        raise PreflightBuildError("model hash does not match the bound DP model")

    root = workspace_root.resolve()
    work = (root / Path(*PurePosixPath(request.work_path).parts)).resolve()
    if not work.is_relative_to(root) or not work.is_dir():
        raise PreflightBuildError("preflight work directory is missing or escapes workspace")
    structure = work / "structure.data"
    if not structure.is_file():
        raise PreflightBuildError("preflight structure.data is missing")

    input_text = render_preflight_input(
        setup_input,
        kind=request.kind,
        short_steps=request.short_steps,
        temperature_K=request.temperature_K,
        velocity_seed=request.velocity_seed,
        timestep_ps=request.timestep_ps,
    )
    if request.diagnostic_rules:
        policy_hash = content_hash(
            {"rules": [r.model_dump(mode="json") for r in request.diagnostic_rules]}
        )
        input_text = f"# diagnostic-policy-sha256: {policy_hash}\n" + input_text
    external_model_ref = _deepmd_model_ref(request.model_binding)
    model_filename = model_path.name
    if not re.fullmatch(r"[A-Za-z0-9_.+-]+", model_filename):
        raise PreflightBuildError("DP model must have a safe local filename")
    staged_potential_mod = _rewrite_deepmd_model_ref(
        potential_mod,
        expected_ref=external_model_ref,
        local_filename=model_filename,
    )
    generated_static = validate_lammps_static(
        StaticValidationRequest(
            entrypoint="in.preflight.lammps",
            files={"in.preflight.lammps": input_text, "potential.mod": staged_potential_mod},
            expected_lammps_type_ids=request.model_binding.lammps_type_ids,
            allowed_external_paths=(model_filename,),
        )
    )
    if not generated_static.can_generate_preflight:
        codes = sorted(
            issue.code for issue in generated_static.issues if issue.severity.value == "error"
        )
        raise PreflightBuildError(f"generated preflight failed static validation: {codes}")

    _write_new_or_identical(work / "in.preflight.lammps", input_text)
    _write_new_or_identical(work / "potential.mod", staged_potential_mod)
    _copy_new_or_identical_model(
        model_path, work / model_filename, request.model_binding.model_hash
    )
    forward_files = ["in.preflight.lammps", "potential.mod", "structure.data", model_filename]
    if request.runtime_profile is None:
        probe_script = _runtime_probe_script(
            command_argv=command_argv,
            execution_profile_id=execution_profile_id,
            execution_profile_hash=execution_profile_hash,
            required_capabilities=tuple(sorted(required)),
            container_expected=(
                execution_profile.container_launcher is not None
                if execution_profile is not None
                else False
            ),
            gpu_required=resources.gpu_per_node > 0,
        )
        _write_new_or_identical(work / "runtime_probe.sh", probe_script)
        forward_files.append("runtime_probe.sh")
    preflight_input_hash = execution_input_hash(work, forward_files)
    binding = PreflightBinding.create(
        source_input_hash=request.source_input_hash,
        preflight_input_hash=preflight_input_hash,
        model_hash=request.model_binding.model_hash,
        software_hash=software_hash,
        static_report_hash=content_hash(request.static_report),
    )
    argv = (
        ("bash", "runtime_probe.sh")
        if request.runtime_profile is None
        else (*command_argv, "-in", "in.preflight.lammps")
    )
    outputs = ["log.lammps", "preflight.dump", "stdout.log", "stderr.log"]
    if request.runtime_profile is None:
        outputs.extend(("runtime-observation.json", "preflight.exit-code"))
    task = ExecutionTask(
        task_id=f"preflight-{request.input_id}-{binding.binding_hash[:12]}",
        run_id=request.run_id,
        execution_profile_id=execution_profile_id,
        execution_profile_hash=execution_profile_hash,
        command=shlex.join(argv),
        work_path=request.work_path,
        forward_files=forward_files,
        backward_files=outputs,
        expected_outputs=outputs,
        input_hash=preflight_input_hash,
        approval_hash=approval_hash,
        dependencies=[],
    )
    return PreflightPackage(
        request=request,
        task=task,
        resources=resources,
        binding=binding,
        preflight_static_report=generated_static,
        container_expected=(
            execution_profile.container_launcher is not None
            if execution_profile is not None
            else False
        ),
    )


def _validate_resources(resources: ResourceRequest) -> None:
    bounded = (
        resources.nodes == 1
        and resources.cpu_per_node <= 16
        and resources.gpu_per_node <= 1
        and resources.memory_gb <= 64
        and resources.walltime_minutes <= 10
        and resources.group_size == 1
        and resources.parallel_degree == 1
    )
    if not bounded:
        raise PreflightBuildError("preflight resource request exceeds the small-job boundary")


def _deepmd_model_ref(binding: DPModelBinding) -> str:
    tokens = shlex.split(binding.pair_style)
    if len(tokens) < 2 or tokens[0].lower() != "deepmd":
        raise PreflightBuildError("DP model binding has an invalid pair_style")
    return tokens[1]


def _rewrite_deepmd_model_ref(
    potential_mod: str, *, expected_ref: str, local_filename: str
) -> str:
    """Relocate the bound DP model reference into the transferable task directory."""
    output: list[str] = []
    replacements = 0
    pattern = re.compile(r"^(\s*pair_style\s+deepmd\s+)(\S+)(.*)$", re.IGNORECASE)
    for line in potential_mod.splitlines(keepends=True):
        content = line.rstrip("\r\n")
        match = pattern.match(content)
        if match:
            if match.group(2) != expected_ref:
                raise PreflightBuildError(
                    "potential.mod model reference differs from the DP model binding"
                )
            output.append(f"{match.group(1)}{local_filename}{match.group(3)}")
            if line.endswith("\r\n"):
                output[-1] += "\r\n"
            elif line.endswith("\n"):
                output[-1] += "\n"
            replacements += 1
        else:
            output.append(line)
    if replacements != 1:
        raise PreflightBuildError(
            "potential.mod must contain exactly one DeepMD pair_style model reference"
        )
    return "".join(output)


def _copy_new_or_identical_model(source: Path, target: Path, expected_hash: str) -> None:
    """Stage a model without replacing existing task data and verify its bytes."""
    if target.exists():
        if not target.is_file() or _file_hash(target) != expected_hash:
            raise PreflightBuildError(
                f"refusing to overwrite different preflight model: {target.name}"
            )
        return
    try:
        with source.open("rb") as source_handle, target.open("xb") as target_handle:
            shutil.copyfileobj(source_handle, target_handle, length=1024 * 1024)
    except FileExistsError:
        if not target.is_file() or _file_hash(target) != expected_hash:
            raise PreflightBuildError(
                f"refusing to overwrite different preflight model: {target.name}"
            ) from None
        return
    if _file_hash(target) != expected_hash:
        raise PreflightBuildError("staged DP model hash does not match the bound model")


def _runtime_probe_script(
    *,
    command_argv: tuple[str, ...],
    execution_profile_id: str,
    execution_profile_hash: str,
    required_capabilities: tuple[str, ...],
    container_expected: bool,
    gpu_required: bool,
) -> str:
    """Observe the node/runtime before running the bounded LAMMPS preflight."""
    command = shlex.join(command_argv)
    payload = {
        "execution_profile_id": execution_profile_id,
        "execution_profile_hash": execution_profile_hash,
        "command_argv": list(command_argv),
        "required_capabilities": list(required_capabilities),
        "container_expected": container_expected,
        "gpu_required": gpu_required,
    }
    payload_json = json.dumps(payload, separators=(",", ":"))
    python_program = '''\
import hashlib, json, os, subprocess, sys
p = json.loads(sys.argv[1])
exe = subprocess.check_output(
    ["bash", "-lc", "command -v " + os.environ["LLM_MC_PROBE_EXE"]], text=True
).strip()
try:
    import deepmd
    dp = getattr(deepmd, "__version__", "unknown")
except Exception:
    dp = "unavailable"
capabilities = []
ldd = subprocess.run(["ldd", exe], capture_output=True, text=True)
libraries = hashlib.sha256(ldd.stdout.encode()).hexdigest() if ldd.returncode == 0 else None
node_class = "unknown"
for path in ("/sys/class/dmi/id/product_name", "/sys/devices/virtual/dmi/id/product_name"):
    try:
        node_class = open(path).read().strip()
        break
    except OSError:
        pass
acc = "unknown"
try:
    result = subprocess.run(
        ["rocm-smi", "--showproductname"], capture_output=True, text=True, timeout=5
    )
    acc = (result.stdout or result.stderr).strip()[:256] or "unknown"
except Exception:
    pass
data = {
    "execution_profile_id": p["execution_profile_id"],
    "execution_profile_hash": p["execution_profile_hash"],
    "command_argv": p["command_argv"],
    "lammps_version": "unknown",
    "deepmd_version": dp,
    "executable_hash": hashlib.sha256(open(exe, "rb").read()).hexdigest(),
    "node_class": node_class,
    "accelerator_class": acc,
    "container_image_digest": os.environ.get("LLM_MC_CONTAINER_IMAGE_SHA256") or None,
    "runtime_libraries_hash": libraries,
    "launcher_environment_hash": os.environ.get("LLM_MC_LAUNCHER_ENVIRONMENT_SHA256"),
    "capabilities": capabilities,
}
print(json.dumps(data))
# Do not launch the MPI executable for -h before the real run in the same
# srun step. Runtime version and capabilities come from that one actual run.
if dp == "unavailable":
    sys.exit(43)
if p["container_expected"] and not data["container_image_digest"]:
    sys.exit(44)
if p["gpu_required"] and acc == "unknown":
    sys.exit(45)
'''
    completion_program = '''\
import json, pathlib, re, sys
path = pathlib.Path("runtime-observation.json")
data = json.loads(path.read_text())
log = pathlib.Path("log.lammps").read_text(errors="replace")
completed = re.search(r"^Loop time of .+ for \\d+ steps with \\d+ atoms", log, re.M)
version = re.search(r"^LAMMPS[^\\r\\n]+", log, re.M)
if version:
    data["lammps_version"] = version.group(0).strip()
if int(sys.argv[1]) == 0 and completed and "error:" not in log.lower():
    capabilities = set(data["capabilities"])
    if "deepmd" in log.lower():
        capabilities.add("lammps:pair_style/deepmd")
    if re.search(r"^compute\\s+\\S+\\s+all\\s+centroid/stress/atom\\b", log, re.M):
        capabilities.add("lammps:compute/centroid-stress-atom")
    data["capabilities"] = sorted(capabilities)
path.write_text(json.dumps(data))
'''
    script = f'''#!/usr/bin/env bash
set -euo pipefail
touch log.lammps preflight.dump stdout.log stderr.log
export LLM_MC_PROBE_EXE={shlex.quote(command_argv[0])}
export LLM_MC_CONTAINER_IMAGE_SHA256="${{LLM_MC_CONTAINER_IMAGE_SHA256:-}}"
export LLM_MC_LAUNCHER_ENVIRONMENT_SHA256="${{LLM_MC_LAUNCHER_ENVIRONMENT_SHA256:-}}"
set +e
python3 -c {shlex.quote(python_program)} {shlex.quote(payload_json)} > runtime-observation.json
probe_exit=$?
set -e
if [ "$probe_exit" -ne 0 ]; then
  printf '%s\\n' "$probe_exit" > preflight.exit-code
  exit "$probe_exit"
fi
set +e
{command} -in in.preflight.lammps
exit_code=$?
set -e
printf '%s\\n' "$exit_code" > preflight.exit-code
python3 -c {shlex.quote(completion_program)} "$exit_code"
exit "$exit_code"
    '''
    return script


def _write_new_or_identical(path: Path, content: str) -> None:
    if path.exists():
        if not path.is_file() or path.read_text(encoding="utf-8") != content:
            raise PreflightBuildError(
                f"refusing to overwrite different preflight file: {path.name}"
            )
        return
    path.write_text(content, encoding="utf-8", newline="\n")


def evaluate_preflight_outputs(
    *,
    package: PreflightPackage,
    attempt_id: str,
    outputs: PreflightOutputBundle,
    reviewed_diagnostic_rules: tuple[PreflightDiagnosticRule, ...] = (),
) -> ValidationReport:
    """Convert collected diagnostic output into a non-scientific gate report."""
    failure_codes: set[str] = set()
    observed: set[str] = set()
    metrics: dict[str, JsonValue] = {}
    _verify_artifact_hashes(outputs, failure_codes)
    if not outputs.scheduler_succeeded:
        failure_codes.add("EXECUTION_FAILED")
    if outputs.exit_code not in (None, 0):
        failure_codes.add("NONZERO_EXIT_CODE")
    if package.request.runtime_profile is None:
        observed_profile = outputs.observed_runtime_profile
        if observed_profile is None:
            failure_codes.add("RUNTIME_OBSERVATION_MISSING")
        else:
            if outputs.runtime_observation_text is None:
                failure_codes.add("RUNTIME_OBSERVATION_ARTIFACT_MISSING")
            if (
                observed_profile.execution_profile_id != package.task.execution_profile_id
                or observed_profile.execution_profile_hash != package.task.execution_profile_hash
                or tuple(observed_profile.command_argv) != package.request.declared_command_argv
            ):
                failure_codes.add("RUNTIME_OBSERVATION_MISMATCH")
            if not observed_profile.node_class or not observed_profile.runtime_libraries_hash:
                failure_codes.add("RUNTIME_IDENTITY_INCOMPLETE")
            if observed_profile.lammps_version.lower() == "unknown" or (
                observed_profile.deepmd_version.lower() in {"unknown", "unavailable"}
            ):
                failure_codes.add("RUNTIME_VERSION_UNAVAILABLE")
            if package.container_expected and not observed_profile.container_image_digest:
                failure_codes.add("CONTAINER_IMAGE_IDENTITY_MISSING")
            if (
                package.resources.gpu_per_node > 0
                and observed_profile.accelerator_class in (None, "unknown")
            ):
                failure_codes.add("ACCELERATOR_IDENTITY_MISSING")
            required_observed = {
                "lammps:pair_style/deepmd",
                "lammps:compute/centroid-stress-atom",
                *package.request.required_capabilities,
            }
            if not required_observed.issubset(observed_profile.capabilities):
                failure_codes.add("RUNTIME_CAPABILITY_MISSING")
            if outputs.exit_code is None:
                failure_codes.add("EXIT_CODE_UNAVAILABLE")
    else:
        observed_profile = package.request.runtime_profile

    combined_log = "\n".join((outputs.log_text, outputs.stdout_text))
    lower_log = combined_log.lower()
    if "deepmd" in lower_log and not _contains_model_load_error(lower_log):
        observed.add("deepmd:model-loaded")
    else:
        failure_codes.add("MODEL_LOAD_FAILED")
    if "error:" in lower_log:
        failure_codes.add("LAMMPS_ERROR")
    if "heat/flux" in lower_log and "error" in lower_log:
        failure_codes.add("HEAT_FLUX_INTERFACE_ERROR")
    if not re.search(r"^Loop time of .+ for \d+ steps with \d+ atoms", outputs.log_text, re.M):
        failure_codes.add("MISSING_COMPLETION_MARKER")

    thermo = _parse_thermo(outputs.log_text, failure_codes)
    metrics.update(thermo)
    dump_metrics, dump_capabilities = _parse_dump(outputs.dump_text, failure_codes)
    metrics.update(dump_metrics)
    observed.update(dump_capabilities)

    if package.request.kind is PreflightKind.SHORT_INTEGRATION:
        raw_steps = metrics.get("observed_timesteps", [])
        steps = (
            [value for value in raw_steps if isinstance(value, int) and not isinstance(value, bool)]
            if isinstance(raw_steps, list)
            else []
        )
        if len(steps) < 2 or max(steps) - min(steps) != package.request.short_steps:
            failure_codes.add("SHORT_INTEGRATION_INCOMPLETE")

    if re.search(
        r"\b(error|fatal|failed|failure|exception)\b|segmentation fault", outputs.stderr_text, re.I
    ):
        matched = [
            rule
            for rule in (*package.request.diagnostic_rules, *reviewed_diagnostic_rules)
            if (
                rule.stderr_sha256 == diagnostic_signature(outputs.stderr_text, rule.signature_mode)
                and rule.software_hash == (
                    package.binding.software_hash
                    or (observed_profile.content_hash if observed_profile is not None else None)
                )
                and rule.model_hash == package.binding.model_hash
                and rule.run_id == package.request.run_id
                and (
                    rule.input_id == package.request.input_id
                    or package.request.input_id in rule.input_ids
                )
                and (not rule.attempt_ids or attempt_id in rule.attempt_ids)
            )
        ]
        # Only the explicitly reviewed launcher diagnostic can be downgraded.
        # LAMMPS errors in stdout/log and incomplete/nonnumeric output always fail.
        if (
            matched
            and "pmix" in outputs.stderr_text.lower()
            and outputs.exit_code == 0
            and not failure_codes
        ):
            metrics["accepted_diagnostic_rules"] = [rule.rule_id for rule in matched]
            metrics["diagnostic_evidence_refs"] = [rule.evidence_ref for rule in matched]
        else:
            failure_codes.add("UNCLASSIFIED_STDERR_ERROR")

    failures = tuple(sorted(failure_codes))
    status = PreflightStatus.PASSED if not failures else PreflightStatus.FAILED
    evidence_refs = tuple(
        f"artifact://{attempt_id}/{name}#sha256={digest}"
        for name, digest in sorted(outputs.artifact_hashes.items())
    )
    payload = {
        "input_id": package.request.input_id,
        "validator_version": PREFLIGHT_VALIDATOR_VERSION,
        "static_issues": package.request.static_report.issues,
        "preflight_attempt_id": attempt_id,
        "binding": package.binding,
        "observed_capabilities": tuple(sorted(observed)),
        "observed_runtime_profile": observed_profile,
        "metrics": metrics,
        "status": status,
        "failure_codes": failures,
        "evidence_refs": evidence_refs,
        "artifact_hashes": outputs.artifact_hashes,
        "permits_production_submission": status is PreflightStatus.PASSED,
        "scientific_conclusion_allowed": False,
    }
    return ValidationReport.model_validate({**payload, "report_id": content_hash(payload)})


def _verify_artifact_hashes(outputs: PreflightOutputBundle, failure_codes: set[str]) -> None:
    content = {
        "log.lammps": outputs.log_text,
        "preflight.dump": outputs.dump_text,
        "stdout.log": outputs.stdout_text,
        "stderr.log": outputs.stderr_text,
    }
    for name, text in content.items():
        if hashlib.sha256(text.encode("utf-8")).hexdigest() != outputs.artifact_hashes[name]:
            failure_codes.add("ARTIFACT_HASH_MISMATCH")
    if outputs.runtime_observation_text is not None:
        expected = outputs.artifact_hashes.get("runtime-observation.json")
        actual = hashlib.sha256(outputs.runtime_observation_text.encode("utf-8")).hexdigest()
        if expected != actual:
            failure_codes.add("ARTIFACT_HASH_MISMATCH")


def _contains_model_load_error(lower_log: str) -> bool:
    return "deepmd" in lower_log and any(
        marker in lower_log for marker in ("failed", "cannot", "unable", "invalid model")
    )


def _parse_thermo(log_text: str, failure_codes: set[str]) -> dict[str, JsonValue]:
    lines = log_text.splitlines()
    records: list[dict[str, float]] = []
    for index, line in enumerate(lines):
        headers = line.split()
        if not headers or headers[0].lower() != "step" or "PotEng" not in headers:
            continue
        for candidate in lines[index + 1 :]:
            values = candidate.split()
            if not values or candidate.startswith(("Loop", "ERROR", "WARNING")):
                break
            if len(values) != len(headers):
                break
            try:
                record = {name: float(value) for name, value in zip(headers, values, strict=True)}
            except ValueError:
                break
            records.append(record)
    if not records:
        failure_codes.add("MISSING_THERMO_DATA")
        return {}
    if any(not math.isfinite(value) for record in records for value in record.values()):
        failure_codes.add("NONFINITE_THERMO")
    last = records[-1]
    metrics: dict[str, JsonValue] = {}
    potential_energy = last.get("PotEng")
    if potential_energy is not None and math.isfinite(potential_energy):
        metrics["potential_energy_eV"] = potential_energy
    pressure = last.get("Press")
    if pressure is not None and math.isfinite(pressure):
        metrics["pressure_bar"] = pressure
    finite_steps = [record["Step"] for record in records if math.isfinite(record["Step"])]
    metrics["observed_timesteps"] = [int(step) for step in finite_steps]
    return metrics


def _parse_dump(dump_text: str, failure_codes: set[str]) -> tuple[dict[str, JsonValue], set[str]]:
    lines = dump_text.splitlines()
    frames: list[tuple[list[str], list[list[str]]]] = []
    expected_atoms: int | None = None
    for header_index, line in enumerate(lines):
        if line == "ITEM: NUMBER OF ATOMS":
            try:
                expected_atoms = int(lines[header_index + 1])
            except (ValueError, IndexError):
                expected_atoms = None
                failure_codes.add("INCOMPLETE_DUMP_DATA")
        if not line.startswith("ITEM: ATOMS "):
            continue
        fields = line.split()[2:]
        frame_rows: list[list[str]] = []
        for row_line in lines[header_index + 1 :]:
            if row_line.startswith("ITEM:"):
                break
            values = row_line.split()
            if len(values) == len(fields):
                frame_rows.append(values)
            elif values:
                failure_codes.add("INCOMPLETE_DUMP_DATA")
        if expected_atoms is None or expected_atoms <= 0 or len(frame_rows) != expected_atoms:
            failure_codes.add("INCOMPLETE_DUMP_DATA")
        if frame_rows:
            frames.append((fields, frame_rows))
    if not frames:
        failure_codes.add("MISSING_DUMP_DATA")
        return {}, set()

    fields = frames[0][0]
    if any(frame_fields != fields for frame_fields, _ in frames[1:]):
        failure_codes.add("DUMP_SCHEMA_CHANGED")
    matching_frames = [rows for frame_fields, rows in frames if frame_fields == fields]
    rows = [row for frame_rows in matching_frames for row in frame_rows]

    index_by_name = {name: index for index, name in enumerate(fields)}
    required_force = ("fx", "fy", "fz")
    required_virial = tuple(f"c_preflight_virial[{index}]" for index in range(1, 7))
    energy_name = "c_preflight_pe"
    if energy_name not in index_by_name:
        failure_codes.add("MISSING_ENERGY_OUTPUT")
    if any(name not in index_by_name for name in required_force):
        failure_codes.add("MISSING_FORCE_OUTPUT")
    if any(name not in index_by_name for name in required_virial):
        failure_codes.add("MISSING_VIRIAL_OUTPUT")

    energies = _numeric_column(
        rows,
        index_by_name.get(energy_name),
        "NONFINITE_ENERGY",
        failure_codes,
    )
    forces = [
        _numeric_column(rows, index_by_name.get(name), "NONFINITE_FORCE", failure_codes)
        for name in required_force
    ]
    virials = [
        _numeric_column(rows, index_by_name.get(name), "NONFINITE_VIRIAL", failure_codes)
        for name in required_virial
    ]
    metrics: dict[str, JsonValue] = {
        "atom_count": len(matching_frames[-1]),
        "dump_frame_count": len(frames),
    }
    if energies:
        metrics["per_atom_energy_sum_eV"] = sum(energies)
    if all(forces):
        metrics["max_force_eV_per_A"] = max(
            math.sqrt(sum(component[row] ** 2 for component in forces)) for row in range(len(rows))
        )
    if all(virials):
        metrics["max_abs_centroid_virial"] = max(
            abs(value) for component in virials for value in component
        )
    capabilities = set()
    if energy_name in index_by_name:
        capabilities.add("deepmd:per-atom-energy")
    if all(name in index_by_name for name in required_force):
        capabilities.add("deepmd:forces")
    if all(name in index_by_name for name in required_virial):
        capabilities.add("deepmd:centroid-virial-6")
    return metrics, capabilities


def _numeric_column(
    rows: list[list[str]],
    index: int | None,
    failure_code: str,
    failure_codes: set[str],
) -> list[float]:
    if index is None:
        return []
    try:
        values = [float(row[index]) for row in rows]
    except ValueError:
        failure_codes.add(failure_code)
        return []
    if any(not math.isfinite(value) for value in values):
        failure_codes.add(failure_code)
        return []
    return values


def assert_preflight_current(
    report: ValidationReport,
    *,
    source_input_hash: str,
    model_hash: str,
    software_hash: str,
) -> None:
    """Reject reuse of a preflight report after any bound dependency changes."""
    if report.validator_version != PREFLIGHT_VALIDATOR_VERSION:
        raise StalePreflightError("validator version changed after dynamic preflight")
    current = {
        "source_input_hash": source_input_hash,
        "model_hash": model_hash,
        "software_hash": software_hash,
    }
    for field, value in current.items():
        if getattr(report.binding, field) != value:
            raise StalePreflightError(f"{field} changed after dynamic preflight")


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
