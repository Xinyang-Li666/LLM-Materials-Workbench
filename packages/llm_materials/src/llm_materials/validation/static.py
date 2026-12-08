"""Parser-based static checks for generated LAMMPS inputs."""

from __future__ import annotations

import re
import shlex
from collections.abc import Iterable
from enum import StrEnum
from pathlib import PurePosixPath
from typing import Annotated

from pydantic import Field, field_validator, model_validator

from ..contracts.common import NonEmptyStr, StrictContract

VALIDATOR_VERSION = "lammps-static-v1"
_VARIABLE_BRACED = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
_VARIABLE_SINGLE = re.compile(r"\$([A-Za-z_])\b")
_VARIABLE_EXPRESSION = re.compile(r"\bv_([A-Za-z_][A-Za-z0-9_]*)\b")
_WINDOWS_ABSOLUTE = re.compile(r"^[A-Za-z]:[\\/]")
_INTEGRATING_FIXES = {"nve", "nvt", "npt", "nph"}


class IssueSeverity(StrEnum):
    ERROR = "error"
    WARNING = "warning"
    INFO = "info"


class InputRecipeKind(StrEnum):
    GENERIC = "generic"
    ELASTIC_REFERENCE = "elastic_reference"
    ELASTIC_DEFORMED = "elastic_deformed"
    DIFFUSION_NPT = "diffusion_npt"
    DIFFUSION_FIXED_CELL = "diffusion_fixed_cell"
    DIFFUSION_PRODUCTION = "diffusion_production"


class DumpOutputContract(StrictContract):
    dump_id: NonEmptyStr
    path: NonEmptyStr
    sample_every: Annotated[int, Field(gt=0)]
    required_fields: Annotated[tuple[NonEmptyStr, ...], Field(min_length=1)]

    @field_validator("required_fields")
    @classmethod
    def require_unique_fields(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        if len(values) != len(set(values)):
            raise ValueError("required dump fields must be unique")
        return values


class StaticValidationRequest(StrictContract):
    entrypoint: NonEmptyStr
    files: Annotated[dict[NonEmptyStr, str], Field(min_length=1)]
    expected_lammps_type_ids: dict[NonEmptyStr, Annotated[int, Field(gt=0)]] = {}
    allowed_external_paths: tuple[NonEmptyStr, ...] = ()
    allowed_shell_commands: tuple[NonEmptyStr, ...] = ()
    predefined_variables: tuple[NonEmptyStr, ...] = ()
    dump_contracts: tuple[DumpOutputContract, ...] = ()
    recipe_kind: InputRecipeKind = InputRecipeKind.GENERIC

    @model_validator(mode="after")
    def validate_file_inventory(self) -> StaticValidationRequest:
        for path in self.files:
            if _is_escaping_path(path):
                raise ValueError(f"input file inventory contains unsafe path: {path}")
        if self.entrypoint not in self.files:
            raise ValueError("entrypoint must exist in files")
        ids = list(self.expected_lammps_type_ids.values())
        if len(ids) != len(set(ids)):
            raise ValueError("expected LAMMPS type IDs must be unique")
        if len(self.dump_contracts) != len({item.dump_id for item in self.dump_contracts}):
            raise ValueError("dump contracts must have unique IDs")
        return self


class StaticIssue(StrictContract):
    code: NonEmptyStr
    severity: IssueSeverity
    message: NonEmptyStr
    file: NonEmptyStr | None = None
    line: Annotated[int, Field(gt=0)] | None = None


class StaticValidationReport(StrictContract):
    validator_version: NonEmptyStr
    entrypoint: NonEmptyStr
    command_count: Annotated[int, Field(ge=0)]
    issues: tuple[StaticIssue, ...]
    can_generate_preflight: bool

    @model_validator(mode="after")
    def validate_gate(self) -> StaticValidationReport:
        expected = all(issue.severity is not IssueSeverity.ERROR for issue in self.issues)
        if self.can_generate_preflight is not expected:
            raise ValueError("preflight gate must equal whether static errors are absent")
        return self


class _Command(StrictContract):
    file: NonEmptyStr
    line: Annotated[int, Field(gt=0)]
    name: NonEmptyStr
    args: tuple[str, ...]
    raw: NonEmptyStr


class _Collector:
    def __init__(self) -> None:
        self.issues: list[StaticIssue] = []

    def add(
        self,
        code: str,
        severity: IssueSeverity,
        message: str,
        command: _Command | None = None,
        *,
        file: str | None = None,
        line: int | None = None,
    ) -> None:
        self.issues.append(
            StaticIssue(
                code=code,
                severity=severity,
                message=message,
                file=command.file if command is not None else file,
                line=command.line if command is not None else line,
            )
        )


def validate_lammps_static(request: StaticValidationRequest) -> StaticValidationReport:
    """Parse a LAMMPS file set and return a submission-gating report."""
    collector = _Collector()
    commands = _expand_file(request, request.entrypoint, collector, stack=())
    _check_variables(commands, request, collector)
    _check_commands(commands, request, collector)
    _check_type_map(commands, request, collector)
    _check_dump_contracts(commands, request, collector)
    _check_recipe_rules(commands, request, collector)
    collector.add(
        "VALIDATED_COMMAND_COUNT",
        IssueSeverity.INFO,
        f"parsed and validated {len(commands)} LAMMPS commands",
    )
    can_generate_preflight = all(
        issue.severity is not IssueSeverity.ERROR for issue in collector.issues
    )
    return StaticValidationReport(
        validator_version=VALIDATOR_VERSION,
        entrypoint=request.entrypoint,
        command_count=len(commands),
        issues=tuple(collector.issues),
        can_generate_preflight=can_generate_preflight,
    )


def _expand_file(
    request: StaticValidationRequest,
    filename: str,
    collector: _Collector,
    *,
    stack: tuple[str, ...],
) -> list[_Command]:
    if filename in stack:
        collector.add(
            "INCLUDE_CYCLE",
            IssueSeverity.ERROR,
            f"include cycle detected: {' -> '.join((*stack, filename))}",
            file=filename,
            line=1,
        )
        return []
    text = request.files.get(filename)
    if text is None:
        collector.add(
            "MISSING_INCLUDE",
            IssueSeverity.ERROR,
            f"included file is absent from the input bundle: {filename}",
            file=filename,
            line=1,
        )
        return []

    commands: list[_Command] = []
    for line_number, raw in _logical_lines(text):
        try:
            tokens = _tokenize(raw)
        except ValueError as exc:
            collector.add(
                "PARSE_ERROR",
                IssueSeverity.ERROR,
                f"cannot parse LAMMPS command: {exc}",
                file=filename,
                line=line_number,
            )
            continue
        if not tokens:
            continue
        command = _Command(
            file=filename,
            line=line_number,
            name=tokens[0].lower(),
            args=tuple(tokens[1:]),
            raw=raw,
        )
        if command.name != "include":
            commands.append(command)
            continue
        if not command.args:
            collector.add("PARSE_ERROR", IssueSeverity.ERROR, "include requires a path", command)
            continue
        include_path = command.args[0]
        if _report_path_if_unsafe(include_path, request, collector, command):
            continue
        resolved = _resolve_relative(filename, include_path)
        commands.extend(_expand_file(request, resolved, collector, stack=(*stack, filename)))
    return commands


def _logical_lines(text: str) -> Iterable[tuple[int, str]]:
    buffer = ""
    start_line = 1
    for line_number, line in enumerate(text.splitlines(), start=1):
        stripped = line.rstrip()
        if not buffer:
            start_line = line_number
        if stripped.endswith("&"):
            buffer += stripped[:-1] + " "
            continue
        yield start_line, buffer + line
        buffer = ""
    if buffer:
        yield start_line, buffer


def _tokenize(raw: str) -> list[str]:
    lexer = shlex.shlex(raw, posix=True)
    lexer.whitespace_split = True
    lexer.commenters = "#"
    return list(lexer)


def _resolve_relative(parent: str, child: str) -> str:
    return str(PurePosixPath(parent).parent / PurePosixPath(child))


def _variable_references(raw: str) -> set[str]:
    return (
        set(_VARIABLE_BRACED.findall(raw))
        | set(_VARIABLE_SINGLE.findall(raw))
        | set(_VARIABLE_EXPRESSION.findall(raw))
    )


def _check_variables(
    commands: list[_Command], request: StaticValidationRequest, collector: _Collector
) -> None:
    defined = set(request.predefined_variables)
    for command in commands:
        references = _variable_references(command.raw)
        for name in sorted(references - defined):
            collector.add(
                "UNDEFINED_VARIABLE",
                IssueSeverity.ERROR,
                f"variable is referenced before definition: {name}",
                command,
            )
        if command.name == "variable" and len(command.args) >= 2:
            name, style = command.args[0], command.args[1].lower()
            if style == "delete":
                defined.discard(name)
            else:
                defined.add(name)


def _check_commands(
    commands: list[_Command], request: StaticValidationRequest, collector: _Collector
) -> None:
    units_seen = False
    box_defined = False
    pair_style_seen = False
    active_dumps: set[str] = set()
    active_integrators: dict[str, tuple[str, str]] = {}

    for command in commands:
        name, args = command.name, command.args
        if name == "units":
            if box_defined:
                collector.add(
                    "COMMAND_ORDER",
                    IssueSeverity.ERROR,
                    "units must be declared before the simulation box",
                    command,
                )
            units_seen = True
            if not args or args[0].lower() != "metal":
                collector.add(
                    "INVALID_UNITS",
                    IssueSeverity.ERROR,
                    "DP LAMMPS recipes require units metal",
                    command,
                )
        elif name in {"dimension", "boundary", "atom_style"} and box_defined:
            collector.add(
                "COMMAND_ORDER",
                IssueSeverity.ERROR,
                f"{name} must be set before read_data/read_restart",
                command,
            )
        elif name in {"read_data", "read_restart"}:
            if not units_seen:
                collector.add(
                    "COMMAND_ORDER",
                    IssueSeverity.ERROR,
                    f"{name} appears before units",
                    command,
                )
            if box_defined:
                collector.add(
                    "COMMAND_ORDER",
                    IssueSeverity.ERROR,
                    "multiple box-defining read commands require clear between them",
                    command,
                )
            box_defined = True
        elif name == "clear":
            box_defined = False
            pair_style_seen = False
            active_dumps.clear()
            active_integrators.clear()
        elif name in {"mass", "change_box", "fix", "dump", "run", "minimize"} and not box_defined:
            collector.add(
                "COMMAND_ORDER",
                IssueSeverity.ERROR,
                f"{name} requires a simulation box",
                command,
            )

        if name == "pair_style":
            pair_style_seen = True
        elif name == "pair_coeff" and not pair_style_seen:
            collector.add(
                "COMMAND_ORDER",
                IssueSeverity.ERROR,
                "pair_coeff appears before pair_style",
                command,
            )

        if name == "dump" and args:
            active_dumps.add(args[0])
        elif name == "undump" and args:
            active_dumps.discard(args[0])
        elif (
            name == "change_box"
            and any(arg in {"ortho", "triclinic"} for arg in args)
            and active_dumps
        ):
            collector.add(
                "COMMAND_ORDER",
                IssueSeverity.ERROR,
                "box conversion is forbidden while dumps are active",
                command,
            )

        _check_fix_conflicts(command, active_integrators, collector)
        _check_command_paths(command, request, collector)
        if name == "shell":
            payload = " ".join(args)
            if payload not in request.allowed_shell_commands:
                collector.add(
                    "UNAPPROVED_SHELL",
                    IssueSeverity.ERROR,
                    f"shell command is not exactly approved: {payload}",
                    command,
                )
            else:
                collector.add(
                    "APPROVED_SHELL",
                    IssueSeverity.WARNING,
                    f"approved shell command remains security-sensitive: {payload}",
                    command,
                )

    if not units_seen:
        collector.add(
            "MISSING_UNITS",
            IssueSeverity.ERROR,
            "input does not declare units metal",
        )


def _check_fix_conflicts(
    command: _Command,
    active_integrators: dict[str, tuple[str, str]],
    collector: _Collector,
) -> None:
    if command.name == "unfix" and command.args:
        active_integrators.pop(command.args[0], None)
        return
    if command.name != "fix" or len(command.args) < 3:
        return
    fix_id, group, style = command.args[0], command.args[1], command.args[2].lower()
    if style not in _INTEGRATING_FIXES:
        return
    for other_id, (other_group, other_style) in active_integrators.items():
        if other_group == group and other_id != fix_id:
            collector.add(
                "CONFLICTING_ENSEMBLES",
                IssueSeverity.ERROR,
                f"fix {fix_id} {style} overlaps fix {other_id} {other_style} on group {group}",
                command,
            )
    active_integrators[fix_id] = (group, style)


def _check_command_paths(
    command: _Command, request: StaticValidationRequest, collector: _Collector
) -> None:
    args = command.args
    candidates: list[str] = []
    if command.name in {"read_data", "read_restart", "write_data", "write_restart"} and args:
        candidates.append(args[0])
    elif command.name == "restart" and len(args) >= 3:
        candidates.extend(args[1:3])
    elif command.name == "dump" and len(args) >= 5:
        candidates.append(args[4])
    elif command.name == "print" and "file" in args:
        index = args.index("file")
        if index + 1 < len(args):
            candidates.append(args[index + 1])
    elif command.name == "pair_style" and len(args) >= 2 and args[0].lower() == "deepmd":
        candidates.append(args[1])
    for path in candidates:
        allow_external = command.name == "pair_style"
        _report_path_if_unsafe(
            path,
            request,
            collector,
            command,
            allow_external=allow_external,
        )


def _report_path_if_unsafe(
    path: str,
    request: StaticValidationRequest,
    collector: _Collector,
    command: _Command,
    *,
    allow_external: bool = False,
) -> bool:
    if allow_external and path in request.allowed_external_paths:
        return False
    if _is_escaping_path(path):
        collector.add(
            "PATH_ESCAPE",
            IssueSeverity.ERROR,
            f"path leaves the approved task directory: {path}",
            command,
        )
        return True
    return False


def _is_escaping_path(path: str) -> bool:
    normalized = path.replace("\\", "/")
    parsed = PurePosixPath(normalized)
    return parsed.is_absolute() or ".." in parsed.parts or _WINDOWS_ABSOLUTE.match(path) is not None


def _check_type_map(
    commands: list[_Command], request: StaticValidationRequest, collector: _Collector
) -> None:
    if not request.expected_lammps_type_ids:
        return
    mass_ids: set[int] = set()
    for command in commands:
        if command.name != "mass" or not command.args:
            continue
        try:
            type_id = int(command.args[0])
        except ValueError:
            collector.add(
                "TYPE_MAP_MISMATCH",
                IssueSeverity.ERROR,
                f"mass command does not use one explicit integer type ID: {command.args[0]}",
                command,
            )
            continue
        if type_id in mass_ids:
            collector.add(
                "DUPLICATE_MASS",
                IssueSeverity.ERROR,
                f"LAMMPS type {type_id} has multiple mass commands",
                command,
            )
        mass_ids.add(type_id)
    expected = set(request.expected_lammps_type_ids.values())
    if mass_ids != expected:
        collector.add(
            "TYPE_MAP_MISMATCH",
            IssueSeverity.ERROR,
            (
                f"mass type IDs differ from binding; expected={sorted(expected)}, "
                f"found={sorted(mass_ids)}"
            ),
        )


def _check_dump_contracts(
    commands: list[_Command], request: StaticValidationRequest, collector: _Collector
) -> None:
    dumps = {
        command.args[0]: command
        for command in commands
        if command.name == "dump" and len(command.args) >= 5
    }
    for contract in request.dump_contracts:
        command = dumps.get(contract.dump_id)
        if command is None:
            collector.add(
                "MISSING_DUMP",
                IssueSeverity.ERROR,
                f"required dump is absent: {contract.dump_id}",
            )
            continue
        if command.args[2].lower() != "custom":
            collector.add(
                "MISSING_DUMP_FIELDS",
                IssueSeverity.ERROR,
                f"dump {contract.dump_id} must use custom style",
                command,
            )
            continue
        try:
            observed_every = int(command.args[3])
        except ValueError:
            observed_every = -1
        if observed_every != contract.sample_every:
            collector.add(
                "SAMPLING_INTERVAL_MISMATCH",
                IssueSeverity.ERROR,
                (
                    f"dump {contract.dump_id} samples every {command.args[3]}, "
                    f"analysis requires {contract.sample_every}"
                ),
                command,
            )
        if command.args[4] != contract.path:
            collector.add(
                "OUTPUT_PATH_MISMATCH",
                IssueSeverity.ERROR,
                (
                    f"dump {contract.dump_id} writes {command.args[4]}, "
                    f"analysis expects {contract.path}"
                ),
                command,
            )
        observed_fields = set(command.args[5:])
        missing = sorted(set(contract.required_fields) - observed_fields)
        if missing:
            collector.add(
                "MISSING_DUMP_FIELDS",
                IssueSeverity.ERROR,
                f"dump {contract.dump_id} lacks analysis fields: {missing}",
                command,
            )


def _check_recipe_rules(
    commands: list[_Command], request: StaticValidationRequest, collector: _Collector
) -> None:
    if request.recipe_kind is InputRecipeKind.ELASTIC_DEFORMED:
        for command in commands:
            if command.name == "fix" and len(command.args) >= 3 and command.args[2] == "box/relax":
                collector.add(
                    "ELASTIC_CELL_RELAXATION",
                    IssueSeverity.ERROR,
                    "deformed elastic tasks must keep the strained cell fixed",
                    command,
                )
        return
    diffusion_kinds = {
        InputRecipeKind.DIFFUSION_NPT,
        InputRecipeKind.DIFFUSION_FIXED_CELL,
        InputRecipeKind.DIFFUSION_PRODUCTION,
    }
    if request.recipe_kind not in diffusion_kinds:
        return
    integrators = {
        command.args[2] for command in commands if command.name == "fix" and len(command.args) >= 3
    }
    if request.recipe_kind is InputRecipeKind.DIFFUSION_NPT and "npt" not in integrators:
        collector.add(
            "DIFFUSION_NPT_MISSING",
            IssueSeverity.ERROR,
            "NPT equilibration recipe requires fix npt",
        )
    if request.recipe_kind is InputRecipeKind.DIFFUSION_FIXED_CELL:
        if "nvt" not in integrators:
            collector.add(
                "DIFFUSION_NVT_MISSING",
                IssueSeverity.ERROR,
                "fixed-cell equilibration requires fix nvt",
            )
        if "npt" in integrators or "nph" in integrators:
            collector.add(
                "DIFFUSION_VARIABLE_CELL",
                IssueSeverity.ERROR,
                "fixed-cell equilibration cannot use a barostat",
            )
    if request.recipe_kind is InputRecipeKind.DIFFUSION_PRODUCTION:
        if not integrators.intersection({"nve", "nvt"}):
            collector.add(
                "DIFFUSION_PRODUCTION_MISSING",
                IssueSeverity.ERROR,
                "production requires NVE or NVT integration",
            )
        if integrators.intersection({"npt", "nph", "box/relax"}):
            collector.add(
                "DIFFUSION_VARIABLE_CELL",
                IssueSeverity.ERROR,
                "diffusion production must keep a fixed cell",
            )
