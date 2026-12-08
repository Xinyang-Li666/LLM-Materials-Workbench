"""Hash-bound LAMMPS and DeePMD runtime capabilities."""

from __future__ import annotations

import re
from typing import Annotated, Any, Self

from pydantic import Field, field_validator, model_validator

from ..contracts.common import NonEmptyStr, Sha256Hex, StrictContract
from ..workflow.approval import content_hash

_SHELL_CONTROL = re.compile(r"[;&|<>`\r\n]|\$\(")


class LammpsRuntimeProfile(StrictContract):
    """Audited executable identity owned by an execution profile."""

    execution_profile_id: NonEmptyStr
    execution_profile_hash: Sha256Hex
    command_argv: Annotated[tuple[NonEmptyStr, ...], Field(min_length=1)]
    lammps_version: NonEmptyStr
    deepmd_version: NonEmptyStr
    executable_hash: Sha256Hex
    # These fields are observations made on the compute node. Optional at the
    # contract level so legacy profiles remain readable; absent observations
    # make an environment receipt non-reusable.
    node_class: NonEmptyStr | None = None
    accelerator_class: NonEmptyStr | None = None
    container_image_digest: Sha256Hex | None = None
    launcher_environment_hash: Sha256Hex | None = None
    runtime_libraries_hash: Sha256Hex | None = None
    capabilities: Annotated[tuple[NonEmptyStr, ...], Field(min_length=0)]
    content_hash: Sha256Hex

    @field_validator("command_argv")
    @classmethod
    def reject_shell_syntax(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        if any(_SHELL_CONTROL.search(value) for value in values):
            raise ValueError("runtime command tokens must not contain shell control syntax")
        return values

    @field_validator("capabilities")
    @classmethod
    def require_unique_capabilities(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        if len(values) != len(set(values)):
            raise ValueError("runtime capabilities must be unique")
        return tuple(sorted(values))

    @model_validator(mode="after")
    def validate_content_hash(self) -> LammpsRuntimeProfile:
        expected = content_hash(self, ignored_fields={"content_hash"})
        if self.content_hash != expected:
            raise ValueError("content_hash does not match runtime profile")
        return self

    @classmethod
    def create(cls, **data: Any) -> Self:
        unhashed = dict(data)
        command_argv = unhashed.get("command_argv")
        if isinstance(command_argv, list):
            unhashed["command_argv"] = tuple(command_argv)
        capabilities = unhashed.get("capabilities")
        if isinstance(capabilities, (list, tuple)):
            unhashed["capabilities"] = tuple(sorted(capabilities))
        normalized = cls.model_construct(
            **unhashed, content_hash="0" * 64
        ).model_dump(mode="json", exclude={"content_hash"})
        return cls.model_validate({**unhashed, "content_hash": content_hash(normalized)})
