"""Redacted diagnostics for private local configuration."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from ..contracts.common import StrictContract
from .components import ComponentBindingError, validate_llm_matgen_binding
from .loader import LoadedLocalConfig

Availability = Literal["available", "missing"]
ConfigurationStatus = Literal["configured", "missing", "incompatible"]


class KnowledgeDiagnostic(StrictContract):
    scicrucible_source: Availability
    scicrucible_target: Availability
    managed_root: Availability
    sources_root: Availability
    index: Availability
    scicrucible_binding: Availability = "missing"


class ConfigDiagnosticReport(StrictContract):
    configuration: ConfigurationStatus
    schema_version: int
    llm_mode: str
    llm_status: ConfigurationStatus
    knowledge: KnowledgeDiagnostic
    llm_matgen: Availability
    secrets_configured: dict[str, bool]
    action_codes: tuple[str, ...] = ()
    learning: dict[str, bool | str] = Field(default_factory=dict)


def diagnose_local_config(loaded: LoadedLocalConfig) -> ConfigDiagnosticReport:
    config = loaded.config
    llm_configured = config.llm.mode.value == "codex" or config.llm.openai_compatible.enabled
    knowledge = config.knowledge
    from ..knowledge.scicrucible import resolve_scicrucible_binding

    binding = resolve_scicrucible_binding(knowledge)
    private_key = config.ssh.private_key_path
    secrets = dict(loaded.secret_state)
    secrets["ssh_private_key"] = private_key is not None
    actions: list[str] = []
    try:
        validate_llm_matgen_binding(config)
        matgen_available = True
    except ComponentBindingError:
        matgen_available = False
    if not matgen_available:
        actions.append("CHECK_LLM_MATGEN_BINDING")
    if not knowledge.scicrucible_source.is_dir():
        actions.append("CHECK_SCICRUCIBLE_SOURCE")
    return ConfigDiagnosticReport(
        learning={
            "python_bound": config.learning.python is not None,
            "manifest_bound": config.learning.environment_manifest is not None,
            "device": config.learning.device,
            "training_available": False,
        },
        configuration="configured",
        schema_version=config.schema_version,
        llm_mode=config.llm.mode.value,
        llm_status="configured" if llm_configured else "missing",
        knowledge=KnowledgeDiagnostic(
            scicrucible_source=_availability(knowledge.scicrucible_source.exists()),
            scicrucible_target=_availability(knowledge.scicrucible_root.exists()),
            managed_root=_availability(knowledge.managed_root.exists()),
            sources_root=_availability(knowledge.sources_root.exists()),
            index=_availability(knowledge.index_path.is_file()),
            scicrucible_binding=_availability(binding.status == "available"),
        ),
        llm_matgen=_availability(matgen_available),
        secrets_configured=secrets,
        action_codes=tuple(actions),
    )


def _availability(value: bool) -> Availability:
    return "available" if value else "missing"
