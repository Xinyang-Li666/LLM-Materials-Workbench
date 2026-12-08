"""Strict contracts for the user-owned local configuration file."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Annotated, Literal

from pydantic import ConfigDict, Field, SecretStr, field_validator, model_validator

from ..contracts.common import NonEmptyStr, StrictContract


class LlmMode(StrEnum):
    CODEX = "codex"
    OPENAI_COMPATIBLE = "openai_compatible"


class ReasoningEffort(StrEnum):
    NONE = "none"
    MINIMAL = "minimal"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    XHIGH = "xhigh"
    MAX = "max"


class ComponentMode(StrEnum):
    INTEGRATED = "integrated"
    EXTERNAL = "external"


class ResearchCollaborationMode(StrEnum):
    AUTONOMOUS = "autonomous"
    COLLABORATIVE = "collaborative"
    CO_RESEARCH = "co_research"


class ResearchConfig(StrictContract):
    collaboration_mode: ResearchCollaborationMode = (
        ResearchCollaborationMode.COLLABORATIVE
    )


def resolve_collaboration_mode(
    default_mode: ResearchCollaborationMode,
    project_mode: ResearchCollaborationMode | None = None,
    explicit_mode: ResearchCollaborationMode | None = None,
) -> ResearchCollaborationMode:
    """Resolve session choice before saved project choice and configured default."""

    return explicit_mode or project_mode or default_mode


class ModelRoute(StrictContract):
    model: NonEmptyStr
    reasoning_effort: ReasoningEffort = ReasoningEffort.MEDIUM
    avoid_same_model_as_primary: bool = False
    alternate_model: NonEmptyStr | None = None

    @model_validator(mode="after")
    def require_review_alternate(self) -> ModelRoute:
        if self.avoid_same_model_as_primary and self.alternate_model is None:
            raise ValueError("review route requires an alternate model")
        return self


def _default_policy() -> dict[str, ModelRoute]:
    return {
        "routine": ModelRoute(model="gpt-5.6-luna"),
        "standard": ModelRoute(model="gpt-5.6-terra"),
        "expert": ModelRoute(model="gpt-5.6-sol"),
        "critical": ModelRoute(model="gpt-6-astra"),
        "review": ModelRoute(
            model="gpt-5.6-sol",
            avoid_same_model_as_primary=True,
            alternate_model="gpt-6-astra",
        ),
    }


class CodexConfig(StrictContract):
    execution_mode: Literal["subagent_router"] = "subagent_router"
    max_parallel_workers: Annotated[int, Field(ge=1, le=3)] = 3
    root: ModelRoute = Field(default_factory=lambda: ModelRoute(model="gpt-5.6-sol"))
    model_policy: dict[str, ModelRoute] = Field(default_factory=_default_policy)
    override_policy: Literal["require_user_approval"] = "require_user_approval"

    @model_validator(mode="after")
    def require_all_tiers(self) -> CodexConfig:
        required = {"routine", "standard", "expert", "critical", "review"}
        if set(self.model_policy) != required:
            raise ValueError("model_policy must define exactly the five approved tiers")
        return self


class OpenAICompatibleConfig(StrictContract):
    enabled: bool = False
    base_url: NonEmptyStr | None = None
    api_key: SecretStr | None = None
    low_cost_model: NonEmptyStr | None = None
    strong_model: NonEmptyStr | None = None
    reviewer_model: NonEmptyStr | None = None

    @model_validator(mode="after")
    def require_complete_service(self) -> OpenAICompatibleConfig:
        values = (
            self.base_url,
            self.api_key,
            self.low_cost_model,
            self.strong_model,
            self.reviewer_model,
        )
        if self.enabled and any(value is None for value in values):
            raise ValueError("enabled service requires base_url, api_key and all model names")
        return self


class LlmConfig(StrictContract):
    mode: LlmMode = LlmMode.CODEX
    codex: CodexConfig = Field(default_factory=CodexConfig)
    openai_compatible: OpenAICompatibleConfig = Field(
        default_factory=OpenAICompatibleConfig
    )

    @model_validator(mode="after")
    def require_selected_service(self) -> LlmConfig:
        if self.mode is LlmMode.OPENAI_COMPATIBLE and not self.openai_compatible.enabled:
            raise ValueError("openai_compatible mode requires enabled service configuration")
        return self


class KnowledgeConfig(StrictContract):
    scicrucible_project_root: Path | None = None
    scicrucible_python: Path | None = None
    scicrucible_root: Path = Field(
        default_factory=lambda: Path("knowledge/scicrucible")
    )
    scicrucible_source: Path = Field(
        default_factory=lambda: Path("knowledge/scicrucible/wiki")
    )
    managed_root: Path = Field(default_factory=lambda: Path("knowledge/managed"))
    sources_root: Path = Field(default_factory=lambda: Path("knowledge/sources"))
    index_path: Path = Field(
        default_factory=lambda: Path("knowledge/index/knowledge.sqlite3")
    )
    sync_mode: Literal["explicit"] = "explicit"
    delete_orphans: Literal[False] = False
    preserve_history: Literal[True] = True
    manual_source_policy: Literal["local_primary_official_verify"] = (
        "local_primary_official_verify"
    )

    @field_validator(
        "scicrucible_project_root",
        "scicrucible_python",
        "scicrucible_root",
        "scicrucible_source",
        "managed_root",
        "sources_root",
        "index_path",
        mode="before",
    )
    @classmethod
    def reject_empty_path(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            raise ValueError("configuration path cannot be empty")
        return value


class ExternalComponentConfig(StrictContract):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        str_strip_whitespace=True,
        json_schema_extra={
            "allOf": [
                {
                    "if": {"required": ["mode"], "properties": {"mode": {"const": "external"}}},
                    "then": {
                        "required": ["root"],
                        "properties": {"root": {"type": "string"}},
                    },
                },
                {
                    "if": {"required": ["mode"], "properties": {"mode": {"const": "integrated"}}},
                    "then": {"properties": {"root": {"type": "null"}}},
                },
            ]
        },
    )
    mode: ComponentMode = ComponentMode.INTEGRATED
    root: Path | None = None

    @model_validator(mode="before")
    @classmethod
    def migrate_legacy_root(cls, value: object) -> object:
        if isinstance(value, dict) and value.get("root") is not None and "mode" not in value:
            value = {**value, "mode": ComponentMode.EXTERNAL}
        return value

    @model_validator(mode="after")
    def validate_mode_root(self) -> ExternalComponentConfig:
        if self.mode is ComponentMode.EXTERNAL and self.root is None:
            raise ValueError("external LLM-MatGen mode requires root")
        if self.mode is ComponentMode.INTEGRATED and self.root is not None:
            raise ValueError("integrated LLM-MatGen mode does not accept root")
        return self


class ComponentsConfig(StrictContract):
    llm_matgen: ExternalComponentConfig = Field(default_factory=ExternalComponentConfig)


class MaterialsProjectConfig(StrictContract):
    api_key: SecretStr | None = None


class ExternalServicesConfig(StrictContract):
    materials_project: MaterialsProjectConfig = Field(
        default_factory=MaterialsProjectConfig
    )


class SshConfig(StrictContract):
    host: NonEmptyStr | None = None
    port: Annotated[int | None, Field(ge=1, le=65535)] = None
    username: NonEmptyStr | None = None
    private_key_path: Path | None = None


class LearningConfig(StrictContract):
    python: Path | None = None
    environment_manifest: Path | None = None
    device: Literal["cpu"] = "cpu"


class LocalConfig(StrictContract):
    schema_version: Literal[1] = 1
    learning: LearningConfig = Field(default_factory=LearningConfig)
    knowledge: KnowledgeConfig = Field(default_factory=KnowledgeConfig)
    components: ComponentsConfig = Field(default_factory=ComponentsConfig)
    llm: LlmConfig = Field(default_factory=LlmConfig)
    external_services: ExternalServicesConfig = Field(
        default_factory=ExternalServicesConfig
    )
    ssh: SshConfig = Field(default_factory=SshConfig)
    research: ResearchConfig = Field(default_factory=ResearchConfig)
