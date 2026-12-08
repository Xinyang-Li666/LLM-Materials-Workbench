"""Local, private configuration contracts and loading services."""

from typing import TYPE_CHECKING as _TYPE_CHECKING

from .bootstrap import BootstrapResult, initialize_local_workspace
from .components import (
    ComponentBindingError,
    ExternalComponentBinding,
    ExternalComponentIdentity,
    validate_llm_matgen_binding,
)
from .diagnostics import ConfigDiagnosticReport, diagnose_local_config
from .loader import ConfigLoadError, LoadedLocalConfig, load_local_config
from .models import (
    LlmMode,
    LocalConfig,
    ReasoningEffort,
    ResearchCollaborationMode,
    ResearchConfig,
    resolve_collaboration_mode,
)

if _TYPE_CHECKING:
    from .knowledge import build_local_knowledge_backend as build_local_knowledge_backend


def __getattr__(name: str) -> object:
    if name == "build_local_knowledge_backend":
        from .knowledge import build_local_knowledge_backend

        return build_local_knowledge_backend
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(globals().keys() | {"build_local_knowledge_backend"})


__all__ = [
    "BootstrapResult",
    "ComponentBindingError",
    "ConfigDiagnosticReport",
    "ConfigLoadError",
    "ExternalComponentBinding",
    "ExternalComponentIdentity",
    "LoadedLocalConfig",
    "LlmMode",
    "LocalConfig",
    "ReasoningEffort",
    "ResearchCollaborationMode",
    "ResearchConfig",
    "diagnose_local_config",
    "initialize_local_workspace",
    "load_local_config",
    "resolve_collaboration_mode",
    "build_local_knowledge_backend",
    "validate_llm_matgen_binding",
]
