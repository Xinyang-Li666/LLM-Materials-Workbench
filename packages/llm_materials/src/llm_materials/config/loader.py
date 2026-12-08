"""Deterministic discovery and loading of private local configuration."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from ..contracts.common import Sha256Hex, StrictContract
from .models import LocalConfig


class ConfigLoadError(ValueError):
    """Raised when local configuration cannot be safely loaded."""


class LoadedLocalConfig(StrictContract):
    config: LocalConfig
    source_path: Path
    canonical_hash: Sha256Hex
    secret_state: dict[str, bool]


def load_local_config(
    path: Path | None,
    *,
    project_root: Path,
    environ: Mapping[str, str] | None = None,
) -> LoadedLocalConfig:
    source = dict(os.environ if environ is None else environ)
    selected = _discover(path, project_root=project_root, environ=source)
    payload = _read_json(selected)
    _apply_environment(payload, source)
    try:
        config = LocalConfig.model_validate(payload)
    except ValidationError as exc:
        fields = sorted(
            {
                ".".join(str(part) for part in error["loc"])
                for error in exc.errors(include_input=False, include_context=False)
            }
        )
        locations = ", ".join(fields) if fields else "unknown"
        raise ConfigLoadError(f"invalid local configuration fields: {locations}") from exc
    resolved = _resolve_paths(config, selected.parent)
    canonical = json.dumps(
        resolved.model_dump(mode="json"),
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )
    return LoadedLocalConfig(
        config=resolved,
        source_path=selected,
        canonical_hash=hashlib.sha256(canonical.encode()).hexdigest(),
        secret_state={
            "llm_api_key": resolved.llm.openai_compatible.api_key is not None,
            "materials_project_api_key": (
                resolved.external_services.materials_project.api_key is not None
            ),
        },
    )


def _discover(
    explicit: Path | None,
    *,
    project_root: Path,
    environ: Mapping[str, str],
) -> Path:
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(explicit)
    configured = environ.get("LLM_MC_CONFIG", "").strip()
    if configured:
        candidates.append(Path(configured))
    candidates.append(project_root / ".local" / "config.json")
    candidates.append(_user_config_path(environ))
    for candidate in candidates:
        resolved = candidate.expanduser().resolve(strict=False)
        if resolved.is_file():
            return resolved
    raise ConfigLoadError("configuration file was not found; initialize .local/config.json")


def _user_config_path(environ: Mapping[str, str]) -> Path:
    if os.name == "nt":
        base = environ.get("APPDATA", "").strip()
        if base:
            return Path(base) / "llm-materials" / "config.json"
    base = environ.get("XDG_CONFIG_HOME", "").strip()
    return (
        Path(base) / "llm-materials" / "config.json"
        if base
        else Path.home() / ".config" / "llm-materials" / "config.json"
    )


def _read_json(path: Path) -> dict[str, Any]:
    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in items:
            if key in result:
                raise ConfigLoadError(f"duplicate JSON key: {key}")
            result[key] = value
        return result

    try:
        payload = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=pairs)
    except ConfigLoadError:
        raise
    except (OSError, UnicodeDecodeError) as exc:
        raise ConfigLoadError("configuration file is unreadable") from exc
    except json.JSONDecodeError as exc:
        raise ConfigLoadError("invalid JSON in configuration file") from exc
    if not isinstance(payload, dict):
        raise ConfigLoadError("configuration root must be an object")
    return payload


def _apply_environment(payload: dict[str, Any], environ: Mapping[str, str]) -> None:
    mappings = {
        "LLM_MC_LLM_BASE_URL": ("llm", "openai_compatible", "base_url"),
        "LLM_MC_LLM_API_KEY": ("llm", "openai_compatible", "api_key"),
        "LLM_MC_LLM_LOW_COST_MODEL": ("llm", "openai_compatible", "low_cost_model"),
        "LLM_MC_LLM_STRONG_MODEL": ("llm", "openai_compatible", "strong_model"),
        "LLM_MC_LLM_REVIEWER_MODEL": ("llm", "openai_compatible", "reviewer_model"),
        "MP_API_KEY": ("external_services", "materials_project", "api_key"),
    }
    for name, target in mappings.items():
        value = environ.get(name, "").strip()
        if value:
            _nested_set(payload, target, value)


def _nested_set(payload: dict[str, Any], path: tuple[str, ...], value: str) -> None:
    current = payload
    for key in path[:-1]:
        child = current.setdefault(key, {})
        if not isinstance(child, dict):
            raise ConfigLoadError(f"configuration field {key} must be an object")
        current = child
    current[path[-1]] = value


def _resolve_paths(config: LocalConfig, base: Path) -> LocalConfig:
    knowledge = config.knowledge.model_copy(
        update={
            name: _resolve(getattr(config.knowledge, name), base)
            if getattr(config.knowledge, name) is not None
            else None
            for name in (
                "scicrucible_project_root",
                "scicrucible_python",
                "scicrucible_root",
                "scicrucible_source",
                "managed_root",
                "sources_root",
                "index_path",
            )
        }
    )
    component_root = config.components.llm_matgen.root
    component = config.components.llm_matgen.model_copy(
        update={"root": _resolve(component_root, base) if component_root is not None else None}
    )
    components = config.components.model_copy(update={"llm_matgen": component})
    ssh = config.ssh
    if ssh.private_key_path is not None:
        ssh = ssh.model_copy(update={"private_key_path": _resolve(ssh.private_key_path, base)})
    return config.model_copy(update={"knowledge": knowledge, "components": components, "ssh": ssh})


def _resolve(path: Path, base: Path) -> Path:
    expanded = path.expanduser()
    return (
        expanded.resolve(strict=False)
        if expanded.is_absolute()
        else (base / expanded).resolve(strict=False)
    )
