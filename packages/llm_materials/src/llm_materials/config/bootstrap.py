"""Safe first-run initialization of the private local workspace."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from ..contracts.common import StrictContract
from .models import LocalConfig


class BootstrapResult(StrictContract):
    created: bool
    config_path: Path
    warnings: tuple[str, ...] = ()


_DIRECTORIES = (
    "knowledge/scicrucible",
    "knowledge/sources",
    "knowledge/managed/pages",
    "knowledge/managed/revisions",
    "knowledge/managed/metadata",
    "knowledge/managed/method-cards",
    "knowledge/managed/chunks",
    "knowledge/index",
    "cache",
)


def initialize_local_workspace(project_root: Path) -> BootstrapResult:
    """Create the private template once, without replacing any existing file."""

    local_root = project_root.resolve(strict=False) / ".local"
    local_root.mkdir(parents=True, exist_ok=True)
    for relative in _DIRECTORIES:
        (local_root / relative).mkdir(parents=True, exist_ok=True)

    config_path = local_root / "config.json"
    created = False
    if not config_path.exists():
        created = _create_exclusively(config_path, _template_bytes())

    warnings: list[str] = []
    try:
        _restrict_config_permissions(config_path)
    except OSError:
        warnings.append("CONFIG_PERMISSION_HARDENING_FAILED")
    return BootstrapResult(
        created=created,
        config_path=config_path,
        warnings=tuple(warnings),
    )


def _template_bytes() -> bytes:
    payload = LocalConfig().model_dump(mode="json")
    for name in (
        "scicrucible_root",
        "scicrucible_source",
        "managed_root",
        "sources_root",
        "index_path",
    ):
        payload["knowledge"][name] = Path(payload["knowledge"][name]).as_posix()
    component_root = payload["components"]["llm_matgen"]["root"]
    if component_root is not None:
        payload["components"]["llm_matgen"]["root"] = Path(component_root).as_posix()
    return (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def _create_exclusively(path: Path, content: bytes) -> bool:
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            return False
        return True
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _restrict_config_permissions(path: Path) -> None:
    os.chmod(path, 0o600)
