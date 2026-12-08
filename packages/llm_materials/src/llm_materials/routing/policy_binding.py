"""Optional approved shared-policy snapshots, kept separate from private native config."""

import json
from pathlib import Path
from typing import Any, cast

from filelock import FileLock

from .co_research_policy import CoResearchPolicy
from .dispatch import _atomic_json


def read_policy_snapshot(path: Path) -> dict[str, Any]:
    value = cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))
    policy = CoResearchPolicy.model_validate(value["policy"])
    if (
        value.get("hash") != policy.content_hash
        or not value.get("actor")
        or not value.get("approval_ref")
    ):
        raise ValueError("approved shared policy snapshot required")
    return value


def initialize_policy_sidecar(
    defaults: Path, destination: Path, *, new_project: bool
) -> dict[str, Any] | None:
    """Existing projects never silently inherit changed defaults; a sidecar is immutable."""
    if not new_project and not destination.exists():
        return None
    destination.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(destination.with_suffix(".lock")):
        if destination.exists():
            return read_policy_snapshot(destination)
        if not defaults.is_file():
            return None
        value = read_policy_snapshot(defaults)
        _atomic_json(destination, value)
        return value
