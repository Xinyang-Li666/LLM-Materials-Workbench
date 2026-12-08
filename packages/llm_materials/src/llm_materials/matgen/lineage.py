"""Workspace-safe references for imported structure artifacts."""

from pathlib import Path


def resolve_workspace_ref(workspace_root: Path, reference: str) -> Path:
    root = workspace_root.resolve()
    path_text = reference.split("#", maxsplit=1)[0]
    resolved = (root / path_text).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"artifact reference escapes workspace: {reference}")
    if not resolved.is_file():
        raise FileNotFoundError(f"artifact does not exist: {reference}")
    return resolved


def logical_ref(workspace_root: Path, path: Path) -> str:
    root = workspace_root.resolve()
    resolved = path.resolve()
    if not resolved.is_relative_to(root):
        raise ValueError("artifact is outside workspace")
    return resolved.relative_to(root).as_posix()

