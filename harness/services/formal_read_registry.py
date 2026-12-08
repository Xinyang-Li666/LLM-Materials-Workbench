"""Trusted process configuration for formal workbench reads and rollback protection.

A deployment supplies MATERIALS_FORMAL_READ_REGISTRY before process startup, or
injects a FormalReadRegistry directly. The original single-pin S3 file represents
revision 1. Managed deployments use {"revision": n, "bindings": [pin, ...]}.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path, PureWindowsPath

from filelock import FileLock
from llm_materials.storage.layout import PROJECT_ID

from .mcp import Rejection, atomic_json, scoped_path
from .mcp.workbench_read import SOURCES

_LEGACY_FILE = (
    Path(__file__).resolve().parents[1] / "dsh-workbench-first-release/s3-formal-read-binding.json"
)
_S3_PROJECT = "perovskite-low-kappa-high-cte-20261012"


def _positive(value):
    return type(value) is int and 1 <= value < 2**53


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate registry key")
        result[key] = value
    return result


def _local_root(value):
    if not isinstance(value, str) or not value or "\0" in value:
        raise ValueError("Invalid registry root")
    windows = PureWindowsPath(value)
    path = Path(value)
    if (
        (not path.is_absolute() and not windows.is_absolute())
        or windows.drive.startswith("\\\\")
        or ".." in windows.parts
    ):
        raise ValueError("Expected an absolute local registry root")
    if path.is_absolute():
        scoped_path(path, Path(path.anchor))
    return path


@dataclass(frozen=True, slots=True)
class FormalReadPin:
    revision: int
    project_id: str
    ownership_version: int
    state_root: Path
    _json: bytes

    def as_dict(self) -> dict:
        """Return a detached registration for consumers that require mutable JSON."""
        return json.loads(self._json)


@dataclass(frozen=True, slots=True)
class RegistrySnapshot:
    revision: int
    pins: tuple[FormalReadPin, ...]

    def resolve(self, project, ownership_version, *, state_root=None):
        for pin in self.pins:
            if pin.project_id == project:
                if state_root is not None and state_root != pin.state_root:
                    raise Rejection("ACCESS_DENIED", "workbench:formal-binding")
                if not _positive(ownership_version) or ownership_version != pin.ownership_version:
                    raise Rejection("BINDING_VERSION_MISMATCH", "identity:binding-version")
                return pin
        raise Rejection("ACCESS_DENIED", "workbench:formal-binding")

    def protects(self, project, path, access_mode):
        path = Path(path).resolve()
        return access_mode == "read_only" or any(
            project.casefold() == pin.project_id.casefold() or path.is_relative_to(pin.state_root)
            for pin in self.pins
        )

    def authorize(self, project, ownership_version, config):
        if config.get("access_mode") != "read_only":
            raise Rejection("ACCESS_DENIED", "workbench:formal-binding")
        root = Path(config["state_root"]).resolve()
        return self.resolve(project, ownership_version, state_root=root).as_dict()


def _snapshot(document, *, source_bytes=None):
    if not isinstance(document, dict):
        raise ValueError("Expected a registry object")
    if "revision" in document or "bindings" in document:
        if set(document) != {"revision", "bindings"}:
            raise ValueError("Invalid registry envelope")
        revision, rows = document["revision"], document["bindings"]
        source_bytes = None
    else:
        revision, rows = 1, [document]
    if not _positive(revision) or not isinstance(rows, list) or not rows:
        raise ValueError("Invalid registry revision or bindings")
    pins, names = [], set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Invalid registration")
        project, version = row.get("project_id"), row.get("ownership_version")
        if (
            not isinstance(project, str)
            or not PROJECT_ID.fullmatch(project)
            or project.endswith(".")
            or project.casefold() in names
            or not _positive(version)
        ):
            raise ValueError("Invalid or duplicate active project")
        names.add(project.casefold())
        if row.get("access_mode", "read_only") != "read_only":
            raise ValueError("Expected read-only registration")
        root = _local_root(row.get("state_root"))
        if "project_label" in row:
            label = row["project_label"]
            if (
                not isinstance(label, dict)
                or set(label) != {"name", "group"}
                or not isinstance(label["name"], str)
                or not label["name"].strip()
                or label["name"].strip() != label["name"]
                or len(label["name"]) > 120
                or not label["name"].isprintable()
                or label["group"] not in ("实验", "理论")
            ):
                raise ValueError("Invalid project label")
        entries = row.get("artifacts", {})
        if not isinstance(entries, dict):
            raise ValueError("Invalid registered artifacts")
        for kind, entry in entries.items():
            if (
                kind not in SOURCES
                or not isinstance(entry, dict)
                or entry.get("path") != SOURCES[kind][0]
                or not _positive(entry.get("version"))
            ):
                raise ValueError("Invalid registered artifact")
        if row.get("evidence") is not None:
            evidence = row["evidence"]
            if not isinstance(evidence, dict):
                raise ValueError("Invalid evidence registration")
            _local_root(evidence.get("root"))
            dataset = evidence.get("dataset")
            if not isinstance(dataset, str) or not dataset or "\0" in dataset:
                raise ValueError("Invalid dataset")
            relative = PureWindowsPath(dataset)
            if not relative.parts or relative.anchor or ".." in relative.parts:
                raise ValueError("Expected a relative dataset")
        encoded = json.dumps(row, ensure_ascii=False, allow_nan=False).encode()
        if source_bytes is not None:
            encoded = source_bytes
        pins.append(FormalReadPin(revision, project, version, root, encoded))
    return RegistrySnapshot(revision, tuple(pins))


@dataclass(frozen=True, slots=True)
class FormalReadRegistry:
    path: Path

    def _checked_path(self):
        path = Path(self.path)
        if not path.is_absolute() or PureWindowsPath(path).drive.startswith("\\\\"):
            raise ValueError("Expected a local absolute deployment path")
        return scoped_path(path, Path(path.anchor))

    def _read(self):
        try:
            data = self._checked_path().read_bytes()
            return data, _snapshot(json.loads(data, object_pairs_hook=_object), source_bytes=data)
        except (OSError, ValueError, RuntimeError, Rejection):
            raise Rejection("ACCESS_DENIED", "workbench:registry") from None

    def snapshot(self) -> RegistrySnapshot:
        return self._read()[1]

    def host_decision(self, project, version, state_root, access_mode):
        """Project only the policy needed by the desktop Host for one trusted session."""
        data, snapshot = self._read()
        root = Path(state_root).resolve() if state_root is not None else None
        formal = snapshot.protects(project, root if root is not None else Path.cwd(), access_mode)
        authorized = False
        if root is not None and access_mode == "read_only":
            try:
                snapshot.resolve(project, version, state_root=root)
                authorized = True
            except Rejection:
                pass
        return {
            "formal": formal,
            "authorized": authorized,
            "path": str(self.path),
            "sha256": sha256(data).hexdigest(),
        }

    def resolve(self, project, ownership_version) -> FormalReadPin:
        return self.snapshot().resolve(project, ownership_version)

    def read_bytes(self) -> bytes:
        """Project the original single-pin document for legacy S3 readers."""
        snapshot = self.snapshot()
        if len(snapshot.pins) == 1:
            return snapshot.pins[0]._json
        for pin in snapshot.pins:
            if pin.project_id == _S3_PROJECT:
                return pin._json
        raise Rejection("ACCESS_DENIED", "workbench:legacy-binding")

    def replace(self, bindings: list[dict], *, expected_revision: int) -> RegistrySnapshot:
        """Publish one validated revision. Only a trusted deployment writer calls this."""
        if type(expected_revision) is not int or expected_revision < 0:
            raise ValueError("Invalid expected revision")
        path = self._checked_path()
        if path == _LEGACY_FILE:
            raise ValueError("Manage revisions in a separate deployment registry")
        with FileLock(str(path) + ".lock"):
            current = self.snapshot().revision if path.exists() else 0
            if current != expected_revision:
                raise ValueError("Registry revision changed")
            # Validate the same detached document that will be published.
            document = json.loads(
                json.dumps({"revision": current + 1, "bindings": bindings}, allow_nan=False)
            )
            snapshot = _snapshot(document)
            atomic_json(path, document)
            return snapshot


FORMAL_BINDING = FormalReadRegistry(
    Path(os.environ.get("MATERIALS_FORMAL_READ_REGISTRY", _LEGACY_FILE))
)


def load_formal_binding(project, ownership_version):
    """Load a detached legacy binding from the active deployment."""
    return FORMAL_BINDING.resolve(project, ownership_version).as_dict()

if __name__ == "__main__":
    if sys.argv[1:] != ["--host-decision"]:
        raise SystemExit(2)
    try:
        print(json.dumps(FORMAL_BINDING.host_decision(**json.load(sys.stdin))))
    except (OSError, ValueError, TypeError, Rejection):
        raise SystemExit(1) from None
