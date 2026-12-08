"""Read-only validation for externally maintained components."""

from __future__ import annotations

import ast
import hashlib
import importlib.metadata
import importlib.util
import json
import re
import subprocess
import tomllib
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import TYPE_CHECKING, Literal
from urllib.parse import unquote, urlparse
from urllib.request import url2pathname

from ..contracts.common import NonEmptyStr, StrictContract
from .models import ComponentMode, LocalConfig

if TYPE_CHECKING:
    from ..matgen.models import ArtifactRef

class ComponentBindingError(RuntimeError):
    """Raised when an explicitly configured external component cannot be used."""


class ExternalComponentIdentity(StrictContract):
    name: NonEmptyStr
    version: NonEmptyStr
    source_revision: NonEmptyStr | None = None
    content_digest: NonEmptyStr | None = None
    capability_status: Literal["available"] = "available"


class ExternalComponentBinding(StrictContract):
    name: NonEmptyStr
    root: Path
    version: NonEmptyStr
    source_revision: NonEmptyStr | None = None
    content_digest: NonEmptyStr | None = None
    capability_status: Literal["available"] = "available"
    capabilities: tuple[NonEmptyStr, ...]

    def public_identity(self) -> ExternalComponentIdentity:
        return ExternalComponentIdentity(
            name=self.name,
            version=self.version,
            source_revision=self.source_revision,
            content_digest=self.content_digest,
            capability_status=self.capability_status,
        )


class TaskCapabilityFinding(StrictContract):
    capability: NonEmptyStr
    implemented: bool
    bound: bool
    validation_level: Literal["none", "api", "instance"]
    status: Literal[
        "ready", "needs_configuration", "needs_validation", "unavailable"
    ]
    reason: NonEmptyStr
    evidence_refs: tuple[NonEmptyStr, ...]
    component_digest: NonEmptyStr


def assess_llm_matgen_lammps_export(
    binding: ExternalComponentBinding,
    *,
    required_features: tuple[str, ...],
    validated_export: ArtifactRef | None = None,
) -> tuple[TaskCapabilityFinding, ...]:
    """Assess only the requested external export API, not task-instance success."""
    supported = {"triclinic_cell", "explicit_full_type_map"}
    unknown = set(required_features) - supported
    if unknown:
        raise ValueError(f"unknown LLM-MatGen export features: {sorted(unknown)}")
    exporter = binding.root / "llm_matgen" / "io" / "exporters.py"
    try:
        source = exporter.read_bytes()
        tree = ast.parse(source, filename="exporters.py")
    except (OSError, SyntaxError, UnicodeError):
        source = b""
        tree = None
    digest = llm_matgen_exporter_digest(binding)
    options_fields: set[str] = set()
    writer_source = ""
    if tree is not None:
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name == "ExportOptions":
                options_fields = {
                    target.target.id
                    for target in node.body
                    if isinstance(target, ast.AnnAssign)
                    and isinstance(target.target, ast.Name)
                }
            if isinstance(node, ast.ClassDef) and node.name == "StructureExporter":
                writer_source = ast.unparse(node)
    api_support = {
        "triclinic_cell": (
            "LammpsData.from_structure" in writer_source
            and "box.tilt" in writer_source
        ),
        "explicit_full_type_map": (
            "lammps_type_map" in options_fields
            and "requested_type_map" in writer_source
        ),
    }
    verified = (
        _string_set(validated_export.metadata.get("validated_capabilities"))
        if validated_export is not None
        and validated_export.metadata.get("capability_component_digest") == digest
        and validated_export.metadata.get("round_trip_reader")
        == "pymatgen.io.lammps.data.LammpsData"
        and _string_set(validated_export.metadata.get("round_trip_checks"))
        >= {"lattice_metric", "periodic_coordinates", "atom_types", "full_mass_table"}
        else set()
    )
    return tuple(
        TaskCapabilityFinding(
            capability=feature,
            implemented=True,
            bound=api_support[feature],
            validation_level=(
                "instance" if feature in verified and api_support[feature]
                else "api" if api_support[feature]
                else "none"
            ),
            status=(
                "ready" if feature in verified and api_support[feature]
                else "needs_validation" if api_support[feature]
                else "unavailable"
            ),
            reason=(
                "current task export passed an instance round-trip"
                if feature in verified and api_support[feature]
                else "external API is present; an instance round-trip is still required"
                if api_support[feature]
                else "the currently bound external exporter lacks the required API"
            ),
            evidence_refs=(
                (f"llm-matgen:exporters:{digest}", f"llm-matgen:artifact:{validated_export.sha256}")
                if feature in verified and api_support[feature] and validated_export is not None
                else (f"llm-matgen:exporters:{digest}",)
            ),
            component_digest=digest,
        )
        for feature in required_features
    )


def _string_set(value: object) -> set[str]:
    if isinstance(value, (list, tuple)) and all(isinstance(item, str) for item in value):
        return {str(item) for item in value}
    return set()


def llm_matgen_exporter_digest(binding: ExternalComponentBinding) -> str:
    """Identity of the actual export/read/validation chain (legacy public name)."""
    digest = hashlib.sha256(b"lammps-io-chain-v2\0" + binding.version.encode("utf-8"))
    files = {
        "exporter": binding.root / "llm_matgen" / "io" / "exporters.py",
        "component_reader": binding.root / "llm_matgen" / "io" / "readers.py",
        "adapter": Path(__file__).parents[1] / "matgen" / "adapter.py",
        "mapped_reader": Path(__file__).parents[1] / "matgen" / "lammps_io.py",
    }
    for name, path in files.items():
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(path.read_bytes() if path.is_file() else b"missing")
    for dependency in ("pymatgen", "pymatgen-core", "numpy", "pandas"):
        try:
            installed = version(dependency)
        except PackageNotFoundError:
            installed = "unavailable"
        digest.update(f"{dependency}={installed}\0".encode())
    return digest.hexdigest()


def validate_llm_matgen_binding(
    config: LocalConfig,
    *,
    project_root: Path | None = None,
) -> ExternalComponentBinding:
    component = config.components.llm_matgen
    if component.mode is ComponentMode.INTEGRATED:
        spec = importlib.util.find_spec("llm_matgen")
        if spec is None or spec.origin is None:
            raise ComponentBindingError("LLM_MATGEN_UNAVAILABLE")
        entry = Path(spec.origin).resolve()
        if entry.name != "__init__.py" or entry.parent.name != "llm_matgen":
            raise ComponentBindingError("LLM_MATGEN_SOURCE_MISMATCH")
        root = entry.parent.parent
        try:
            distribution = importlib.metadata.distribution("llm-matgen")
        except importlib.metadata.PackageNotFoundError as exc:
            raise ComponentBindingError("LLM_MATGEN_UNAVAILABLE") from exc
        version = distribution.version
        if not _supported_version(version):
            raise ComponentBindingError("LLM_MATGEN_INCOMPATIBLE")
        if not _matches_distribution(entry, distribution):
            raise ComponentBindingError("LLM_MATGEN_SOURCE_MISMATCH")
        if project_root is not None:
            workspace = (project_root / "packages" / "llm_matgen").resolve(strict=False)
            if workspace.is_dir() and root != workspace and _editable_distribution(distribution):
                raise ComponentBindingError("LLM_MATGEN_SOURCE_MISMATCH")
        source = _integrated_source_record(root)
        if source.get("upstream_version") != version:
            raise ComponentBindingError("LLM_MATGEN_SOURCE_MISMATCH")
        return ExternalComponentBinding(
            name="llm-matgen",
            root=root,
            version=version,
            source_revision=source.get("upstream_revision") or _git_revision(root),
            content_digest=_component_content_digest(root),
            capabilities=("structure_generation", "structure_validation"),
        )

    if component.root is None:
        raise ComponentBindingError("LLM_MATGEN_UNAVAILABLE")
    root = component.root.resolve(strict=False)
    if project_root is not None:
        integrated_root = (project_root / "packages" / "llm_matgen").resolve(strict=False)
        if root == integrated_root:
            raise ComponentBindingError("LLM_MATGEN_VENDORED_FORBIDDEN")
    if not root.is_dir():
        raise ComponentBindingError("LLM_MATGEN_UNAVAILABLE")
    manifest = root / "pyproject.toml"
    entry = root / "llm_matgen" / "__init__.py"
    if not manifest.is_file() or not entry.is_file():
        raise ComponentBindingError("LLM_MATGEN_UNAVAILABLE")
    try:
        payload = tomllib.loads(manifest.read_text(encoding="utf-8"))
        project = payload["project"]
        name = str(project["name"])
        version = str(project["version"])
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError, KeyError, TypeError) as exc:
        raise ComponentBindingError("LLM_MATGEN_UNAVAILABLE") from exc
    if name != "llm-matgen" or not _supported_version(version):
        raise ComponentBindingError("LLM_MATGEN_INCOMPATIBLE")
    return ExternalComponentBinding(
        name=name,
        root=root,
        version=version,
        source_revision=_git_revision(root),
        content_digest=_component_content_digest(root),
        capabilities=("structure_generation", "structure_validation"),
    )


def _editable_distribution(distribution: importlib.metadata.Distribution) -> bool:
    text = distribution.read_text("direct_url.json")
    if text is None:
        return False
    try:
        direct_url = json.loads(text)
    except json.JSONDecodeError:
        return False
    return direct_url.get("dir_info", {}).get("editable") is True


def _matches_distribution(entry: Path, distribution: importlib.metadata.Distribution) -> bool:
    """Require the imported package to belong to this distribution, including editable installs."""
    installed = distribution.files or ()
    for item in installed:
        if item.as_posix() == "llm_matgen/__init__.py":
            return Path(str(distribution.locate_file(item))).resolve(strict=False) == entry
    direct_url_text = distribution.read_text("direct_url.json")
    if direct_url_text is None:
        return False
    try:
        direct_url = json.loads(direct_url_text)
        parsed = urlparse(direct_url["url"])
        if parsed.scheme != "file" or not _editable_distribution(distribution):
            return False
        source = Path(url2pathname(unquote(parsed.path))).resolve(strict=False)
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        return False
    return entry == source / "llm_matgen" / "__init__.py"


def _integrated_source_record(root: Path) -> dict[str, str]:
    record = root / "llm_matgen" / "_integration_source.json"
    if not record.is_file():
        raise ComponentBindingError("LLM_MATGEN_SOURCE_MISMATCH")
    try:
        payload = json.loads(record.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ComponentBindingError("LLM_MATGEN_SOURCE_MISMATCH") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("upstream_revision"), str):
        raise ComponentBindingError("LLM_MATGEN_SOURCE_MISMATCH")
    return payload


def _supported_version(value: str) -> bool:
    match = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)(?:[-+].*)?", value)
    if match is None:
        return False
    version = tuple(int(part) for part in match.groups())
    return (0, 2, 0) <= version < (1, 0, 0)


def _component_content_digest(root: Path) -> str:
    package = root / "llm_matgen"
    digest = hashlib.sha256(b"llm-matgen-package-v1\0")
    if not package.is_dir():
        raise ComponentBindingError("LLM_MATGEN_UNAVAILABLE")
    files = sorted(
        path
        for path in package.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc"
    )
    for path in files:
        try:
            relative = path.relative_to(package).as_posix()
            digest.update(relative.encode("utf-8") + b"\0")
            digest.update(path.read_bytes())
        except OSError as exc:
            raise ComponentBindingError("LLM_MATGEN_UNAVAILABLE") from exc
    return digest.hexdigest()


def _git_revision(root: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            check=False,
            capture_output=True,
            text=True,
            timeout=3,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    revision = result.stdout.strip()
    valid = result.returncode == 0 and re.fullmatch(r"[0-9a-fA-F]{40}", revision)
    return revision if valid else None
