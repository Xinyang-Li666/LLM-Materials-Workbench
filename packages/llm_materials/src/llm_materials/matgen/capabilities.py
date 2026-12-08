"""Runtime capability discovery from the bound component registry."""

import json
from collections.abc import Callable
from importlib import import_module, metadata
from importlib.util import find_spec
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from .models import FeatureStatus, GeneratorKind, MatGenCapabilities, StructureFormat

if TYPE_CHECKING:
    from ..config.components import ExternalComponentBinding

FEATURE_REQUIREMENTS: dict[str, tuple[tuple[str, ...], str]] = {
    "core": (
        ("pymatgen", "mp_api", "numpy", "scipy", "ase", "pydantic", "platformdirs"),
        "pip install -e packages/llm_matgen",
    ),
    "sqs": (("sqsgenerator",), "pip install -e 'packages/llm_matgen[sqs]'"),
    "rdf-fps": (("numpy", "sklearn"), "pip install -e 'packages/llm_matgen[fps]'"),
    "soap-fps": (
        ("numpy", "sklearn", "dscribe"),
        "pip install -e 'packages/llm_matgen[soap]'",
    ),
    "mcp": (("mcp",), "pip install -e 'packages/llm_matgen[mcp]'"),
}


def _default_probe(module: str) -> bool:
    try:
        return find_spec(module) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


def detect_capabilities(
    *, probe: Callable[[str], bool] = _default_probe
) -> MatGenCapabilities:
    features: dict[str, FeatureStatus] = {}
    unavailable: list[str] = []
    for name, (requirements, install_hint) in FEATURE_REQUIREMENTS.items():
        missing = [module for module in requirements if not probe(module)]
        available = not missing
        reason = "" if available else f"missing optional dependencies: {', '.join(missing)}"
        features[name] = FeatureStatus(
            available=available,
            reason=reason,
            install_hint=install_hint,
        )
        if not available:
            unavailable.append(name)

    try:
        package = import_module("llm_matgen")
        record = Path(package.__file__ or "").parent / "_integration_source.json"
        source = json.loads(record.read_text(encoding="utf-8")) if record.is_file() else {}
    except (ImportError, OSError, UnicodeError, json.JSONDecodeError):
        source = {}
    try:
        actual_version = metadata.version("llm-matgen")
    except metadata.PackageNotFoundError:
        actual_version = str(source.get("upstream_version", "uninstalled"))
    try:
        registry = _registry()
    except ImportError:
        registry = {}
    supported = {kind for kind in GeneratorKind if kind.value.replace("_", "-") in registry}
    formats = set(StructureFormat)
    return MatGenCapabilities(
        version=actual_version,
        commit=str(source.get("upstream_revision", "unknown")),
        generators=sorted(supported, key=lambda kind: kind.value),
        input_formats=formats,
        output_formats=formats,
        optional_features=features,
        unavailable_reasons=unavailable,
    )


def _registry() -> dict[str, Any]:
    service = import_module("llm_matgen.services.generation")
    return cast(dict[str, Any], service.default_generator_registry())


def describe_capabilities(
    binding: "ExternalComponentBinding", *, generator: str | None = None
) -> dict[str, Any]:
    """Return a compact bound catalog, or one generator's input and parameter schema."""
    package = import_module("llm_matgen")
    actual = Path(package.__file__ or "").resolve()
    expected = (binding.root / "llm_matgen" / "__init__.py").resolve()
    if actual != expected:
        raise RuntimeError("LLM_MATGEN_SOURCE_MISMATCH")
    registry = _registry()
    supported = {kind.value.replace("_", "-") for kind in GeneratorKind}
    identity = binding.public_identity().model_dump(mode="json")
    if generator is not None:
        selected = generator.replace("_", "-")
        if selected not in registry:
            raise ValueError(f"unknown LLM-MatGen generator: {generator}")
        entry = registry[selected]
        return {
            "component_identity": identity,
            "generator": selected,
            "orchestration_supported": selected in supported,
            "inputs": [
                {"role": item.role, "kind": item.kind, "cardinality": item.cardinality}
                for item in entry.inputs
            ],
            "parameters_schema": entry.params_model.model_json_schema(),
        }
    return {
        "component_identity": identity,
        "generators": [
            {
                "name": name,
                "orchestration_supported": name in supported,
                "inputs": [
                    {"role": item.role, "kind": item.kind, "cardinality": item.cardinality}
                    for item in entry.inputs
                ],
            }
            for name, entry in sorted(registry.items())
        ],
        "operations": [
            {"name": "import", "orchestration_supported": True},
            {"name": "collect_mp", "orchestration_supported": True},
            {"name": "generate", "orchestration_supported": True},
            {"name": "check", "orchestration_supported": True},
            {"name": "export", "orchestration_supported": True},
        ],
        "optional_features": {
            key: feature.model_dump(mode="json")
            for key, feature in detect_capabilities().optional_features.items()
        },
    }
