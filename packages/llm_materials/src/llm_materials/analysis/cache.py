"""Content-bound reuse of the existing analysis record and its two figure artifacts."""

from __future__ import annotations

import hashlib
import json
import platform
import shutil
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import NamedTemporaryFile

from ..workflow.approval import content_hash
from .diffusion_plots import (
    diffusion_arrhenius_svg_text,
    diffusion_csv_text,
    diffusion_plot_data_text,
    diffusion_plot_svg_text,
)
from .io import sha256_file
from .models import AnalysisRecord, AnalysisRequest
from .plots import build_elastic_figure, render_elastic_svg

OUTPUT_FILES = (
    "analysis-record.json",
    "elastic-figure-data.json",
    "elastic-stress-strain.svg",
)
DIFFUSION_OUTPUT_FILES = (
    "analysis-record.json",
    "diffusion-msd-data.json",
    "diffusion-msd.svg",
    "diffusion-results.csv",
    "diffusion-arrhenius.svg",
)


def analyzer_identity() -> dict[str, object]:
    """Bind the running implementation, including local geometry and record helpers."""
    package = Path(__file__).resolve().parent.parent
    paths = sorted((package / "analysis").glob("*.py"))
    paths.extend(
        package / name
        for name in (
            "recipes/elastic.py",
            "recipes/base.py",
            "recipes/transport.py",
            "recipes/transport_render.py",
            "recipes/diffusion.py",
            "workflow/transport_steps.py",
            "contracts/common.py",
            "workflow/approval.py",
        )
    )
    dependencies: dict[str, str] = {}
    for name in (
        "numpy",
        "scipy",
        "pymatgen",
        "pymatgen-core",
        "spglib",
        "pydantic",
        "monty",
        "pandas",
        "MDAnalysis",
        "tidynamics",
        "ovito",
        "matplotlib",
    ):
        try:
            dependencies[name] = version(name)
        except PackageNotFoundError:
            dependencies[name] = "not-installed"
    return {
        "source_hashes": {
            path.relative_to(package).as_posix(): sha256_file(path) for path in paths
        },
        "dependencies": dependencies,
        "python": platform.python_version(),
    }


def cache_identity(request: AnalysisRequest, artifact_map: dict[str, object]) -> dict[str, str]:
    return {
        "request_hash": content_hash(request),
        "artifact_map_hash": content_hash(artifact_map),
        "implementation_hash": content_hash(analyzer_identity()),
    }


def output_texts(record: AnalysisRecord) -> dict[str, str]:
    if record.parameters.get("property_kind") == "local_stress_distortion":
        from .local_structure_outputs import local_structure_output_texts

        return local_structure_output_texts(record)
    if record.parameters.get("property_kind") in {"thermal_conductivity", "shear_viscosity"}:
        from .transport_plots import transport_output_texts

        return transport_output_texts(record)
    if record.parameters.get("property_kind") == "diffusion":
        return {
            DIFFUSION_OUTPUT_FILES[0]: record.model_dump_json(indent=2),
            DIFFUSION_OUTPUT_FILES[1]: diffusion_plot_data_text(record),
            DIFFUSION_OUTPUT_FILES[2]: diffusion_plot_svg_text(record),
            DIFFUSION_OUTPUT_FILES[3]: diffusion_csv_text(record),
            DIFFUSION_OUTPUT_FILES[4]: diffusion_arrhenius_svg_text(record),
        }
    figure = build_elastic_figure(record)
    return dict(
        zip(
            OUTPUT_FILES,
            (
                record.model_dump_json(indent=2),
                figure.model_dump_json(indent=2),
                render_elastic_svg(figure),
            ),
            strict=True,
        )
    )


def cached_record(output_dir: Path, identity: dict[str, str]) -> AnalysisRecord | None:
    try:
        record = AnalysisRecord.model_validate_json(
            (output_dir / OUTPUT_FILES[0]).read_text(encoding="utf-8")
        )
        if record.statistics.get("analysis_cache_identity") != identity:
            return None
        if record.parameters.get("property_kind") == "local_stress_distortion":
            for frame in record.statistics["frames"]:
                for path_key, hash_key in (("path", "sha256"),
                                           ("metadata_path", "metadata_sha256")):
                    path = (output_dir / frame[path_key]).resolve()
                    if (
                        not path.is_relative_to(output_dir.resolve())
                        or sha256_file(path) != frame[hash_key]
                    ):
                        return None
        # Derive all expected artifacts from the content-hashed record, so a missing
        # or modified plot cannot silently validate a partly written output bundle.
        for name, text in output_texts(record).items():
            expected = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if sha256_file(output_dir / name) != expected:
                return None
        return record
    except (OSError, ValueError, TypeError, KeyError):
        return None


def write_outputs(output_dir: Path, record: AnalysisRecord) -> None:
    """Keep old bundles before replacing outputs; incomplete writes are never reusable."""
    from .local_structure_outputs import LOCAL_STRUCTURE_OUTPUT_FILES
    from .transport_plots import TRANSPORT_OUTPUT_FILES

    existing = {
        name: sha256_file(output_dir / name)
        for name in (*OUTPUT_FILES, *DIFFUSION_OUTPUT_FILES, *TRANSPORT_OUTPUT_FILES,
                     *LOCAL_STRUCTURE_OUTPUT_FILES)
        if (output_dir / name).is_file()
    }
    if existing:
        archive = output_dir / "history" / content_hash(existing)
        archive.mkdir(parents=True, exist_ok=True)
        for name, digest in existing.items():
            destination = archive / name
            if destination.exists():
                if sha256_file(destination) != digest:
                    raise ValueError("analysis history content mismatch; refusing overwrite")
            else:
                shutil.copy2(output_dir / name, destination)
        (archive / "output-hashes.json").write_text(
            json.dumps(existing, sort_keys=True, indent=2), encoding="utf-8"
        )
    for name, text in output_texts(record).items():
        temporary: Path | None = None
        try:
            with NamedTemporaryFile(mode="wb", dir=output_dir, delete=False) as handle:
                temporary = Path(handle.name)
                handle.write(text.encode("utf-8"))
            temporary.replace(output_dir / name)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
