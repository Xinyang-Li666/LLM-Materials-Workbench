"""Trajectory conversion, review, sampling, and scientific-semantics guards."""

import hashlib
import json
from collections.abc import Collection
from importlib import import_module
from pathlib import Path
from uuid import uuid4

from .lineage import logical_ref
from .models import (
    ArtifactManifest,
    MatGenCapabilities,
    SamplingMethod,
    TrajectoryInputFormat,
    TrajectoryReviewRequest,
)


class MissingSamplingCapabilityError(RuntimeError):
    """Raised when the exact requested descriptor backend is unavailable."""


def sampling_feature_name(
    method: SamplingMethod,
    *,
    available_features: Collection[str] | None = None,
) -> str | None:
    feature = {
        SamplingMethod.RDF_FPS: "rdf-fps",
        SamplingMethod.SOAP_FPS: "soap-fps",
    }.get(method)
    if feature is not None and available_features is not None and feature not in available_features:
        raise MissingSamplingCapabilityError(
            f"requested sampling capability {feature!r} is unavailable; no fallback is permitted"
        )
    return feature


def require_complete_timeseries(manifest: ArtifactManifest) -> ArtifactManifest:
    """Reject sampled or filtered trajectories as formal time-series inputs."""
    if not manifest.is_complete_timeseries:
        raise ValueError(
            "formal property analysis requires a complete time series; "
            "sampled or anomaly-filtered frames are review/training data only"
        )
    return manifest


def review_trajectory(
    workspace_root: Path,
    request: TrajectoryReviewRequest,
    capabilities: MatGenCapabilities,
) -> ArtifactManifest:
    """Run the pinned upstream trajectory tools without modifying their input."""
    root = workspace_root.resolve()
    source = _resolve_input(
        root,
        request.input_ref,
        directory=request.input_format is TrajectoryInputFormat.DEEPMD,
    )
    reference = (
        _resolve_input(root, request.reference_ref, directory=False)
        if request.reference_ref is not None
        else None
    )
    output_root = _resolve_output(root, request.output_root)
    run_dir = output_root / f"review-{request.request_id}-{uuid4().hex[:12]}"
    run_dir.mkdir(parents=True, exist_ok=False)
    input_hash = _path_hash(source)

    upstream_manifest: Path | None = None
    filter_input = source
    filter_format = request.input_format.value
    if request.input_format is TrajectoryInputFormat.DEEPMD:
        filter_input, upstream_manifest = _convert_deepmd(source, run_dir)
        filter_format = TrajectoryInputFormat.EXTXYZ.value

    filtering_config = import_module("llm_matgen.trajectories.filtering.config")
    filtering_service = import_module("llm_matgen.trajectories.filtering.service")
    config = filtering_config.FilterConfig(
        checks=tuple(sorted(item.value for item in request.checks)),
        sample_count=request.sample_count,
        sample_method=(
            request.sampling_method.value
            if request.sampling_method in {SamplingMethod.UNIFORM, SamplingMethod.RANDOM}
            else SamplingMethod.UNIFORM.value
        ),
        seed=request.seed,
    )
    filtered = filtering_service.TrajectoryFilterService().filter(
        filter_input,
        run_dir / "filter",
        config,
        reference_path=reference,
        input_format=filter_format,
        lammps_type_map=dict(request.element_map),
        output_format="extxyz",
    )
    reviews = [
        json.loads(line)
        for line in filtered.review_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    clean_original_indices = [
        int(item["source_index"]) for item in reviews if not bool(item["anomalous"])
    ]
    sampled_path, selected_indices = _sample_clean_frames(
        filtered.clean_path,
        clean_original_indices,
        request,
        run_dir,
        capabilities,
    )
    preserved = _path_hash(source) == input_hash
    complete = (
        request.sampling_method is SamplingMethod.ALL
        and filtered.anomalous == 0
        and selected_indices == list(range(filtered.total))
    )
    warnings = [f"check not evaluated: {name}" for name in filtered.not_evaluated]
    payload = {
        "request_id": request.request_id,
        "input_ref": request.input_ref,
        "input_hash": input_hash,
        "input_preserved": preserved,
        "sampling_method": request.sampling_method.value,
        "original_frame_indices": selected_indices,
        "total_frames": filtered.total,
        "clean_frames": filtered.clean,
        "anomalous_frames": filtered.anomalous,
        "is_complete_timeseries": complete,
        "clean_ref": logical_ref(root, filtered.clean_path),
        "anomalous_ref": logical_ref(root, filtered.anomalous_path),
        "review_ref": logical_ref(root, filtered.review_path),
        "sampled_ref": logical_ref(root, sampled_path),
        "upstream_manifest_ref": (
            logical_ref(root, upstream_manifest) if upstream_manifest is not None else None
        ),
        "warnings": warnings,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    manifest_id = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    manifest = ArtifactManifest(manifest_id=manifest_id, **payload)
    (run_dir / "manifest.json").write_text(
        json.dumps(manifest.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest


def _resolve_input(root: Path, reference: str, *, directory: bool) -> Path:
    path = (root / reference.split("#", maxsplit=1)[0]).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"trajectory reference escapes workspace: {reference}")
    valid = path.is_dir() if directory else path.is_file()
    if not valid:
        kind = "directory" if directory else "file"
        raise FileNotFoundError(f"trajectory input {kind} does not exist: {reference}")
    return path


def _resolve_output(root: Path, reference: str) -> Path:
    path = (root / reference).resolve()
    if not path.is_relative_to(root):
        raise ValueError("trajectory output root escapes workspace")
    path.mkdir(parents=True, exist_ok=True)
    return path


def _path_hash(path: Path) -> str:
    digest = hashlib.sha256()
    if path.is_file():
        return hashlib.sha256(path.read_bytes()).hexdigest()
    for child in sorted(item for item in path.rglob("*") if item.is_file()):
        digest.update(child.relative_to(path).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(hashlib.sha256(child.read_bytes()).digest())
    return digest.hexdigest()


def _convert_deepmd(source: Path, run_dir: Path) -> tuple[Path, Path]:
    trajectory_service = import_module("llm_matgen.trajectories.service")
    deepmd = import_module("llm_matgen.trajectories.deepmd")
    upstream_manifest = trajectory_service.TrajectoryService().convert_deepmd(
        source, run_dir / "deepmd-conversion"
    )
    frames = list(deepmd.DeepMDFrameReader(source).iter_frames())
    adaptor = import_module("pymatgen.io.ase").AseAtomsAdaptor()
    atoms = []
    for frame in frames:
        item = adaptor.get_atoms(frame.structure)
        item.info["source_index"] = frame.source_index
        atoms.append(item)
    converted = run_dir / "deepmd-converted.extxyz"
    import_module("ase.io").write(converted, atoms, format="extxyz")
    return converted, Path(upstream_manifest)


def _sample_clean_frames(
    clean_path: Path,
    original_indices: list[int],
    request: TrajectoryReviewRequest,
    run_dir: Path,
    capabilities: MatGenCapabilities,
) -> tuple[Path, list[int]]:
    if not original_indices:
        raise ValueError("trajectory review produced no clean frames to sample")
    method = request.sampling_method
    if method is SamplingMethod.ALL:
        return clean_path, original_indices
    if request.sample_count > len(original_indices):
        raise ValueError(
            f"sample count {request.sample_count} exceeds clean frames {len(original_indices)}"
        )
    if method in {SamplingMethod.UNIFORM, SamplingMethod.RANDOM}:
        sampling = import_module("llm_matgen.trajectories.sampling")
        local_indices = (
            sampling.uniform_indices(len(original_indices), request.sample_count)
            if method is SamplingMethod.UNIFORM
            else sampling.random_indices(len(original_indices), request.sample_count, request.seed)
        )
        atoms = list(import_module("ase.io").iread(clean_path, index=":"))
        selected_atoms = []
        for local_index in local_indices:
            item = atoms[local_index]
            item.info["source_index"] = original_indices[local_index]
            selected_atoms.append(item)
        sampled_path = run_dir / "sampled.extxyz"
        import_module("ase.io").write(sampled_path, selected_atoms, format="extxyz")
        return sampled_path, [original_indices[index] for index in local_indices]
    return _sample_representative(
        clean_path, original_indices, request, run_dir, capabilities
    )


def _sample_representative(
    clean_path: Path,
    original_indices: list[int],
    request: TrajectoryReviewRequest,
    run_dir: Path,
    capabilities: MatGenCapabilities,
) -> tuple[Path, list[int]]:
    feature = sampling_feature_name(request.sampling_method)
    assert feature is not None
    available = {
        name for name, status in capabilities.optional_features.items() if status.available
    }
    sampling_feature_name(request.sampling_method, available_features=available)
    readers = import_module("llm_matgen.trajectories.filtering.readers")
    filter_models = import_module("llm_matgen.trajectories.filtering.models")
    frames = []
    for local_index, frame in enumerate(
        readers.FilterTrajectoryReader(clean_path, "extxyz").iter_frames()
    ):
        frames.append(
            filter_models.FilterFrame(
                atomic_numbers=frame.atomic_numbers,
                positions=frame.positions,
                cell=frame.cell,
                pbc=frame.pbc,
                forces=frame.forces,
                source_index=original_indices[local_index],
                timestep=frame.timestep,
                metadata=frame.metadata,
            )
        )
    representative = import_module("llm_matgen.trajectories.representative")
    source = representative.SourceSpec(
        name="clean", path=clean_path, input_format="extxyz", cleaned=True
    )
    upstream_request = representative.RepresentativeSamplingRequest(
        sources=(source,),
        method=request.sampling_method.value,
        count=request.sample_count,
        allocation="global",
        output_root=run_dir / feature,
    )
    species = sorted({int(number) for frame in frames for number in frame.atomic_numbers})
    if request.sampling_method is SamplingMethod.RDF_FPS:
        rdf = import_module("llm_matgen.trajectories.representative.rdf")
        descriptor = rdf.RDFDescriptor(
            rdf.build_hybrid_channels(species), r_min=0.8, r_max=6.0, bin_width=0.1
        )
    else:
        soap = import_module("llm_matgen.trajectories.representative.soap")
        descriptor = soap.SOAPDescriptorBackend(species)
    result = representative.sample_representative(
        upstream_request, descriptor, {"clean": frames}
    )
    records = [
        json.loads(line)
        for line in result.selection_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    selected = sorted(int(record["source_index"]) for record in records)
    return result.selected_path, selected
