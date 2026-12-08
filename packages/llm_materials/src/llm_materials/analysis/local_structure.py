"""OVITO-backed local deformation and explicit per-atom stress conventions."""

from typing import Any

import numpy as np
from numpy.typing import NDArray

from .local_structure_io import LocalFrame, require_ovito
from .local_structure_models import LocalStressSource, LocalStructureAnalysisParameters

COMPONENTS = ("xx", "yy", "zz", "xy", "xz", "yz")


def strain_scalars(tensor: NDArray[Any]) -> dict[str, NDArray[Any]]:
    mean = tensor[:, :3].mean(axis=1)
    dev = tensor.copy()
    dev[:, :3] -= mean[:, None]
    norm2 = (dev[:, :3] ** 2).sum(axis=1) + 2 * (dev[:, 3:] ** 2).sum(axis=1)
    return {
        "mean_normal_strain": mean,
        "equivalent_deviatoric_strain": np.sqrt(2 * norm2 / 3),
        "legacy_al_eps_eq": np.sqrt(1.5 * norm2),
    }


def normalize_local_stress(
    raw: NDArray[Any], volumes: NDArray[Any] | None, source: LocalStressSource
) -> NDArray[Any]:
    raw = np.asarray(raw, dtype=float)
    if raw.ndim != 2 or raw.shape[1] != len(source.order):
        raise ValueError("stress array shape differs from component definition")
    columns = {name: raw[:, i] for i, name in enumerate(source.order)}
    if len(source.order) == 9:
        for first, second in (("xy", "yx"), ("xz", "zx"), ("yz", "zy")):
            if not np.allclose(
                columns[first], columns[second], rtol=1e-7, atol=1e-10, equal_nan=True
            ):
                raise ValueError("nine-component tensor is not symmetric; explicit method needed")
    stress = np.column_stack([columns[name] for name in COMPONENTS])
    if source.kind == "normalized_stress":
        stress *= {"GPa": 1.0, "bar": 1e-4, "Pa": 1e-9}[source.unit]
    else:
        if (
            volumes is None
            or len(volumes) != len(raw)
            or not np.all(np.isfinite(volumes))
            or np.any(volumes <= 0)
        ):
            raise ValueError("positive finite per-atom volume is required")
        factor = 1e-4 if source.unit == "bar*angstrom^3" else 160.2176634
        stress = stress / volumes[:, None] * factor
        if source.kind == "configurational_virial":
            stress *= -1
    if source.sign == "compression_positive":
        stress *= -1
    return stress


def _reference_cutoffs(
    current: LocalFrame,
    reference: LocalFrame,
    parameters: Any,
    id_map: dict[int, int],
    sublattices: dict[int, str],
) -> NDArray[Any]:
    neighbors = parameters.neighbors
    if neighbors.mode == "cutoff":
        result = []
        for atom_id in current.ids:
            ref_id = id_map.get(int(atom_id), int(atom_id))
            label = sublattices.get(ref_id)
            radius = neighbors.by_sublattice.get(label, neighbors.cutoff)
            if radius is None:
                raise ValueError(f"missing cutoff/sublattice for reference site {ref_id}")
            result.append(radius)
        return np.asarray(result)
    from ovito.data import NearestNeighborFinder

    # Derive a spherical cutoff from the complete reference BEFORE removing vacancies.
    # Mature nearest-neighbor queries and AtomicStrainModifier perform all geometry/fitting.
    finder = NearestNeighborFinder(neighbors.count + 1, reference.data)
    indices = {int(atom_id): i for i, atom_id in enumerate(reference.ids)}
    result = []
    for atom_id in current.ids:
        ref_id = id_map.get(int(atom_id), int(atom_id))
        distances = sorted(n.distance for n in finder.find(indices[ref_id]))
        if len(distances) <= neighbors.count:
            raise ValueError("not enough reference neighbors for fixed count")
        left, right = distances[neighbors.count - 1 : neighbors.count + 1]
        if np.isclose(left, right, rtol=1e-8, atol=1e-10):
            raise ValueError("fixed count cuts a degenerate shell; choose a complete shell/cutoff")
        midpoint = (left + right) / 2
        rounded = round(midpoint, 10)
        result.append(rounded if left < rounded < right else midpoint)
    return np.asarray(result)


def _strain(
    current: LocalFrame, reference: LocalFrame, parameters: Any, mapping: dict[str, Any]
) -> tuple[dict[str, NDArray[Any]], list[int]]:
    from ovito.modifiers import AtomicStrainModifier
    from ovito.pipeline import Pipeline, ReferenceConfigurationModifier, StaticSource

    id_map = {int(k): int(v) for k, v in mapping.get("current_to_reference", {}).items()}
    if id_map and set(id_map) != set(map(int, current.ids)):
        raise ValueError("explicit mapping must cover exactly current particle IDs")
    desired = [id_map.get(int(i), int(i)) for i in current.ids]
    if len(set(desired)) != len(desired) or not set(desired) <= set(reference.ids):
        raise ValueError("reference mapping is not one-to-one or current IDs are absent")
    sublattices = {int(k): str(v) for k, v in mapping.get("sublattices", {}).items()}
    cutoffs = _reference_cutoffs(current, reference, parameters, id_map, sublattices)
    ref_data = reference.data.clone()
    keep = np.isin(reference.ids, desired)
    ref_data.particles_.delete_indices(np.flatnonzero(~keep))
    reverse = dict(zip(desired, map(int, current.ids), strict=True))
    ref_data.particles_.create_property(
        "Particle Identifier",
        data=[reverse[int(i)] for i in np.asarray(ref_data.particles["Particle Identifier"])],
    )
    metrics: dict[str, NDArray[Any]] = {}
    for view in parameters.strain_views:
        if view == "internal" and not all(current.data.cell.pbc):
            raise ValueError("internal cell mapping requires fully periodic boundaries")
        tensors = np.full((len(current.ids), 6), np.nan)
        # Distinct per-center radii can reuse one mature modifier per radius group.
        for radius in np.unique(cutoffs):
            modifier: Any = AtomicStrainModifier(cutoff=float(radius), output_strain_tensors=True)
            modifier.reference = StaticSource(data=ref_data)
            modifier.select_invalid_particles = True
            if view == "internal":
                modifier.affine_mapping = ReferenceConfigurationModifier.AffineMapping.ToReference
            pipeline = Pipeline(source=StaticSource(data=current.data))
            pipeline.modifiers.append(modifier)
            data = pipeline.compute()
            tensor = np.asarray(data.particles["Strain Tensor"]).copy()
            invalid = np.asarray(data.particles["Selection"], dtype=bool)
            tensor[invalid] = np.nan
            selected = cutoffs == radius
            tensors[selected] = tensor[selected]
        metrics[f"{view}.strain_tensor"] = tensors
        metrics.update({f"{view}.{key}": value for key, value in strain_scalars(tensors).items()})
    return metrics, sorted(set(map(int, reference.ids)) - set(desired))


def _stress(current: LocalFrame, p: LocalStructureAnalysisParameters) -> dict[str, NDArray[Any]]:
    source = p.stress_source
    if source is None:
        raise ValueError("per-atom stress source is absent; coordinates alone do not supply stress")
    particles = current.data.particles
    raw = np.column_stack([np.asarray(particles[name]) for name in source.columns])
    volumes = None
    if source.kind != "normalized_stress":
        if p.volume_method == "provided":
            if source.volume_column is None:
                raise ValueError("provided volume needs an explicit column")
            volumes = np.asarray(particles[source.volume_column])
        else:
            from ovito.modifiers import VoronoiAnalysisModifier
            from ovito.pipeline import Pipeline, StaticSource

            if not all(current.data.cell.pbc):
                raise ValueError(
                    "Voronoi volume for nonperiodic boundaries needs an explicit method"
                )
            pipeline = Pipeline(source=StaticSource(data=current.data))
            pipeline.modifiers.append(VoronoiAnalysisModifier())
            volumes = np.asarray(pipeline.compute().particles["Atomic Volume"])
    stress = normalize_local_stress(raw, volumes, source)
    diagonal = stress[:, :3]
    differences = np.stack(
        [
            diagonal[:, 0] - diagonal[:, 1],
            diagonal[:, 1] - diagonal[:, 2],
            diagonal[:, 2] - diagonal[:, 0],
        ],
        axis=1,
    )
    return {
        "stress.tensor_GPa": stress,
        "stress.mean_normal_GPa": diagonal.mean(axis=1),
        "stress.von_mises_GPa": np.sqrt(
            0.5 * (differences**2).sum(axis=1) + 3 * (stress[:, 3:] ** 2).sum(axis=1)
        ),
    }


def analyze_local_structure_frame(
    current: LocalFrame,
    reference: LocalFrame | None,
    parameters: LocalStructureAnalysisParameters,
    mapping: dict[str, Any] | None = None,
) -> dict[str, Any]:
    require_ovito()
    metrics: dict[str, NDArray[Any]] = {}
    issues: list[str] = []
    missing: list[int] = []
    if "strain" in parameters.analyses:
        for view in parameters.strain_views:
            try:
                if reference is None:
                    raise ValueError("reference is absent")
                selected = parameters.model_copy(update={"strain_views": (view,)})
                strain, missing = _strain(current, reference, selected, mapping or {})
                metrics.update(strain)
            except (ValueError, RuntimeError, KeyError) as exc:
                issues.append(f"strain/{view}: {exc}")
    if "stress" in parameters.analyses:
        try:
            metrics.update(_stress(current, parameters))
        except (ValueError, RuntimeError, KeyError) as exc:
            issues.append(f"stress: {exc}")
    validity = {
        key: np.isfinite(value).all(axis=1) if value.ndim == 2 else np.isfinite(value)
        for key, value in metrics.items()
    }
    for key, valid in validity.items():
        if not np.all(valid):
            issues.append(f"{key}: {int((~valid).sum())} invalid particles (geometry/data)")
    return {
        "index": current.index,
        "step": current.step,
        "time_ps": current.time_ps,
        "ids": current.ids,
        "elements": current.elements,
        "metrics": metrics,
        "validity": validity,
        "issues": issues,
        "missing_reference_ids": missing,
    }
