"""Mature importers handle geometry; this module preserves explicit IDs and frame choices."""

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .local_structure_models import FrameSelection


def require_ovito() -> None:
    try:
        import ovito  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "Install llm-materials[local-structure] in the analysis environment"
        ) from exc


def source_pipeline(path: Path) -> Any:
    require_ovito()
    from ovito.io import import_file

    return import_file(str(path))


def inspect_local_structure_source(path: Path) -> dict[str, object]:
    pipeline = source_pipeline(path)
    return {
        "path": str(path),
        "frame_count": pipeline.source.num_frames,
        "size_bytes": path.stat().st_size,
    }


@dataclass
class LocalFrame:
    data: Any
    index: int
    ids: NDArray[Any]
    elements: NDArray[Any]
    step: int | None
    time_ps: float | None


def frame_from_data(
    data: Any, index: int, type_map: dict[int, str], timestep_ps: float | None = None
) -> LocalFrame:
    if data.particles is None or data.cell is None or len(data.particles.positions) == 0:
        raise ValueError("nonempty particles and simulation cell are required")
    if "Particle Identifier" not in data.particles:
        raise ValueError("unique Particle Identifier is required; row order is not a mapping")
    ids = np.asarray(data.particles["Particle Identifier"], dtype=np.int64)
    if len(set(ids)) != len(ids):
        raise ValueError("particle identifiers must be unique")
    types = np.asarray(data.particles["Particle Type"], dtype=int)
    if not set(types) <= set(type_map):
        raise ValueError("explicit type_map does not cover actual particle types")
    geometry = np.asarray(data.cell)
    if not np.isfinite(geometry).all() or abs(np.linalg.det(geometry[:, :3])) < 1e-12:
        raise ValueError("cell must be finite and nonsingular")
    if not np.isfinite(np.asarray(data.particles.positions)).all():
        raise ValueError("positions must be finite")
    raw_step = data.attributes.get("Timestep")
    step = int(raw_step) if raw_step is not None else None
    time = data.attributes.get("Time")
    # OVITO's Time attribute has no universal unit; only use explicitly declared timestep.
    time_ps = step * timestep_ps if step is not None and timestep_ps is not None else None
    if time is not None:
        data.attributes["SourceTimeUnconverted"] = time
    return LocalFrame(data, index, ids, np.array([type_map[t] for t in types]), step, time_ps)


def load_selected_local_frames(
    path: Path,
    selection: FrameSelection,
    type_map: dict[int, str],
    timestep_ps: float | None = None,
) -> Iterator[LocalFrame]:
    pipeline = source_pipeline(path)
    if any(i >= pipeline.source.num_frames for i in selection.indices):
        raise ValueError("selected frame exceeds source frame count")
    for index in selection.indices:
        yield frame_from_data(pipeline.compute(index), index, type_map, timestep_ps)
