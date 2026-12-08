"""Spatial distributions and variation of frame statistics are distinct quantities."""

from typing import Any

import numpy as np
from numpy.typing import NDArray


def summarize_local_structure(
    results: list[dict[str, Any]], quantiles: tuple[float, ...]
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    distributions: dict[tuple[str, str], list[NDArray[Any]]] = {}
    issues: list[str] = []
    for result in results:
        issues.extend(f"frame {result['index']}: {issue}" for issue in result["issues"])
        elements = np.asarray(result["elements"])
        for metric, values in result["metrics"].items():
            if values.ndim != 1:
                continue
            for element in ["All", *sorted(set(elements))]:
                selected = values if element == "All" else values[elements == element]
                finite = selected[np.isfinite(selected)]
                rows.append(
                    dict(
                        frame=result["index"],
                        step=result["step"],
                        time_ps=result["time_ps"],
                        metric=metric,
                        element=str(element),
                        count_valid=len(finite),
                        count_invalid=len(selected) - len(finite),
                        mean=float(finite.mean()) if len(finite) else None,
                        std=float(finite.std()) if len(finite) else None,
                        median=float(np.median(finite)) if len(finite) else None,
                        quantiles={
                            str(q): float(np.quantile(finite, q)) if len(finite) else None
                            for q in quantiles
                        },
                    )
                )
                if len(finite):
                    distributions.setdefault((metric, str(element)), []).append(finite)
    temporal = []
    for metric, element in sorted(distributions):
        selected = [
            r
            for r in rows
            if r["metric"] == metric and r["element"] == element and r["mean"] is not None
        ]
        means = np.array([r["mean"] for r in selected])
        temporal.append(
            dict(
                metric=metric,
                element=element,
                frame_count=len(means),
                frame_indices=[r["frame"] for r in selected],
                times_ps=[r["time_ps"] for r in selected],
                mean_of_frame_means=float(means.mean()),
                std_of_frame_means=float(means.std()),
                weighting="equal_selected_frames",
                uncertainty_definition="none; temporal spread is not a confidence interval",
            )
        )
    histograms = []
    shared_edges = {
        metric: np.histogram_bin_edges(np.concatenate(arrays), bins=25)
        for (metric, element), arrays in distributions.items()
        if element == "All"
    }
    for (metric, element), arrays in sorted(distributions.items()):
        if "legacy_al" in metric:
            continue  # Keep compatibility numbers, but do not advertise two equivalent measures.
        values = np.concatenate(arrays)
        weights = np.concatenate([np.full(len(a), 1 / (len(arrays) * len(a))) for a in arrays])
        counts, edges = np.histogram(values, bins=shared_edges[metric], weights=weights)
        histograms.append(
            dict(
                metric=metric,
                element=element,
                edges=edges.tolist(),
                probability=counts.tolist(),
                weighting="equal_frame_then_equal_atom",
            )
        )
    return {"spatial": rows, "temporal": temporal, "histograms": histograms, "issues": issues}
