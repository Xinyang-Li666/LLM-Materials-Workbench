"""Reproducible plot data and dependency-free SVG rendering."""

from __future__ import annotations

import html
import math
from typing import Annotated, Literal, cast

from pydantic import Field, JsonValue, field_validator, model_validator

from ..contracts.common import NonEmptyStr, Sha256Hex, StrictContract
from .elastic import ElasticObservation, ElasticTensorResult, Tensor6, Vector6
from .models import AnalysisRecord

VoigtLabel = Literal["xx", "yy", "zz", "yz", "xz", "xy"]
VOIGT_ORDER: tuple[VoigtLabel, ...] = ("xx", "yy", "zz", "yz", "xz", "xy")


class PlotConfiguration(StrictContract):
    width_px: Annotated[int, Field(ge=600, le=2400)] = 1200
    height_px: Annotated[int, Field(ge=400, le=1600)] = 760
    decimal_places: Annotated[int, Field(ge=2, le=10)] = 6
    style_version: Literal["llm-materials-scientific-v1"] = "llm-materials-scientific-v1"
    strain_convention: Literal["engineering"] = "engineering"
    stress_unit: Literal["GPa"] = "GPa"


class ElasticPlotPanel(StrictContract):
    mode: VoigtLabel
    task_ids: Annotated[tuple[NonEmptyStr, ...], Field(min_length=2)]
    strain: tuple[float, ...]
    strain_range: tuple[float, float]
    observed_stress_GPa: tuple[float, ...]
    fitted_stress_GPa: tuple[float, ...]
    uncertainty_definition: Literal["none_deterministic_fit"] = "none_deterministic_fit"

    @field_validator("strain", "observed_stress_GPa", "fitted_stress_GPa")
    @classmethod
    def require_finite_series(cls, values: tuple[float, ...]) -> tuple[float, ...]:
        if any(not math.isfinite(value) for value in values):
            raise ValueError("plot series must be finite")
        return values

    @model_validator(mode="after")
    def require_aligned_series(self) -> ElasticPlotPanel:
        lengths = {
            len(self.task_ids),
            len(self.strain),
            len(self.observed_stress_GPa),
            len(self.fitted_stress_GPa),
        }
        if len(lengths) != 1:
            raise ValueError("elastic plot series must have equal lengths")
        if tuple(sorted(self.strain)) != self.strain:
            raise ValueError("elastic plot strain values must be sorted")
        if self.strain_range != (self.strain[0], self.strain[-1]):
            raise ValueError("elastic plot strain range must match plotted data")
        return self


class ElasticFigureData(StrictContract):
    figure_id: NonEmptyStr
    source_analysis_id: NonEmptyStr
    source_analyzer_version: NonEmptyStr
    source_content_hash: Sha256Hex
    title: NonEmptyStr
    evidence_refs: tuple[NonEmptyStr, ...]
    configuration: PlotConfiguration
    panels: Annotated[tuple[ElasticPlotPanel, ...], Field(min_length=6, max_length=6)]


class _ElasticStatistics(StrictContract):
    voigt_order: tuple[VoigtLabel, ...]
    strain_convention: Literal["engineering"]
    stress_unit: Literal["GPa"]
    observations: tuple[ElasticObservation, ...]
    raw_tensor_GPa: Tensor6
    symmetrized_tensor_GPa: Tensor6
    residual_stress_GPa: Vector6
    crystal_system: NonEmptyStr | None = None
    space_group_symbol: NonEmptyStr | None = None
    space_group_number: int | None = None
    symmetry_projected_tensor_GPa: Tensor6 = ()
    symmetry_projection_relative_deviation: float | None = None
    independent_constants_GPa: dict[NonEmptyStr, float] = Field(default_factory=dict)


def elastic_statistics_payload(
    observations: tuple[ElasticObservation, ...], result: ElasticTensorResult
) -> dict[str, JsonValue]:
    """Create the exact record payload later consumed by the figure builder."""
    if len(result.raw_tensor_GPa) != 6 or len(result.residual_stress_GPa) != 6:
        raise ValueError("a complete elastic result is required for plotting")
    payload = _ElasticStatistics(
        voigt_order=VOIGT_ORDER,
        strain_convention="engineering",
        stress_unit="GPa",
        observations=observations,
        raw_tensor_GPa=result.raw_tensor_GPa,
        symmetrized_tensor_GPa=result.symmetrized_tensor_GPa,
        residual_stress_GPa=result.residual_stress_GPa,
        crystal_system=result.crystal_system,
        space_group_symbol=result.space_group_symbol,
        space_group_number=result.space_group_number,
        symmetry_projected_tensor_GPa=result.symmetry_projected_tensor_GPa,
        symmetry_projection_relative_deviation=(
            result.symmetry_projection_relative_deviation
        ),
        independent_constants_GPa=result.independent_constants_GPa,
    ).model_dump(mode="json")
    return {"elastic": cast(JsonValue, payload)}


def build_elastic_figure(
    record: AnalysisRecord, configuration: PlotConfiguration | None = None
) -> ElasticFigureData:
    """Derive elastic figure data solely from an immutable analysis record."""
    raw = record.statistics.get("elastic")
    if not isinstance(raw, dict):
        raise ValueError("analysis record does not contain elastic statistics")
    try:
        source = _ElasticStatistics.model_validate(raw)
    except ValueError as error:
        raise ValueError("analysis record contains invalid elastic statistics") from error
    if source.voigt_order != VOIGT_ORDER:
        raise ValueError("elastic statistics use an unsupported Voigt order")

    panels = tuple(_build_panel(mode, index, source) for index, mode in enumerate(VOIGT_ORDER))
    return ElasticFigureData(
        figure_id=f"{record.analysis_id}-stress-strain",
        source_analysis_id=record.analysis_id,
        source_analyzer_version=record.analyzer_version,
        source_content_hash=record.content_hash,
        title="Finite-strain elastic response",
        evidence_refs=record.artifact_refs,
        configuration=configuration or PlotConfiguration(),
        panels=panels,
    )


def _build_panel(mode: VoigtLabel, index: int, source: _ElasticStatistics) -> ElasticPlotPanel:
    selected = []
    for item in source.observations:
        active = [i for i, value in enumerate(item.engineering_strain) if abs(value) > 1.0e-15]
        if active and active != [index]:
            continue
        strain = item.engineering_strain[index]
        fitted = source.residual_stress_GPa[index] + sum(
            source.raw_tensor_GPa[index][column] * item.engineering_strain[column]
            for column in range(6)
        )
        selected.append((strain, item.task_id, item.stress_GPa[index], fitted))
    selected.sort(key=lambda row: (row[0], row[1]))
    if len(selected) < 2:
        raise ValueError(f"elastic statistics do not contain enough {mode} observations")
    return ElasticPlotPanel(
        mode=mode,
        strain=tuple(row[0] for row in selected),
        strain_range=(selected[0][0], selected[-1][0]),
        task_ids=tuple(row[1] for row in selected),
        observed_stress_GPa=tuple(row[2] for row in selected),
        fitted_stress_GPa=tuple(row[3] for row in selected),
    )


def render_elastic_svg(figure: ElasticFigureData) -> str:
    """Render a deterministic six-panel SVG without changing source data."""
    config = figure.configuration
    width, height = config.width_px, config.height_px
    outer_left, outer_top, outer_right, outer_bottom = 72.0, 76.0, 28.0, 56.0
    gap_x, gap_y = 34.0, 42.0
    panel_width = (width - outer_left - outer_right - 2.0 * gap_x) / 3.0
    panel_height = (height - outer_top - outer_bottom - gap_y) / 2.0
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img">',
        f"<title>{html.escape(figure.title)}</title>",
        f'<metadata data-analysis-id="{html.escape(figure.source_analysis_id)}" '
        f'data-analyzer-version="{html.escape(figure.source_analyzer_version)}" '
        f'data-content-hash="{figure.source_content_hash}" '
        f'data-style-version="{config.style_version}" '
        f'data-decimal-places="{config.decimal_places}" />',
        '<rect width="100%" height="100%" fill="#ffffff" />',
        '<g font-family="Arial, sans-serif" fill="#1f2937">',
        f'<text x="{width / 2:.2f}" y="34" text-anchor="middle" '
        f'font-size="22" font-weight="700">{html.escape(figure.title)}</text>',
        f'<text x="{width / 2:.2f}" y="56" text-anchor="middle" font-size="12">'
        f"engineering strain; stress (GPa)</text>",
    ]
    for index, panel in enumerate(figure.panels):
        column, row = index % 3, index // 3
        left = outer_left + column * (panel_width + gap_x)
        top = outer_top + row * (panel_height + gap_y)
        parts.extend(_render_panel(panel, left, top, panel_width, panel_height, config))
    parts.extend(
        [
            f'<text x="{width / 2:.2f}" y="{height - 14}" text-anchor="middle" '
            f'font-size="11">source: {html.escape(figure.source_analysis_id)}</text>',
            "</g>",
            "</svg>",
        ]
    )
    return "\n".join(parts) + "\n"


def _render_panel(
    panel: ElasticPlotPanel,
    left: float,
    top: float,
    width: float,
    height: float,
    config: PlotConfiguration,
) -> list[str]:
    x_min, x_max = _padded_range((*panel.strain, 0.0))
    y_min, y_max = _padded_range((*panel.observed_stress_GPa, *panel.fitted_stress_GPa, 0.0))
    plot_left, plot_top = left + 44.0, top + 24.0
    plot_width, plot_height = width - 54.0, height - 58.0

    def point(x_value: float, y_value: float) -> tuple[float, float]:
        x = plot_left + (x_value - x_min) / (x_max - x_min) * plot_width
        y = plot_top + plot_height - (y_value - y_min) / (y_max - y_min) * plot_height
        return x, y

    fitted_points = " ".join(
        f"{x:.2f},{y:.2f}"
        for x, y in (
            point(x_value, y_value)
            for x_value, y_value in zip(panel.strain, panel.fitted_stress_GPa, strict=True)
        )
    )
    parts = [
        f'<g data-panel="{panel.mode}">',
        f'<text x="{left + width / 2:.2f}" y="{top + 15:.2f}" text-anchor="middle" '
        f'font-size="14" font-weight="700">{panel.mode}</text>',
        f'<rect x="{plot_left:.2f}" y="{plot_top:.2f}" width="{plot_width:.2f}" '
        f'height="{plot_height:.2f}" fill="none" stroke="#6b7280" stroke-width="1" />',
        f'<polyline points="{fitted_points}" fill="none" stroke="#d97706" '
        f'stroke-width="2" data-series="fit" />',
    ]
    for task_id, strain, stress in zip(
        panel.task_ids, panel.strain, panel.observed_stress_GPa, strict=True
    ):
        x, y = point(strain, stress)
        parts.append(
            f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3.2" fill="#2563eb" '
            f'data-task-id="{html.escape(task_id)}" />'
        )
    places = config.decimal_places
    parts.extend(
        [
            f'<text x="{plot_left:.2f}" y="{plot_top + plot_height + 17:.2f}" '
            f'font-size="9">{x_min:.{places}f}</text>',
            f'<text x="{plot_left + plot_width:.2f}" y="{plot_top + plot_height + 17:.2f}" '
            f'text-anchor="end" font-size="9">{x_max:.{places}f}</text>',
            f'<text x="{plot_left - 5:.2f}" y="{plot_top + 4:.2f}" text-anchor="end" '
            f'font-size="9">{y_max:.{places}f}</text>',
            f'<text x="{plot_left - 5:.2f}" y="{plot_top + plot_height:.2f}" '
            f'text-anchor="end" font-size="9">{y_min:.{places}f}</text>',
            "</g>",
        ]
    )
    return parts


def _padded_range(values: tuple[float, ...]) -> tuple[float, float]:
    minimum, maximum = min(values), max(values)
    if math.isclose(minimum, maximum, abs_tol=1.0e-15):
        padding = max(abs(minimum) * 0.05, 1.0)
    else:
        padding = (maximum - minimum) * 0.08
    return minimum - padding, maximum + padding
