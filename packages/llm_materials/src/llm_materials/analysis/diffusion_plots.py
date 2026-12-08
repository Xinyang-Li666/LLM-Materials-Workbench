"""Deterministic diffusion MSD figure data and CSV serialization."""

from __future__ import annotations

import csv
import html
import io
import math
from typing import Any

from ..contracts.common import NonEmptyStr, StrictContract
from .models import AnalysisRecord


class DiffusionPlotSeries(StrictContract):
    species: NonEmptyStr
    direction: NonEmptyStr
    lag_time_ps: tuple[float, ...]
    msd_A2: tuple[float, ...]
    origin_count: tuple[int, ...]


class DiffusionMSDData(StrictContract):
    series: tuple[DiffusionPlotSeries, ...]
    estimates: tuple[dict[str, Any], ...]
    analysis_status: NonEmptyStr
    arrhenius_result: dict[str, Any] | None = None


def diffusion_statistics_payload(result: Any) -> dict[str, Any]:
    return {"diffusion_result": result.model_dump(mode="json")}


def build_diffusion_msd_data(record: AnalysisRecord) -> DiffusionMSDData:
    raw = record.statistics.get("diffusion_result")
    if not isinstance(raw, dict):
        raise ValueError("analysis record does not contain diffusion statistics")
    diagnostics = raw.get("diagnostics")
    if not isinstance(diagnostics, dict):
        raise ValueError("analysis record contains invalid diffusion diagnostics")
    raw_series = diagnostics.get("msd_series", [])
    estimates = raw.get("estimates", [])
    if not isinstance(raw_series, list) or not isinstance(estimates, list):
        raise ValueError("analysis record contains invalid diffusion arrays")
    return DiffusionMSDData(
        series=tuple(DiffusionPlotSeries.model_validate(item) for item in raw_series),
        estimates=tuple(item for item in estimates if isinstance(item, dict)),
        analysis_status=str(raw.get("analysis_status", "INCONCLUSIVE")),
        arrhenius_result=(
            record.statistics.get("arrhenius_result")
            if isinstance(record.statistics.get("arrhenius_result"), dict)
            else None
        ),
    )


def render_diffusion_msd_svg(data: DiffusionMSDData) -> str:
    width, height = 800, 480
    left, right, top, bottom = 76, 24, 36, 64
    plot_width, plot_height = width - left - right, height - top - bottom
    points = [
        (x, y)
        for series in data.series
        for x, y in zip(series.lag_time_ps, series.msd_A2, strict=True)
        if x > 0 and y >= 0 and math.isfinite(x) and math.isfinite(y)
    ]
    max_x = max((x for x, _ in points), default=1.0)
    max_y = max((y for _, y in points), default=1.0)
    colors = ("#1769aa", "#c33d3d", "#2e8540", "#8c54a1", "#db8b00", "#227f8d")
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
        f'height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<path d="M {left} {top} V {height - bottom} H {width - right}" '
        'fill="none" stroke="#222"/>',
        f'<text x="{width / 2}" y="{height - 18}" text-anchor="middle" '
        'font-family="sans-serif">Lag time (ps)</text>',
        f'<text x="20" y="{height / 2}" '
        f'transform="rotate(-90 20 {height / 2})" text-anchor="middle" '
        'font-family="sans-serif">MSD (Å²)</text>',
        f'<text x="{left}" y="22" font-family="sans-serif" font-size="14">'
        f"{html.escape(data.analysis_status)}</text>",
    ]
    for index, series in enumerate(data.series):
        coords = []
        for x, y in zip(series.lag_time_ps, series.msd_A2, strict=True):
            if x <= 0 or y < 0 or not math.isfinite(x) or not math.isfinite(y):
                continue
            px = left + x / max_x * plot_width
            py = top + plot_height - y / max_y * plot_height
            coords.append(f"{px:.2f},{py:.2f}")
        if coords:
            color = colors[index % len(colors)]
            label = html.escape(f"{series.species} {series.direction}")
            lines.append(
                f'<polyline points="{" ".join(coords)}" fill="none" '
                f'stroke="{color}" stroke-width="1.5"/> '
                f'<text x="{left + 8}" y="{top + 18 * (index + 1)}" '
                f'fill="{color}" font-family="sans-serif">{label}</text>'
            )
    lines.append("</svg>")
    return "\n".join(lines)


def diffusion_results_csv(data: DiffusionMSDData) -> str:
    output = io.StringIO(newline="")
    fields = (
        "species",
        "direction",
        "estimate_kind",
        "diffusion_A2_per_ps",
        "diffusion_m2_per_s",
        "standard_error_A2_per_ps",
        "confidence_low_A2_per_ps",
        "confidence_high_A2_per_ps",
        "confidence_target",
        "calibration_status",
        "physical_status",
        "fit_status",
        "statistical_status",
        "window_start_ps",
        "window_end_ps",
        "block_count",
        "failure_codes",
    )
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()
    for estimate in data.estimates:
        interval = estimate.get("confidence_interval_A2_per_ps")
        writer.writerow(
            {
                **{
                    field: estimate.get(field)
                    for field in fields
                    if field
                    not in {
                        "confidence_low_A2_per_ps",
                        "confidence_high_A2_per_ps",
                        "failure_codes",
                    }
                },
                "confidence_low_A2_per_ps": interval[0]
                if isinstance(interval, list) and len(interval) == 2
                else "",
                "confidence_high_A2_per_ps": interval[1]
                if isinstance(interval, list) and len(interval) == 2
                else "",
                "failure_codes": ";".join(estimate.get("failure_codes", [])),
            }
        )
    return output.getvalue()


def diffusion_plot_data_text(record: AnalysisRecord) -> str:
    return build_diffusion_msd_data(record).model_dump_json(indent=2)


def diffusion_plot_svg_text(record: AnalysisRecord) -> str:
    return render_diffusion_msd_svg(build_diffusion_msd_data(record))


def diffusion_csv_text(record: AnalysisRecord) -> str:
    return diffusion_results_csv(build_diffusion_msd_data(record))


def render_diffusion_arrhenius_svg(data: DiffusionMSDData) -> str:
    result = data.arrhenius_result
    if result is None:
        return (
            '<svg xmlns="http://www.w3.org/2000/svg" width="640" height="360">'
            '<text x="24" y="36" font-family="sans-serif">Arrhenius analysis not requested</text>'
            "</svg>"
        )
    temperatures = [float(value) for value in result["temperatures_K"]]
    diffusion = [float(value) for value in result["diffusion_A2_per_ps"]]
    x_values = [1000.0 / value for value in temperatures]
    y_values = [math.log(value) for value in diffusion]
    activation = float(result["activation_energy_eV"])
    prefactor = float(result["prefactor_A2_per_ps"])
    fitted_y = [
        math.log(prefactor) - activation * value / (8.617333262145e-5 * 1000.0)
        for value in x_values
    ]
    x_min, x_max = min(x_values), max(x_values)
    y_min, y_max = min((*y_values, *fitted_y)), max((*y_values, *fitted_y))
    width, height = 640, 360
    left, top, plot_width, plot_height = 72, 32, 540, 260
    coords = [
        (
            left + (x - x_min) / max(x_max - x_min, 1e-12) * plot_width,
            top + plot_height - (y - y_min) / max(y_max - y_min, 1e-12) * plot_height,
        )
        for x, y in zip(x_values, y_values, strict=True)
    ]
    point_tags = " ".join(
        f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4" fill="#1769aa"/>' for x, y in coords
    )
    fit = f"ln(D0)-Ea/(kBT), Ea={activation:.6g} eV"
    fit_start_y = (
        top + plot_height - (fitted_y[0] - y_min) / max(y_max - y_min, 1e-12) * plot_height
    )
    fit_end_y = top + plot_height - (fitted_y[-1] - y_min) / max(y_max - y_min, 1e-12) * plot_height
    return "\n".join(
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
            '<rect width="100%" height="100%" fill="white"/>',
            f'<path d="M {left} {top} V {top + plot_height} H {left + plot_width}" '
            'fill="none" stroke="#222"/>',
            f'<line x1="{coords[0][0]:.2f}" y1="{fit_start_y:.2f}" '
            f'x2="{coords[-1][0]:.2f}" y2="{fit_end_y:.2f}" stroke="#c33d3d"/>',
            f'<text x="{left + plot_width / 2}" y="{height - 18}" '
            'text-anchor="middle" font-family="sans-serif">1000/T (K⁻¹)</text>',
            f'<text x="20" y="{top + plot_height / 2}" '
            f'transform="rotate(-90 20 {top + plot_height / 2})" '
            'text-anchor="middle" font-family="sans-serif">ln D</text>',
            point_tags,
            f'<text x="{left}" y="22" font-family="sans-serif">{html.escape(fit)}</text>',
            "</svg>",
        )
    )


def diffusion_arrhenius_svg_text(record: AnalysisRecord) -> str:
    return render_diffusion_arrhenius_svg(build_diffusion_msd_data(record))
