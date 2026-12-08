"""Read powder XRD profiles and estimate a B1 cubic lattice from local peaks."""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from zipfile import BadZipFile, ZipFile

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares
from scipy.signal import find_peaks

FloatArray = NDArray[np.float64]
_REFLECTIONS = ((1, 1, 1), (2, 0, 0), (2, 2, 0), (3, 1, 1), (2, 2, 2))
_NORMS = np.sqrt([sum(index**2 for index in hkl) for hkl in _REFLECTIONS])
_PROFILE = re.compile(r"Data(\d+)/Profile(\d+)\.txt", re.IGNORECASE)
_TEXT_BYTES = 32 * 1024**2
_XML_BYTES = 4 * 1024**2


@dataclass(frozen=True)
class Scan:
    """A one-dimensional powder profile with optional point standard deviations."""

    angle: FloatArray
    intensity: FloatArray
    sigma: FloatArray | None
    metadata: dict[str, Any]


def _read_bytes(path: Path) -> bytes:
    with path.open("rb") as source:
        data = source.read(_TEXT_BYTES + 1)
    if len(data) > _TEXT_BYTES:
        raise ValueError("scan text exceeds the supported size")
    return data


def _decode(data: bytes) -> str:
    encodings = (
        ("utf-16",)
        if data.startswith((b"\xff\xfe", b"\xfe\xff"))
        else (
            "utf-8-sig",
            "gb18030",
            "cp932",
        )
    )
    for encoding in encodings:
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError("unsupported profile text encoding")


def _numeric_rows(data: bytes) -> tuple[FloatArray, list[str]]:
    rows: list[list[float]] = []
    headers: list[str] = []
    for line_number, line in enumerate(_decode(data).splitlines(), 1):
        value = line.strip()
        if not value or value.startswith(("#", ";", "!", "*")):
            if value:
                headers.append(value)
            continue
        tokens = re.split(r"[\s,;]+", value)
        try:
            row = [float(token) for token in tokens]
        except ValueError as exc:
            if (
                not rows
                and re.match(r"[^\W\d_]", value)
                and not re.match(r"(?i)(?:nan|inf(?:inity)?)(?:[\s,;]|$)", value)
            ):
                headers.append(value)
                continue
            raise ValueError(f"invalid numeric profile row at line {line_number}") from exc
        if len(row) not in (2, 3) or (rows and len(row) != len(rows[0])):
            raise ValueError(f"inconsistent or unsupported column count at line {line_number}")
        if not all(math.isfinite(item) for item in row):
            raise ValueError(f"non-finite profile data at line {line_number}")
        rows.append(row)
    if len(rows) < 3:
        raise ValueError("scan requires at least three numeric rows")
    return np.asarray(rows, dtype=float), headers


class _XmlTree(ET.TreeBuilder):
    def doctype(self, name: str, pubid: str | None, system: str | None) -> None:
        raise ValueError("RASX XML must not contain a DOCTYPE or entity declarations")


def _member(archive: ZipFile, name: str, max_bytes: int) -> bytes:
    info = archive.getinfo(name)
    if info.file_size > max_bytes:
        raise ValueError(f"RASX member {name} exceeds the supported size")
    with archive.open(info) as source:
        data = source.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError(f"RASX member {name} exceeds the supported size")
    return data


def _xml(archive: ZipFile, name: str) -> ET.Element:
    try:
        return ET.fromstring(_member(archive, name, _XML_BYTES), ET.XMLParser(target=_XmlTree()))
    except ET.ParseError as exc:
        raise ValueError(f"invalid RASX XML in {name}: {exc}") from exc


def _tag(name: str) -> str:
    return name.rsplit("}", 1)[-1]


def _conditions(root: ET.Element) -> dict[str, Any]:
    fields: dict[str, Any] = {}
    stack = [(root, "")]
    while stack:
        node, parent = stack.pop()
        if len(parent) > 4096:
            raise ValueError("RASX conditions XML path exceeds the supported length")
        name = f"{parent}/{_tag(node.tag)}" if parent else _tag(node.tag)
        entries = [(f"{name}/@{_tag(key)}", value) for key, value in node.attrib.items()]
        if node.text and node.text.strip():
            entries.append((name, node.text.strip()))
        for key, value in entries:
            if key not in fields:
                fields[key] = value
            elif isinstance(fields[key], list):
                fields[key].append(value)
            else:
                fields[key] = [fields[key], value]
        stack.extend((child, name) for child in reversed(node))
    return fields


def _rasx_measurement(fields: dict[str, Any]) -> dict[str, Any]:
    def field(suffix: str) -> str | None:
        values = [
            value
            for key, value in fields.items()
            if key.endswith(suffix) and isinstance(value, str)
        ]
        return values[0] if len(values) == 1 else None

    axis = field("/ScanInformation/AxisName") or field("/ScanAxis/@AxisId")
    unit = field("/ScanInformation/PositionUnit") or field("/ScanAxis/@Unit")
    if axis:
        normalized = re.sub(r"[^a-z0-9]", "", axis.lower().replace("θ", "theta"))
        if normalized not in {
            "twotheta",
            "twothetaomega",
            "twothetatheta",
            "2theta",
            "2thetaomega",
            "2thetatheta",
        }:
            raise ValueError(f"unsupported RASX scan axis {axis}")
    if unit and unit.lower() not in {"deg", "degree", "degrees", "°"}:
        raise ValueError(f"unsupported RASX angle unit {unit}")
    radiation: dict[str, str | float] = {}
    target = field("/XrayGenerator/TargetName")
    if target:
        radiation["target"] = target
    for key, tag in (
        ("wavelength_angstrom", "WavelengthKalpha1"),
        ("wavelength2_angstrom", "WavelengthKalpha2"),
    ):
        value = field(f"/XrayGenerator/{tag}")
        if value is None:
            continue
        try:
            wavelength = float(value)
        except ValueError:
            continue
        if math.isfinite(wavelength) and wavelength > 0:
            radiation[key] = wavelength
    return {
        "axis_name": axis,
        "declared_angle_unit": unit,
        "declared_intensity_unit": field("/ScanInformation/IntensityUnit"),
        "radiation": radiation,
    }


def _rasx(path: Path, scan_index: int | None) -> tuple[bytes, dict[str, Any]]:
    try:
        with ZipFile(path) as archive:
            names = archive.namelist()
            if len(names) != len(set(names)):
                raise ValueError("RASX contains duplicate ZIP member names")
            profiles = sorted(
                (
                    (int(match[1]), int(match[2]), name)
                    for name in names
                    if (match := _PROFILE.fullmatch(name))
                ),
            )
            groups: list[str] = []
            metadata: dict[str, Any] = {}
            if "root.xml" in names:
                manifest = _xml(archive, "root.xml")
                metadata["format_version"] = manifest.get("Version")
                groups = [
                    _tag(child.tag)
                    for child in manifest
                    if re.fullmatch(r"Data\d+", _tag(child.tag))
                ]
            if groups:
                if len(groups) != len(set(groups)):
                    raise ValueError("RASX manifest contains duplicate scan groups")
                profiles = [
                    item
                    for group in groups
                    for item in profiles
                    if item[2].split("/", 1)[0] == group
                ]
            if not profiles:
                raise ValueError("RASX contains no Data*/Profile*.txt powder profile")
            if scan_index is None and len(profiles) != 1:
                raise ValueError(f"RASX contains {len(profiles)} profiles; specify scan_index")
            index = 0 if scan_index is None else scan_index
            if (
                isinstance(index, bool)
                or not isinstance(index, int)
                or not 0 <= index < len(profiles)
            ):
                raise ValueError(f"scan_index must be between 0 and {len(profiles) - 1}")
            _, number, profile = profiles[index]
            folder = profile.split("/", 1)[0]
            selected = [
                f"{folder}/{name}{number}.xml"
                for name in ("MesurementConditions", "MeasurementConditions")
                if f"{folder}/{name}{number}.xml" in names
            ]
            if len(selected) != 1:
                raise ValueError(f"RASX requires one conditions XML for {profile}")
            conditions = _xml(archive, selected[0])
            fields = _conditions(conditions)
            metadata.update(
                profile_member=profile,
                conditions_member=selected[0],
                scan_index=index,
                scan_count=len(profiles),
                conditions=fields,
                **_rasx_measurement(fields),
            )
            return _member(archive, profile, _TEXT_BYTES), metadata
    except (BadZipFile, RuntimeError, NotImplementedError) as exc:
        raise ValueError(f"unable to read RASX archive {path}: {exc}") from exc


def read_scan(
    path: str | Path,
    *,
    data_kind: str | None = None,
    third_column: str | None = None,
    scan_index: int | None = None,
) -> Scan:
    """Read 2theta/intensity data; derive Poisson sigma only for explicit raw counts.

    Text intensity has an unknown basis by default. RASX intensity is used as
    stored; attenuation and measurement fields are preserved for provenance.
    """
    source = Path(path)
    rasx = source.suffix.lower() == ".rasx"
    if data_kind not in (None, "unknown", "counts", "cps", "processed"):
        raise ValueError("data_kind must be unknown, counts, cps, or processed")
    if third_column not in (None, "sigma", "ignore"):
        raise ValueError("third_column must be sigma or ignore")
    if rasx and third_column == "sigma":
        raise ValueError("RASX profile third column is attenuation; explicit sigma is unsupported")
    if scan_index is not None and not rasx:
        raise ValueError("scan_index is supported only for RASX archives")
    data, metadata = _rasx(source, scan_index) if rasx else (_read_bytes(source), {})
    rows, headers = _numeric_rows(data)
    if np.all(np.diff(rows[:, 0]) < 0):
        rows = rows[::-1]
    if np.any(np.diff(rows[:, 0]) <= 0):
        raise ValueError("angle must be strictly monotonic without duplicates")
    if np.any((rows[:, 0] < 0) | (rows[:, 0] > 180)):
        raise ValueError("2theta must be in degrees between 0 and 180")
    metadata.update(
        source=str(source),
        format="rasx" if rasx else "text",
        data_kind=data_kind or "unknown",
        angle_basis="2theta_deg",
        intensity_transform="as_stored",
        headers=headers,
        third_column=None,
        sigma_source=None,
    )
    if rows.shape[1] == 3:
        metadata["third_column"] = "attenuation_factor" if rasx else third_column or "unknown"
        metadata["third_column_values"] = rows[:, 2].tolist()
    intensity = rows[:, 1]
    if data_kind == "counts" and (
        np.any(intensity < 0) or np.any(intensity != np.floor(intensity))
    ):
        raise ValueError("raw counts require nonnegative integer intensities")
    sigma = None
    if third_column == "sigma":
        if rows.shape[1] != 3 or np.any(rows[:, 2] <= 0):
            raise ValueError("explicit sigma requires a positive third column for every point")
        sigma = rows[:, 2]
        metadata["sigma_source"] = "third_column"
    elif data_kind == "counts":
        sigma = np.sqrt(np.maximum(intensity, 1))
        metadata["sigma_source"] = "poisson_counts"
    return Scan(rows[:, 0], intensity, sigma, metadata)


def _bragg(a: float, wavelength: float) -> FloatArray:
    argument = wavelength * _NORMS / (2 * a)
    return np.asarray(
        np.degrees(2 * np.arcsin(np.where(argument < 1, argument, np.nan))), dtype=float
    )


def _mad(values: FloatArray) -> float:
    return float(1.4826 * np.median(np.abs(values - np.median(values))))


def _seed(scan: Scan, wavelength: float, wavelength2: float | None) -> float | None:
    x, y = scan.angle, scan.intensity
    step = float(np.median(np.diff(x)))
    noise = _mad(np.diff(y)) / math.sqrt(2)
    floor = max(5 * noise, float(np.ptp(y)) * 0.01, 1e-12)
    indices, properties = find_peaks(y, prominence=floor, distance=max(1, int(0.15 / step)))
    if len(indices) < 3:
        return None
    strongest = np.argsort(properties["prominences"])[-30:]
    observed = x[indices[strongest]]
    tolerance = max(0.3, 3 * step)
    scores: list[tuple[int, float, float]] = []
    for line in (wavelength, wavelength2):
        if line is None:
            continue
        for lattice in (line * _NORMS / (2 * np.sin(np.radians(observed[:, None] / 2)))).flat:
            a = float(lattice)
            predicted = _bragg(a, wavelength)
            if wavelength2 is not None:
                predicted = (predicted + _bragg(a, wavelength2)) / 2
            distance = np.min(np.abs(predicted[:, None] - observed), axis=1)
            matched = distance < tolerance
            if np.count_nonzero(matched) >= 3:
                scores.append((int(matched.sum()), -float(np.mean(distance[matched])), a))
    return max(scores)[2] if scores else None


def _pv(q: FloatArray, width: float, eta: float) -> FloatArray:
    scaled = q / width
    gaussian = (2 * math.sqrt(math.log(2) / math.pi)) * np.exp(-4 * math.log(2) * scaled**2)
    lorentzian = 2 / (math.pi * (1 + 4 * scaled**2))
    return ((1 - eta) * gaussian + eta * lorentzian) / width


def _fit_local(
    scan: Scan,
    predicted: float,
    wavelength: float,
    wavelength2: float | None,
    ratio: float,
    *,
    half_window: float,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "center_deg": None,
        "fwhm_deg": None,
        "area": None,
        "accepted": False,
    }
    angle = scan.angle
    if not math.isfinite(predicted) or not angle[0] < predicted < angle[-1]:
        return {**record, "reason": "outside_scan"}
    line_ratio = wavelength2 / wavelength if wavelength2 is not None else 1.0

    def secondary_center(center: float) -> float:
        argument = line_ratio * math.sin(math.radians(center / 2))
        return math.degrees(2 * math.asin(min(argument, 1.0)))

    shift = secondary_center(predicted) - predicted
    if predicted - half_window < angle[0] or predicted + shift + half_window > angle[-1]:
        return {**record, "reason": "truncated_window"}
    window = (angle >= predicted - half_window) & (angle <= predicted + shift + half_window)
    x, y = angle[window], scan.intensity[window]
    if len(x) < 12:
        return {**record, "reason": "insufficient_points"}
    sigma = scan.sigma[window] if scan.sigma is not None else np.ones_like(x)
    span = float(np.ptp(y))
    if span <= 1e-12:
        return {**record, "reason": "flat_window"}
    step = float(np.median(np.diff(x)))
    min_width = 1.5 * step
    max_width = half_window
    if min_width >= max_width:
        return {**record, "reason": "insufficient_resolution"}
    center_bound = min(0.65, 0.7 * half_window)
    center_bound_low = predicted - center_bound
    center_bound_high = predicted + center_bound
    if wavelength2 is not None:
        center_bound_high = min(center_bound_high, math.degrees(2 * math.asin(1 / line_ratio)))
    if center_bound_high <= center_bound_low:
        return {**record, "reason": "secondary_line_unavailable"}
    margin = 1e-5 * (center_bound_high - center_bound_low)
    offset = x - predicted
    tail_count = max(2, len(y) // 8)
    baseline = float((np.median(y[:tail_count]) + np.median(y[-tail_count:])) / 2)
    width0 = float(np.clip(0.2, min_width + 1e-6, max_width - 1e-6))

    def profile(params: FloatArray) -> FloatArray:
        center, width, eta, area, intercept, slope = params
        shape = _pv(x - center, width, eta)
        if wavelength2 is not None:
            shape += ratio * _pv(x - secondary_center(center), width, eta)
        return np.asarray(area * shape + intercept + slope * offset, dtype=float)

    result = least_squares(
        lambda params: (profile(params) - y) / sigma,
        [
            np.clip(predicted, center_bound_low + margin, center_bound_high - margin),
            width0,
            0.35,
            span * width0,
            baseline,
            0.0,
        ],
        bounds=(
            [center_bound_low, min_width, 0.0, 0.0, -np.inf, -np.inf],
            [center_bound_high, max_width, 1.0, np.inf, np.inf, np.inf],
        ),
        x_scale="jac",
        max_nfev=500,
    )
    center, width, eta, area, intercept, slope = map(float, result.x)
    residual = y - profile(result.x)
    noise = max(
        _mad(residual),
        float(np.median(sigma)) if scan.sigma is not None else 0.0,
        1e-12,
    )
    peak_height = float(np.max(profile(result.x) - intercept - slope * offset))
    reason = "accepted"
    if not result.success:
        reason = "optimizer_failed"
    elif result.active_mask[0] or result.active_mask[1]:
        reason = "center_or_width_at_bound"
    elif peak_height < max(5 * noise, 0.12 * span):
        reason = "weak_peak"
    record.update(
        center_deg=center,
        fwhm_deg=width,
        secondary_center_deg=secondary_center(center) if wavelength2 is not None else None,
        area=area * (1 + ratio) if wavelength2 is not None else area,
        primary_area=area,
        eta=eta,
        background_at_prediction=intercept,
        background_slope=slope,
        points=len(x),
        window_deg=[float(x[0]), float(x[-1])],
        rmse=float(np.sqrt(np.mean(residual**2))),
        weighted_rss=float(np.sum(result.fun**2)),
        peak_snr=peak_height / noise,
        accepted=reason == "accepted",
        reason=reason,
    )
    return record


def fit_b1(
    scan: Scan,
    *,
    wavelength: float = 1.540593,
    wavelength2: float | None = None,
    ratio: float = 0.5,
    a_seed: float | None = None,
) -> dict[str, Any]:
    """Fit independent local B1 reflections with fixed Kalpha2/Kalpha1 area ratio.

    Centers denote the primary line and areas sum both components when supplied.
    The lattice estimate is the median of the accepted per-reflection estimates.
    This fit assumes that 2theta is calibrated and does not refine zero shift.
    """
    if not math.isfinite(wavelength) or wavelength <= 0:
        raise ValueError("wavelength must be finite and positive")
    if wavelength2 is not None and (not math.isfinite(wavelength2) or wavelength2 <= wavelength):
        raise ValueError("wavelength2 must be finite and larger than wavelength")
    if not math.isfinite(ratio) or ratio <= 0:
        raise ValueError("ratio must be finite and positive")
    if a_seed is not None and (not math.isfinite(a_seed) or a_seed <= 0):
        raise ValueError("a_seed must be finite and positive")
    seed = a_seed if a_seed is not None else _seed(scan, wavelength, wavelength2)
    peaks = []
    predicted = _bragg(seed, wavelength) if seed is not None else np.full(len(_NORMS), np.nan)
    for index, (hkl, location) in enumerate(zip(_REFLECTIONS, predicted, strict=True)):
        if seed is None:
            peak: dict[str, Any] = dict(
                center_deg=None, fwhm_deg=None, area=None, accepted=False, reason="no_lattice_seed"
            )
        else:
            spacing = min(
                (
                    abs(location - other)
                    for other in predicted
                    if math.isfinite(other) and other != location
                ),
                default=5.0,
            )
            peak = _fit_local(
                scan,
                float(location),
                wavelength,
                wavelength2,
                ratio,
                half_window=min(1.25, float(spacing) * 0.38),
            )
        peak.update(
            hkl=list(hkl), predicted_deg=float(location) if math.isfinite(location) else None
        )
        if peak["accepted"]:
            peak["lattice_a_angstrom"] = float(
                wavelength * _NORMS[index] / (2 * math.sin(math.radians(peak["center_deg"] / 2)))
            )
        peaks.append(peak)

    accepted = [peak for peak in peaks if peak["accepted"]]
    if len(accepted) >= 3:
        middle = float(np.median([peak["lattice_a_angstrom"] for peak in accepted]))
        for peak in accepted:
            center = peak["center_deg"]
            expected = math.degrees(
                2
                * math.asin(
                    min(
                        math.sin(math.radians(center / 2)) * peak["lattice_a_angstrom"] / middle,
                        1.0,
                    )
                )
            )
            if abs(center - expected) > 0.22:
                peak.update(accepted=False, reason="inconsistent_lattice")
        accepted = [peak for peak in peaks if peak["accepted"]]

    lattice = None
    scatter = None
    if len(accepted) >= 3:
        estimates = np.asarray([peak["lattice_a_angstrom"] for peak in accepted])
        lattice = float(np.median(estimates))
        scatter = _mad(estimates)
    return {
        "lattice_a_angstrom": lattice,
        "peaks": peaks,
        "diagnostics": {
            "accepted_reflections": len(accepted),
            "status": "ok" if lattice is not None else "insufficient_reflections",
            "a_seed_angstrom": seed,
            "lattice_mad_angstrom": scatter,
            "wavelength_angstrom": wavelength,
            "wavelength2_angstrom": wavelength2,
            "secondary_to_primary_area_ratio": ratio if wavelength2 is not None else None,
            "weights": "inverse_variance" if scan.sigma is not None else "uniform",
        },
    }
