"""Read explicitly registered, immutable material tables under a formal project pin.

Each material_sources entry binds workspace_id, topic_id, id, version, adapter,
root, path and sha256. The enclosing pin supplies project and ownership_version.
Only fields in the adapter's dictionary (optionally narrowed by fields) are public.
Optional row_map maps producer record ids to verified formula_row_id, series_id,
kind and kind_evidence. CSV ids refer to physical lines in this exact digest.
Optional artifacts specify public id, title, version, locator and a target. A target
registers kind, project-relative path, sha256, version and optional required_scope.
"""

import csv
import io
import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path, PureWindowsPath

from starlette.responses import JSONResponse, Response

from harness.services import workbench_material_sources as ms
from harness.services.mcp import Rejection

from .contracts import (
    Chart,
    Count,
    Datasets,
    Description,
    Fault,
    Id,
    MaterialOrigin,
    PointDetail,
    Public,
    check_literals,
    check_public,
)
from .documents import project_root
from .project_files import checked_parts, read_bytes, registered_pdf
from .references import path_id

LIMIT = 256 * 1024
PARSER = "material-reader-1"
MODES = {"scatter", "trend", "histogram"}
BROWSE_FILTERS = {"temperature": "温度", "method": "方法", "source": "来源"}
BROWSE_FILTER_PARAMS = {f"filter_{name}" for name in BROWSE_FILTERS}
SOURCE_TYPES = {
    "ablation": "wiki_csv",
    "oxyacetylene": "wiki_csv",
    "tga": "wiki_csv",
    "records": "project_records",
    "theory": "theory_md",
    "snapshot": "project_snapshot",
}


@dataclass(frozen=True)
class Column:
    id: str
    key: str
    unit: str
    basis: str
    ordered: bool = False
    unit_key: str | None = None
    display_label: str | None = None

    def axis(self, conditions=None):
        return dict(
            id=self.id,
            label=self.display_label or self.key,
            unit=self.unit,
            basis=self.basis,
            conditions=conditions,
            numeric=True,
            ordered=self.ordered,
            roles=["x", "y"],
        )


SCHEMAS = {
    "ablation": (
        Column("temperature", "温度_K", "K", "烧蚀温度", True),
        Column("duration", "时间_s", "s", "烧蚀时间", True),
        Column("mass_rate", "Rm_值", "mg/cm²·s", "单位面积质量烧蚀率", unit_key="Rm_单位"),
        Column("linear_rate", "Rd_值", "mm/s", "线烧蚀率", unit_key="Rd_单位"),
    ),
    "tga": (
        Column("temperature", "氧化温度(K)", "K", "氧化温度", True),
        Column("kp", "抛物线速率常数kp(mg²/cm⁴/s)", "mg²/cm⁴/s", "抛物线氧化速率常数"),
    ),
    "oxyacetylene": (
        Column("temperature", "烧蚀温度(K)", "K", "烧蚀温度", True),
        Column("duration", "烧蚀时间(s)", "s", "烧蚀时间", True),
        Column("mass_rate", "质量烧蚀率(mg/cm²·s)", "mg/cm²·s", "单位面积质量烧蚀率"),
        Column("linear_rate", "线烧蚀率(mm/s)", "mm/s", "线烧蚀率"),
    ),
    "records": (
        Column("temperature", "temperature_K", "K", "测量温度", True),
        Column(
            "thermal_conductivity",
            "thermal_conductivity",
            "W/(m·K)",
            "reported_thermal_conductivity",
        ),
        Column("specific_heat", "specific_heat", "J/(g·K)", "reported_heat_capacity_basis"),
        Column("density", "density", "g/cm³", "reported_density"),
        Column("porosity", "porosity", "%", "reported_porosity"),
        Column(
            "thermal_diffusivity", "thermal_diffusivity", "mm²/s", "reported_thermal_diffusivity"
        ),
        Column("linear_expansion_avg", "linear_expansion_avg", "10^-6/K", "mean_linear_expansion"),
    ),
    "theory": (
        Column(
            "kappa_actual", "kappa_gk_window_centered_actual_T", "W/(m·K)", "gk_centered_actual_T"
        ),
        Column(
            "kappa_nominal",
            "kappa_gk_window_nominal_1500_K",
            "W/(m·K)",
            "gk_uncentered_nominal_1500_K",
        ),
        Column("cte", "linear_cte_effective_avg_300_1500_K", "10^-6/K", "linear_secant_300_1500_K"),
    ),
    "snapshot": (
        Column("cte", "cte_1e-6_K", "10^-6 K^-1", "linear_secant_300_1500_K"),
        Column("kappa_nominal", "kappa_W_mK_nominal", "W/(m·K)", "gk_uncentered_nominal_1500_K"),
        Column("kappa_actual", "kappa_W_mK_demeaned", "W/(m·K)", "gk_centered_actual_T"),
    ),
}


# Additional fields apply only to explicitly registered normalized datasets.
RECORD_COLUMNS = (
    Column("cu_wt_pct", "composition_Cu_wt_pct", "wt.%", "reported_copper_mass_fraction"),
    Column("kappa_lattice_derived", "kappa_lattice_derived", "W/(m·K)", "lattice_component_from_experiment"),
    Column("kappa_nominal", "kappa_nominal", "W/(m·K)", "reported_nominal_window"),
    Column("kappa_actual", "kappa_actual", "W/(m·K)", "reported_centered_actual_temperature_window"),
    Column("vickers_hardness", "vickers_hardness", "HV", "reported_vickers"),
    Column("vickers_hardness_vhn", "vickers_hardness_vhn", "VHN", "reported_vickers"),
    Column("aging_time", "aging_time", "h", "aging_condition", True),
    Column("aging_temperature", "aging_temperature", "°C", "aging_condition", True),
    Column("linear_rate", "linear_rate", "mm/s", "length_per_time"),
    Column("mass_rate", "mass_rate", "mg/s", "mass_per_time"),
    Column("mass_rate_area", "mass_rate_area", "mg/(cm²·s)", "mass_per_area_time"),
)


def cover(status="ready", reason=None):
    return {"status": status, "reason": reason, "as_of": None}


def token(*parts):
    return sha256(json.dumps(parts, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def identifier(value):
    return isinstance(value, str) and len(value) <= 128 and ms.SELECTOR.fullmatch(value)


def import_catalog_name(project, ownership):
    return f"material-imports/catalog-{project}-{ownership}.json"


def imported_rows(pin, workspace, base):
    root = getattr(pin, "state_root", None)
    if root is None or workspace != "llm-materials":
        return base
    rel = import_catalog_name(pin.project_id, pin.ownership_version)
    if not (Path(root) / rel).exists():
        return base
    try:
        raw = read_bytes(Path(root), rel)
    except Fault as exc:
        if exc.status == 404:
            return base
        raise
    try:
        catalog = json.loads(raw)
        if (catalog["project_id"], catalog["ownership_version"], catalog["workspace_id"]) != (
                pin.project_id, pin.ownership_version, workspace):
            raise ValueError()
        merged = list(base)
        for dataset, item in catalog["entries"].items():
            digest, task = item["sha256"], item["task"]
            if (not identifier(dataset) or not re.fullmatch("[0-9a-f]{64}", digest)
                    or not re.fullmatch("[a-z0-9][a-z0-9-]{0,63}", task)
                    or not isinstance(item["label"], str) or not item["label"].strip()
                    or len(item["label"]) > 120):
                raise ValueError()
            original = [x for x in base if x["id"] == dataset and x["workspace_id"] == workspace]
            if original and (len(original) != 1 or original[0]["adapter"] != "records"
                    or original[0]["version"] != item.get("base_version")):
                continue
            row = dict(workspace_id=workspace, id=dataset, topic_id=dataset, label=item["label"],
                       topic_label=item["label"], adapter="records", fields=item["fields"],
                       root=str(Path(root)/"material-imports"/task/digest), path="records.json",
                       sha256=digest, version="v-"+digest[:16])
            if item.get("field_map"):
                row["field_map"] = item["field_map"]
                row["version"] += "-" + token(item["field_map"])[:12]
            if "pdf_sources" in item:
                row["pdf_sources"] = item["pdf_sources"]
            published_fields = columns(row)
            if original:
                source = original[0]
                if {c.id for c in published_fields} - {c.id for c in columns(source)}:
                    raise ValueError()
                for key in ("required_scope", "actions", "topic_id", "topic_label"):
                    if key in source:
                        row[key] = source[key]
                merged.remove(source)
            elif item.get("base_version") is not None:
                continue
            merged.append(row)
        return merged
    except (KeyError, ValueError, TypeError, AttributeError):
        raise Fault(503, "schema_mismatch") from None


def source_rows(pin, session, granted_scopes):
    rows = imported_rows(pin, session.workspace_id, pin.as_dict().get("material_sources", []))
    result = {}
    for row in rows:
        if row["workspace_id"] != session.workspace_id:
            continue
        scopes = {"project:read"}
        if row["adapter"] in ("ablation", "oxyacetylene", "tga"):
            scopes.add("scicrucible:read")
        if "required_scope" in row:
            scopes.add(row["required_scope"])
        if not scopes <= granted_scopes:
            continue
        key = row["topic_id"], row["id"], row["version"]
        if key in result or not all(map(identifier, key)) or row["adapter"] not in SCHEMAS:
            raise Fault(503, "schema_mismatch")
        result[key] = row
    return result


def mapped_columns(mapping, allowed):
    if not isinstance(mapping, list) or len(mapping) > 64:
        raise ValueError("字段映射最多允许 64 个性质")
    reserved = {col.id for col in (*SCHEMAS["records"], *RECORD_COLUMNS)}
    used_keys = set()
    result = []
    for entry in mapping:
        if not isinstance(entry, dict) or set(entry) != {"id","label","key","unit","basis"}:
            raise ValueError("字段映射需要 id、label、key、unit、basis")
        if any(not isinstance(v,str) or not v.strip() or v.strip()!=v or not v.isprintable() or len(v)>96 for v in entry.values()):
            raise ValueError("无效的映射文本")
        for key in ("id","key"):
            if not re.fullmatch("[A-Za-z][A-Za-z0-9_]{0,63}", entry[key]):
                raise ValueError("字段只允许 properties 下的单层 ASCII 标识")
        if entry["id"] in reserved or entry["id"] not in allowed or entry["key"] in used_keys:
            raise ValueError("字段未授权、重复或试图覆盖内置字段")
        check_public(entry)
        used_keys.add(entry["key"])
        reserved.add(entry["id"])
        result.append(Column(entry["id"],entry["key"],entry["unit"],entry["basis"],display_label=entry["label"]))
    return result


def columns(row):
    schema = SCHEMAS[row["adapter"]]
    if row["adapter"] == "records" and "fields" in row:
        schema = (*schema, *RECORD_COLUMNS, *mapped_columns(row.get("field_map", []), row["fields"]))
    allowed = row.get("fields", [col.id for col in schema])
    if not isinstance(allowed, list) or set(allowed) - {col.id for col in schema}:
        raise Fault(503, "schema_mismatch")
    return [col for col in schema if col.id in allowed]


def authorize(row, session, clock, action):
    # MaterialGrants receives only the rights explicitly exposed by this formal pin.
    # Registries are request-local. A second formal-pin lookup guards disclosure.
    fields = tuple(
        ms.Field(col.id, col.display_label or col.key, unit=col.unit, basis=col.basis) for col in columns(row)
    )
    root = Path(row["root"])
    if (
        not root.is_absolute()
        or ".." in root.parts
        or PureWindowsPath(root).drive.startswith("\\\\")
    ):
        raise Fault(503, "schema_mismatch")
    actions = frozenset(row.get("actions", ms.READ_ACTIONS))
    entry = ms.Registration(
        row["id"],
        row["version"],
        session.project_id,
        root,
        token(row["path"], row["sha256"]),
        row["sha256"],
        PARSER,
        fields,
        read_only=True,
        actions=actions,
    )
    registry = ms.MaterialRegistry([entry])
    grants = ms.MaterialGrants(now=clock)
    host = grants.bind(
        session.principal,
        session.project_id,
        session.project_binding_id,
        session.generation,
        session.grant.ownership_version,
    )
    grants.put(
        ms.Grant(
            "pin",
            session.principal,
            session.project_id,
            session.project_id,
            entry.source_id,
            entry.snapshot_id,
            entry.digest,
            PARSER,
            actions,
            frozenset(col.id for col in fields),
            session.expires_at,
            1,
        )
    )
    if action not in actions:
        raise Fault(404)
    ms.resolve_material_grant(host, entry.selector(), action, registry=registry, grants=grants)
    return entry


def read_version(row):
    body = read_bytes(Path(row["root"]), row["path"])
    if sha256(body).hexdigest() != row["sha256"]:
        raise Fault(409)
    return body


def dataset(row, coverage):
    return dict(
        id=row["id"],
        topic_id=row["topic_id"],
        label=row.get("label", row["id"]),
        version=row["version"],
        sha256=row["sha256"],
        source_type=SOURCE_TYPES[row["adapter"]],
        coverage=coverage,
    )


def numeric(column, raw, unit, basis, *, shape="point", qualifier=None):
    reason = None
    try:
        number = float(raw) if not isinstance(raw, bool) else math.nan
    except (ValueError, TypeError, OverflowError):
        number = math.nan
    if raw is None or raw == "" or shape == "missing":
        reason = "missing"
    elif shape != "point":
        reason = "interval" if shape in {"interval", "range"} else "unsupported_shape"
    elif not unit:
        reason = "unknown_unit"
    elif unit != column.unit:
        reason = "incompatible_unit"
    elif basis != column.basis:
        reason = "incompatible_basis"
    elif not math.isfinite(number):
        reason = "non_finite"
    if isinstance(raw, (list, dict, bool)) or isinstance(raw, float) and not math.isfinite(raw):
        raw = json.dumps(raw, ensure_ascii=False)
    return (
        dict(
            field_id=column.id,
            raw=raw,
            value=None if reason else number,
            unit=unit,
            basis=basis,
            qualifier=qualifier,
        ),
        reason,
    )


@dataclass
class Observation:
    record_id: str
    cells: dict
    locators: dict
    controls: dict
    kind: str = "unknown"
    review: str | None = None
    formula_row_id: str | None = None
    series_id: str | None = None
    upstream: tuple = ()
    independent_configuration: bool = False
    plot_formula: str | None = None
    citation: str | None = None
    origin: MaterialOrigin | None = None
    source_snapshot_id: str | None = None


def csv_rows(row, body, fields):
    table = csv.DictReader(io.StringIO(body.decode("utf-8-sig"), newline=""), strict=True)
    adapter = row["adapter"]
    controls = {
        "ablation": ["烧蚀方法", "时间_s", "热流_MW/m2", "温度_K"],
        "tga": ["是否等温", "氧化温度(K)", "升温速率(K/min)"],
        "oxyacetylene": ["烧蚀时间(s)", "烧蚀温度(K)"],
    }[adapter]
    required = {
        "DOI",
        "数据来源",
        *controls,
        *(col.key for col in fields),
        *(col.unit_key for col in fields if col.unit_key),
    }
    if not required.issubset(table.fieldnames or []) or len(set(table.fieldnames)) != len(
        table.fieldnames
    ):
        raise Fault(503, "schema_mismatch")
    for values in table:
        malformed = None in values or None in values.values()
        line = table.line_num
        cells = {
            col.id: numeric(
                col, values[col.key], values[col.unit_key] if col.unit_key else col.unit, col.basis
            )
            for col in fields
        }
        if malformed:
            # The two Hu2023 rows in the registered ablation table have excess cells.
            # Preserve their line identity, but avoid attributing shifted cells to a field.
            cells = {
                col.id: (numeric(col, None, col.unit, col.basis)[0], "row_width_mismatch")
                for col in fields
            }
        locators = {col.id: f"csv:line={line};column={col.key}" for col in fields}
        # The pinned classification is a curator assertion about this digest.
        kind = row.get("kind") if row.get("kind_evidence") and values["数据来源"] else None
        upstream = tuple((key, values[key]) for key in ("DOI", "数据来源") if values[key])
        yield Observation(
            str(line),
            cells,
            locators,
            {key: values[key] for key in controls},
            kind if kind in ms.KINDS else "unknown",
            upstream=upstream,
        )


def record_rows(row, body, fields):
    data = json.loads(body)
    if not isinstance(data, list):
        raise Fault(503, "schema_mismatch")
    for rec in data:
        rid = rec["record_id"]
        identity, props = rec["material_identity"], rec["properties"]
        cells, locators = {}, {}
        for col in fields:
            if col.id in {"temperature", "cu_wt_pct"}:
                prop = {"raw_value": identity.get(col.key), "unit": col.unit, "basis": col.basis}
                pointer = f"material_identity/{col.key}"
            else:
                prop = props.get(col.key, {})
                pointer = f"properties/{col.key}"
            qualifier = prop.get("qualifier")
            uncertainty = prop.get("uncertainty_text") or prop.get("uncertainty")
            if uncertainty is not None:
                qualifier = json.dumps(
                    {"qualifier": qualifier, "uncertainty": uncertainty}, ensure_ascii=False
                )
            cells[col.id] = numeric(
                col,
                prop.get("raw_value"),
                prop.get("unit"),
                prop.get("basis"),
                shape=prop.get("shape", "point"),
                qualifier=qualifier,
            )
            locators[col.id] = f"record_id={rid}#{pointer}"
        control = {
            key: identity.get(key) for key in ("temperature_K", "method", "direction", "atmosphere")
        }
        kind = rec.get("observation_kind")
        if kind not in ms.KINDS:
            kind = {"project_experiment": "experiment", "llm_mc_calculation": "theory",
                    "mp_calculation": "theory"}.get(rec.get("record_kind"), "unknown")
            if kind == "unknown" and identity.get("thermal_conductivity_source_kind") == "measured_total":
                kind = "experiment"
        upstream = (
            ("record_kind", rec["record_kind"]),
            ("source_snapshot_id", rec["source_snapshot_id"]),
            ("source_pointer", rec["source_record_locator"]["pointer"]),
        )
        if row["id"] == "alcu-aging-hardness" and "cu_wt_pct" in cells:
            for key, title in (("composition_measured_wt_pct", "实测成分原文（wt.%）"),
                               ("composition_nominal_wt_pct", "名义成分原文（wt.%）")):
                excerpt = identity.get(key)
                if isinstance(excerpt, str) and excerpt.strip():
                    upstream += ((title, excerpt),)
        thermal = row["id"] == "thermal-conductivity"
        formula = identity.get("nominal_composition")
        formula = formula.get("reported_formula") if isinstance(formula, dict) else formula
        citation = (rec.get("paired_source") or {}).get("source_url")
        snapshot = rec["source_snapshot_id"]
        origin = None
        if "origin" in identity and snapshot in row.get("pdf_sources", {}).get("snapshots", {}):
            origin = MaterialOrigin.model_validate(identity["origin"])
        yield Observation(
            rid, cells, locators, control, kind, rec.get("review_state"), upstream=upstream,
            independent_configuration=thermal and bool(rec.get("parent_composition")),
            plot_formula=formula if thermal and isinstance(formula, str) else None,
            citation=citation if thermal and isinstance(citation, str) and citation.startswith("https://doi.org/") else None,
            origin=origin, source_snapshot_id=snapshot,
        )


def theory_rows(row, body, fields):
    text = body.decode("utf-8-sig")
    rid = re.search(r"^记录：([\w.-]+)\s*$", text, re.M)
    state = re.search(r"^质量：([^；\n]+)", text, re.M)
    if not rid or "| 性质 | 原值 | 单位 | 依据 | 误差与限定 |" not in text:
        raise Fault(503, "schema_mismatch")
    values = {}
    for line, raw in enumerate(text.splitlines(), 1):
        if not raw.startswith("|"):
            continue
        cells = [cell.strip() for cell in raw.strip("|").split("|")]
        if len(cells) == 5 and cells[0] in {col.key for col in fields}:
            if cells[0] in values:
                raise Fault(503, "schema_mismatch")
            values[cells[0]] = (*cells[1:], line)
    cells, locators = {}, {}
    for col in fields:
        if col.key not in values:
            raise Fault(503, "schema_mismatch")
        value, unit, basis, limits, line = values[col.key]
        cells[col.id] = numeric(col, value, unit, json.loads(basis), qualifier=limits)
        locators[col.id] = f"record_id={rid[1]};line={line};property={col.key}"
    yield Observation(
        rid[1], cells, locators, {"计算记录": rid[1]}, "theory", state[1] if state else None
    )


def snapshot_rows(row, body, fields):
    data = json.loads(body)
    for i, item in enumerate(data["items"]):
        cells = {
            col.id: numeric(
                col, item[col.key], item["cte_unit" if col.id == "cte" else "kappa_unit"], col.basis
            )
            for col in fields
        }
        locators = {col.id: f"items[{i}].{col.key}" for col in fields}
        yield Observation(
            str(i), cells, locators, {"计算方案": "300–1500 K CTE / 1500 K GK"}, "theory"
        )


def parse(row, body, fields):
    reader = {"records": record_rows, "theory": theory_rows, "snapshot": snapshot_rows}.get(
        row["adapter"], csv_rows
    )
    rows = {}
    for obs in reader(row, body, fields):
        if not isinstance(obs.record_id, str) or not obs.record_id or obs.record_id in rows:
            raise Fault(503, "schema_mismatch")
        if "fields" in row:
            # A withheld axis must not reappear in conditions or trend grouping.
            hidden = {column.key for column in SCHEMAS[row["adapter"]] if column not in fields}
            obs.controls = {k: None if k in hidden else v for k, v in obs.controls.items()}
            obs.upstream = tuple((key, value) for key, value in obs.upstream
                                 if key in {"实测成分原文（wt.%）", "名义成分原文（wt.%）"} and "cu_wt_pct" in obs.cells)
        mapping = row.get("row_map", {}).get(obs.record_id, {})
        for key in ("formula_row_id", "series_id"):
            if key in mapping:
                if not identifier(mapping[key]):
                    raise Fault(503, "schema_mismatch")
                setattr(obs, key, mapping[key])
        if mapping.get("kind_evidence") and mapping.get("kind") in ms.KINDS:
            obs.kind = mapping["kind"]
        rows[obs.record_id] = obs
    return rows


def point_id(row, obs):
    return token(row["topic_id"], row["id"], row["version"], row["sha256"], PARSER, obs.record_id)


def ref(row, loc):
    return dict(
        source_id=row["id"],
        version=row["version"],
        sha256=row["sha256"],
        locator=loc,
        parser_version=PARSER,
    )


def details(row, obs):
    fields = [value for value, _ in obs.cells.values()]
    sources = [ref(row, locator) for locator in obs.locators.values()]
    for key, value in obs.upstream:
        if key == "source_pointer":
            if not re.fullmatch(r"/records/[0-9]+", value):
                continue
            value = "#" + value
        fields.append(
            dict(field_id=key, raw=value, value=None, unit=None, basis=None, qualifier=None)
        )
    return dict(
        id=point_id(row, obs),
        topic_id=row["topic_id"],
        formula_row_id=obs.formula_row_id,
        record_id=obs.record_id,
        kind=obs.kind,
        fields=fields,
        sources=sources,
        review_state=obs.review,
        **({"origin": obs.origin.model_dump()} if obs.origin else {}),
    )


def scope_groups(rows, fields):
    result = {}
    ordered = [None, *(col for col in fields if col.ordered)]
    for obs in rows.values():
        for scan in ordered:
            control = {k: v for k, v in obs.controls.items() if not scan or k != scan.key}
            conditions = "，".join(f"{k}={v or '待核'}" for k, v in control.items()) or "单次观测"
            scan_id = scan.id if scan else None
            if scan:
                conditions += f"，扫描量={scan.key}"
            missing = any(value in (None, "") for value in control.values())
            sid = token(control, scan_id, obs.record_id if missing else None)
            if sid not in result:
                result[sid] = (
                    dict(
                        id=sid,
                        conditions=conditions,
                        basis="同一观测的登记物性口径",
                        scan_field=scan_id,
                    ),
                    [],
                )
            result[sid][1].append(obs)
    return result


class BrowseOption(Public):
    id: Id
    label: str
    count: Count


class BrowseFilter(Public):
    id: Id
    label: str
    options: list[BrowseOption]


class BrowseDescription(Description):
    filters: list[BrowseFilter]


def browse_values(obs):
    values = {}
    if "temperature" in obs.cells:
        temperature = obs.cells["temperature"][0]
        if temperature["value"] is not None:
            number = str(temperature["value"]).removesuffix(".0")
            values["temperature"] = f'{number} {temperature["unit"]}'
    method = obs.controls.get("method") or obs.controls.get("烧蚀方法")
    upstream = dict(obs.upstream)
    source = upstream.get("DOI") or upstream.get("source_snapshot_id")
    for name, value in (("method", method), ("source", source)):
        if isinstance(value, str) and value.strip():
            values[name] = value
    return values


def browse_options(row, observations):
    options = {name: {} for name in BROWSE_FILTERS}
    identity = (row["topic_id"], row["id"], row["version"], row["sha256"])
    for obs in observations.values():
        for name, label in browse_values(obs).items():
            key = token("browse-filter", identity, name, label)
            option, records = options[name].setdefault(
                key, (dict(id=key, label=label), set())
            )
            records.add(obs.record_id)
    return options


def describe_browse(data, options):
    data["filters"] = [
        dict(id=name, label=BROWSE_FILTERS[name], options=[])
        for name, choices in options.items()
        if choices
    ]
    remaining = LIMIT - len(JSONResponse(data).body) - 100
    for group in data["filters"]:
        choices = options[group["id"]].values()
        for option, records in sorted(choices, key=lambda item: item[0]["label"]):
            public = option | {"count": len(records)}
            size = len(JSONResponse(public).body) + 1
            if size > remaining:
                data["coverage"] = cover("partial", "filter_limit")
                break
            remaining -= size
            group["options"].append(public)
    data["filters"] = [group for group in data["filters"] if group["options"]]


def chart_browse(row, entry, fields, observations, params):
    filters = {key.removeprefix("filter_"): params[key] for key in sorted(BROWSE_FILTER_PARAMS & params.keys())}
    selected = observations.keys()
    if filters:
        options = browse_options(row, observations)
        for name, key in filters.items():
            if key not in options[name]:
                raise Fault(400)
            selected = selected & options[name][key][1]
    scope = dict(
        id=token("browse", row["sha256"], filters),
        conditions="各观测条件独立，见来源记录",
        basis="按登记物性及单位浏览",
        scan_field=None,
    )
    rows = [obs for key, obs in observations.items() if key in selected]
    if row["id"] == "thermal-conductivity" and {params["x"], params["y"]} == {"thermal_conductivity", "linear_expansion_avg"}:
        rows = [obs for obs in rows if not obs.independent_configuration]
    return chart(row, entry, fields, {scope["id"]: (scope, rows)}, params | {"scope_id": scope["id"]})


def public_artifacts(row, read_target):
    """Cards have public metadata and optionally a separately authorized project target."""
    cards = row.get(
        "artifacts", [dict(id=row["id"], title=row.get("label", row["id"]), version=row["version"])]
    )
    return [
        dict(
            id=card["id"],
            title=card["title"],
            version=card["version"],
            source={
                k: v
                for k, v in ref(row, card.get("locator", "dataset")).items()
                if k != "parser_version"
            },
            target=read_target(card["target"]) if card.get("target") else None,
        )
        for card in cards
    ]


def _select_points(series, limit):
    """Proportional quotas per nonempty series, with deterministic in-series spacing."""
    total = sum(group["total"] for group in series)
    if total <= limit:
        return series
    result = []
    remaining = limit
    for index, group in enumerate(series):
        n = group["total"]
        reserve = min(remaining, len(series) - index - 1)
        quota = min(remaining - reserve, n, max(1, round(remaining * n / total)))
        points = group["points"]
        picked = [points[i * (n - 1) // max(1, quota - 1)] for i in range(quota)]
        result.append(group | {"points": picked, "returned": len(picked)})
        total -= n
        remaining -= quota
    return result


def chart(row, entry, fields, groups, params):
    mode, x, y = (params[k] for k in ("mode", "x", "y"))
    scope, observations = groups.get(params["scope_id"], (None, []))
    if scope is None or mode not in MODES:
        raise Fault(400)
    axes = {col.id: col.axis(scope["conditions"]) for col in fields}
    if x not in axes or (scope["scan_field"] and x != scope["scan_field"]):
        raise Fault(400)
    if mode == "trend" and (not axes[x]["ordered"] or scope["scan_field"] != x):
        raise Fault(400)
    if mode == "histogram":
        bins = params.get("bins", "10")
        if y not in {"count", "fraction"} or not re.fullmatch(r"[1-9][0-9]?|100", bins):
            raise Fault(400)
        ay = dict(
            id=y,
            label="观测数" if y == "count" else "本系列有效观测占比",
            unit="条" if y == "count" else "1",
            basis="本系列全部有效观测",
            conditions=scope["conditions"],
            numeric=True,
            ordered=False,
            roles=["y"],
        )
    else:
        if "bins" in params or y not in axes or x == y:
            raise Fault(400)
        ay = axes[y]
    reasons = Counter()
    series = {}
    hist_rows = {}
    # A missing x within a group leaves its position unknown and precludes a continuous trend.
    trend_breaks = Counter()
    missing_x = set()

    def series_key(obs):
        if (
            not obs.series_id
            or not obs.formula_row_id
            or any(
                value is None or value == ""
                for key, value in obs.controls.items()
                if key != axes[x]["label"]
            )
        ):
            return (obs.kind, obs.record_id)
        return (obs.kind, obs.formula_row_id, obs.series_id)

    if mode == "trend":
        missing_x = {series_key(obs) for obs in observations if obs.cells[x][0]["value"] is None}
        observations = sorted(
            observations,
            key=lambda obs: (
                series_key(obs),
                obs.cells[x][0]["value"] if obs.cells[x][0]["value"] is not None else math.inf,
                obs.record_id,
            ),
        )
    for obs in observations:
        if obs.kind not in ms.KINDS:
            reasons["unknown_source"] += 1
            continue
        values = {k: v["value"] for k, (v, _) in obs.cells.items()}
        axis_reasons = {k: r for k, (_, r) in obs.cells.items() if r}
        raw_row = dict(
            id=obs.record_id,
            formula="",
            compositionText="",
            kind=obs.kind,
            values=values,
            axisReasons=axis_reasons,
        )
        selected = ms.select_axis_values(raw_row, x, None if mode == "histogram" else y)
        if not selected["eligible"]:
            reasons[selected["reason"]] += 1
            if mode == "trend":
                trend_breaks[series_key(obs)] += 1
            continue
        group = series.setdefault(
            obs.kind,
            dict(
                id=obs.kind,
                kind=obs.kind,
                label="实验" if obs.kind == "experiment" else "理论",
                basis=axes[x if mode == "histogram" else y]["basis"],
                total=0,
                returned=0,
                points=[],
                bins=[],
            ),
        )
        group["total"] += 1
        if mode == "histogram":
            hist_rows[obs.record_id] = {"row": raw_row}
        else:
            pid = point_id(row, obs)
            segment = pid
            if mode == "trend":
                key = series_key(obs)
                if key not in missing_x:
                    segment = token(key, trend_breaks[key], scope["id"], x, y)
            group["points"].append(
                dict(
                    id=pid,
                    topic_id=row["topic_id"],
                    formula_row_id=obs.formula_row_id,
                    **({"temperature_K": values["temperature"]} if row["id"] == "thermal-conductivity"
                       and values.get("temperature") is not None else {}),
                    **({"formula": obs.plot_formula} if obs.plot_formula else {}),
                    **({"citation": obs.citation} if obs.citation else {}),
                    x=selected["x"],
                    y=selected["y"],
                    segment=segment,
                    sources=[ref(row, obs.locators[x]), ref(row, obs.locators[y])],
                )
            )
            group["returned"] += 1

    if hist_rows:
        descriptor = {
            "verification": {"state": "complete"},
            "fields": [c.public() for c in entry.fields],
        }
        source = ms.MaterialSource(entry.selector(), descriptor, hist_rows)
        aggregate = source.aggregate(type="histogram", x=x, bins=int(bins), groupBy="kind")
        for grouped in aggregate["groups"]:
            group = series.get(grouped["key"])
            if group:
                group["bins"] = [
                    dict(lo=b["lo"], hi=b["hi"], count=b["n"], fraction=b["n"] / group["total"])
                    for b in grouped["bins"]
                ]
                group["returned"] = len(group["bins"])
    valid = sum(group["total"] for group in series.values())
    payload = dict(
        mode=mode,
        x=x,
        y=y,
        topic_id=row["topic_id"],
        dataset_id=row["id"],
        version=row["version"],
        scope=scope,
        axis_x=axes[x],
        axis_y=ay,
        coverage=cover()
        if valid
        else cover("zero_match", "all_excluded" if observations else "no_match"),
        matched=len(observations),
        valid=valid,
        excluded=[dict(reason=r, count=n) for r, n in sorted(reasons.items())],
        series=list(series.values()),
        sampled=False,
        method=None,
    )
    if mode != "histogram" and valid:
        budget = min(valid, 5000)
        complete = list(series.values())
        while True:
            payload.update(
                series=_select_points(complete, budget),
                sampled=budget < valid,
                method="stratified_even_spacing_v1" if budget < valid else None,
            )
            size = len(JSONResponse(payload).body)
            if size <= LIMIT:
                break
            if not budget:
                raise Fault(413)
            budget = min(budget - 1, budget * LIMIT // size)
    return payload


SELECTORS = {"topic_id", "dataset_id", "version"}
PARAMETERS = {
    "datasets": (set(), {"topic_id"}),
    "describe": (SELECTORS, set()),
    "point": (SELECTORS | {"point_id"}, set()),
    "source-pdf": (SELECTORS | {"point_id"}, set()),
    "chart": (SELECTORS | {"scope_id", "mode", "x", "y"}, {"bins"}),
}


def prepare_datasets(queries, session, pid, view, params):
    if view not in PARAMETERS:
        raise Fault(404)
    required, optional = PARAMETERS[view]
    browse = params.get("view_mode") == "browse"
    if browse and view == "describe":
        required = required | {"view_mode"}
    elif browse and view == "chart":
        if params.get("mode") != "scatter":
            raise Fault(400)
        required = (required - {"scope_id"}) | {"view_mode"}
        optional = BROWSE_FILTER_PARAMS
    if not required <= params.keys() <= required | optional or not all(
        identifier(v) for v in params.values()
    ):
        raise Fault(400)

    def resolve():
        return queries.resolveSnapshot(session, pid, None, "materials")

    from .queries import effective_scopes

    state = resolve()
    scoped = effective_scopes(session, state)
    checked = []
    target_checks = []
    document_ids = None
    pdf_source = None
    source_files = {
        entry.get("sha256")
        for entry in state.pin.as_dict().get("material_sources", [])
        if isinstance(entry, dict)
    }

    def read_target(target):
        nonlocal document_ids
        try:
            kind, path, digest = target["kind"], target["path"], target["sha256"]
            if (
                target.get("required_scope", "project:read") not in scoped
                or digest in source_files
                or not ms.DIGEST.fullmatch(digest)
            ):
                return None
            root = project_root(state.pin)
            relative = "/".join(checked_parts(path))
            rid = path_id(relative)
            if kind == "document":
                if document_ids is None:
                    listing, confirm = queries.prepare_project_file(session, pid, "documents", None)
                    confirm()
                    document_ids = {
                        item["doc_id"]
                        for item in json.loads(listing.body)["items"]
                        if not item["too_large"]
                    }
                if rid not in document_ids:
                    return None
                resp, confirm = queries.prepare_project_file(session, pid, "documents", relative)
                body = json.loads(resp.body)["text"].encode("utf-8")
            elif kind in {"artifact", "registered_pdf"}:
                resp, confirm = queries.prepare_project_file(session, pid, "asset", rid)
                body = resp.body
                if kind == "registered_pdf" and resp.headers["content-type"] != "application/pdf":
                    return None
            else:
                return None
            if sha256(body).hexdigest() != digest:
                return None
            confirm()
            target_checks.append((root, relative, digest, confirm))
            return dict(kind=kind, id=rid, version=target["version"])
        except (Fault, Rejection, ValueError, KeyError, TypeError):
            return None

    def load(row):
        raw = read_version(row)
        checked.append(row)
        return parse(row, raw, columns(row))

    try:
        registered = source_rows(state.pin, session, scoped)
        topics = {
            t: r.get("topic_label", t)
            for (t, _, _), r in registered.items()
            if "sources" in r.get("actions", ms.READ_ACTIONS)
        }
        if view == "datasets":
            selected = params.get("topic_id")
            if selected is None and len(topics) == 1:
                selected = next(iter(topics))
            if selected is not None and selected not in topics:
                raise Fault(404)
            datasets, artifacts = [], []
            for (topic, _, _), row in registered.items():
                if topic != selected or "sources" not in row.get("actions", ms.READ_ACTIONS):
                    continue
                try:
                    authorize(row, session, queries.clock, "sources")
                    if "describe" not in row.get("actions", ms.READ_ACTIONS):
                        cov = cover("partial", "metadata_only")
                    else:
                        authorize(row, session, queries.clock, "describe")
                        items = load(row)
                        cov = cover() if items else cover("zero_match", "empty_table")
                        artifacts.extend(public_artifacts(row, read_target))
                except (
                    Fault,
                    ms.MaterialError,
                    ValueError,
                    KeyError,
                    TypeError,
                    AttributeError,
                    csv.Error,
                ) as exc:
                    cov = cover(
                        "partial",
                        "schema_mismatch"
                        if isinstance(exc, Fault) and exc.code == "schema_mismatch"
                        else "unreadable",
                    )
                datasets.append(dataset(row, cov))
            any_failed = any(d["coverage"]["status"] == "partial" for d in datasets)
            data = dict(
                topics=[dict(id=t, label=label) for t, label in topics.items()],
                selected_topic_id=selected,
                datasets=datasets,
                artifacts=artifacts,
                coverage=cover("partial", "unreadable")
                if any_failed
                else (cover() if topics else cover("no_source", "unbound")),
            )
        else:
            key = params["topic_id"], params["dataset_id"], params["version"]
            if key not in registered:
                raise Fault(404)
            row = registered[key]
            entry = authorize(
                row,
                session,
                queries.clock,
                {"describe": "describe", "chart": "aggregate", "point": "get", "source-pdf": "get"}[view],
            )
            observations = load(row)
            fields = columns(row)
            if view in {"point", "source-pdf"}:
                obs = next((o for o in observations.values() if point_id(row, o) == params["point_id"]), None)
                if obs is None:
                    raise Fault(404)
                if view == "point":
                    data = details(row, obs)
                else:
                    if obs.origin is None:
                        raise Fault(404)
                    catalog = row["pdf_sources"]
                    pdf_source = catalog, catalog["snapshots"][obs.source_snapshot_id]
            elif browse and view == "chart":
                data = chart_browse(row, entry, fields, observations, params)
            else:
                groups = {} if browse else scope_groups(observations, fields)
                if view == "describe":
                    cov = cover() if observations else cover("zero_match", "empty_table")
                    data = dict(
                        dataset=dataset(row, cov),
                        fields=[col.axis() for col in fields],
                        scopes=[],
                        artifacts=public_artifacts(row, read_target),
                        coverage=cov,
                    )
                    if browse:
                        describe_browse(data, browse_options(row, observations))
                    # Prioritize broad scan scopes over many individual fixed-condition slices.
                    # Measure UTF-8 JSON so describe remains usable for a 5001-temperature scan.
                    remaining = LIMIT - len(JSONResponse(data).body) - 100
                    for scope, _ in sorted(groups.values(), key=lambda item: -len(item[1])):
                        size = len(JSONResponse(scope).body) + 1
                        if size > remaining:
                            data["coverage"] = cover("partial", "scope_limit")
                            break
                        remaining -= size
                        data["scopes"].append(scope)
                else:
                    data = chart(row, entry, fields, groups, params)
        if pdf_source is None:
            check_public(data)
            response = JSONResponse(data)
            contract = {
                "datasets": Datasets,
                "describe": BrowseDescription if browse else Description,
                "chart": Chart,
                "point": PointDetail,
            }[view]
            contract.model_validate_json(response.body)
        else:
            body = registered_pdf(*pdf_source, return_bytes=True)
            if not body.startswith(b"%PDF-"):
                raise Fault(404)
            response = Response(body, media_type="application/pdf", headers={
                "Content-Disposition": 'inline; filename="source.pdf"',
                "Cross-Origin-Resource-Policy": "same-origin",
            })
    except ms.MaterialError as exc:
        raise Fault(403 if exc.code == "ACCESS_DENIED" else 503) from None
    except (ValueError, KeyError, TypeError, AttributeError, csv.Error):
        raise Fault(503, "schema_mismatch") from None
    if pdf_source is None and len(response.body) > LIMIT:
        raise Fault(413)

    def recheck():
        if queries.registry.resolve(pid, session.grant.ownership_version) != state.pin:
            raise Fault(409, "BINDING_CHANGED")
        for root, relative, digest, confirm in target_checks:
            if sha256(read_bytes(root, relative)).hexdigest() != digest:
                raise Fault(409)
            confirm()
        for row in checked:
            read_version(row)
        fresh = resolve()
        if fresh.pin != state.pin:
            raise Fault(409, "BINDING_CHANGED")
        if effective_scopes(session, fresh) != scoped:
            raise Fault(403)
        if queries.registry.resolve(pid, session.grant.ownership_version) != fresh.pin:
            raise Fault(409, "BINDING_CHANGED")
        if view in {"point", "source-pdf"} and source_rows(fresh.pin, session, scoped).get(key) != row:
            raise Fault(409, "BINDING_CHANGED")
        if pdf_source is None:
            check_literals(response.body, state.reads, fresh.reads)
        else:
            registered_pdf(*pdf_source)

    return response, recheck
