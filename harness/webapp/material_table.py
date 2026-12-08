"""Read the standard material table from authorized material snapshots."""

import csv
import json
import re

from starlette.responses import JSONResponse

from harness.services.workbench_material_sources import READ_ACTIONS, MaterialError

from .contracts import Fault, check_literals, check_public
from .dataset_adapters import (
    BROWSE_FILTER_PARAMS,
    SELECTORS,
    authorize,
    browse_options,
    columns,
    identifier,
    parse,
    point_id,
    read_version,
    source_rows,
    token,
)
from .knowledge import decode_cursor, encode_cursor
from .queries import effective_scopes

PAGE_SIZE = 25
LABELS = {
    "vickers_hardness": "维氏硬度",
    "vickers_hardness_vhn": "维氏硬度",
    "cu_wt_pct": "铜含量",
    "aging_time": "时效时间",
    "aging_temperature": "时效温度",
    "mass_rate": "质量烧蚀率",
    "mass_rate_area": "单位面积质量烧蚀率",
    "linear_rate": "线烧蚀率",
    "duration": "时间",
    "kp": "抛物线氧化速率常数",
    "cte": "热膨胀系数",
    "kappa_nominal": "名义温度热导率",
    "kappa_actual": "实际温度热导率",
    "kappa_lattice_derived": "实验推算晶格热导率",
    "temperature": "温度",
    "thermal_conductivity": "热导率",
    "specific_heat": "比热容",
    "density": "密度",
    "porosity": "孔隙率",
    "thermal_diffusivity": "热扩散率",
    "linear_expansion_avg": "平均线膨胀系数",
}


def reported_formula(identity):
    """Use the source's reported bulk formula, preserving original stoichiometry."""
    for key in ("measured_composition", "nominal_composition"):
        formula = identity.get(key)
        if isinstance(formula, dict):
            formula = formula.get("reported_formula")
        if not isinstance(formula, str):
            continue
        formula = formula.strip()
        if not formula or len(formula) > 220 or any(ord(char) < 32 for char in formula):
            continue
        try:
            check_public(formula)
        except ValueError:
            continue
        return formula
    return None


def composition_text(dataset, rec):
    identity = rec.get("material_identity", {})
    if dataset == "alcu-aging-hardness":
        from .alloy_composition import alloy_composition
        return alloy_composition(identity)
    if dataset == "ablation-experiments":
        from .ablation_composition import ablation_composition
        return ablation_composition(rec)
    if dataset == "thermal-conductivity" and not reported_formula(identity):
        counts = identity.get("actual_composition")
        if isinstance(counts, dict) and counts and all(
            re.fullmatch(r"[A-Z][a-z]?", key) and type(n) is int and n > 0 for key, n in counts.items()
        ):
            return "模拟晶胞原子数：" + "，".join(f"{key} {n}" for key, n in counts.items())
        label = re.fullmatch(r"Zhang2020 Ca_xBa_\(1-x\)ZrO3 x=(0\.\d+)", str(identity.get("label", "")))
        if label:
            return f"CaₓBa₁₋ₓZrO₃（x = {label[1]}，原文样品标注）"
    return None


def prepare_table_sources(queries, session, pid, params):
    if params:
        raise Fault(400)

    def resolve():
        return queries.resolveSnapshot(session, pid, None, "materials")

    state = resolve()
    scopes = effective_scopes(session, state)
    items = []
    for row in source_rows(state.pin, session, scopes).values():
        actions = row.get("actions", READ_ACTIONS)
        if not {"query", "sources"}.issubset(actions):
            continue
        try:
            authorize(row, session, queries.clock, "sources")
        except (Fault, MaterialError):
            continue
        items.append(
            {
                **{key: row[key] for key in ("id", "topic_id", "version")},
                "label": row.get("label", row["id"]),
                "topic": row.get("topic_label", row["topic_id"]),
                "preferred": row["adapter"] == "records",
            }
        )
    items.sort(
        key=lambda item: (not item["preferred"], item["topic"], item["label"], item["version"])
    )
    check_public(items)
    response = JSONResponse({"items": items})

    def recheck():
        fresh = resolve()
        if fresh.pin != state.pin or effective_scopes(session, fresh) != scopes:
            raise Fault(409, "BINDING_CHANGED")
        check_literals(response.body, state.reads, fresh.reads)

    return response, recheck


def prepare_material_table(queries, session, pid, params):
    if (
        params.keys() - (SELECTORS | BROWSE_FILTER_PARAMS | {"cursor", "sort", "order", "kind"})
        or (SELECTORS & params.keys() and not params.keys() >= SELECTORS)
        or not all(identifier(v) for k, v in params.items() if k != "cursor")
        or params.get("kind", "experiment") not in {"experiment", "theory"}
        or params.get("order", "asc") not in {"asc", "desc"}
    ):
        raise Fault(400)

    def resolve():
        return queries.resolveSnapshot(session, pid, None, "materials")

    state = resolve()
    scopes = effective_scopes(session, state)
    registered = {
        key: row
        for key, row in source_rows(state.pin, session, scopes).items()
        if "query" in row.get("actions", READ_ACTIONS)
    }
    explicit = params.keys() >= SELECTORS
    key = tuple(params[k] for k in ("topic_id", "dataset_id", "version")) if explicit else None
    defaults = [source for source in registered.values() if source["adapter"] == "records"]
    row = registered.get(key) if explicit else defaults[0] if len(defaults) == 1 else None
    if row is None and "cursor" in params:
        raise Fault(409, "STALE_READ")
    data = {
        "dataset": None,
        "columns": [],
        "rows": [],
        "next_cursor": None,
    }
    if row is not None:
        try:
            authorize(row, session, queries.clock, "query")
        except MaterialError as exc:
            raise Fault(403 if exc.code == "ACCESS_DENIED" else 503) from None
        fields = columns(row)
        sort = params.get("sort")
        field_ids = {field.id for field in fields}
        if sort is not None and sort not in field_ids:
            raise Fault(400)
        try:
            raw = read_version(row)
            observations = parse(row, raw, fields)
            source_records = {}
            identities = {}
            if row["adapter"] == "records":
                source_records = {rec["record_id"]: rec for rec in json.loads(raw)}
                identities = {rid: rec["material_identity"] for rid, rec in source_records.items()}
            elif row["adapter"] == "snapshot":
                identities = {
                    str(i): {"nominal_composition": item.get("formula_nominal")}
                    for i, item in enumerate(json.loads(raw)["items"])
                }
        except (OSError, ValueError, KeyError, TypeError, AttributeError, csv.Error):
            raise Fault(503, "MATERIAL_TABLE_UNAVAILABLE") from None
        options = browse_options(row, observations)
        picked = set(observations)
        for name in BROWSE_FILTER_PARAMS & params.keys():
            group = options[name.removeprefix("filter_")]
            if params[name] not in group:
                raise Fault(409, "STALE_READ")
            picked &= group[params[name]][1]
        available_kinds = sorted({observations[rid].kind for rid in picked} & {"experiment", "theory"})
        records = []
        for rid, obs in observations.items():
            if rid not in picked or ("kind" in params and obs.kind != params["kind"]):
                continue
            formula = reported_formula(identities.get(rid, {}))
            records.append(
                {
                    "id": point_id(row, obs),
                    "composition": formula,
                    "composition_text": composition_text(row["id"], source_records[rid]) if rid in source_records else None,
                    "formula": formula,
                    "kind": obs.kind,
                    **({"value_notes": {"thermal_conductivity": "晶格分量"}}
                       if row["id"] == "thermal-conductivity" and
                       "kappa_lattice_derived" in source_records.get(rid, {}).get("properties", {}) else {}),
                    "values": {f.id: obs.cells[f.id][0]["value"] for f in fields},
                }
            )
        records.sort(key=lambda record: record["id"])
        if sort is not None:
            present = [record for record in records if record["values"][sort] is not None]
            present.sort(
                key=lambda record: record["values"][sort], reverse=params.get("order") == "desc"
            )
            records = present + [record for record in records if record["values"][sort] is None]
        snapshot = token(state.pin.revision, row["version"], row["sha256"])
        scope = json.dumps(
            [
                "materials-table",
                pid,
                session.generation,
                {k: params[k] for k in sorted(params) if k != "cursor"},
            ]
        ).encode()
        start = 0
        if "cursor" in params:
            try:
                version, start = decode_cursor(session, scope, params["cursor"])
            except Fault:
                raise Fault(409, "STALE_READ") from None
            if version != snapshot or type(start) is not int or not 0 <= start < len(records):
                raise Fault(409, "STALE_READ")
        end = start + PAGE_SIZE
        data = {
            "dataset": {k: row[k] for k in ("topic_id", "id", "version")},
            "columns": [
                {"id": f.id, "label": ("烧蚀温度" if row["id"] == "ablation-experiments" and f.id == "temperature" else f.display_label or LABELS.get(f.id, f.key)), "unit": f.unit} for f in fields
            ],
            "rows": records[start:end],
            "available_kinds": available_kinds,
            "total_count": len(records),
            "formula_count": sum(bool(item["formula"]) for item in records),
            "composition_count": sum(bool(item["composition_text"] or item["formula"]) for item in records),
            "next_cursor": encode_cursor(session, scope, snapshot, end)
            if end < len(records)
            else None,
        }
    check_public(data)
    response = JSONResponse(data)

    def recheck():
        fresh = resolve()
        if fresh.pin != state.pin or effective_scopes(session, fresh) != scopes:
            raise Fault(409, "BINDING_CHANGED")
        if row is not None:
            read_version(row)
        check_literals(response.body, state.reads, fresh.reads)

    return response, recheck
