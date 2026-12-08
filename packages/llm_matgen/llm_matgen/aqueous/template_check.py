"""分子模板的键、几何与电荷检查。坐标和范围的单位均为 Å，原子编号从 1 开始。"""
import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import sysconfig

from ase.data import atomic_numbers, covalent_radii
import numpy as np
from pymatgen.core import Element, Molecule

from llm_matgen import __version__
from llm_matgen.aqueous import has_source_text
from llm_matgen.mof.fragment_ops import sdf_template
from llm_matgen.mof.graph import pair_limits
from llm_matgen.mof.ledger import sdf_charges


# 以下元素的 r2/r3（pm）已逐项核对作者原表；限 JSON 显式声明的双键、三键。
_MULTIPLE_PM = {
    "B": (78, 73), "C": (67, 60), "N": (60, 54), "O": (57, 53),
    "F": (59, 53), "Si": (107, 102), "P": (102, 94), "S": (94, 95),
    "Cl": (95, 93), "Ni": (101, 101), "U": (134, 118),
}
_SINGLE_SOURCE = "ASE covalent_radii，Cordero 等，Dalton Trans. (2008)，DOI:10.1039/B801115J"
_MULTIPLE_SOURCE = (
    "Pyykkö & Atsumi (2009), Fig. 3，作者原表 r2/r3，核对日期 2026-11-23。"
    "双键 DOI:10.1002/chem.200901472；三键 DOI:10.1002/chem.200401299。"
    "https://citeseerx.ist.psu.edu/document?doi=536ea6c0e49b5d45b5056e4959397f9f765e4ec4&repid=rep1&type=pdf"
)


def _key(atoms, size):
    if (not isinstance(atoms, (list, tuple)) or len(atoms) != 2
            or any(type(i) is not int or not 1 <= i <= size for i in atoms)
            or atoms[0] == atoms[1]):
        raise ValueError(f"无效的键端点：{atoms}")
    return tuple(sorted(atoms))


def _load(path):
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    ext = path.suffix.lower()
    sdf_orders = None
    if ext == ".sdf":
        symbols, coords, pairs = sdf_template(path)
        n = len(symbols)
        if sum(line.strip() == "$$$$" for line in lines) > 1:
            raise ValueError("请提供单个分子记录")
        charge = sum(sdf_charges(lines, n))
        sdf_orders = {}
        for k, (i, j) in enumerate(pairs):
            key = _key([i+1, j+1], n)
            if key in sdf_orders:
                raise ValueError(f"SDF 含重复键 {key}")
            sdf_orders[key] = int(lines[4+n+k][6:9])
    elif ext == ".xyz":
        count = int(lines[0])
        atoms = [line.split() for line in lines[2:] if line.strip()]
        if len(atoms) != count or any(len(row) < 4 for row in atoms):
            raise ValueError("XYZ 原子数或坐标列不完整")
        symbols = [row[0] for row in atoms]
        coords = [[float(v) for v in row[1:4]] for row in atoms]
        # 普通 XYZ 无标准电荷字段；只接受注释行显式提供的值。
        meta = json.loads(lines[1]) if lines[1].lstrip().startswith("{") else {}
        charge = meta.get("formal_charge")
    elif ext in (".mson", ".json"):
        data = json.loads("\n".join(lines))
        mol = Molecule.from_dict(data)
        symbols = [s.specie.symbol for s in mol]
        coords = mol.cart_coords
        charge = data.get("charge")
        if type(charge) is float and charge.is_integer():
            charge = int(charge)
    else:
        raise ValueError("模板只支持 XYZ、SDF V2000 或 MSON 分子")
    coords = np.asarray(coords, dtype=float)
    if not symbols or coords.shape != (len(symbols), 3) or not np.isfinite(coords).all():
        raise ValueError("分子为空或坐标无效")
    for symbol in symbols:
        if symbol not in atomic_numbers or not Element.is_valid_symbol(symbol):
            raise ValueError(f"未知元素 {symbol}")
    return symbols, coords, charge, sdf_orders


def metadata_for(path, metadata_path=None):
    path = Path(path)
    if metadata_path:
        return Path(metadata_path)
    if path.suffix.lower() == ".json":
        return path.with_suffix(".metadata.json")
    return path.with_suffix(".json")


def _reference_catalog():
    relative = Path("references/template-bond-ranges-v1.json")
    shared = Path("share/llm-matgen") / relative
    root = Path(__file__).resolve().parents[2]
    for path in (root / shared, root / relative, root / f"llm_matgen-{__version__}.data/data" / shared,
                 Path(sysconfig.get_path("data")) / shared):
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    raise ValueError("缺少随包分发的模板参考范围表")


def _reference_bonds(meta, symbols, catalog):
    result = {}
    for row in meta["bonds"]:
        key = _key(row["atoms"], len(symbols))
        if key in result:
            raise ValueError(f"重复的参考键 {key}")
        order = row.get("order", 1)
        if type(order) is not int or order not in (1, 2, 3):
            raise ValueError(f"参考键 {key} 的键级须为 1、2 或 3")
        ref_id = row.get("reference_id")
        entry = None
        if "reference_id" in row:
            if not isinstance(ref_id, str) or ref_id not in catalog["ranges"]:
                raise ValueError(f"参考键 {key} 的集中参考条目不存在：{ref_id}")
            entry = catalog["ranges"][ref_id]
            pair = sorted(symbols[i-1] for i in key)
            if sorted(entry["elements"]) != pair or entry["order"] != order:
                raise ValueError(f"参考键 {key} 与集中条目 {ref_id} 的元素或键级不符")

        # 只有 ID 时直接读集中值。有自填值时逐项核对，保留有出处的不同值供初查。
        supplied = "range_A" in row or "source" in row
        data = row if supplied or entry is None else entry
        span, source = data.get("range_A"), data.get("source")
        if (not isinstance(span, list) or len(span) != 2
                or any(type(v) not in (int, float) or not np.isfinite(v) for v in span)
                or not 0 < span[0] <= span[1] or not has_source_text(source)):
            raise ValueError(f"参考键 {key} 缺少有效范围或出处")
        central = entry is not None and span == entry["range_A"] and source == entry["source"]
        result[key] = dict(row, range_A=span, source=source,
                           reference_id=ref_id if central else None,
                           reference_origin="central" if central else "template",
                           reference_status="verified" if central and entry["status"] == "verified" else "pending")
    return result


def check_template(path, metadata_path=None):
    path = Path(path)
    metadata_path = metadata_for(path, metadata_path)
    if not metadata_path.is_file():
        raise ValueError(f"缺少模板说明 {metadata_path}")
    try:
        meta = json.loads(metadata_path.read_text(encoding="utf-8-sig"))
        symbols, xyz, charge, sdf = _load(path)
        catalog = _reference_catalog()
        refs = _reference_bonds(meta, symbols, catalog)
        expected_formula = meta["formula"]
        expected_charge = meta["formal_charge"]
        expected_coord = meta["coordination"]
    except (TypeError, AttributeError, KeyError, IndexError) as exc:
        raise ValueError(f"模板或说明的格式无效：{exc}") from exc
    if (not isinstance(expected_formula, dict) or not expected_formula
            or any(not Element.is_valid_symbol(s) or type(n) is not int or n < 1
                   for s, n in expected_formula.items()) or type(expected_charge) is not int):
        raise ValueError("说明必须声明整数形式电荷与正整数元素计数")
    if not isinstance(expected_coord, dict):
        raise ValueError("coordination 应为中心原子编号到配位数的映射")
    if type(meta.get("complete_bonds", False)) is not bool:
        raise ValueError("complete_bonds 必须是布尔值")

    violations = []
    formula = dict(Counter(symbols))
    verified = bool(refs) and all(ref["reference_status"] == "verified" for ref in refs.values())
    set_id = meta.get("reference_set_id")
    if "reference_set_id" in meta:
        entry = catalog.get("zero_bond_species", {}).get(set_id) if isinstance(set_id, str) else None
        if (len(symbols) != 1 or not entry or entry["formula"] != formula
                or entry["formal_charge"] != charge):
            raise ValueError(f"单原子模板与集中参考条目 {set_id} 不符")
        verified = entry["status"] == "verified"
    if formula != expected_formula:
        violations.append({"rule": "formula", "actual": formula, "expected": expected_formula})
    if type(charge) is not int or charge != expected_charge:
        violations.append({"rule": "formal_charge", "actual": charge, "expected": expected_charge})

    elements = [Element(s) for s in symbols]
    radii = [float(covalent_radii[e.Z]) for e in elements]
    degree = Counter()
    bonds = []
    borderline = []
    for i, j in combinations(range(len(symbols)), 2):
        key = (i+1, j+1)
        ref = refs.get(key, {})
        sdf_order = sdf.get(key) if sdf is not None else None
        # SDF 只登记连接关系。键级只能由模板说明逐键显式给出。
        order = ref.get("order", 1)
        order_source = "metadata" if "order" in ref else "single_default"
        d = float(np.linalg.norm(xyz[i] - xyz[j]))
        limit, width = pair_limits(elements[i], elements[j], radii[i]+radii[j])
        inferred = d < limit-width
        near_limit = abs(d-limit) <= width
        if near_limit:
            borderline.append({"atoms": list(key), "distance_A": d, "threshold_A": limit})
        if inferred:
            degree[i+1] += 1
            degree[j+1] += 1
        if not (inferred or ref or sdf_order is not None):
            continue

        if order == 1:
            r = [radii[i], radii[j]]
            radius_source = _SINGLE_SOURCE
        else:
            try:
                r = [_MULTIPLE_PM[symbols[k]][order-2]/100 for k in (i, j)]
            except KeyError as exc:
                raise ValueError(f"缺少 {exc.args[0]} 的 {order} 重键共价半径；请先核对来源") from exc
            radius_source = _MULTIPLE_SOURCE
        floor = 0.75*sum(r)
        span = ref.get("range_A")
        failures = []
        range_ok = None if span is None else span[0] <= d <= span[1]
        if range_ok is False:
            failures.append("reference_range")
        if d < floor:
            failures.append("short_radius_floor")
        if not inferred:
            failures.append("borderline_expected_bond" if near_limit else "long_missing_bond")
        if ((meta.get("complete_bonds") and key not in refs)
                or (sdf is not None and sdf_order is None)):
            failures.append("unexpected_bond")
        row = dict(atoms=list(key), elements=[symbols[i], symbols[j]], distance_A=d,
                   status="fail" if failures else "pass", inferred=inferred, order=order, order_source=order_source, radii_A=r,
                   radii_source=radius_source, radii_status=("ASE 实际值" if order == 1 else "verified"),
                   floor_A=floor, floor_ok=d>=floor,
                   reference_range_A=span, reference_source=ref.get("source"),
                   reference_id=ref.get("reference_id"), reference_origin=ref.get("reference_origin"),
                   reference_status=ref.get("reference_status", "not_applicable"),
                   reference_ok=range_ok, rules_triggered=failures)
        bonds.append(row)
        for rule in failures:
            violations.append({"rule": rule, "atoms": list(key), "distance_A": d})

    if len(elements) > 1 and any(e.is_metal and str(i) not in expected_coord for i, e in enumerate(elements, 1)):
        raise ValueError("说明须逐个声明所有金属中心的配位数")
    observed_coord = {}
    for label, value in expected_coord.items():
        if not label.isdecimal() or not 1 <= int(label) <= len(symbols) or type(value) is not int or value < 0:
            raise ValueError(f"无效配位数或中心编号 {label}")
        observed_coord[label] = degree[int(label)]
        if observed_coord[label] != value:
            violations.append({"rule": "coordination", "center": int(label),
                               "actual": observed_coord[label], "expected": value})
    return dict(status="fail" if violations else "pass", formula=formula, formal_charge=charge,
                coordination=observed_coord, bonds=bonds, borderline=borderline, violations=violations,
                metadata=str(metadata_path), data_status="verified" if verified else "pending",
                data_status_scope="声明的参考键长范围或单原子条目", reference_set_id=set_id,
                declared_geometry_status=meta.get("status"))


def configure(parser: argparse.ArgumentParser):
    parser.add_argument("--input", required=True, help="分子坐标文件")
    parser.add_argument("--metadata", help="模板说明 JSON，默认与坐标同名")
    parser.add_argument("--output", help="保存为新的检查报告，默认打印")
    parser.set_defaults(_handler=run)


def run(args):
    report = check_template(args.input, args.metadata)
    output = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    if args.output:
        path = Path(args.output)
        if path.exists():
            raise ValueError("输出文件已存在")
        with path.open("x", encoding="utf-8") as f:
            f.write(output + "\n")
    else:
        print(output)
    return 0 if report["status"] == "pass" else 2
