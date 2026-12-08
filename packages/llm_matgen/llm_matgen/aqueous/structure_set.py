"""检查结构集合的角色、实际晶胞和原子，不涉及能量。"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import sysconfig

import numpy as np
from pymatgen.core import Element, Molecule, Structure
from pymatgen.io.vasp.inputs import Poscar
from scipy.optimize import linear_sum_assignment

from llm_matgen import __version__


def load_rules():
    base = Path(__file__).resolve().parents[2]
    relative = Path("references/structure-sets-v1.json")
    shared = Path("share/llm-matgen") / relative
    for path in (base / shared, base / relative, base / f"llm_matgen-{__version__}.data/data" / shared,
                 Path(sysconfig.get_path("data")) / shared):
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    raise FileNotFoundError("缺少随包分发的 structure-sets-v1.json")


def _bound(path, workspace):
    path = Path(path).resolve()
    if workspace is not None and not path.is_relative_to(Path(workspace).resolve()):
        raise ValueError(f"文件超出工作区：{path}")
    return path


def _object(path):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError(f"{path.name} 须为 JSON 对象")
    return data


@dataclass
class Entry:
    role: str
    path: Path
    data: dict
    model: Structure | Molecule
    sidecar_path: Path

    @property
    def symbols(self):
        return [s.specie.symbol for s in self.model]

    @property
    def periodic(self):
        return isinstance(self.model, Structure)

    @property
    def charge(self):
        return self.data.get("formal_charge", self.data.get("formal_charge_ledger", {}).get("child"))


def _read(sidecar_path, workspace):
    sidecar = _object(sidecar_path)
    fields = sidecar.get("structure_set", {})
    if not isinstance(fields, dict):
        raise ValueError("structure_set 须为对象")
    data = {**sidecar, **fields}
    if not all(isinstance(data.get(k), str) and data[k].strip() for k in ("role", "structure")):
        raise ValueError("sidecar 须注明 role 和相对坐标文件 structure")
    path = _bound(sidecar_path.parent / data["structure"], workspace)
    for field in ("formal_charge_ledger", "counterion"):
        if field in data and not isinstance(data[field], dict):
            raise ValueError(f"{field} 须为对象")
    for charge in (data.get("formal_charge"), data.get("formal_charge_ledger", {}).get("child")):
        if charge is not None and type(charge) is not int:
            raise ValueError("形式电荷须为整数")
    if (data.get("formal_charge") is not None and data.get("formal_charge_ledger", {}).get("child") is not None
            and data["formal_charge"] != data["formal_charge_ledger"]["child"]):
        raise ValueError("显式形式电荷与结构电荷账本不一致")
    expected = data.get("structure_sha256")
    hashes = {data.get(key) for key in ("product_sha256", "poscar_sha256")} - {None}
    if expected or hashes:
        actual = sha256(path.read_bytes()).hexdigest()
        if (expected and expected != actual) or (hashes and actual not in hashes):
            raise ValueError("坐标摘要与 sidecar 不符")
    suffix = path.suffix.lower()
    if suffix == ".xyz":
        model = Molecule.from_file(path)
        comment = path.read_text(encoding="utf-8").splitlines()[1].strip()
        if comment.startswith("{"):
            xyz_charge = json.loads(comment).get("formal_charge")
            if xyz_charge is not None:
                recorded = data.get("formal_charge", data.get("formal_charge_ledger", {}).get("child"))
                if type(xyz_charge) is not int or (recorded is not None and recorded != xyz_charge):
                    raise ValueError("XYZ 注释行与 sidecar 形式电荷不一致")
                data["formal_charge"] = xyz_charge
    elif suffix == ".cif":
        from llm_matgen.mof.cif import read_model
        model = read_model(path).structure
    else:
        model = Poscar.from_file(str(path), check_for_potcar=False).structure
    if not len(model) or not model.is_ordered or not np.isfinite(model.cart_coords).all():
        raise ValueError("需要非空、有序且坐标有限的结构")
    return Entry(data["role"], path, data, model, sidecar_path)


def _index(entry, field):
    index = entry.data.get(field)
    if type(index) is not int or not 1 <= index <= len(entry.model):
        raise ValueError(f"{entry.role} 的 {field} 须为有效的 1 起原子编号")
    return index - 1


def _layers(entry, part):
    n = entry.data.get("layer_count")
    fixed = entry.data.get("fixed_layers")
    if part is not None:
        n = n.get(part) if isinstance(n, dict) else None
        fixed = fixed.get(part) if isinstance(fixed, dict) else None
    if type(n) is not int or n < 1:
        raise ValueError(f"{entry.role} 缺少有效的 layer_count" + (f"[{part}]" if part else ""))
    if (not isinstance(fixed, list) or any(type(k) is not int or not 1 <= k <= n for k in fixed)
            or len(set(fixed)) != len(fixed)):
        raise ValueError(f"{entry.role} 缺少有效的 fixed_layers 层号列表")
    return n, sorted(fixed)


def _compare_cell(base, other, issue, tol, part=None):
    if not base.periodic or not other.periodic:
        issue("periodicity", [base.role, other.role], "此对照需要两个周期结构")
        return
    if not np.allclose(base.model.lattice.matrix, other.model.lattice.matrix, rtol=0, atol=tol):
        issue("cell", [base.role, other.role], "晶胞向量不一致")
    if part is None and "framework" in (base.data.get("topology"), other.data.get("topology")):
        if base.data.get("topology") != other.data.get("topology"):
            issue("topology", [base.role, other.role], "三维框架与对照的类型不一致")
        return
    try:
        a = _layers(base, part)
        b = _layers(other, None)
    except ValueError as exc:
        issue("layer_metadata", [base.role, other.role], str(exc))
        return
    if a[0] != b[0]:
        issue("layer_count", [base.role, other.role], "板片层数不一致")
    if a[1] != b[1]:
        issue("fixed_layers", [base.role, other.role], "固定层编号不一致")


def _fixed(entry):
    flags = entry.model.site_properties.get("selective_dynamics")
    declared = entry.data.get("fixed_atoms")
    if declared is not None:
        if not isinstance(declared,list) or any(type(i) is not int or not 1 <= i <= len(entry.model)
                                                for i in declared) or len(set(declared)) != len(declared):
            raise ValueError(f"{entry.role} 的 fixed_atoms 须为有效的 1 起编号列表")
        if flags is not None:
            actual = [i+1 for i, row in enumerate(flags) if not all(row)]
            if set(actual) != set(declared):
                raise ValueError(f"{entry.role} 的 fixed_atoms 与坐标文件移动标志不符")
        else:
            ids = set(declared)
            flags = [(i+1 not in ids,)*3 for i in range(len(entry.model))]
    if flags is None:
        return None
    return [tuple(bool(v) for v in row) for row in flags]


def _fixed_comparison(base, parts, issue, evidence):
    roles = [base.role] + [p.role for p in parts]
    if not all(e.periodic for e in [base,*parts]):
        return
    try:
        mask = _fixed(base)
        masks = [_fixed(p) for p in parts]
    except ValueError as exc:
        issue("fixed_sites",roles,str(exc))
        return
    if mask is None and all(m is None for m in masks):
        evidence.append(dict(roles=roles, method="sidecar_layers_only",
                             detail="坐标文件无逐原子固定掩码，仅能核对声明的固定层。"))
        return
    free = (True,True,True)
    # 无逐原子掩码时只有明确的空固定层声明可作为全自由。
    def flags(entry, values):
        if values is not None:
            return values
        layers = entry.data.get("fixed_layers")
        if layers == [] or (isinstance(layers,dict) and layers and all(v==[] for v in layers.values())):
            return [free]*len(entry.model)
        return None
    mask = flags(base, mask)
    masks = [flags(p,m) for p,m in zip(parts,masks)]
    if mask is None or any(m is None for m in masks):
        issue("fixed_evidence",roles,"一侧有固定原子信息，另一侧缺逐原子掩码或明确的全自由声明")
        return
    if base.role == "interface" and any("interface_atom_map" in p.data for p in parts):
        seen = set()
        for p, fixed in zip(parts,masks):
            ids = p.data.get("interface_atom_map")
            if (not isinstance(ids,list) or len(ids)!=len(p.model) or
                    any(type(i) is not int or not 1 <= i <= len(base.model) for i in ids)
                    or len(set(ids))!=len(ids) or seen.intersection(ids)):
                issue("interface_atom_map",roles,"两个板片须给出互不重叠的完整子→界面编号")
                return
            for k,i in enumerate(ids):
                if base.symbols[i-1] != p.symbols[k] or mask[i-1] != fixed[k]:
                    issue("fixed_sites",roles,"界面与板片对应原子的元素或移动限制不同")
                    return
            seen.update(ids)
        evidence.append(dict(roles=roles,method="interface_atom_map"))
        return
    # 用固定原子的元素、三个方向的移动标志及最近周期像确认是同一批位点。
    def grouped(group, constraints):
        result = {}
        for entry, rows in zip(group,constraints):
            for i,(el,mobility) in enumerate(zip(entry.symbols,rows)):
                if mobility != free:
                    result.setdefault((el,mobility),[]).append(entry.model[i].frac_coords)
        return result
    left, right = grouped([base],[mask]), grouped(parts,masks)
    matched = left.keys() == right.keys()
    for key in left if matched else ():
        if len(left[key])!=len(right[key]):
            matched = False
            break
        ds = base.model.lattice.get_all_distances(left[key],right[key])
        rows, cols = linear_sum_assignment(ds > 0.001)
        if np.any(ds[rows,cols] > 0.001):
            matched = False
            break
    evidence.append(dict(roles=roles, method="fixed_site_periodic_coordinates", tolerance_A=0.001))
    if not matched:
        issue("fixed_sites",roles,"固定原子的元素、方向掩码或周期位置不一致")


def _coverage_map(surface, covered):
    """在同一晶胞中按元素和最近周期像确认旧位点，返回子→父编号。"""
    if not (surface and surface.periodic and covered.periodic):
        raise ValueError("辨认新增吸附物需要周期裸面和覆盖态的坐标")
    if not np.allclose(surface.model.lattice.matrix, covered.model.lattice.matrix,
                       atol=1e-5, rtol=0):
        raise ValueError("裸面和覆盖态的晶胞不同，无法核对吸附物来源")
    parent_symbols, child_symbols = surface.symbols, covered.symbols
    mapping = [None] * len(child_symbols)
    for element in set(parent_symbols):
        old = [i for i, sym in enumerate(parent_symbols) if sym == element]
        new = [i for i, sym in enumerate(child_symbols) if sym == element]
        if len(new) < len(old):
            raise ValueError(f"覆盖态中缺少裸面的 {element} 位点")
        lattice = surface.model.lattice
        distances = lattice.get_all_distances(surface.model.frac_coords[old],
                                               covered.model.frac_coords[new])
        closest = distances.argmin(axis=1)
        if len(set(closest)) != len(old):
            raise ValueError(f"多个裸面 {element} 指向同一个子位点，无法唯一识别新增吸附物")
        if len(new) > 1:
            # 位移小于与其他同元素候选的间距的一半，才能靠坐标辨别旧位点。
            child_separations = lattice.get_all_distances(covered.model.frac_coords[new],
                                                          covered.model.frac_coords[new])
            np.fill_diagonal(child_separations, np.inf)
            residual = distances[np.arange(len(old)), closest]
            if np.any(2 * residual + 1e-7 >= child_separations.min(axis=1)[closest]):
                raise ValueError(f"裸面 {element} 与覆盖态的对应存在歧义，无法唯一识别新增吸附物")
        for parent, column in zip(old, closest):
            mapping[new[column]] = parent + 1
    return mapping


def _coverage(surface, entry, issue, evidence):
    roles = ["surface", entry.role]
    try:
        declared_anchor = _index(entry, "adsorbate_anchor")
        target = _index(entry, "target_atom")
        mapping = _coverage_map(surface, entry)
    except ValueError as exc:
        issue("coverage_identity", roles, str(exc))
        return
    declared_map = entry.data.get("atom_map")
    if declared_map is not None and (not isinstance(declared_map, list)
            or any(v is not None and type(v) is not int for v in declared_map)
            or declared_map != mapping):
        issue("coverage_mapping", roles, "声明的子→父映射与同元素周期坐标不符")

    symbols = entry.symbols
    added = [i for i, parent in enumerate(mapping) if parent is None]
    if entry.role in ("oh_covered", "o_covered"):
        added_oxygens = [i for i in added if symbols[i] == "O"]
        if len(added_oxygens) != 1:
            issue("coverage_identity", roles, "OH/O 覆盖应有一个可唯一辨认的新增 O",
                  added_atoms=[i + 1 for i in added])
            return
        anchor = added_oxygens[0]
    else:
        anchor = declared_anchor
    if declared_anchor != anchor or mapping[declared_anchor] is not None:
        issue("coverage_anchor", roles, "声明的锚点不是实际新增的吸附物位点",
              declared_anchor=declared_anchor + 1, added_atoms=[i + 1 for i in added])
        if mapping[anchor] is not None:
            return

    metals = [i for i, parent in enumerate(mapping)
              if parent is not None and Element(symbols[i]).is_metal]
    if target not in metals:
        issue("coverage_target", roles, "目标须为从裸面保留的金属原子")
        return
    if "target_atom" in surface.data and mapping[target] != surface.data["target_atom"]:
        issue("target_mapping", roles, "覆盖态指定的目标与裸面目标不同")
    ds = np.array([entry.model.get_distance(anchor, i) for i in metals])
    distance = float(ds.min())
    nearest = [i + 1 for i, d in zip(metals, ds) if abs(d - distance) <= 1e-7]
    match = dict(anchor=anchor + 1, added_atoms=[i + 1 for i in added],
                 target=target + 1, nearest=nearest, minimum_A=distance)
    evidence.append(dict(roles=roles, method="coverage_added_site_periodic_coordinates", **match))
    if nearest != [target + 1]:
        issue("coverage_target", roles, "新增吸附物的最近金属未唯一对应目标原子", **match)


def _neb(entries, issue, tol):
    ends = {}
    for e in entries.values():
        endpoint = e.data.get("neb_endpoint", {"neb_initial":"initial","neb_final":"final"}.get(e.role))
        if endpoint is None:
            continue
        if endpoint not in ("initial","final") or endpoint in ends:
            issue("neb_endpoint", [e.role], "NEB 端点标记无效或重复")
        else:
            ends[endpoint] = e
    if not ends:
        return
    if len(ends) != 2:
        issue("neb_missing_endpoint", [e.role for e in ends.values()], "缺一侧 NEB 端点")
        return
    a, b = ends["initial"], ends["final"]
    roles = [a.role,b.role]
    if a.symbols != b.symbols:
        issue("neb_atom_order", roles, "NEB 初末态的原子数、元素或顺序不同",
              initial_atoms=len(a.model), final_atoms=len(b.model))
    ids = [e.data.get("atom_ids") for e in (a,b)]
    if any(v is not None for v in ids):
        if any(not isinstance(v,list) or len(v)!=len(e.model) or
               any(type(x) not in (str,int) for x in v) or len(set(v))!=len(v)
               for e,v in zip((a,b),ids)) or ids[0] != ids[1]:
            issue("neb_atom_ids", roles, "显式稳定原子编号缺失、重复或顺序不同")
    if a.periodic != b.periodic or (a.periodic and not np.allclose(
            a.model.lattice.matrix,b.model.lattice.matrix,atol=tol,rtol=0)):
        issue("neb_cell", roles, "NEB 端点周期性或晶胞不同")


def _check_binding(entries, issue):
    metal = entries.get("aquo_metal")
    complex_ = entries.get("complex")
    ligand = entries.get("ligand")
    if metal is None:
        return
    free = Counter(metal.symbols)
    centers = [el for el in metal.symbols if Element(el).is_metal]
    if (len(centers) != 1 or set(free) != set(centers) | {"H", "O"}
            or free["H"] != 2*free["O"]):
        issue("aquo_metal_formula",["aquo_metal"],"游离参考须为单个金属中心加完整配位水")
        return
    if complex_ is None:
        return
    if Counter(centers) != Counter(el for el in complex_.symbols if Element(el).is_metal):
        issue("complex_metal",["complex","aquo_metal"],"金属中心不一致")
        return
    if ligand is None:
        return
    bound = Counter(complex_.symbols)
    organic = Counter(ligand.symbols)
    # 元素守恒推得配体份数；配位水进出只影响 H2O 的整数倍。
    tracers = set(organic) - {"H", "O"}
    copies = {bound[el] // organic[el] for el in tracers}
    if tracers and (len(copies) != 1 or any(bound[el] % organic[el] for el in tracers)):
        issue("ligand_formula",["complex","ligand"],"络合物不能包含整数份所给配体")
        return
    n = next(iter(copies)) if copies else complex_.data.get("ligand_count", 1)
    if type(n) is not int or n < 1:
        issue("ligand_formula",["complex","ligand"],"缺少可对应的配体")
        return
    difference = bound.copy()
    difference.subtract({el: n*count for el,count in organic.items()})
    difference.subtract(free)
    if (any(count for el,count in difference.items() if el not in ("H","O"))
            or difference["H"] != 2*difference["O"]):
        issue("ligand_formula",["complex","aquo_metal","ligand"],"配体组成或质子化形态与络合物不符")
    if None not in (complex_.charge, metal.charge, ligand.charge):
        if complex_.charge != metal.charge + n*ligand.charge:
            issue("binding_charge",["complex","aquo_metal","ligand"],"络合物电荷与所选水合金属和配体不符")


def _adsorption_ledger(ads, workspace):
    """从当前 sidecar 或带摘要的原始 sidecar 读取本产物的放置记录。"""
    data = ads.data
    if data.get("source_sidecar") and data.get("source_sidecar_sha256"):
        source = _bound(ads.sidecar_path.parent / data["source_sidecar"], workspace)
        if sha256(source.read_bytes()).hexdigest() != data["source_sidecar_sha256"]:
            raise ValueError("吸附态的原始 sidecar 摘要不符")
        data = _object(source)
    if data.get("composition_ledger"):
        hashes = {data.get("product_sha256"), data.get("poscar_sha256")}
        if sha256(ads.path.read_bytes()).hexdigest() not in hashes:
            raise ValueError("吸附态组成账本与坐标摘要不符")
    return data


def _exchange_atoms(surface, ads, excluded):
    """用同元素、同周期位置的最大一一匹配识别交换前后保留的宿主位点。"""
    symbols = np.array(ads.symbols)
    kept = np.array([i for i in range(len(symbols)) if i not in excluded], dtype=int)
    if not len(kept):
        return Counter(), Counter(surface.symbols)
    lattice = surface.model.lattice
    distances = lattice.get_all_distances(surface.model.frac_coords, ads.model.frac_coords[kept])
    match = (np.array(surface.symbols)[:, None] == symbols[kept]) & (distances <= 1e-3)
    before, after = linear_sum_assignment(~match)
    valid = match[before, after]
    common = Counter(symbols[kept[after[valid]]])
    return Counter(symbols[kept]) - common, Counter(surface.symbols) - common


def _adsorption_change(surface, ads, guest, workspace):
    bare = Counter(surface.symbols)
    product = Counter(ads.symbols)
    molecule = Counter(guest.symbols) if guest else None
    if product == bare:
        return False, {"detail": "候选与裸面组成相同，没有验证到新增吸附物"}
    if molecule is None:  # 缺失的孤立物种由角色清单报告。
        return True, None
    if product == bare + molecule:
        return True, {"basis": "host_plus_guest"}
    data = _adsorption_ledger(ads, workspace)
    ledger = data.get("composition_ledger", {})
    counterions = set()
    for row in ledger.get("added", []):
        if row.get("source") != "counterion":
            continue
        idx = row.get("index")
        if (type(idx) is not int or not 1 <= idx <= len(ads.model) or idx-1 in counterions
                or row.get("element") != ads.symbols[idx-1]):
            raise ValueError("反离子新增位点与吸附态实际原子不符")
        counterions.add(idx-1)

    adjusted = product - Counter(ads.symbols[i] for i in counterions)
    added = adjusted - bare
    matched = _match_guest(guest, added, data)
    if adjusted >= bare and matched is not None:
        return True, dict(basis="element_difference", guest_added=dict(added),
                          counterion_atoms=[i+1 for i in sorted(counterions)], **matched)

    # 发生宿主片段交换时，净元素增量可能同时混有从宿主删去的原子。
    added, removed = _exchange_atoms(surface, ads, counterions)
    record = {"basis": "periodic_site_difference", "site_tolerance_A": 0.001,
              "host_removed": dict(removed), "guest_added": dict(added),
              "counterion_atoms": [i+1 for i in sorted(counterions)]}
    matched = _match_guest(guest, added, data)
    if matched is not None and removed != bare:
        return True, dict(record, **matched)
    return False, dict(record, detail="实际新增原子与孤立客体、置换片段及反离子组成无法对应")


def _match_guest(guest, added, data):
    """判断新增原子是完整客体，或是能由片段账本或配位水解释的保留部分。"""
    molecule = Counter(guest.symbols)
    if not added:
        return None
    if added == molecule:
        return {}
    fragments = data.get("guest_fragment_ledger", {})
    if fragments.get("parent") == molecule and fragments.get("retained") == added:
        lost = Counter(row["element"] for row in fragments["removed"])
        if added + lost == molecule:
            return {"displaced": dict(lost)}
    lost = molecule - added
    if (added + lost != molecule or not lost.get("O") or
            lost != {"O": lost["O"], "H": 2*lost["O"]}):
        return None
    # 多步产物的最后一次写出可能只记录反离子。核对原客体的配位水，
    # 避免把任意含 O、H 的片段解释为丢失的水。
    from ase.data import covalent_radii
    from llm_matgen.mof.graph import pair_limits
    elements = [site.specie for site in guest.model]
    waters = 0
    for i, oxygen in enumerate(elements):
        if oxygen.symbol != "O":
            continue
        partners = []
        for j, other in enumerate(elements):
            if i == j or other.is_metal:
                continue
            limit, width = pair_limits(oxygen, other, covalent_radii[oxygen.Z]+covalent_radii[other.Z])
            if guest.model.get_distance(i, j) < limit-width:
                partners.append(other.symbol)
        waters += partners == ["H", "H"]
    if waters >= lost["O"]:
        return {"displaced_water_count": lost["O"]}
    return None


def check_set(problem, sidecars, workspace=None):
    rules = load_rules()
    spec = rules["types"].get(problem)
    if spec is None:
        raise ValueError(f"未知问题类型 {problem}，可选 {', '.join(rules['types'])}")
    required = [r["role"] for r in spec["roles"]]
    entries = {}
    issues = []
    evidence = []
    def issue(code, roles, detail, **extra):
        issues.append(dict(rule=code,roles=roles,detail=detail,**extra))
    for name in sidecars:
        try:
            sc = _bound(name, workspace)
            e = _read(sc, workspace)
        except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
            issue("invalid_input", [], f"{name}：{exc}")
            continue
        if e.role not in [*required,"neb_initial","neb_final"]:
            issue("unknown_role", [e.role], "该类型未定义此角色")
            continue
        if e.role in entries:
            issue("duplicate_role", [e.role], "同一角色出现多个结构，请按变体分别建集合")
            continue
        entries[e.role] = e
    missing = [r for r in required if r not in entries]
    surface = entries.get("surface")
    cell_tol = rules["units"]["lattice_tolerance_A"]
    for name in ("vacancy_surface","oh_covered","o_covered","adsorbed"):
        if surface and name in entries:
            _compare_cell(surface, entries[name], issue, cell_tol)
            if surface.data.get("topology") != "framework":
                _fixed_comparison(surface,[entries[name]],issue,evidence)
    interface = entries.get("interface")
    if interface:
        for part in ("a","b"):
            slab = entries.get("slab_"+part)
            if slab:
                _compare_cell(interface, slab, issue, cell_tol, part)
        if "slab_a" in entries and "slab_b" in entries:
            parts = [entries["slab_a"],entries["slab_b"]]
            if Counter(interface.symbols) != Counter(parts[0].symbols)+Counter(parts[1].symbols):
                issue("interface_formula",["interface","slab_a","slab_b"],"两个板片的元素计数之和与界面不符")
            _fixed_comparison(interface,parts,issue,evidence)

    if problem in ("dissolution","detachment","oxidation") and surface:
        try:
            ti = _index(surface,"target_atom")
            symbol = surface.symbols[ti]
            if problem == "oxidation" and not Element(symbol).is_metal:
                issue("target_element", ["surface"], "表面氧化的目标原子须为金属")
            for role in ("vacancy_surface","oh_covered","o_covered"):
                other = entries.get(role)
                if other is None:
                    continue
                expected = Counter(surface.symbols)
                if role == "vacancy_surface":
                    expected[symbol] -= 1
                else:
                    expected.update("OH" if role == "oh_covered" else "O")
                if Counter(other.symbols) != +expected:
                    issue("surface_formula", ["surface",role], "组成变化与移除或覆盖操作不符")
            for role in ("metal_bulk","oxide_bulk","detached_reference"):
                ref = entries.get(role)
                if ref is None:
                    continue
                composition = set(ref.symbols)
                if symbol not in composition or (role=="metal_bulk" and composition != {symbol}) or (
                        role=="oxide_bulk" and ("O" not in composition or composition=={"O"})):
                    issue("reference_element",[role],"参考相的组成与目标元素不符")
        except ValueError as exc:
            issue("target_metadata", ["surface"], str(exc))
    ref = entries.get("detached_reference")
    if ref and ref.data.get("reference_kind") not in ("bulk","atom","cluster"):
        issue("reference_kind",[ref.role],"须声明目标去向 bulk、atom 或 cluster")
    elif ref and ((ref.data["reference_kind"] == "atom" and len(ref.model) != 1)
                  or (ref.data["reference_kind"] == "bulk" and not ref.periodic)):
        issue("reference_kind",[ref.role],"参考结构与声明的去向形态不符")
    for role in ("metal_bulk","oxide_bulk","slab_a","slab_b","interface","surface","adsorbed",
                 "vacancy_surface","oh_covered","o_covered"):
        if role in entries and not entries[role].periodic:
            issue("periodicity",[role],"此角色须有晶胞")
    for role, expected in (("h2",{"H":2}),("h2o",{"H":2,"O":1})):
        if role in entries and Counter(entries[role].symbols) != expected:
            issue("reference_formula",[role],"孤立参考分子的组成错误")
    for e in entries.values():
        if e.role in ("oh_covered","o_covered") or e.data.get("target_coverage") is True:
            _coverage(surface, e, issue, evidence)
    if problem=="adsorption" and "adsorbed" in entries:
        ads = entries["adsorbed"]
        guest = entries.get("isolated_complex")
        if surface and surface.periodic and ads.periodic:
            try:
                present, detail = _adsorption_change(surface, ads, guest, workspace)
            except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
                present, detail = False, {"detail": str(exc)}
            if not present:
                missing.append("adsorbed")
                issue("adsorbate_not_found", ["adsorbed", "surface"], **detail)
            elif detail:
                evidence.append(dict(rule="adsorbate_inventory", **detail))
        unresolved = [e.role for e in (ads,guest,surface) if e and e.charge is None]
        if unresolved:
            issue("charge_unknown", unresolved, "须声明实际形式电荷，再判断周期结构的补偿处理")
        if any(e and e.charge not in (None,0) for e in (ads,guest,surface)):
            method = ads.data.get("compensation") or (ads.data.get("counterion") or {}).get("compensation")
            if ads.data.get("counterion",{}).get("placements") and ads.charge==0:
                method = "explicit_counterion"
            if not isinstance(method,str) or method.strip().lower() in ("","none","unknown","pending","待定","未定"):
                issue("charge_treatment",["adsorbed"],"周期带电物种需明确补偿方式")
    if problem=="coordination":
        _check_binding(entries, issue)
    _neb(entries,issue,cell_tol)
    return dict(problem_type=problem, complete=[r for r in required if r in entries and r not in missing], missing=missing,
                issues=issues, consistency_evidence=evidence, structures={k:str(v.path) for k,v in entries.items()},
                postprocessing=spec.get("postprocessing"), status="fail" if missing or issues else "pass")


def configure(parser):
    parser.add_argument("--type", required=True, dest="problem_type", help="结构集合问题类型")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--input", type=Path, help="含 structures 侧记列表的 JSON，路径相对该文件")
    group.add_argument("--sidecar", action="append", type=Path, help="结构侧记，可重复指定")
    parser.add_argument("--workspace", type=Path, help="将所有输入和输出限制在此目录内")
    parser.add_argument("--output", type=Path, help="另存新 JSON 文件，默认输出到终端")
    parser.set_defaults(_handler=run)


def run(args):
    sidecars = args.sidecar or []
    if args.input is not None:
        source = _bound(args.input,args.workspace)
        names = _object(source).get("structures")
        if not isinstance(names,list) or any(not isinstance(p,str) or not p.strip() for p in names):
            raise ValueError("集合输入须提供 structures 路径列表")
        sidecars = [source.parent / p for p in names]
    report = check_set(args.problem_type,sidecars,args.workspace)
    output = json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)
    if args.output is None:
        print(output)
    else:
        path = _bound(args.output, args.workspace)
        if path.exists():
            raise ValueError("输出报告已存在")
        with path.open("x",encoding="utf-8") as f:
            f.write(output+"\n")
    return 0 if report["status"]=="pass" else 2

