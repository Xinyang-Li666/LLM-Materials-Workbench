"""在周期胞内逐个放置反离子，用最近周期像比较位置。"""
from collections import Counter
from itertools import groupby, product
import json
from pathlib import Path

import numpy as np
from pymatgen.core import Molecule
from scipy.spatial.transform import Rotation

from llm_matgen.mof.cif import read_model
from llm_matgen.mof.cli import _paired_bond_model
from llm_matgen.mof.graph import BondGraph
from llm_matgen.mof.ledger import charge_ledger, source_charge, verify_output
from llm_matgen.mof.placement import scan
from llm_matgen.mof.sidecar import publish, sha256


def configure(parser):
    parser.description = "按周期距离放置反离子，或登记带电胞的补偿方式"
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--host-charge", type=int, help="显式宿主形式电荷；有配套账本时需一致")
    parser.add_argument("--ion", type=Path, help="带形式电荷声明的 XYZ 模板")
    parser.add_argument("--ion-charge", type=int, help="普通 XYZ 的显式形式电荷")
    parser.add_argument("--count", type=int, help="反离子数量；默认按电中性推导")
    parser.add_argument("--rule", choices=("far", "near", "region"))
    parser.add_argument("--center", type=int, help="far 的带电中心或 near 的指定宿主原子，从 1 起")
    parser.add_argument("--anchor", type=int, default=1, help="反离子定位原子，从 1 起")
    parser.add_argument("--region", type=float, nargs=6, metavar=("X0","X1","Y0","Y1","Z0","Z1"),
                        help="分数坐标范围；低端大于高端表示跨胞，整个反离子均须在范围内")
    parser.add_argument("--grid", type=int, default=8, help="每个分数坐标方向的等分数")
    parser.add_argument("--rotation", dest="rotations", action="append", nargs=3, type=float,
                        help="XYZ 欧拉角（度），可重复")
    parser.add_argument("--min-nonbond", type=float, default=1.65, help="周期非键碰撞下限（Å）")
    parser.add_argument("--compensation", help="不放反离子时显式登记，例如 background")
    parser.set_defaults(_handler=run)


def _charge(label, declared, known):
    if any(q is not None and type(q) is not int for q in (known, declared)):
        raise ValueError(f"{label}电荷须为整数")
    if known is not None and declared is not None and declared != known:
        raise ValueError(f"{label}形式电荷与输入的声明不一致")
    value = declared if known is None else known
    if type(value) is not int:
        raise ValueError(f"须显式声明{label}形式电荷")
    return value


def _host(source):
    model = read_model(source)
    meta = source.with_name("sidecar.json")
    assumptions = []
    if meta.is_file():
        side = json.loads(meta.read_text(encoding="utf-8"))
        digest = sha256(source)
        if digest not in (side.get("product_sha256"), side.get("poscar_sha256")):
            raise ValueError("宿主与同目录 sidecar 摘要不符")
        if digest == side.get("poscar_sha256") and side.get("product_sha256"):
            model = _paired_bond_model(source, meta, side)
        assumptions.extend(side.get("assumptions", []))
    return BondGraph(model), assumptions


def _ion(path, declared):
    if path.suffix.lower() != ".xyz":
        raise ValueError("反离子模板须为 XYZ")
    lines = path.read_text(encoding="utf-8").splitlines()
    if len(lines) < 3:
        raise ValueError("反离子 XYZ 缺少坐标块")
    known = None
    if lines[1].strip().startswith("{"):
        header = json.loads(lines[1])
        if not isinstance(header, dict):
            raise ValueError("XYZ 电荷说明须为 JSON 对象")
        known = header.get("formal_charge")
    mol = Molecule.from_file(path)
    if len(mol) != int(lines[0]) or not np.isfinite(mol.cart_coords).all():
        raise ValueError("反离子 XYZ 原子数或坐标无效")
    desc = path.with_suffix(".json")
    if desc.is_file():
        description = json.loads(desc.read_text(encoding="utf-8"))
        if not isinstance(description, dict) or "formal_charge" not in description or "formula" not in description:
            raise ValueError("反离子说明缺少组成或形式电荷")
        known = _charge("反离子说明", description["formal_charge"], known)
        if dict(Counter(s.specie.symbol for s in mol)) != description["formula"]:
            raise ValueError("反离子组成与模板说明不一致")
    return mol, _charge("反离子", declared, known)


def _grid(args):
    if args.grid < 1:
        raise ValueError("网格等分数须为正")
    if args.rule == "region":
        if args.region is None:
            raise ValueError("region 规则须指定分数坐标范围")
        limits = np.reshape(args.region, (3, 2))
        if not np.isfinite(limits).all() or np.any(limits < 0) or np.any(limits > 1):
            raise ValueError("region 边界须在 [0,1] 内")
        start = limits[:, 0]
        width = limits[:, 1] - start
        width = np.where(width < 0, width + 1, width)
        if np.any(width <= 0):
            raise ValueError("region 各方向须有正宽度")
    else:
        if args.region is not None:
            raise ValueError("--region 只用于 region 规则")
        start, width = np.zeros(3), np.ones(3)
    axes = [(a + (np.arange(args.grid)+0.5)*w/args.grid) % 1 for a,w in zip(start,width)]
    return np.array(list(product(*axes))), start, width


def _place(host, ion_path, mol, args, centers, start, width, rotations):
    lattice = host.structure.lattice
    local = mol.cart_coords - mol.cart_coords[args.anchor-1]
    distances = np.zeros(len(centers))
    if args.center is not None:
        distances = lattice.get_all_distances(centers, [host.coords[args.center-1]]).ravel()
    # 同一距离的各网格点按非键净距决胜。区域内所有点同一优先级。
    scores = np.zeros(len(centers)) if args.rule == "region" else np.round(distances, 12)
    order = np.argsort(-scores if args.rule == "far" else scores, kind="stable")
    tried = rejected = region_excluded = 0
    closest = None
    for _, group in groupby(order, key=lambda i: scores[i]):
        candidates = centers[list(group)]
        best = None
        for rot in rotations:
            eligible = candidates
            if args.rule == "region":
                offset = lattice.get_fractional_coords(Rotation.from_euler("xyz",rot,degrees=True).apply(local))
                rel = np.mod(candidates[:,None,:]+offset-start+1e-12, 1.)
                eligible = candidates[np.all(rel <= width+2e-12, axis=(1,2))]
                region_excluded += len(candidates)-len(eligible)
            if not len(eligible):
                continue
            recipe = dict(site=dict(kind="pore",fractional=[0,0,0]), anchor=args.anchor,
                          rotations=[rot], translations=lattice.get_cartesian_coords(eligible).tolist(),
                          min_nonbond=args.min_nonbond, top=1, select=1)
            report, result = scan(host, ion_path, recipe)
            tried += report["total"]
            rejected += report["rejected"]
            if result is None:
                row = report["closest"]
                if closest is None or row["min_nonbond"] > closest["min_nonbond"]:
                    closest = row
            else:
                row = report["top"][0]
                if best is None or row["min_nonbond"] > best[0]["min_nonbond"]:
                    best = row,result[0]
        if best is not None:
            row, graph = best
            frac = np.array(row["guest_fractional"][args.anchor-1]) % 1
            center_distance = (float(lattice.get_distance_and_image(frac, host.coords[args.center-1])[0])
                               if args.center is not None else None)
            record = dict(first_child_index=len(host.coords)+1, anchor_child_index=len(host.coords)+args.anchor,
                          anchor_fractional=frac.tolist(), rotation_deg=row["rotation"],
                          center_distance_A=center_distance, min_nonbond_A=row["min_nonbond"],
                          scanned=tried, collision_rejected=rejected, outside_region=region_excluded)
            return graph, record
    return None, dict(scanned=tried, collision_rejected=rejected, outside_region=region_excluded,
                      closest_rejected=closest, min_nonbond_A=args.min_nonbond)


def account_output(out, source, parent, mapping, params, report, template):
    """从输入模板和指定份数重建预期原子清单，再核对 CIF、POSCAR 与映射。"""
    count = params["count"]
    charge = _charge("宿主", params["host_charge"], source_charge(parent.structure, source))
    added = []
    integrity = []
    symbols = []
    ion_charge = 0
    if count:
        if sha256(template) != params["ion_sha256"]:
            raise ValueError("反离子模板摘要不一致")
        mol, ion_charge = _ion(template, params["ion_charge"])
        symbols = [s.specie.symbol for s in mol]
        for copy in range(1,count+1):
            offset = len(parent.coords)+len(added)
            for j,symbol in enumerate(symbols,1):
                added.append(dict(index=offset+j,element=symbol,source="counterion",copy=copy,template_index=j))
            integrity.append(dict(copy=copy,atom_map={str(offset+j):j for j in range(1,len(symbols)+1)}))
    ledger = charge_ledger(charge,0,ion_charge*count)
    if count and ledger["child"] != 0:
        raise ValueError("放置反离子后形式电荷未闭合")
    if not count and not params["compensation"]:
        raise ValueError("须显式记录补偿方式")
    if mapping != list(range(1,len(parent.coords)+1))+[None]*len(added):
        raise ValueError("反离子子位点映射与模板不符")
    account = verify_output(out,parent.symbols,[],added,ledger,expected_sites=parent.symbols+symbols*count)
    if count:
        account["template_integrity"] = dict(sha256=sha256(template),atom_count=len(symbols),
                                             copies=integrity,discarded=[])
    account["counterion"] = report
    return account


def run(args):
    host, assumptions = _host(args.input)
    host_charge = _charge("宿主", args.host_charge, source_charge(host.structure,args.input))
    if args.output_dir.exists():
        raise ValueError("输出目录已存在")
    if args.center is not None and not 1 <= args.center <= len(host.coords):
        raise ValueError("宿主中心编号越界")
    if args.ion is None:
        if (args.count not in (None,0) or not (args.compensation or "").strip()
                or any(v is not None for v in (args.ion_charge,args.rule,args.center,args.region,args.rotations))):
            raise ValueError("未放反离子时须单独指定 --compensation 及零数量")
        params = dict(count=0, compensation=args.compensation,host_charge=host_charge)
        graph = host
        placements = []
    else:
        if args.compensation or args.rule is None:
            raise ValueError("放反离子须明确选定放置规则")
        if args.rule in ("near","far") and args.center is None:
            raise ValueError("near 和 far 须显式指定 --center 宿主位点")
        mol, charge = _ion(args.ion,args.ion_charge)
        if host_charge*charge >= 0 or host_charge % charge:
            raise ValueError("宿主与反离子须异号且整数配平")
        count = -host_charge//charge
        if args.count is not None and args.count != count:
            raise ValueError(f"显式数量不能配平；需要 {count} 个")
        if not 1 <= args.anchor <= len(mol):
            raise ValueError("反离子锚点编号越界")
        centers,start,width = _grid(args)
        if not np.isfinite(args.min_nonbond) or args.min_nonbond <= 0:
            raise ValueError("碰撞下限须为正的有限距离")
        if args.rotations and not np.isfinite(args.rotations).all():
            raise ValueError("转角须为有限数")
        rotations = args.rotations or ([[0,0,0]] if len(mol)==1 else
                                        [[0,0,0],[90,0,0],[0,90,0],[0,0,90],[45,45,0],[0,45,45]])
        params = dict(host_charge=host_charge, ion_charge=charge, ion_sha256=sha256(args.ion), count=count,
                      compensation=None, rule=args.rule, center=args.center, ion_anchor=args.anchor,
                      grid=args.grid, region=args.region, rotations_deg=rotations, min_nonbond_A=args.min_nonbond)
        graph = host
        placements = []
        for i in range(count):
            graph, data = _place(graph,args.ion,mol,args,centers,start,width,rotations)
            if graph is None:
                print(json.dumps(dict(status="no_candidate",copy=i+1,**data),ensure_ascii=False))
                return 2
            placements.append(data)
        assumptions.append("刚性反离子逐个放置。far/near 比较有限网格上锚点到指定中心的最近周期像距离，同距点与 region 采用 scan-placement 的非键净距排序。")
    mapping = list(range(1,len(host.coords)+1))+[None]*(len(graph.coords)-len(host.coords))
    report = dict(rule=args.rule, placements=placements, compensation=args.compensation)
    publish(args.output_dir,args.input,"counterion",host,graph,mapping,params,report,assumptions,template=args.ion)
    print(json.dumps(dict(status="unoptimized_candidate",count=params["count"],
                          formal_charge=0 if placements else host_charge),ensure_ascii=False))
    return 0
