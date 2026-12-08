"""Local PDF intake receipts and publication of verified Forge exports."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "packages/llm_materials/src"), str(REPO / "packages/llm_matgen"), str(REPO / "packages/scientific_reasoning/src")]
from harness.webapp.dataset_adapters import columns, identifier, parse, import_catalog_name, imported_rows
from harness.webapp.project_files import SIZE_LIMIT, checked_parts, registered_bytes, registered_pdf
from types import SimpleNamespace
from harness.services.mcp import scoped_path


def read(path):
    return json.loads(path.read_bytes())


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(json.dumps(obj, ensure_ascii=False, indent=2).encode("utf8"))
        temp = Path(f.name)
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


@contextmanager
def locked(path):
    import msvcrt
    with path.open("a+b") as f:
        if f.tell() == 0:
            f.write(b"0")
            f.flush()
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            yield
        finally:
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)


def bind_pdf_sources(evidence_file, source_root, scanned, rows, version):
    """Bind a candidate parse snapshot to an explicitly scanned, hashed PDF."""
    evidence = read(evidence_file)
    documents = {doc["document_id"]: doc for doc in evidence["documents"]}
    snapshots = {snap["snapshot_id"]: snap for snap in evidence["parse_snapshots"]}
    bindings, texts = {}, {}
    for row in rows:
        origin = row["material_identity"].get("origin")
        if origin is None:
            continue
        sid = row["source_snapshot_id"]
        if sid not in bindings:
            snapshot = snapshots[sid]
            doc = documents[snapshot["document_id"]]
            pdf = dict(path=doc["source_path"], sha256=doc["source_sha256"], version=version)
            if Path(pdf["path"]).suffix.lower() != ".pdf" or not identifier(sid):
                raise ValueError("来源必须是显式扫描的 PDF")
            if str(source_root.joinpath(*checked_parts(pdf["path"]))) not in scanned.get(pdf["sha256"], []):
                raise ValueError("来源 PDF 不在已绑定的扫描批次中")
            registered_pdf({"root": str(source_root)}, pdf)
            text = dict(path=snapshot["text_path"], sha256=snapshot["text_sha256"], version=version)
            texts[sid] = registered_bytes({"root": str(source_root)}, text).decode("utf-8")
            bindings[sid] = pdf
        start, end, quote = origin["start"], origin["end"], origin["quote"]
        if (type(origin["physical_page"]) is not int or origin["physical_page"] < 1
                or type(start) is not int or type(end) is not int or not 0 <= start < end <= len(texts[sid])
                or not isinstance(quote, str) or not quote or len(quote) > 2000
                or texts[sid][start:end] != quote):
            raise ValueError("原文引文和字符位置与已确认的解析快照不符")
    return dict(root=str(source_root), snapshots=bindings)


def run(args):
    cfg = read(args.registry)
    pin = next(b for b in cfg["bindings"] if b["project_id"] == args.project)
    if not re.fullmatch("[a-z0-9][a-z0-9-]{0,63}", args.task):
        raise ValueError("任务 ID 使用小写字母、数字和连字符")
    folder = Path(pin["state_root"]) / "material-imports" / args.task
    scoped_path(folder, Path(pin["state_root"]))
    folder.mkdir(parents=True, exist_ok=True)
    status_file = folder / "status.json"
    state = read(status_file) if status_file.exists() else {}
    owner = dict(project_id=args.project, ownership_version=pin["ownership_version"])
    if state and any(state.get(k) != v for k, v in owner.items()):
        raise ValueError("任务与当前项目归属不匹配")
    if args.command == "scan":
        if not args.pdf_dir.is_dir() or not args.name.strip() or len(args.name)>120 or not args.name.isprintable():
            raise ValueError("需要有效的 PDF 文件夹和数据库名称")
        if state and state["dataset_name"] != args.name:
            raise ValueError("已有同名任务，请选择其他任务 ID")
        source_root = args.pdf_dir.resolve(strict=True)
        unique = {}
        for p in sorted(args.pdf_dir.rglob("*")):
            if p.is_file() and p.suffix.lower() == ".pdf":
                with p.open("rb") as f:
                    digest = hashlib.file_digest(f, "sha256").hexdigest()
                unique.setdefault(digest, []).append(str(p.resolve()))
        if not unique:
            raise ValueError("文件夹内没有 PDF")
        if state and read(folder / "sources.json") != unique:
            raise ValueError("来源批次已改变，请用新任务 ID 追加")
        if state.get("source_root", str(source_root)) != str(source_root):
            raise ValueError("来源目录已改变，请用新任务 ID")
        save(folder / "sources.json", unique)
        if not state:
            state = dict(**owner, dataset_name=args.name, pdf_count=len(unique), phase="scan",
                         processed_count=0, record_count=0, needs_review_count=0)
        state["source_root"] = str(source_root)
    elif not state:
        raise ValueError("先 scan 建立任务")
    elif args.command == "progress":
        receipt = read(args.receipt)
        sources = read(folder / "sources.json")
        done = set(receipt["processed_pdf_hashes"])
        if done - sources.keys() or set(state.get("processed_pdf_hashes", [])) - done:
            raise ValueError("完成列表与来源不一致")
        if args.phase == "sample" and state["phase"] not in {"scan","sample"} or state["phase"] == "published":
            raise ValueError("状态不能回退")
        sample = receipt.get("sample", state.get("sample", []))
        keys = {"composition","property","value","unit","source"}
        if len(sample)>3 or any(set(r)!=keys or not all(isinstance(v,str) and len(v)<=250 for v in r.values()) for r in sample):
            raise ValueError("样表不符合公开字段要求")
        if any(type(receipt[k]) != int or receipt[k] < 0 for k in ("record_count","needs_review_count")):
            raise ValueError("计数需为非负整数")
        state.update(phase=args.phase, processed_pdf_hashes=sorted(done), processed_count=len(done), sample=sample,
                     record_count=receipt["record_count"], needs_review_count=receipt["needs_review_count"])
    else:
        if state["phase"] not in {"extract","published"} or state["processed_count"] != state["pdf_count"]:
            raise ValueError("请先记录完整的批次处理回执")
        manifest = read(args.export / "manifest.json")
        data = (args.export / "records.json").read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        dataset = manifest["dataset_id"]
        if (manifest.get("schema_version") != "scicrucible-material-export/1.0"
                or manifest.get("view") or not identifier(dataset)
                or manifest["output_files"]["records.json"] != digest):
            raise ValueError("需要已提交、已核对摘要的完整 Forge 导出")
        dest = folder / digest / "records.json"
        if len(data) > SIZE_LIMIT:
            raise ValueError("完整导出超出当前工作台单个材料文件读取上限")
        rows = json.loads(data)
        if not rows or len({r["record_id"] for r in rows}) != len(rows):
            raise ValueError("正式导出为空或存在重复记录")
        spec = dict(workspace_id="llm-materials", topic_id=dataset, topic_label=state["dataset_name"],
                    id=dataset, label=state["dataset_name"], version="v-"+digest[:16], root=str(dest.parent),
                    path=dest.name, sha256=digest, adapter="records", fields=args.fields)
        if args.field_map:
            spec["field_map"] = read(args.field_map)
        if len(args.fields) != len(set(args.fields)):
            raise ValueError("重复字段")
        fields = columns(spec)
        obs = parse(spec, data, fields)
        if len(obs)!=len(rows) or not any(o.cells[c.id][0]["value"] is not None for o in obs.values() for c in fields):
            raise ValueError("导出无法按已声明字段和单位展示")
        for col in fields:
            if col.display_label and not any(o.cells[col.id][0]["value"] is not None for o in obs.values()):
                raise ValueError("导出没有与样表映射、单位、基准全部匹配的 " + col.id)
        scoped_path(dest, Path(pin["state_root"]))
        dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():
            with dest.open("xb") as f:
                f.write(data)
        if hashlib.sha256(dest.read_bytes()).hexdigest()!=digest:
            raise ValueError("冻结导出损坏")
        root = Path(pin["state_root"])
        catalog_path = root / import_catalog_name(args.project, pin["ownership_version"])
        scoped_path(catalog_path, root)
        catalog = read(catalog_path) if catalog_path.exists() else dict(**owner, workspace_id="llm-materials", entries={})
        base = pin.get("material_sources", [])
        actual = imported_rows(SimpleNamespace(**owner, state_root=root), "llm-materials", base)
        matches = [s for s in actual if s["id"] == dataset and s["workspace_id"] == "llm-materials"]
        base_matches = [s for s in base if s["id"] == dataset and s["workspace_id"]=="llm-materials"]
        entry = dict(task=args.task, sha256=digest, fields=args.fields, label=state["dataset_name"],
                     base_version=base_matches[0]["version"] if base_matches else None)
        if spec.get("field_map"):
            entry["field_map"] = spec["field_map"]
        previous_entry = catalog["entries"].get(dataset, {})
        if args.source_evidence:
            if not state.get("source_root"):
                raise ValueError("请先重新扫描并显式绑定来源目录")
            entry["pdf_sources"] = bind_pdf_sources(
                args.source_evidence, Path(state["source_root"]), read(folder / "sources.json"), rows, spec["version"]
            )
        elif previous_entry.get("sha256") == digest and "pdf_sources" in previous_entry:
            entry["pdf_sources"] = previous_entry["pdf_sources"]
        if catalog["entries"].get(dataset) != entry:
            if matches:
                old_payload = {key: value for key, value in previous_entry.items() if key != "pdf_sources"}
                new_payload = {key: value for key, value in entry.items() if key != "pdf_sources"}
                same_snapshot = old_payload == new_payload
                if len(matches)!=1 or (not same_snapshot and args.replace_version != matches[0]["version"]) or matches[0]["adapter"]!="records":
                    raise ValueError("追加需要当前版本及完整合并导出")
                if set(fields) - set(columns(matches[0])):
                    raise ValueError("追加字段超出已授权范围")
                previous = read(Path(matches[0]["root"])/matches[0]["path"])
                if {r["record_id"] for r in previous} - set(obs):
                    raise ValueError("追加导出缺少已有记录")
            catalog["entries"][dataset] = entry
            save(catalog_path, catalog)
        state.update(phase="published",record_count=len(rows))
    save(status_file,state)
    print(json.dumps(state,ensure_ascii=False))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--registry",type=Path,required=True)
    p.add_argument("--project",required=True)
    p.add_argument("--task",required=True)
    cmds=p.add_subparsers(dest="command",required=True)
    s=cmds.add_parser("scan")
    s.add_argument("--pdf-dir",type=Path,required=True)
    s.add_argument("--name",required=True)
    s=cmds.add_parser("progress")
    s.add_argument("--phase",choices=["sample","extract"],required=True)
    s.add_argument("--receipt",type=Path,required=True)
    s=cmds.add_parser("publish")
    s.add_argument("--export",type=Path,required=True)
    s.add_argument("--fields",nargs="+",required=True)
    s.add_argument("--replace-version")
    s.add_argument("--source-evidence", type=Path, help="候选生成的证据清单，PDF 和文本必须来自显式扫描的来源目录")
    s.add_argument("--field-map",type=Path,help="已确认样表字段映射 JSON")
    args=p.parse_args()
    with locked(args.registry.with_suffix(".intake.lock")):
        run(args)


if __name__=="__main__":
    main()

