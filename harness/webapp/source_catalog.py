"""One-shot projections of the paired project's literature and the local tool catalog."""

import csv
import io
import json
import os
import re
import tomllib
from collections import Counter
from hashlib import sha256
from pathlib import Path

import yaml

from harness.services.mcp import Rejection

from .contracts import Fault, check_public
from .project_files import _directory, _reparse, checked_parts, read_bytes

SCREEN = "research_2026-11-20/C批_文献筛选_41-60.json"
COMPARE = "报告附件/研究地图/文献对照/文献对照数据.csv"
NOTES = "报告附件/研究地图/文献对照/文献对照说明.md"
DIGEST = re.compile(r"[0-9a-f]{64}")
NAME = re.compile(r"[\w.-]{1,160}")


def signature(value):
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    return sha256(raw).hexdigest()


def literature(root, params):
    raw = read_bytes(root, SCREEN)
    snapshot = {"source_file": SCREEN, "sha256": sha256(raw).hexdigest()}
    source = {"source_file": SCREEN, "source_sha256": snapshot["sha256"]}
    articles, counts = [], Counter()
    doi = params.get("doi")
    prop = params.get("property")
    for i, item in enumerate(json.loads(raw)["articles"]):
        if doi is not None and item["doi"].casefold() != doi.casefold():
            continue
        article = {k: item[k] for k in ("sequence", "doi", "pdf", "sha256", "disposition")}
        if len(checked_parts(article["pdf"])) != 1 or not DIGEST.fullmatch(article["sha256"]):
            raise ValueError("Invalid PDF reference")
        if "title" in item:
            article["title"] = item["title"]
        if type(article["sequence"]) is not int or any(
            not isinstance(value, str) for key, value in article.items() if key != "sequence"
        ):
            raise ValueError("Invalid article metadata")
        observations = []
        for j, obs in enumerate(item["observations"]):
            if prop is not None and obs["property"] != prop:
                continue
            row = {
                k: obs[k]
                for k in ("property", "sample", "value", "unit", "temperature_as_reported")
            }
            if type(row["value"]) not in (float, int):
                raise ValueError("Invalid observation")
            for field in ("qualifier", "uncertainty", "uncertainty_text", "value_origin", "basis"):
                if field in obs:
                    row[field] = obs[field]
            evidence = {k: obs["evidence"][k] for k in ("file", "physical_page", "locator")}
            if any(
                value is not None and type(value) not in (str, float, int)
                for value in (*row.values(), *evidence.values())
            ):
                raise ValueError("Invalid observation metadata")
            row["evidence"] = evidence
            observations.append(
                row | source | {"source_pointer": f"/articles/{i}/observations/{j}"}
            )
            counts[row["property"]] += 1
        if observations or prop is None:
            articles.append(article | {"observations": observations})

    csv_bytes = read_bytes(root, COMPARE)
    digest = sha256(csv_bytes).hexdigest()
    notes = read_bytes(root, NOTES)
    comparisons = []
    table = csv.DictReader(io.StringIO(csv_bytes.decode("utf-8-sig"), newline=""), strict=True)
    fields = ("id", "formula", "source_url", "source_location", "notes", "property_type")
    measurements = {
        "thermal_conductivity": ("kappa_W_mK", "kappa_temperature_K"),
        "linear_expansion_avg": ("alpha_per_MK", "alpha_condition"),
    }
    expected = {*fields, *(k for keys in measurements.values() for k in keys)}
    if not expected.issubset(table.fieldnames or ()):
        raise ValueError("Invalid comparison columns")
    for i, record in enumerate(table, start=1):
        if (
            doi is not None
            and record["source_url"].casefold() != "https://doi.org/" + doi.casefold()
        ):
            continue
        if None in record or any(value is None for value in record.values()):
            raise ValueError("Incomplete comparison record")
        if prop is None:
            keys = (*measurements["thermal_conductivity"], *measurements["linear_expansion_avg"])
        elif prop in measurements and record[measurements[prop][0]]:
            keys = measurements[prop]
        else:
            continue
        keys += tuple(k for k in ("plotted_A", "reproduced_in") if k in record)
        comparisons.append(
            {k: record[k] for k in (*fields, *keys)}
            | {
                "source_file": COMPARE,
                "source_sha256": digest,
                "source_record": i,
            }
        )
    return {
        "snapshot": snapshot,
        "articles": articles,
        "observations_total": counts.total(),
        "by_property": dict(counts),
        "comparisons": comparisons,
        "comparison_notes": {
            "source_file": NOTES,
            "sha256": sha256(notes).hexdigest(),
            "text": notes.decode("utf-8-sig"),
        },
    }


def subdirectories(root):
    with _directory(root) as directory, os.scandir(directory) as entries:
        return sorted(
            e.name
            for e in entries
            if e.is_dir(follow_symlinks=False) and not _reparse(e.stat(follow_symlinks=False))
        )


def skill_info(raw, directory):
    lines = raw.decode("utf-8-sig").splitlines()
    if lines[0] != "---":
        raise ValueError("Missing frontmatter")
    header = lines[1 : lines.index("---", 1)]
    try:
        data = yaml.safe_load("\n".join(header))
    except yaml.YAMLError:
        # Legacy installed skills use unquoted, one-line descriptions containing ': '.
        data = {}
        for line in header:
            key, sep, value = line.partition(":")
            if key not in ("name", "description") or not sep or key in data:
                raise ValueError("Unreadable frontmatter") from None
            data[key] = value.strip()
    name = data.get("name", directory)
    description = data["description"]
    if not NAME.fullmatch(name) or not isinstance(description, str) or not description.strip():
        raise ValueError("Invalid skill metadata")
    return {
        "name": name,
        "description": description.strip(),
        "source": f"skills/{directory}/SKILL.md",
    }


def _visible_rows(records, project):
    items = []
    partial = False
    for record in records:
        try:
            item = project(record)
            if item is not None:
                check_public(item)
                items.append(item)
        except (
            Fault,
            Rejection,
            ValueError,
            OSError,
            TypeError,
            IndexError,
            KeyError,
            AttributeError,
        ):
            partial = True
    return items, coverage("partial", "unreadable") if partial else coverage()


def _mcp_entry(pair):
    name, record = pair
    if not NAME.fullmatch(name) or not isinstance(record, dict):
        raise ValueError("Invalid MCP registration")
    command, url = record.get("command"), record.get("url")
    if not isinstance(record.get("enabled", True), bool):
        raise ValueError("Invalid MCP status")
    if (
        (command is not None and not isinstance(command, str))
        or (url is not None and not isinstance(url, str))
        or bool(command) == bool(url)
    ):
        raise ValueError("Ambiguous MCP transport")
    return dict(
        name=name,
        transport="stdio" if command else "streamable_http",
        status="configured" if record.get("enabled", True) else "disabled",
    )


def _mcp_catalog():
    home = Path.home()
    config = Path(os.environ.get("CODEX_HOME", home / ".codex"))
    if not config.is_absolute():
        raise ValueError("Invalid configuration directory")
    document = tomllib.loads(read_bytes(config, "config.toml").decode("utf-8-sig"))
    servers = document.get("mcp_servers", {})
    if not isinstance(servers, dict):
        raise ValueError("Invalid MCP catalog")
    return _visible_rows(sorted(servers.items()), _mcp_entry)


def _skill_catalog():
    root = Path.home() / ".agents/skills"

    def read(name):
        try:
            raw = read_bytes(root, f"{name}/SKILL.md")
        except Fault as exc:
            if exc.status == 404:
                return None
            raise
        return skill_info(raw, name)

    return _visible_rows(subdirectories(root), read)


def coverage(status="ready", reason=None):
    return {"status": status, "reason": reason, "as_of": None}


# Add a first-party entry here when a new reusable local capability ships.
_LOCAL_TOOLS = (
    ({
        "id": "computation-methods",
        "name": "计算方法与离线复用",
        "description": "查询计算方法，离线分析热膨胀、核对多相共存方案、准备 DeepMD 训练输入。",
        "status": "本地试用 · 三相未实算",
        "entry": "llm-materials methods",
        "scope": "用 --show 查看输入，--example 获取合成示例。热膨胀与 DeepMD 支持新包准备和回收核查。已通过本地模拟，真实提交仍走原审批与执行器。详见 docs/operations/computation-methods.md。",
    }, ("docs/operations/computation-methods.md", "packages/llm_materials/src/llm_materials/recipes/offline.py")),

    ({
        "id": "private-release",
        "name": "课题组私有数据接入",
        "description": "核对知识库与三套材料数据的版本和来源，按问题查阅获准共享的 RSI 科研经验。",
        "status": "本地试用 · 支持启动时接入",
        "entry": "python -m harness.services.private_release",
        "scope": "默认预检。启动参数 --private-pin 可核验并接入已批准的本地只读快照，不上传数据。详见 docs/operations/private-release.md。",
    }, ("harness/services/private_release.py", "harness/services/knowledge/private_experience.py", "harness/services/private_knowledge.py", "harness/services/private_materials.py", "docs/operations/private-release.md")),
    ({
        "id": "hpc-optimization",
        "name": "高性能计算优化",
        "description": "根据已有日志排查环境兼容性和性能瓶颈，设计短测方案，评估提速收益与计算成本。",
        "status": "知识型 Skill · 仅手动调用",
        "entry": "$hpc-optimization",
        "scope": "仅提供分析和建议，不在后台运行，不自动测试、改环境或提交作业。",
    }, (
        ".agents/skills/hpc-optimization/SKILL.md",
        ".agents/skills/hpc-optimization/agents/openai.yaml",
        ".agents/skills/hpc-optimization/references/optimization-guide.md",
        ".agents/skills/hpc-optimization/references/benchmark-guide.md",
        ".agents/skills/hpc-optimization/references/cost-analysis.md",
        ".agents/skills/hpc-optimization/cases/taiyuan-dcu.md",
    )),
    ({
        "id": "al-aging-validation",
        "name": "铝合金时效预测增益验证",
        "description": "调用 SciCrucible 固定来源与配方分组，对照扩库、图读、峰值选时与组织增益。依赖本地验证快照、pandas、NumPy、SciPy 和 scikit-learn 1.7.2。",
        "status": "已完成历史125条曲线与新增34篇留出对照，增量接口待新批实测",
        "entry": "scripts/dev/validate-al-aging.py",
        "scope": "默认核验已有结果，--run 在独立目录训练验证，不发布模型或写生产库。",
    }, ("scripts/dev/validate-al-aging.py",)),
    ({
        "id": "extraction-coverage",
        "name": "实验文献覆盖清点与缺口重提",
        "description": "调用 SciCrucible，按哈希清点正文和附件，对照成分表、工艺、硬度正文候选、历史记录和模型表。支持指定缺口重读、整篇重提及差异核验。子命令 figure-labels 从 PDF 指定页或 PNG 提取印字标注。子命令 recover-semantic 提取正文样品、工艺分支和硬度并单列冲突。子命令 recover-states 从原文和表格关联状态，可选 --layouts 接入按图标定的曲线和峰值标签。依赖 PyMuPDF、NumPy、SciPy、Pillow 与本地缓存的 PaddleOCR。",
        "status": "adaptive 组合正文、表格与模型判读，十篇回放51个精确候选。adaptive-curves 需指定标定，单图命中42/43个中心。adaptive-linear 自动找框、主刻度和图例符号，需模型读文字，双面板开发复测55/57。均未验证陌生论文泛化。",
        "entry": "scripts/dev/check-extraction-coverage.py",
        "scope": "仅生成离线候选和差异清单，不入库、不训练。adaptive 需要宿主模型处理本地证据包，未知图表保留待核。",
    }, ("scripts/dev/check-extraction-coverage.py",)),
    ({
        "id": "materials-figure",
        "name": "Materials Figure · 科研绘图",
        "description": "将已有分析表绘成论文曲线、分布、对照矩阵和热图，检查字号、配色与边界。",
        "status": "两项目 6 张图复绘通过",
        "entry": "llm_materials.figures",
        "scope": "本地 PNG、SVG 和来源回执。科学口径及最终审美需人工确认。",
    }, (".agents/skills/materials-figure/SKILL.md", "packages/llm_materials/src/llm_materials/figures/__init__.py")),
    ({
        "id": "measure-tem",
        "name": "TEM 板条投影测量与轮廓核验",
        "description": "调用 SciCrucible 对 TEM 和 HAADF-STEM 视场读尺、圈选条形投影，输出长度、表观宽度和视场内近邻距离。依赖 PyMuPDF、NumPy、SciPy 和 Pillow。scripts/dev/benchmark-tem.py 用于离线复跑传统算法、轻量 U-Net 与视觉筛选对照，fuse 模式可联合去重、分级、复测并导出复核图。validate 模式可核验冻结结果与 MicroAl 外部标注。trial 模式复核分组训练结果与双模型对照图，训练入口为 SciCrucible 的 scripts/train_tem_trial.py。refinement 模式复核碎段连接与端点测长，已在两组共 60 张图上离线验证，仅供开发对照。bidirectional 模式按原候选复核双向端点校正与缩放对照，仅输出离线统计。训练与复核依赖 PyTorch，联合识别需已保存的判读。",
        "status": "原版本外部验证覆盖 4/209。新模型在另一组 30 张内部留出图上覆盖 50/161，仅开发候选",
        "entry": "scripts/dev/measure-tem.py",
        "scope": "需冻结文献、图文包、状态和核定过的视场与标尺。保留投影候选，不能逐颗定相或反演真实厚度，不写实验库。",
    }, ("scripts/dev/measure-tem.py", "scripts/dev/benchmark-tem.py")),
    ({
        "id": "digitize-charts",
        "name": "铝基论文统计图读数与分布核验",
        "description": "调用 SciCrucible 标定线性轴，提取黑方块、误差棒和彩色频率柱，输出原图、标记图和读数表。依赖 PyMuPDF、NumPy、SciPy 和 Pillow。",
        "status": "离线开发样例验证",
        "entry": "scripts/dev/digitize-charts.py",
        "scope": "需冻结文献包、图文证据、状态表及核对过的刻度与图例。未确认箱界时只保留柱高，不写入实验库。",
    }, ("scripts/dev/digitize-charts.py",)),
    ({
        "id": "extract-microstructure",
        "name": "铝基论文组织提取与多源融合",
        "description": (
            "调用 SciCrucible，从可搜索 PDF 的正文、图注、无框表提"
            "取晶粒和析出相候选，关联已有工艺状态。integrate 模式合并正文"
            "、表格、统计图和 TEM 投影，按状态联查成分和性能，输出离线 SQL"
            "ite 与 CSV。screen 模式按原值、单位、相别和统计定义分级"
            "，标记疑似互换并检索同篇旁证，仅生成复核建议。link 模式只读匹配已"
            "登记 Al–Cu 库，演练原生隔离暂存、去重、版本追踪和候选视图，未发"
            "布正式数据。verify 模式比对两份独立读数与 PDF 页内数值、工"
            "艺锚点，输出待核验候选。distribution 模式核对图内标签、共"
            "用单位和分布证据，选定图框使用本机 PaddleOCR。profile"
            " 模式保留双读分布统计和空间描述，核对分箱，按同一群体文内试算 CV。"
            "cross 模式关联方法页、统计表与分布峰位，另存可核对的图中范围。"
            "evidence 模式按状态消歧，核对表注颗粒数和 SAXS 团簇尺寸的 Å 换算。"
            "fields 模式按对象和字段核验证据，保留缺均值时的形态和计数，核对分组表头及跨页图文。"
            "对 ± 和区间横线做局部字形复核，保留原页裁片。"
            "区分近似范围、集中区间、分位数和实测极值，群体有争议时仅存局部证据。"
            "核对工艺、相别、晶内或晶界位置和统计子群，单列可追溯的尺寸归属。"
            "跨段核对样品代号、工艺和表格行列，保留短引及未通过原因。"
            "依赖 PyMuPDF、NumPy 和 Pillow。"
        ),
        "status": "离线候选验证，跨页结果单列",
        "entry": "scripts/dev/extract-microstructure.py",
        "scope": "需冻结文献包和状态表。保留原文、冲突及待核验清单，不测量图中颗粒，不写入实验库。",
    }, ("scripts/dev/extract-microstructure.py",)),
    ({
        "id": "alcu-phase-names",
        "name": "铝基析出相标准词典与名称对照",
        "description": "调用 SciCrucible 词典，按样品成分核对铝基相名、撇号、结构限定和多义式。",
        "status": "三篇离线验证",
        "entry": "scripts/dev/align-alcu-phases.py",
        "scope": "需提供铝基组织证据包。仅对齐相名，未检出和结构相似项保留候选。",
    }, ("scripts/dev/align-alcu-phases.py",)),
    ({
        "id": "paper-figure-evidence",
        "name": "论文整图、分图与正文关联",
        "description": "用 SciCrucible 从 PDF 或冻结文献包提取图像和引用证据。需要 PyMuPDF、NumPy 和 Pillow。",
        "status": "三篇离线试验",
        "entry": "scripts/dev/prepare-paper-figures.py",
        "scope": "分图框和按图注顺序推定的字母均为候选。无模型权重，不写入实验数据库。",
    }, ("scripts/dev/prepare-paper-figures.py",)),
    ({
        "id": "calculation-submission-tracking",
        "name": "计算作业提交与跟踪",
        "description": "太原 DCU 的 LAMMPS 新算和兼容续算默认使用对应的 DPA1 或 DPA4C 加速版。指导 LAMMPS、DeepMD 和 VASP 提交，按空槽建议直接提交或分批补位。先核对模型、类型顺序、环境与重启来源，不能自动换势或回退。",
        "status": "双模型新算与续算启动命令已离线核对",
        "entry": "docs/operations/calculation-submission-tracking.md",
        "scope": "优先本地 SSH + Slurm，太原加速版每项 1 DCU、1 进程、8 CPU。使用 scripts/dev/taiyuan_dcu.py 预览，沿用正式审批与槽位复核。",
    }, ("docs/operations/calculation-submission-tracking.md",
        "packages/llm_materials/src/llm_materials/execution/strategy.py")),
    ({
        "id": "powder-xrd",
        "name": "粉末 XRD 分析",
        "description": "读取 RASX 或文本谱，拟合峰位与晶格常数，调用 GSAS-II 做全谱精修。",
        "status": "工程试点",
        "entry": "scripts/dev/run-xrd.ps1",
        "scope": "公开实测已通过工程验收。Hf–Zr–C–N 同样品判相与相含量定量待验收。",
    }, ("scripts/dev/run-xrd.ps1", "packages/llm_materials/src/llm_materials/xrd.py")),
    ({
        "id": "workflow-claude-proposal",
        "name": "科研闭环 Claude 研究提案",
        "description": "在已有委托上派发、回收并登记 Claude CLI 的独立研究提案。",
        "status": "隔离验收",
        "entry": "python -m harness.webapp.workflow_claude",
        "scope": "复用原委托绑定与主对话授权。生产研究提案由原科研对话派发。",
    }, ("harness/webapp/workflow_claude.py", "harness/services/lead/cli_hosts.py")),
)


def _local_tool_catalog(root):
    rows = []
    for tool, required_files in _LOCAL_TOOLS:
        try:
            for path in required_files:
                read_bytes(root, path)
        except Fault as exc:
            if exc.status == 404:
                continue
            raise
        except Rejection as exc:
            if exc.error["code"] == "RESOURCE_NOT_FOUND":
                continue
            raise
        rows.append(tool.copy())
    return rows

def tool_catalog():
    sections, public = {}, {}
    for key, read in (("mcp", _mcp_catalog), ("skills", _skill_catalog)):
        try:
            items, status = read()
        except (FileNotFoundError, NotADirectoryError):
            status = coverage("no_source", "unbound")
        except PermissionError:
            status = coverage("denied", "denied")
        except Fault as exc:
            if exc.status == 404:
                status = coverage("no_source", "unbound")
            else:
                denied = exc.status == 403
                status = coverage(
                    "denied" if denied else "partial", "denied" if denied else "unreadable"
                )
        except Rejection as exc:
            missing = exc.error["code"] == "RESOURCE_NOT_FOUND"
            status = coverage(
                "no_source" if missing else "partial", "unbound" if missing else "unreadable"
            )
        except (ValueError, OSError, KeyError, TypeError, IndexError):
            status = coverage("partial", "unreadable")
        else:
            public[key], sections[key] = items, status
            continue
        public[key], sections[key] = [], status
    try:
        public["local_tools"] = _local_tool_catalog(Path(__file__).resolve().parents[2])
        sections["local_tools"] = coverage()
    except (Fault, Rejection, OSError, ValueError):
        public["local_tools"] = []
        sections["local_tools"] = coverage("partial", "unreadable")
    # A repo skill may also be installed in the user's skill directory.
    local_skills = {f"skills/{row['id']}/SKILL.md" for row in public["local_tools"]
                    if row["entry"] == "$" + row["id"]}
    public["skills"] = [row for row in public["skills"] if row.get("source") not in local_skills]
    return public | {"snapshot": {"sha256": signature(public)}, "section_coverage": sections}
