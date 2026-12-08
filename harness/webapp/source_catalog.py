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
    return public | {"snapshot": {"sha256": signature(public)}, "section_coverage": sections}
