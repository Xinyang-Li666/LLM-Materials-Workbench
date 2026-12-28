"""Read only the concrete workfiles and source pinned by a trusted Host."""

import os
import re
import stat
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from llm_materials.config.models import KnowledgeConfig
from llm_materials.knowledge.scicrucible import resolve_scicrucible_binding

from . import Rejection, require_version, scoped_path
from .deployment_bindings import create_project_server

SOURCES = {
    "report": ("research-progress.md", "text/markdown"),
    "results": ("execution-status.json", "application/json"),
}
SECTIONS = tuple(SOURCES)
FILE_LIMIT = 8 * 1024 * 1024
PAGE_LIMIT = 16 * 1024
NEWLINE = re.compile(rb"\r\n|[\r\n]")
FENCE = re.compile(rb"(?:\A(?:\xef\xbb\xbf)?|(?<=[\r\n])) {0,3}(`{3,}|~{3,})([^\r\n]*)")


def _breaks(body: bytes, end: int) -> int:
    return body.count(b"\r", 0, end) + body.count(b"\n", 0, end) - body.count(b"\r\n", 0, end)


@dataclass(frozen=True)
class ArtifactSnapshot:
    kind: str
    version: int
    body: bytes
    sha256: str
    total_lines: int


def describe_snapshot(snapshot: ArtifactSnapshot) -> dict:
    source, media = SOURCES[snapshot.kind]
    return {
        "status": "ready",
        "version": snapshot.version,
        "source": source,
        "media_type": media,
        "encoding": "utf-8",
        "size_bytes": len(snapshot.body),
        "total_lines": snapshot.total_lines,
        "sha256": snapshot.sha256,
    }


def _inside_character_or_crlf(body: bytes, index: int) -> bool:
    return 0 < index < len(body) and (
        body[index] & 0xC0 == 0x80 or body[index - 1 : index + 1] == b"\r\n"
    )


def _fence_context(body: bytes, offset: int) -> dict:
    fence = b""
    for match in FENCE.finditer(body, 0, offset):
        # Only completed source lines preceding this page may change its context.
        if (
            match.end() == offset
            and offset < len(body)
            and body[offset : offset + 1] not in (b"\r", b"\n")
        ):
            break
        marker, tail = match.groups()
        if not fence and not (marker.startswith(b"`") and b"`" in tail):
            fence = marker
        elif fence and marker.startswith(fence) and not tail.strip(b" \t"):
            fence = b""
    return {
        "starts_in_fence": bool(fence),
        "fence_char": fence[:1].decode() or None,
        "fence_length": len(fence),
    }


def slice_page(snapshot: ArtifactSnapshot, *, offset: int, line_limit: int) -> dict:
    body = snapshot.body
    size = len(body)
    if (
        type(offset) is not int
        or not 0 <= offset < max(size, 1)
        or _inside_character_or_crlf(body, offset)
    ):
        raise Rejection("INVALID_OFFSET", "page:offset")
    if type(line_limit) is not int:
        raise Rejection("INVALID_PARAMETER", "page:lines")
    lines = max(1, min(line_limit, 80))
    ceiling = min(size, offset + PAGE_LIMIT)
    while _inside_character_or_crlf(body, ceiling):
        ceiling -= 1
    end = ceiling
    for n, match in enumerate(NEWLINE.finditer(body, offset, ceiling), 1):
        if ceiling < size or n == lines:
            end = match.end()
        if n == lines:
            break
    chunk = body[offset:end]
    start = _breaks(body, offset) + 1 if size else None
    terminated = chunk.endswith((b"\n", b"\r"))
    result = {
        "offset": offset,
        "end_offset": end,
        "next_offset": end if end < size else None,
        "start_line": start,
        "end_line": start + _breaks(chunk, len(chunk)) - int(terminated) if size else None,
        "starts_mid_line": bool(offset and body[offset - 1 : offset] not in (b"\n", b"\r")),
        "ends_mid_line": end < size and not terminated,
        "total_lines": snapshot.total_lines,
        "total_bytes": size,
        "eof": end == size,
        "page_sha256": sha256(chunk).hexdigest(),
        "text": chunk.decode("utf-8"),
    }
    if snapshot.kind == "report":
        result["markdown_context"] = _fence_context(body, offset)
    return result


def _file_identity(info: os.stat_result) -> tuple:
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


class WorkbenchArtifacts:
    def __init__(self, root: Path, entries: dict, *, results_reader=None):
        self.root = root
        self.entries = entries
        self.results_reader = results_reader

    def _read(self, kind: str, requested_version: int | None):
        entry = self.entries.get(kind)
        if entry is None:
            return None
        version = require_version(entry["version"], "artifact:version")
        if requested_version is not None and requested_version != version:
            return None
        if kind == "results" and self.results_reader is not None:
            self.results_reader()
            return version, SOURCES[kind][0] + ":1"
        path = scoped_path(self.root / entry["path"], self.root)
        if not path.is_file():
            return None
        with path.open("rb") as stream:
            stream.read(1)
        return version, path.relative_to(self.root).as_posix() + ":1"

    def read_snapshot(
        self, kind: str, requested_version: int, *, protected_literals: tuple[bytes, ...]
    ):
        if kind not in SOURCES:
            raise Rejection("INVALID_PARAMETER", "artifact:kind")
        entry = self.entries.get(kind)
        if not entry:
            raise Rejection("RESOURCE_NOT_FOUND", "artifact:registration", status="unavailable")
        source = SOURCES[kind][0]
        if entry.get("path") != source:
            raise Rejection("ACCESS_DENIED", "artifact:source")
        version = require_version(entry.get("version"), "artifact:version")
        if require_version(requested_version, "artifact:version") != version:
            raise Rejection("CONTENT_CHANGED", "artifact:version")
        if kind == "results" and self.results_reader is not None:
            return self._snapshot(kind, version, self.results_reader(), protected_literals)
        path = scoped_path(self.root / source, self.root)
        try:
            expected = path.stat()
            if not stat.S_ISREG(expected.st_mode):
                raise Rejection("RESOURCE_NOT_FOUND", "artifact:file", status="unavailable")
            with path.open("rb") as stream:
                before = os.fstat(stream.fileno())
                if _file_identity(before) != _file_identity(expected):
                    raise Rejection("CONTENT_CHANGED", "artifact:file")
                if before.st_size > FILE_LIMIT:
                    raise Rejection("CONTENT_TOO_LARGE", "artifact:size")
                body = stream.read(FILE_LIMIT + 1)
                final = os.fstat(stream.fileno())
                try:
                    current = scoped_path(path, self.root).stat()
                except (OSError, Rejection):
                    raise Rejection("CONTENT_CHANGED", "artifact:file") from None
                if not (
                    _file_identity(before) == _file_identity(final) == _file_identity(current)
                    and len(body) == before.st_size
                ):
                    raise Rejection("CONTENT_CHANGED", "artifact:file")
        except OSError:
            raise Rejection("RESOURCE_NOT_FOUND", "artifact:file", status="unavailable") from None
        return self._snapshot(kind, version, body, protected_literals)

    @staticmethod
    def _snapshot(kind, version, body, protected_literals):
        if len(body) > FILE_LIMIT:
            raise Rejection("CONTENT_TOO_LARGE", "artifact:size")
        if any(value and value in body for value in protected_literals):
            raise Rejection("CONTENT_RESTRICTED", "artifact:content")
        try:
            body.decode("utf-8")
        except UnicodeDecodeError:
            raise Rejection("INVALID_ENCODING", "artifact:encoding") from None
        total = _breaks(body, len(body)) + int(bool(body) and not body.endswith((b"\r", b"\n")))
        return ArtifactSnapshot(kind, version, body, sha256(body).hexdigest(), total)

    def __call__(self, binding, view, scope, version):
        if view != "artifact" or set(scope) != {"artifact_ref"}:
            return None
        if Path(binding["authoritative_project_root"]) != self.root:
            raise Rejection("ACCESS_DENIED", "artifact:project")
        ref = scope["artifact_ref"]
        for kind in SECTIONS:
            if ref == f"mcp:workbench/{kind}" and (found := self._read(kind, version)):
                return ref, found[0]
        return None

    def status(self, kind):
        try:
            found = self._read(kind, None)
        except OSError:
            found = None
        if found:
            return {"status": "ready", "version": found[0], "locations": [found[1]]}
        return {"status": "unavailable", "code": "RESOURCE_NOT_FOUND"}


def open_workbench_read(layout, project: str, version: int, config: dict, *, read_entry=None):
    root = scoped_path(layout.project_dir(project), layout.root)
    artifacts = WorkbenchArtifacts(root, config.get("artifacts", {}))
    evidence = config.get("evidence")
    knowledge, dataset = None, None
    if evidence is not None:
        native_root = Path(evidence["root"]).resolve()
        knowledge = KnowledgeConfig(
            scicrucible_project_root=native_root,
            scicrucible_python=Path(evidence["python"]) if "python" in evidence else None,
        )
        selected = scoped_path(native_root / evidence["dataset"], native_root)
        if selected.exists() and resolve_scicrucible_binding(knowledge).status == "available":
            dataset = selected
    server = create_project_server(
        state_root=layout.root, project_id=project, binding_version=version,
        read_resource=artifacts, knowledge=knowledge, dataset=dataset,
        **({"read_entry": read_entry} if read_entry is not None else {}),
    )
    return server, artifacts, dataset


def create_stdio_server(*, read_entry=None):
    """Use server-side read bindings from a noncredential deployment JSON file."""
    import json
    import os

    from llm_materials.storage.layout import StorageLayout

    config_path = Path(os.environ["MATERIALS_MCP_READ_BINDINGS"])
    config = json.loads(config_path.read_bytes())
    version = require_version(config["ownership_version"], "identity:binding-version")
    return open_workbench_read(
        StorageLayout(Path(config["state_root"])), config["project_id"], version, config, read_entry=read_entry
    )[0]
