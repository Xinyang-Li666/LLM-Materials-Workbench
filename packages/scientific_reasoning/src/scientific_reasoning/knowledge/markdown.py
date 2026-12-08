"""Safe, deterministic Markdown knowledge-page loading and rendering."""

from __future__ import annotations

import hashlib
import re
from datetime import date, datetime
from pathlib import Path
from typing import Any

import yaml
from pydantic import ConfigDict, JsonValue, field_validator

from ..models import NonEmptyStr, Sha256Hex, StrictContract

_MARKDOWN_SUFFIXES = {".md", ".markdown"}
_HEADING = re.compile(r"^#\s+(.+?)\s*$", re.MULTILINE)


class MarkdownLoadError(ValueError):
    """Raised when one Markdown source cannot be safely or faithfully loaded."""


class DuplicateDocumentIdError(MarkdownLoadError):
    """Raised when two pages claim the same explicit or persisted identity."""


class MarkdownDiagnostic(StrictContract):
    code: NonEmptyStr
    message: NonEmptyStr
    path: Path


class MarkdownKnowledgePage(StrictContract):
    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=False)

    document_id: NonEmptyStr
    metadata: dict[str, JsonValue]
    body: str
    body_hash: Sha256Hex
    path: Path
    diagnostics: tuple[MarkdownDiagnostic, ...] = ()

    @field_validator("body")
    @classmethod
    def require_nonempty_body(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Markdown body must not be empty")
        return value


def load_markdown(
    path: Path,
    *,
    root: Path | None = None,
    root_id: str = "local",
) -> MarkdownKnowledgePage:
    """Load one Markdown page without discarding unknown frontmatter fields."""
    source = path.resolve(strict=False)
    if path.suffix.lower() not in _MARKDOWN_SUFFIXES:
        raise MarkdownLoadError(f"{path}: unsupported Markdown extension")
    if root is not None:
        resolved_root = root.resolve(strict=False)
        try:
            source.relative_to(resolved_root)
        except ValueError as exc:
            raise MarkdownLoadError(f"{path}: Markdown path is outside root") from exc
    else:
        resolved_root = source.parent
    if not source.is_file():
        raise MarkdownLoadError(f"{path}: Markdown file is missing or unreadable")
    try:
        text = source.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise MarkdownLoadError(f"{path}: Markdown file is unreadable") from exc
    if not text:
        raise MarkdownLoadError(f"{path}: empty Markdown document")

    metadata, body = _split_frontmatter(path, text)
    if not body.strip():
        raise MarkdownLoadError(f"{path}: empty Markdown body")
    relative = source.relative_to(resolved_root).as_posix()
    document_id = metadata.get("document_id")
    if not isinstance(document_id, str) or not document_id.strip():
        identity = f"{root_id}:{relative}".encode()
        document_id = f"legacy-{hashlib.sha256(identity).hexdigest()[:24]}"
        metadata["document_id"] = document_id
    title = metadata.get("title")
    if not isinstance(title, str) or not title.strip():
        heading = _HEADING.search(body)
        metadata["title"] = heading.group(1) if heading else path.stem
    digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
    return MarkdownKnowledgePage(
        document_id=document_id,
        metadata=metadata,
        body=body,
        body_hash=digest,
        path=source,
    )


def render_markdown(page: MarkdownKnowledgePage) -> str:
    """Render deterministic UTF-8 Markdown with safe YAML frontmatter."""
    metadata = dict(page.metadata)
    metadata["document_id"] = page.document_id
    frontmatter = yaml.safe_dump(
        metadata,
        allow_unicode=True,
        default_flow_style=False,
        sort_keys=True,
    ).rstrip("\n")
    return f"---\n{frontmatter}\n---\n{page.body}"


def discover_markdown(root: Path, *, root_id: str = "local") -> tuple[MarkdownKnowledgePage, ...]:
    """Load all Markdown pages below a root and reject ambiguous identities."""
    resolved_root = root.resolve(strict=False)
    if not resolved_root.is_dir():
        raise MarkdownLoadError(f"{root}: Markdown root is missing or unreadable")
    paths = sorted(
        path
        for path in resolved_root.rglob("*")
        if path.suffix.lower() in _MARKDOWN_SUFFIXES
    )
    pages: list[MarkdownKnowledgePage] = []
    identities: dict[str, Path] = {}
    for path in paths:
        page = load_markdown(path, root=resolved_root, root_id=root_id)
        previous = identities.get(page.document_id)
        if previous is not None:
            raise DuplicateDocumentIdError(
                f"duplicate document_id {page.document_id!r}: {previous} and {page.path}"
            )
        identities[page.document_id] = page.path
        pages.append(page)
    return tuple(pages)


def _split_frontmatter(path: Path, text: str) -> tuple[dict[str, JsonValue], str]:
    lines = text.splitlines(keepends=True)
    if not lines or lines[0].strip() != "---":
        return {}, text
    closing = next(
        (index for index, line in enumerate(lines[1:], start=1) if line.strip() == "---"),
        None,
    )
    if closing is None:
        raise MarkdownLoadError(f"{path}: frontmatter has no closing delimiter")
    raw = "".join(lines[1:closing])
    try:
        loaded = yaml.safe_load(raw) if raw.strip() else {}
    except yaml.YAMLError as exc:
        raise MarkdownLoadError(f"{path}: invalid frontmatter YAML") from exc
    if not isinstance(loaded, dict) or not all(isinstance(key, str) for key in loaded):
        raise MarkdownLoadError(f"{path}: frontmatter must be a string-keyed mapping")
    metadata = {str(key): _json_value(value) for key, value in loaded.items()}
    return metadata, "".join(lines[closing + 1 :])


def _json_value(value: Any) -> JsonValue:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, list):
        return [_json_value(item) for item in value]
    if isinstance(value, dict) and all(isinstance(key, str) for key in value):
        return {str(key): _json_value(item) for key, item in value.items()}
    raise MarkdownLoadError(f"frontmatter contains unsupported value: {type(value).__name__}")
