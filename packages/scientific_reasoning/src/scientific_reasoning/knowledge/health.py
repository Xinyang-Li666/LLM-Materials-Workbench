"""Read-only structural and content diagnostics for local knowledge trees."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from ..models import NonEmptyStr, StrictContract


class KnowledgeDiagnostic(StrictContract):
    code: NonEmptyStr
    path: Path
    message: NonEmptyStr


class LocalKnowledgeHealth(StrictContract):
    metrics: dict[str, int]
    diagnostics: tuple[KnowledgeDiagnostic, ...]
    modified_paths: tuple[Path, ...] = ()


def inspect_knowledge_health(
    root: Path,
    *,
    max_method_characters: int = 30_000,
) -> LocalKnowledgeHealth:
    pages = tuple(sorted(root.rglob("*.md"))) if root.exists() else ()
    before = {path: _file_hash(path) for path in pages}
    diagnostics: list[KnowledgeDiagnostic] = []
    relative_names = {
        path.relative_to(root).with_suffix("").as_posix().casefold() for path in pages
    }
    stems = {path.stem.casefold() for path in pages}
    links_by_page: dict[Path, tuple[str, ...]] = {}
    incoming: dict[str, int] = {name: 0 for name in relative_names}
    content_hashes: dict[str, list[Path]] = {}

    for path in pages:
        text = path.read_text(encoding="utf-8", errors="replace")
        links = tuple(re.findall(r"\[\[([^\]|#]+)", text))
        links_by_page[path] = links
        for link in links:
            normalized = link.strip().replace("\\", "/").removesuffix(".md").casefold()
            if normalized not in relative_names and Path(normalized).name not in stems:
                diagnostics.append(
                    KnowledgeDiagnostic(
                        code="BROKEN_LINK",
                        path=path,
                        message=f"Unresolved link: {link}",
                    )
                )
            else:
                for name in incoming:
                    if name == normalized or Path(name).name == Path(normalized).name:
                        incoming[name] += 1
        relative = path.relative_to(root).as_posix().casefold()
        if "literature/" in relative and re.search(r"\b10\.\d{4,9}/\S+", text) is None:
            diagnostics.append(
                KnowledgeDiagnostic(code="MISSING_DOI", path=path, message="No DOI found")
            )
        if ("methods/" in relative or "method/" in relative) and len(text) > max_method_characters:
            diagnostics.append(
                KnowledgeDiagnostic(
                    code="OVERLONG_METHOD_PAGE",
                    path=path,
                    message="Method page exceeds configured character budget",
                )
            )
        content_hashes.setdefault(hashlib.sha256(text.encode()).hexdigest(), []).append(path)

    for path in pages:
        relative = path.relative_to(root).with_suffix("").as_posix().casefold()
        if path.name.casefold() == "index.md":
            continue
        if not links_by_page[path] and incoming.get(relative, 0) == 0:
            diagnostics.append(
                KnowledgeDiagnostic(code="ORPHAN_PAGE", path=path, message="Page has no links")
            )
    for duplicate_paths in content_hashes.values():
        for path in duplicate_paths[1:]:
            diagnostics.append(
                KnowledgeDiagnostic(
                    code="DUPLICATE_PAGE",
                    path=path,
                    message="Page duplicates another knowledge page",
                )
            )

    corrupt_indexes = 0
    for index_path in (root / "manifest.json", root / "index.json"):
        if not index_path.exists():
            continue
        try:
            json.loads(index_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            corrupt_indexes += 1
            diagnostics.append(
                KnowledgeDiagnostic(
                    code="CORRUPT_INDEX",
                    path=index_path,
                    message="Index is not valid JSON",
                )
            )

    after = {path: _file_hash(path) for path in pages}
    modified = tuple(path for path in pages if before[path] != after[path])
    metrics = {
        "pages": len(pages),
        "broken_links": _count(diagnostics, "BROKEN_LINK"),
        "orphan_pages": _count(diagnostics, "ORPHAN_PAGE"),
        "corrupt_indexes": corrupt_indexes,
        "missing_doi": _count(diagnostics, "MISSING_DOI"),
        "overlong_method_pages": _count(diagnostics, "OVERLONG_METHOD_PAGE"),
        "duplicate_pages": _count(diagnostics, "DUPLICATE_PAGE"),
    }
    return LocalKnowledgeHealth(
        metrics=metrics,
        diagnostics=tuple(diagnostics),
        modified_paths=modified,
    )


def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _count(items: list[KnowledgeDiagnostic], code: str) -> int:
    return sum(item.code == code for item in items)
