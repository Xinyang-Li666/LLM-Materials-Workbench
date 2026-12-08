"""Atomic, versioned storage for integrated scientific knowledge."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Mapping
from enum import StrEnum
from hashlib import sha256
from pathlib import Path, PurePosixPath
from typing import TypedDict, cast
from uuid import uuid4

from filelock import FileLock

from ..models import StrictContract
from .markdown import MarkdownKnowledgePage, load_markdown, render_markdown
from .models import (
    EvidenceReviewStatus,
    ExtractionIdentity,
    IngestRecord,
    KnowledgeChunk,
    KnowledgeDocumentRevision,
    KnowledgeOrigin,
    KnowledgeSource,
)


class UnsafeKnowledgePathError(ValueError):
    """Raised when an output name can escape its knowledge asset directory."""


class StoreCommitResult(StrictContract):
    ingest_id: str
    created: bool
    manifest_path: Path
    chunks_path: Path
    page_paths: tuple[Path, ...] = ()
    extraction_key: str | None = None


class KnowledgeSyncStatus(StrEnum):
    UNCHANGED = "unchanged"
    UPDATED = "updated"
    CONFLICT = "conflict"
    INVALID = "invalid"


class KnowledgeSyncResult(StrictContract):
    document_id: str
    revision: str | None = None
    status: KnowledgeSyncStatus
    body_hash: str | None = None
    diagnostics: tuple[str, ...] = ()
    candidate_path: Path | None = None


class _SourceEntry(TypedDict):
    ingest_id: str
    source: dict[str, object]
    chunks_path: str
    pages: list[str]
    method_cards: list[str]


class _Manifest(TypedDict):
    version: int
    sources: list[_SourceEntry]
    logical_sources: dict[str, list[str]]


class KnowledgeStore:
    def __init__(
        self,
        root: Path,
        *,
        replacer: Callable[[Path, Path], None] = os.replace,
    ) -> None:
        self._root = root
        self._replace = replacer

    def lookup(self, content_hash: str) -> StoreCommitResult | None:
        manifest_path = self._root / "manifest.json"
        manifest = self._read_manifest(manifest_path)
        existing = next(
            (
                entry
                for entry in manifest["sources"]
                if entry["source"]["content_hash"] == content_hash
            ),
            None,
        )
        if existing is None:
            return None
        ingest_id = existing["ingest_id"]
        return StoreCommitResult(
            ingest_id=ingest_id,
            created=False,
            manifest_path=manifest_path,
            chunks_path=self._root / "chunks" / f"{ingest_id}.jsonl",
            page_paths=tuple(self._root / value for value in existing.get("pages", [])),
        )

    def record_progress(self, request_id: str, record: IngestRecord) -> Path:
        name = sha256(request_id.encode()).hexdigest()
        path = self._root / "ingest-progress" / f"{name}.json"
        self._atomic_write(path, record.model_dump_json(indent=2) + "\n")
        return path

    def lookup_extraction(self, extraction_key: str) -> StoreCommitResult | None:
        path = self._root / "extractions" / f"{extraction_key}.json"
        if not path.exists():
            return None
        payload = json.loads(path.read_text(encoding="utf-8"))
        return StoreCommitResult(
            ingest_id=str(payload["ingest_id"]),
            created=False,
            manifest_path=self._root / "manifest.json",
            chunks_path=self._root / str(payload["chunks_path"]),
            page_paths=tuple(self._root / value for value in payload["page_paths"]),
            extraction_key=extraction_key,
        )

    def load_chunks(self, ingest_id: str) -> tuple[KnowledgeChunk, ...]:
        path = self._root / "chunks" / f"{ingest_id}.jsonl"
        return tuple(
            KnowledgeChunk.model_validate_json(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )

    def sync_document(
        self, path: Path, *, expected_body_hash: str | None = None
    ) -> KnowledgeSyncResult:
        """Record a human edit as an immutable, unapproved revision."""
        try:
            page = load_markdown(path, root=self._root)
        except (OSError, ValueError) as exc:
            return KnowledgeSyncResult(
                document_id=path.parent.name or "unknown",
                status=KnowledgeSyncStatus.INVALID,
                diagnostics=(str(exc),),
            )
        with FileLock(self._root / ".knowledge.lock", timeout=10):
            latest = self._latest_revision(page.document_id)
            if latest is None:
                return KnowledgeSyncResult(
                    document_id=page.document_id,
                    status=KnowledgeSyncStatus.INVALID,
                    body_hash=page.body_hash,
                    diagnostics=("missing revision metadata",),
                )
            if expected_body_hash is not None and latest.body_hash != expected_body_hash:
                return KnowledgeSyncResult(
                    document_id=page.document_id,
                    revision=latest.revision,
                    status=KnowledgeSyncStatus.CONFLICT,
                    body_hash=latest.body_hash,
                    diagnostics=("expected body hash does not match recorded revision",),
                )
            if page.body_hash == latest.body_hash:
                return KnowledgeSyncResult(
                    document_id=page.document_id,
                    revision=latest.revision,
                    status=KnowledgeSyncStatus.UNCHANGED,
                    body_hash=page.body_hash,
                )
            revision = page.body_hash[:20]
            rendered = render_markdown(page)
            revision_path = self._root / "revisions" / page.document_id / f"{revision}.md"
            metadata_path = self._root / "metadata" / page.document_id / f"{revision}.json"
            record = KnowledgeDocumentRevision(
                document_id=page.document_id,
                revision=revision,
                body_hash=page.body_hash,
                source_ids=latest.source_ids,
                source_hashes=latest.source_hashes,
                evidence_bindings=(),
                origin=KnowledgeOrigin.USER_EDITED,
                parent_revision=latest.revision,
                evidence_status=EvidenceReviewStatus.NEEDS_REVIEW,
                execution_parameters_approved=False,
            )
            if revision_path.exists() and revision_path.read_text(encoding="utf-8") != rendered:
                return KnowledgeSyncResult(
                    document_id=page.document_id,
                    status=KnowledgeSyncStatus.CONFLICT,
                    body_hash=page.body_hash,
                    diagnostics=("immutable revision path contains different content",),
                )
            if not revision_path.exists():
                self._atomic_write(revision_path, rendered)
            metadata = record.model_dump(mode="json")
            self._atomic_write(
                metadata_path,
                json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            )
            return KnowledgeSyncResult(
                document_id=page.document_id,
                revision=revision,
                status=KnowledgeSyncStatus.UPDATED,
                body_hash=page.body_hash,
            )

    def stage_generated_candidate(
        self,
        document_id: str,
        body: str,
        *,
        expected_body_hash: str,
    ) -> KnowledgeSyncResult:
        """Stage generated text when current Markdown no longer matches its base."""
        current = self._root / "pages" / document_id / "current.md"
        if not current.is_file():
            return KnowledgeSyncResult(
                document_id=document_id,
                status=KnowledgeSyncStatus.INVALID,
                diagnostics=("current page is missing",),
            )
        page = load_markdown(current, root=self._root)
        if page.body_hash != expected_body_hash:
            candidate_body = body if body.endswith("\n") else body + "\n"
            candidate_hash = sha256(candidate_body.encode()).hexdigest()
            candidate = self._root / "candidates" / document_id / f"{candidate_hash[:20]}.md"
            candidate_page = MarkdownKnowledgePage(
                document_id=document_id,
                metadata={
                    **page.metadata,
                    "origin": "generated_candidate",
                    "base_body_hash": expected_body_hash,
                    "evidence_status": "needs_review",
                    "execution_parameters_approved": False,
                },
                body=candidate_body,
                body_hash=candidate_hash,
                path=candidate,
            )
            self._atomic_write(candidate, render_markdown(candidate_page))
            return KnowledgeSyncResult(
                document_id=document_id,
                status=KnowledgeSyncStatus.CONFLICT,
                body_hash=page.body_hash,
                diagnostics=("current page changed; generated content staged as candidate",),
                candidate_path=candidate,
            )
        return KnowledgeSyncResult(
            document_id=document_id,
            status=KnowledgeSyncStatus.UNCHANGED,
            body_hash=page.body_hash,
            diagnostics=("candidate requires reviewed application",),
        )

    def resolve_revision(self, document_id: str, reference: str) -> Path | None:
        """Resolve either a revision id or an exact historic body hash."""
        directory = self._root / "metadata" / document_id
        if not directory.is_dir():
            return None
        for metadata_path in sorted(directory.glob("*.json")):
            payload = json.loads(metadata_path.read_text(encoding="utf-8"))
            if payload.get("revision") == reference or payload.get("body_hash") == reference:
                target = self._root / "revisions" / document_id / f"{payload['revision']}.md"
                return target if target.is_file() else None
        return None

    def _latest_revision(self, document_id: str) -> KnowledgeDocumentRevision | None:
        directory = self._root / "metadata" / document_id
        if not directory.is_dir():
            return None
        records = [
            KnowledgeDocumentRevision.model_validate_json(path.read_text(encoding="utf-8"))
            for path in directory.glob("*.json")
        ]
        return max(records, key=lambda item: item.updated_at) if records else None

    def commit(
        self,
        source: KnowledgeSource,
        chunks: tuple[KnowledgeChunk, ...],
        *,
        pages: Mapping[str, str],
        method_cards: Mapping[str, str],
        extraction_identity: ExtractionIdentity | None = None,
    ) -> StoreCommitResult:
        self._root.mkdir(parents=True, exist_ok=True)
        with FileLock(self._root / ".knowledge.lock", timeout=10):
            return self._commit_unlocked(
                source,
                chunks,
                pages=pages,
                method_cards=method_cards,
                extraction_identity=extraction_identity,
            )

    def prepare(
        self,
        source: KnowledgeSource,
        chunks: tuple[KnowledgeChunk, ...],
    ) -> StoreCommitResult:
        """Persist parsed chunks without creating extracted pages or method cards."""
        return self.commit(source, chunks, pages={}, method_cards={})

    def _commit_unlocked(
        self,
        source: KnowledgeSource,
        chunks: tuple[KnowledgeChunk, ...],
        *,
        pages: Mapping[str, str],
        method_cards: Mapping[str, str],
        extraction_identity: ExtractionIdentity | None,
    ) -> StoreCommitResult:
        manifest_path = self._root / "manifest.json"
        manifest = self._read_manifest(manifest_path)
        existing = next(
            (
                entry
                for entry in manifest["sources"]
                if entry["source"]["content_hash"] == source.content_hash
            ),
            None,
        )
        if extraction_identity is not None:
            extracted = self.lookup_extraction(extraction_identity.extraction_key)
            if extracted is not None:
                return extracted
        if existing is not None and extraction_identity is None:
            ingest_id = str(existing["ingest_id"])
            return StoreCommitResult(
                ingest_id=ingest_id,
                created=False,
                manifest_path=manifest_path,
                chunks_path=self._root / "chunks" / f"{ingest_id}.jsonl",
                page_paths=tuple(
                    self._root / value for value in existing.get("pages", [])
                ),
            )

        ingest_id = (
            str(existing["ingest_id"])
            if existing is not None
            else f"ingest-{source.content_hash[:20]}"
        )
        chunks_path = self._root / "chunks" / f"{ingest_id}.jsonl"
        page_targets: dict[Path, str] = {}
        revision_targets: dict[Path, str] = {}
        metadata_targets: dict[Path, str] = {}
        document_chunks: dict[Path, str] = {}
        for name, content in pages.items():
            self._safe_target(self._root / "pages", name)
            body = content if content.endswith("\n") else content + "\n"
            identity_suffix = (
                extraction_identity.extraction_key
                if extraction_identity is not None
                else name
            )
            document_id = "doc-" + sha256(
                f"{source.logical_source_id}:{identity_suffix}".encode()
            ).hexdigest()[:24]
            revision = source.content_hash[:20]
            page = MarkdownKnowledgePage(
                document_id=document_id,
                metadata={
                    "document_id": document_id,
                    "title": source.title,
                    "source_id": source.source_id,
                    "logical_source_id": source.logical_source_id,
                    "source_kind": source.kind.value,
                    "source_hash": source.content_hash,
                    "revision": revision,
                    "origin": "generated",
                    "legacy_page_name": name,
                },
                body=body,
                body_hash=sha256(body.encode()).hexdigest(),
                path=self._root / "pages" / document_id / "current.md",
            )
            rendered = render_markdown(page)
            current_path = self._root / "pages" / document_id / "current.md"
            revision_path = self._root / "revisions" / document_id / f"{revision}.md"
            metadata_path = self._root / "metadata" / document_id / f"{revision}.json"
            chunks_copy = self._root / "chunks" / document_id / f"{revision}.jsonl"
            page_targets[current_path] = rendered
            revision_targets[revision_path] = rendered
            revision_record = KnowledgeDocumentRevision(
                document_id=document_id,
                revision=revision,
                body_hash=page.body_hash,
                source_ids=(source.source_id,),
                source_hashes=(source.content_hash,),
                origin=KnowledgeOrigin.GENERATED,
            )
            metadata_targets[metadata_path] = revision_record.model_dump_json(indent=2) + "\n"
            document_chunks[chunks_copy] = ""
        card_targets = {
            self._safe_target(self._root / "method-cards" / ingest_id, name): content
            for name, content in method_cards.items()
        }

        chunk_content = "".join(
            json.dumps(chunk.model_dump(mode="json"), ensure_ascii=False, sort_keys=True)
            + "\n"
            for chunk in chunks
        )
        self._atomic_write(chunks_path, chunk_content)
        for path in document_chunks:
            document_chunks[path] = chunk_content
        for path, content in (
            *revision_targets.items(),
            *metadata_targets.items(),
            *document_chunks.items(),
            *card_targets.items(),
            *page_targets.items(),
        ):
            if path in revision_targets and path.exists():
                if path.read_text(encoding="utf-8") != content:
                    raise ValueError("immutable knowledge revision has different content")
                continue
            self._atomic_write(path, content)

        entry: _SourceEntry = {
            "ingest_id": ingest_id,
            "source": source.model_dump(mode="json"),
            "chunks_path": str(chunks_path.relative_to(self._root)).replace("\\", "/"),
            "pages": [
                str(path.relative_to(self._root)).replace("\\", "/")
                for path in page_targets
            ],
            "method_cards": [
                str(path.relative_to(self._root)).replace("\\", "/")
                for path in card_targets
            ],
        }
        if existing is None:
            manifest["sources"].append(entry)
            manifest["logical_sources"].setdefault(source.logical_source_id, []).append(
                ingest_id
            )
        else:
            known_pages = existing["pages"]
            for value in entry["pages"]:
                if value not in known_pages:
                    known_pages.append(value)
        self._atomic_write(
            manifest_path,
            json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        )
        if extraction_identity is not None:
            extraction_path = (
                self._root
                / "extractions"
                / f"{extraction_identity.extraction_key}.json"
            )
            self._atomic_write(
                extraction_path,
                json.dumps(
                    {
                        "identity": extraction_identity.model_dump(mode="json"),
                        "ingest_id": ingest_id,
                        "chunks_path": str(chunks_path.relative_to(self._root)).replace(
                            "\\", "/"
                        ),
                        "page_paths": [
                            str(path.relative_to(self._root)).replace("\\", "/")
                            for path in page_targets
                        ],
                    },
                    ensure_ascii=False,
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
            )
        return StoreCommitResult(
            ingest_id=ingest_id,
            created=True,
            manifest_path=manifest_path,
            chunks_path=chunks_path,
            page_paths=tuple(page_targets),
            extraction_key=(
                extraction_identity.extraction_key
                if extraction_identity is not None
                else None
            ),
        )

    @staticmethod
    def _read_manifest(path: Path) -> _Manifest:
        if not path.exists():
            return {"version": 1, "sources": [], "logical_sources": {}}
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("knowledge manifest must be an object")
        sources = payload.get("sources")
        logical_sources = payload.get("logical_sources")
        if not isinstance(sources, list) or not isinstance(logical_sources, dict):
            raise ValueError("knowledge manifest has an invalid structure")
        return cast("_Manifest", payload)

    @staticmethod
    def _safe_target(base: Path, name: str) -> Path:
        relative = PurePosixPath(name)
        if relative.is_absolute() or ".." in relative.parts or "\\" in name:
            raise UnsafeKnowledgePathError(f"unsafe knowledge output path: {name}")
        target = base.joinpath(*relative.parts)
        resolved_base = base.resolve(strict=False)
        resolved_parent = target.parent.resolve(strict=False)
        try:
            resolved_parent.relative_to(resolved_base)
        except ValueError as exc:
            raise UnsafeKnowledgePathError(f"knowledge path escapes storage: {name}") from exc
        return target

    def _atomic_write(self, path: Path, content: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid4().hex}.tmp")
        try:
            temporary.write_text(content, encoding="utf-8", newline="\n")
            self._replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
