"""Deterministic, location-preserving document chunking."""

from __future__ import annotations

import hashlib

from .models import KnowledgeChunk
from .parsers import ParsedDocument


class KnowledgeChunker:
    def __init__(self, *, max_characters: int = 1800, overlap_characters: int = 150) -> None:
        if max_characters <= 0:
            raise ValueError("max_characters must be positive")
        if overlap_characters < 0 or overlap_characters >= max_characters:
            raise ValueError("overlap must be non-negative and smaller than chunk size")
        self._max_characters = max_characters
        self._overlap_characters = overlap_characters

    def chunk(self, source_id: str, document: ParsedDocument) -> tuple[KnowledgeChunk, ...]:
        drafts: list[dict[str, object]] = []
        for section in document.sections:
            cursor = 0
            while cursor < len(section.text):
                raw_end = min(cursor + self._max_characters, len(section.text))
                raw = section.text[cursor:raw_end]
                left_trimmed = len(raw) - len(raw.lstrip())
                clean = raw.strip()
                if clean:
                    start = section.character_start + cursor + left_trimmed
                    end = start + len(clean)
                    identity = "|".join(
                        (
                            source_id,
                            str(section.page_number or ""),
                            "/".join(section.section_path),
                            str(start),
                            str(end),
                        )
                    )
                    drafts.append(
                        {
                            "chunk_id": hashlib.sha256(identity.encode()).hexdigest(),
                            "source_id": source_id,
                            "page_number": section.page_number,
                            "section_path": section.section_path,
                            "text": clean,
                            "text_hash": hashlib.sha256(clean.encode()).hexdigest(),
                            "character_start": start,
                            "character_end": end,
                        }
                    )
                if raw_end == len(section.text):
                    break
                cursor = raw_end - self._overlap_characters

        chunks: list[KnowledgeChunk] = []
        for index, draft in enumerate(drafts):
            backlinks = (str(drafts[index - 1]["chunk_id"]),) if index else ()
            forward_links = (
                (str(drafts[index + 1]["chunk_id"]),)
                if index + 1 < len(drafts)
                else ()
            )
            chunks.append(
                KnowledgeChunk.model_validate(
                    {
                        **draft,
                        "backlinks": backlinks,
                        "forward_links": forward_links,
                    }
                )
            )
        return tuple(chunks)
