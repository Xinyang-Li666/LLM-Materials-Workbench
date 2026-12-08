"""Safe local parsers for user-selected scientific documents."""

from __future__ import annotations

import re
from html.parser import HTMLParser
from pathlib import Path
from typing import Protocol

from pydantic import Field, model_validator
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from ..models import NonEmptyStr, StrictContract
from .models import IngestState


class DocumentParseError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class ParsedSection(StrictContract):
    section_path: tuple[NonEmptyStr, ...]
    text: NonEmptyStr
    page_number: int | None = Field(default=None, ge=1)
    character_start: int = Field(ge=0)
    character_end: int = Field(gt=0)

    @model_validator(mode="after")
    def require_valid_range(self) -> ParsedSection:
        if self.character_end <= self.character_start:
            raise ValueError("section character range must be positive")
        return self


class ParsedDocument(StrictContract):
    path: Path
    state: IngestState
    sections: tuple[ParsedSection, ...]


class DocumentParser(Protocol):
    def parse(self, path: Path, content: bytes) -> ParsedDocument: ...


class PdfParser:
    def parse(self, path: Path, content: bytes) -> ParsedDocument:
        if not content.startswith(b"%PDF"):
            raise DocumentParseError("CONTENT_TYPE_MISMATCH", "PDF extension without PDF data")
        try:
            reader = PdfReader(path)
            extracted = [page.extract_text() or "" for page in reader.pages]
        except (PdfReadError, OSError, ValueError) as exc:
            raise DocumentParseError("DAMAGED_DOCUMENT", "PDF cannot be parsed") from exc

        sections: list[ParsedSection] = []
        offset = 0
        for page_number, raw_text in enumerate(extracted, start=1):
            text = raw_text.strip()
            if not text:
                continue
            sections.append(
                ParsedSection(
                    section_path=(path.stem,),
                    text=text,
                    page_number=page_number,
                    character_start=offset,
                    character_end=offset + len(text),
                )
            )
            offset += len(text)
        state = IngestState.PARSED if sections else IngestState.OCR_REQUIRED
        return ParsedDocument(path=path, state=state, sections=tuple(sections))


class MarkdownParser:
    _heading = re.compile(r"^(#{1,6})\s+(.+?)\s*$")

    def parse(self, path: Path, content: bytes) -> ParsedDocument:
        text = _decode(content)
        hierarchy: list[str] = []
        body: list[str] = []
        sections: list[ParsedSection] = []
        offset = 0

        def flush() -> None:
            nonlocal offset
            section_text = "\n".join(body).strip()
            body.clear()
            if not section_text:
                return
            path_parts = tuple(hierarchy) or (path.stem,)
            sections.append(
                ParsedSection(
                    section_path=path_parts,
                    text=section_text,
                    character_start=offset,
                    character_end=offset + len(section_text),
                )
            )
            offset += len(section_text)

        for line in text.splitlines():
            match = self._heading.match(line)
            if match is None:
                body.append(line)
                continue
            flush()
            level = len(match.group(1))
            hierarchy[level - 1 :] = [match.group(2).strip()]
        flush()
        return _parsed(path, sections)


class TextParser:
    def parse(self, path: Path, content: bytes) -> ParsedDocument:
        text = _decode(content).strip()
        section = ParsedSection(
            section_path=(path.stem,),
            text=text,
            character_start=0,
            character_end=len(text),
        )
        return ParsedDocument(path=path, state=IngestState.PARSED, sections=(section,))


class HtmlParser:
    def parse(self, path: Path, content: bytes) -> ParsedDocument:
        text = _decode(content)
        lowered = text[:2048].lower()
        if "<html" not in lowered and "<!doctype html" not in lowered:
            raise DocumentParseError("CONTENT_TYPE_MISMATCH", "HTML extension without HTML data")
        collector = _HtmlSectionCollector(path.stem)
        try:
            collector.feed(text)
            collector.close()
        except (ValueError, AssertionError) as exc:
            raise DocumentParseError("DAMAGED_DOCUMENT", "HTML cannot be parsed") from exc
        return _parsed(path, collector.finish())


class DocumentParserRegistry:
    def __init__(self) -> None:
        self._parsers: dict[str, DocumentParser] = {
            ".pdf": PdfParser(),
            ".md": MarkdownParser(),
            ".markdown": MarkdownParser(),
            ".txt": TextParser(),
            ".text": TextParser(),
            ".html": HtmlParser(),
            ".htm": HtmlParser(),
        }

    def parse(self, path: Path) -> ParsedDocument:
        parser = self._parsers.get(path.suffix.lower())
        if parser is None:
            raise DocumentParseError("UNSUPPORTED_FORMAT", f"unsupported document: {path.suffix}")
        try:
            content = path.read_bytes()
        except OSError as exc:
            raise DocumentParseError("DOCUMENT_UNREADABLE", "document cannot be read") from exc
        if not content:
            raise DocumentParseError("EMPTY_DOCUMENT", "document is empty")
        return parser.parse(path, content)


class _HtmlSectionCollector(HTMLParser):
    def __init__(self, fallback_title: str) -> None:
        super().__init__(convert_charrefs=True)
        self._fallback_title = fallback_title
        self._hierarchy: list[str] = []
        self._capture_tag: str | None = None
        self._capture_data: list[str] = []
        self._body: list[str] = []
        self._sections: list[ParsedSection] = []
        self._offset = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        del attrs
        if tag in {"h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "pre"}:
            self._capture_tag = tag
            self._capture_data = []

    def handle_data(self, data: str) -> None:
        if self._capture_tag is not None:
            self._capture_data.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag != self._capture_tag:
            return
        value = " ".join("".join(self._capture_data).split())
        self._capture_tag = None
        self._capture_data = []
        if not value:
            return
        if tag.startswith("h"):
            self._flush()
            level = int(tag[1])
            self._hierarchy[level - 1 :] = [value]
        else:
            self._body.append(value)

    def finish(self) -> list[ParsedSection]:
        self._flush()
        return self._sections

    def _flush(self) -> None:
        text = "\n".join(self._body).strip()
        self._body.clear()
        if not text:
            return
        self._sections.append(
            ParsedSection(
                section_path=tuple(self._hierarchy) or (self._fallback_title,),
                text=text,
                character_start=self._offset,
                character_end=self._offset + len(text),
            )
        )
        self._offset += len(text)


def _decode(content: bytes) -> str:
    try:
        return content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise DocumentParseError("CONTENT_TYPE_MISMATCH", "document is not UTF-8 text") from exc


def _parsed(path: Path, sections: list[ParsedSection]) -> ParsedDocument:
    if not sections:
        raise DocumentParseError("EMPTY_DOCUMENT", "document has no textual content")
    return ParsedDocument(path=path, state=IngestState.PARSED, sections=tuple(sections))
