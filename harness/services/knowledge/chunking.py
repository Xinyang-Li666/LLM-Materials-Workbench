"""Located parse snapshots and chunk windows. Real adapters are deferred to P1 and later."""

from dataclasses import asdict, dataclass, replace
from difflib import unified_diff
from typing import Literal, Self

from .evidence import EvidenceRef, KnowledgeError, _check_count, _check_text, _fingerprint

BlockKind = Literal["section", "paragraph", "table"]


@dataclass(frozen=True, slots=True)
class ParsedBlock:
    """A typed block with page-relative one-based locators."""

    kind: BlockKind
    text: str
    page: int
    paragraph: int | None = None
    table: int | None = None

    def __post_init__(self) -> None:
        if self.kind not in ("section", "paragraph", "table"):
            raise KnowledgeError("INVALID_PARAMETER", "invalid parsed block kind")
        _check_text(self.text, "block text")
        _check_count(self.page, "page")
        if self.paragraph is not None or self.kind == "paragraph":
            _check_count(self.paragraph, "paragraph")
        if self.table is not None or self.kind == "table":
            _check_count(self.table, "table")

    def locate(self, source: EvidenceRef) -> EvidenceRef:
        """Add this block's source locator to the original artifact reference."""
        return replace(source, page=self.page, paragraph=self.paragraph, table=self.table)


@dataclass(frozen=True, slots=True)
class ParsedDocument:
    """One immutable parse snapshot shared by index, wiki and candidate extractors."""

    evidence: EvidenceRef
    markdown: str
    blocks: tuple[ParsedBlock, ...]

    def to_dict(self) -> dict[str, object]:
        """Serialize Markdown and ordered source blocks for durable recovery."""
        return {
            "evidence": self.evidence.to_dict(),
            "markdown": self.markdown,
            "blocks": [asdict(block) for block in self.blocks],
        }

    @classmethod
    def from_dict(cls, data: dict) -> Self:
        """Restore a serialized parse snapshot and its locators."""
        return cls(
            EvidenceRef.from_dict(data["evidence"]),
            data["markdown"],
            tuple(ParsedBlock(**block) for block in data["blocks"]),
        )


@dataclass(frozen=True, slots=True)
class ChunkingConfig:
    """Character-window parameters for each block and a whole-table option."""

    max_chars: int = 1200
    overlap_chars: int = 100
    preserve_tables: bool = True

    def __post_init__(self) -> None:
        _check_count(self.max_chars, "max_chars")
        _check_count(self.overlap_chars, "overlap_chars", minimum=0)
        if self.overlap_chars >= self.max_chars or type(self.preserve_tables) is not bool:
            raise KnowledgeError("INVALID_PARAMETER", "invalid chunking configuration")


@dataclass(frozen=True, slots=True)
class Chunk:
    """A located source window with block-relative half-open character offsets."""

    chunk_id: str
    kind: BlockKind
    text: str
    evidence: EvidenceRef
    start: int
    end: int


def chunk_document(document: ParsedDocument, config: ChunkingConfig) -> tuple[Chunk, ...]:
    """Cut each type independently, keeping intact tables when requested."""
    chunks = []
    step = config.max_chars - config.overlap_chars
    for index, block in enumerate(document.blocks):
        evidence = block.locate(document.evidence)
        width = (
            len(block.text)
            if block.kind == "table" and config.preserve_tables
            else config.max_chars
        )
        for start in range(0, len(block.text), step):
            end = min(start + width, len(block.text))
            excerpt = block.text[start:end]
            chunk_id = _fingerprint([evidence.to_dict(), block.kind, index, start, end, excerpt])
            chunks.append(Chunk(chunk_id, block.kind, excerpt, evidence, start, end))
            if end == len(block.text):
                break
    return tuple(chunks)


def diff_parsed(before: ParsedDocument, after: ParsedDocument) -> str:
    """Compare Markdown and block text/locators across parse versions."""

    def lines(document: ParsedDocument) -> list[str]:
        result = [*document.markdown.splitlines(), "[Located blocks]"]
        for block in document.blocks:
            result.extend(
                [
                    f"{block.kind} page={block.page} paragraph={block.paragraph} "
                    f"table={block.table}",
                    *block.text.splitlines(),
                ]
            )
        return result

    return "\n".join(unified_diff(lines(before), lines(after), "before", "after", lineterm=""))
