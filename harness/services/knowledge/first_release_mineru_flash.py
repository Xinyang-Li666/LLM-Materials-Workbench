"""Map the observed stateless MinerU 4.2.3 flash/txt output, without running MinerU."""

import json
import re
from dataclasses import dataclass
from hashlib import sha256
from typing import Any

from .chunking import ParsedBlock, ParsedDocument
from .evidence import EvidenceRef, KnowledgeError, _check_sha256

_MAX_JSON_BYTES = 1024 * 1024
_MAX_PAGES = 256
_MAX_BLOCKS_PER_PAGE = 256
_MAX_BLOCK_CHARS = 16_384
_INVALID_TEXT = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ud800-\udfff]")


@dataclass(frozen=True, slots=True)
class TrustedMinerUFlashTextOutput:
    """A trusted producer's handoff of exact input and output fingerprints.

    Only construct this at a trusted boundary that ran the official stateless
    all-page flash/txt command on the identified PDF, or verified its receipt.
    The JSON does not attest which PDF produced it. Rehashing arbitrary input
    and output does not establish that relationship. The producer must also
    establish that the source is text-only: the converter cannot detect images
    or scans silently omitted upstream.
    """

    source_sha256: str
    middle_json_sha256: str
    middle_json: bytes
    source_is_text_only: bool


def _invalid(field: str) -> KnowledgeError:
    return KnowledgeError("INVALID_PARAMETER", f"invalid or unsupported MinerU {field}")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON member")
    return obj


def _reject_constant(_: str) -> None:
    raise ValueError("non-JSON numeric constant")


def _decode(data: bytes) -> object:
    try:
        return json.loads(
            data.decode("utf-8"), object_pairs_hook=_unique_object, parse_constant=_reject_constant
        )
    except (ValueError, RecursionError):
        raise _invalid("middle_json") from None


def _object(value: object, field: str, keys: str) -> dict[str, Any]:
    if not isinstance(value, dict) or value.keys() != set(keys.split()):
        raise _invalid(field)
    return value


def _list(value: object, field: str, limit: int, *, minimum: int = 1) -> list[Any]:
    if not isinstance(value, list) or not minimum <= len(value) <= limit:
        raise _invalid(field)
    return value


def _integer(value: object, expected: int, field: str) -> None:
    if type(value) is not int or value != expected:
        raise _invalid(field)


def _text(value: object, field: str, limit: int, *, allow_blank: bool = False) -> str:
    if (
        not isinstance(value, str)
        or len(value) > limit
        or _INVALID_TEXT.search(value)
        or (not allow_blank and not value.strip())
    ):
        raise _invalid(field)
    return value


def _text_blocks(document: object) -> tuple[ParsedBlock, ...]:
    root = _object(
        document, "document", "metadata extensions pages is_full_document schema schema_version"
    )
    if (
        root["schema"] != "docvortex.middle"
        or root["schema_version"] != "2.0"
        or root["is_full_document"] is not True
    ):
        raise _invalid("full-document schema")
    metadata = _object(root["metadata"], "metadata", "file_suffix producer document")
    producer = _object(metadata["producer"], "producer", "name version")
    if metadata["file_suffix"] != "pdf" or producer != {"name": "mineru", "version": "4.2.3"}:
        raise _invalid("PDF producer")
    extensions = _object(root["extensions"], "extensions", "mineru docvortex_layout")
    mode = _object(extensions["mineru"], "mode", "tier parse_mode")
    if mode != {"tier": "flash", "parse_mode": "txt"}:
        raise _invalid("flash/txt mode")

    pages = _list(root["pages"], "pages", _MAX_PAGES)
    info_fields = "title subject created_at modified_at creator_application producer_application"
    info = _object(
        metadata["document"],
        "document metadata",
        f"{info_fields} authors page_count page_count_kind",
    )
    if info["page_count_kind"] != "physical":
        raise _invalid("physical page count kind")
    _integer(info["page_count"], len(pages), "physical page count")
    for field in info_fields.split():
        _text(info[field], "document metadata", 4096, allow_blank=True)
    for author in _list(info["authors"], "authors", 32, minimum=0):
        _text(author, "author", 4096)

    layout = _object(extensions["docvortex_layout"], "layout", "version pages")
    _integer(layout["version"], 1, "layout version")
    layout_pages = _list(layout["pages"], "layout pages", len(pages), minimum=len(pages))
    blocks = []
    for expected_idx, (page_data, layout_data) in enumerate(zip(pages, layout_pages, strict=True)):
        page = _object(page_data, "page", "page_idx blocks")
        geometry = _object(layout_data, "page layout", "page_idx width_pt height_pt")
        _integer(page["page_idx"], expected_idx, "physical page index")
        _integer(geometry["page_idx"], page["page_idx"], "layout page index")
        for size in (geometry["width_pt"], geometry["height_pt"]):
            if type(size) not in (int, float) or not 0 < size <= 100_000:
                raise _invalid("page dimensions")
        for expected_block, block_data in enumerate(
            _list(page["blocks"], "text blocks", _MAX_BLOCKS_PER_PAGE)
        ):
            block = _object(block_data, "block", "type index bbox content")
            _integer(block["index"], expected_block, "block index")
            if block["type"] != "text":
                raise _invalid("text block type")
            bbox = _list(block["bbox"], "text bbox", 4, minimum=4)
            if (
                any(type(v) not in (int, float) or not 0 <= v <= 1 for v in bbox)
                or bbox[0] >= bbox[2]
                or bbox[1] >= bbox[3]
            ):
                raise _invalid("text bbox")
            (content_data,) = _list(block["content"], "text block content", 1)
            content = _object(content_data, "content", "type content")
            if content["type"] != "text":
                raise _invalid("text content type")
            text = _text(content["content"], "text content", _MAX_BLOCK_CHARS)
            # These are parser-supplied physical page and page-relative text block indices.
            blocks.append(ParsedBlock("paragraph", text, page["page_idx"] + 1, block["index"] + 1))
    return tuple(blocks)


def map_mineru_flash_text(
    source: EvidenceRef, source_bytes: bytes, output: TrustedMinerUFlashTextOutput
) -> ParsedDocument:
    """Pure, fail-closed mapping for full text-only PDFs; no inferred locators or OCR."""
    if (
        not isinstance(source, EvidenceRef)
        or source.media_type != "application/pdf"
        or any(value is not None for value in (source.page, source.paragraph, source.table))
        or type(source_bytes) is not bytes
        or not source_bytes.startswith(b"%PDF-")
    ):
        raise _invalid("unlocated source PDF")
    if type(output) is not TrustedMinerUFlashTextOutput or output.source_is_text_only is not True:
        raise _invalid("trusted text-only parser output")
    _check_sha256(output.source_sha256)
    _check_sha256(output.middle_json_sha256)
    if (
        len(source_bytes) != source.size_bytes
        or sha256(source_bytes).hexdigest() != source.sha256
        or output.source_sha256 != source.sha256
    ):
        raise KnowledgeError("DIGEST_MISMATCH", "MinerU input and source PDF footprints differ")
    if type(output.middle_json) is not bytes or not 0 < len(output.middle_json) <= _MAX_JSON_BYTES:
        raise _invalid("middle_json byte length")
    if sha256(output.middle_json).hexdigest() != output.middle_json_sha256:
        raise KnowledgeError("DIGEST_MISMATCH", "MinerU output fingerprint differs")

    blocks = _text_blocks(_decode(output.middle_json))
    return ParsedDocument(source, "\n\n".join(block.text for block in blocks), blocks)
