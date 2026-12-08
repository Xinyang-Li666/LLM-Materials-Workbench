"""Budgeted lexical retrieval for local scientific knowledge."""

from __future__ import annotations

import re
from enum import StrEnum
from math import log

from pydantic import Field

from ..models import NonEmptyStr, StrictContract
from .models import KnowledgeChunk


class RetrievalStopReason(StrEnum):
    EXHAUSTED = "exhausted"
    TOP_K = "top_k"
    MAX_CHUNKS = "max_chunks"
    CHARACTER_BUDGET = "character_budget"
    NO_MATCH = "no_match"


class RetrievalHit(StrictContract):
    chunk: KnowledgeChunk
    score: float = Field(ge=0)
    matched_fields: tuple[NonEmptyStr, ...]


class RetrievalTrace(StrictContract):
    candidate_count: int = Field(ge=0)
    matched_count: int = Field(ge=0)
    selected_count: int = Field(ge=0)
    selected_characters: int = Field(ge=0)
    stop_reason: RetrievalStopReason


class RetrievalResult(StrictContract):
    query: NonEmptyStr
    hits: tuple[RetrievalHit, ...]
    trace: RetrievalTrace


class KnowledgeRetriever:
    def __init__(self, chunks: tuple[KnowledgeChunk, ...]) -> None:
        self._chunks = chunks
        self._by_id = {chunk.chunk_id: chunk for chunk in chunks}

    def search(
        self,
        query: str,
        *,
        topic_paths: tuple[str, ...],
        top_k: int,
        max_chunks: int,
        max_characters: int,
        follow_links: bool = True,
    ) -> RetrievalResult:
        if min(top_k, max_chunks, max_characters) <= 0:
            raise ValueError("retrieval budgets must be positive")
        candidates = tuple(
            chunk for chunk in self._chunks if _in_topics(chunk, topic_paths)
        )
        terms = _terms(query)
        phrases = _phrases(query)
        term_weights = _inverse_document_frequencies(terms, candidates)
        phrase_weights = _inverse_document_frequencies(phrases, candidates)
        scored = [
            item
            for chunk in candidates
            if (
                item := _score(
                    query,
                    chunk,
                    term_weights=term_weights,
                    phrase_weights=phrase_weights,
                )
            )[0]
            > 0
        ]
        scored.sort(key=lambda item: (-item[0], item[2].chunk_id))

        ranked_primary = scored[:top_k]
        primary = ranked_primary
        contexts: list[tuple[float, tuple[str, ...], KnowledgeChunk]] = []
        if follow_links and ranked_primary:
            contexts = _context_candidates(ranked_primary, candidates)
            if contexts and max_chunks > 1:
                context_capacity = max(1, max_chunks // 3)
                primary_capacity = max(1, max_chunks - context_capacity)
                primary = ranked_primary[:primary_capacity]
                contexts = _context_candidates(primary, candidates)
        pending: list[tuple[float, tuple[str, ...], KnowledgeChunk]] = [
            *primary,
            *contexts,
        ]

        hits: list[RetrievalHit] = []
        characters = 0
        stopped_for_characters = False
        for score, fields, chunk in pending:
            if len(hits) >= max_chunks:
                break
            if characters + len(chunk.text) > max_characters:
                stopped_for_characters = True
                continue
            hits.append(RetrievalHit(chunk=chunk, score=score, matched_fields=fields))
            characters += len(chunk.text)

        if not scored:
            stop_reason = RetrievalStopReason.NO_MATCH
        elif stopped_for_characters:
            stop_reason = RetrievalStopReason.CHARACTER_BUDGET
        elif len(hits) >= max_chunks and len(pending) > len(hits):
            stop_reason = RetrievalStopReason.MAX_CHUNKS
        elif len(ranked_primary) >= top_k:
            stop_reason = RetrievalStopReason.TOP_K
        else:
            stop_reason = RetrievalStopReason.EXHAUSTED
        return RetrievalResult(
            query=query,
            hits=tuple(hits),
            trace=RetrievalTrace(
                candidate_count=len(candidates),
                matched_count=len(scored),
                selected_count=len(hits),
                selected_characters=characters,
                stop_reason=stop_reason,
            ),
        )


def _in_topics(chunk: KnowledgeChunk, topic_paths: tuple[str, ...]) -> bool:
    if not topic_paths:
        return True
    joined = "/".join(chunk.section_path).casefold()
    return any(joined.startswith(topic.casefold().strip("/")) for topic in topic_paths)


def _context_candidates(
    primary: list[tuple[float, tuple[str, ...], KnowledgeChunk]],
    candidates: tuple[KnowledgeChunk, ...],
) -> list[tuple[float, tuple[str, ...], KnowledgeChunk]]:
    candidate_by_id = {chunk.chunk_id: chunk for chunk in candidates}
    primary_ids = {chunk.chunk_id for _, _, chunk in primary}
    selected: set[str] = set(primary_ids)
    contexts: list[tuple[float, tuple[str, ...], KnowledgeChunk]] = []

    def add(chunk: KnowledgeChunk | None, label: str) -> None:
        if chunk is None or chunk.chunk_id in selected:
            return
        selected.add(chunk.chunk_id)
        contexts.append((0.0, (label,), chunk))

    for _, _, chunk in primary:
        for linked_id in (*chunk.forward_links, *chunk.backlinks):
            add(candidate_by_id.get(linked_id), "linked_context")
        if chunk.page_number is None:
            continue
        for page_number in (
            chunk.page_number,
            chunk.page_number + 1,
            chunk.page_number - 1,
        ):
            for candidate in candidates:
                if (
                    candidate.source_id == chunk.source_id
                    and candidate.page_number == page_number
                ):
                    add(candidate, "page_context")
    return contexts


def _score(
    query: str,
    chunk: KnowledgeChunk,
    *,
    term_weights: dict[str, float],
    phrase_weights: dict[str, float],
) -> tuple[float, tuple[str, ...], KnowledgeChunk]:
    terms = _terms(query)
    title = chunk.section_path[0].casefold() if chunk.section_path else ""
    sections = " ".join(chunk.section_path[1:]).casefold()
    body = chunk.text.casefold()
    score = 0.0
    fields: set[str] = set()
    for term in terms:
        weight = term_weights[term]
        if term in title:
            score += 5.0 * weight
            fields.add("title")
        elif term in sections:
            score += 3.0 * weight
            fields.add("section")
        elif term in body:
            score += weight
            fields.add("body")
    phrases = _phrases(query)
    for phrase in phrases:
        weight = phrase_weights[phrase]
        if phrase in title:
            score += 6.0 * weight
            fields.add("title")
        elif phrase in sections:
            score += 4.0 * weight
            fields.add("section")
        elif phrase in body:
            score += 2.5 * weight
            fields.add("body")
    exact = _normalized_english_phrase(query)
    if 1 < len(exact.split()) <= 4:
        if exact in title:
            score += 12.0
            fields.add("title")
        elif exact in sections:
            score += 10.0
            fields.add("section")
        elif exact in body:
            score += 8.0
            fields.add("body")
    return score, tuple(sorted(fields)), chunk


def _inverse_document_frequencies(
    values: tuple[str, ...], candidates: tuple[KnowledgeChunk, ...]
) -> dict[str, float]:
    total = len(candidates)
    if total == 0:
        return {value: 0.0 for value in values}
    searchable = tuple(_searchable_text(chunk) for chunk in candidates)
    return {
        value: log(
            1.0
            + (total - sum(value in text for text in searchable) + 0.5)
            / (sum(value in text for text in searchable) + 0.5)
        )
        for value in values
    }


def _searchable_text(chunk: KnowledgeChunk) -> str:
    return " ".join((*chunk.section_path, chunk.text)).casefold()


def _terms(value: str) -> tuple[str, ...]:
    normalized = value.casefold()
    english = re.findall(r"[a-z0-9_+.-]+", normalized)
    chinese_runs = re.findall(r"[\u3400-\u9fff]+", normalized)
    chinese: list[str] = []
    for run in chinese_runs:
        for size in (2, 3):
            chinese.extend(run[index : index + size] for index in range(len(run) - size + 1))
    return tuple(dict.fromkeys([*english, *chinese]))


def _phrases(value: str) -> tuple[str, ...]:
    words = re.findall(r"[a-z0-9_+.-]+", value.casefold())
    return tuple(f"{left} {right}" for left, right in zip(words, words[1:], strict=False))


def _normalized_english_phrase(value: str) -> str:
    return " ".join(re.findall(r"[a-z0-9_+.-]+", value.casefold()))
