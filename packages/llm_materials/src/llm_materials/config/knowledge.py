"""Composition helper for the configured private knowledge library."""

from __future__ import annotations

from scientific_reasoning.knowledge import LocalKnowledgeBackend

from .loader import LoadedLocalConfig


def build_local_knowledge_backend(loaded: LoadedLocalConfig) -> LocalKnowledgeBackend:
    knowledge = loaded.config.knowledge
    return LocalKnowledgeBackend(
        (knowledge.scicrucible_root, knowledge.managed_root),
        index_path=knowledge.index_path,
    )
