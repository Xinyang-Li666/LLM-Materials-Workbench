"""Root-constrained paths for private knowledge assets."""

from __future__ import annotations

from pathlib import Path

from ..models import StrictContract


class LocalKnowledgeLayout(StrictContract):
    sources_root: Path
    managed_root: Path
    index_root: Path
    cache_root: Path

    @classmethod
    def from_local_root(cls, root: Path) -> LocalKnowledgeLayout:
        base = root.resolve(strict=False)
        return cls(
            sources_root=base / "knowledge" / "sources",
            managed_root=base / "knowledge" / "managed",
            index_root=base / "knowledge" / "index",
            cache_root=base / "cache",
        )

    def ensure(self) -> None:
        for root in self.model_dump().values():
            Path(root).mkdir(parents=True, exist_ok=True)

    def source_path(self, source_id: str, filename: str) -> Path:
        return self._within(self.sources_root, source_id, filename)

    @staticmethod
    def _within(root: Path, *parts: str) -> Path:
        base = root.resolve(strict=False)
        candidate = base.joinpath(*parts).resolve(strict=False)
        if candidate != base and base not in candidate.parents:
            raise ValueError("knowledge path escapes configured root")
        return candidate
