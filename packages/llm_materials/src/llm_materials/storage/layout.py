"""Safe filesystem layout for local workflow state."""

import re
from pathlib import Path

PROJECT_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


class StorageLayout:
    def __init__(self, root: Path) -> None:
        self.root = root.resolve()

    def project_dir(self, project_id: str) -> Path:
        if PROJECT_ID.fullmatch(project_id) is None:
            raise ValueError("project_id must be a safe filesystem identifier")
        return self.root / "projects" / project_id

    def events_file(self, project_id: str) -> Path:
        return self.project_dir(project_id) / "events.jsonl"

    def discussion_file(self, project_id: str) -> Path:
        return self.project_dir(project_id) / "discussion.json"

    def artifact_file(
        self,
        project_id: str,
        artifact_type: str,
        version: int,
    ) -> Path:
        if PROJECT_ID.fullmatch(artifact_type) is None:
            raise ValueError("artifact_type must be a safe filesystem identifier")
        if version < 1:
            raise ValueError("artifact version must be positive")
        return (
            self.project_dir(project_id)
            / "artifacts"
            / artifact_type
            / f"v{version:04d}.json"
        )

    @property
    def index_file(self) -> Path:
        return self.root / "state-index.sqlite3"
