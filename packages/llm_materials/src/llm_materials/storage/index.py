"""Disposable SQLite projection of authoritative workflow events."""

import sqlite3
from datetime import datetime

from llm_materials.workflow.events import WorkflowEvent
from llm_materials.workflow.states import ProjectState, WorkflowPhase, fold_events

from .layout import StorageLayout

SCICRUCIBLE_CREDENTIAL_PREFIX = "scicrucible:"


class StateIndex:
    def __init__(self, layout: StorageLayout) -> None:
        self.layout = layout

    def _connect(self) -> sqlite3.Connection:
        self.layout.index_file.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.layout.index_file)
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS project_state (
                project_id TEXT PRIMARY KEY,
                revision INTEGER NOT NULL,
                phase TEXT NOT NULL,
                last_event_hash TEXT NOT NULL,
                archived_at TEXT
            )
            """
        )
        if self._needs_archive_column(connection):
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                if self._needs_archive_column(connection):
                    connection.execute("ALTER TABLE project_state ADD COLUMN archived_at TEXT")
        connection.execute(f"""
            CREATE VIEW IF NOT EXISTS project_credential_binding AS
            SELECT project_id, '{SCICRUCIBLE_CREDENTIAL_PREFIX}' || project_id AS credential_key
            FROM project_state WHERE phase <> 'archived'
        """)
        return connection

    @staticmethod
    def _needs_archive_column(connection: sqlite3.Connection) -> bool:
        return all(row[1] != "archived_at" for row in connection.execute(
            "PRAGMA table_info(project_state)"
        ))

    def rebuild(self, project_id: str, events: list[WorkflowEvent]) -> ProjectState:
        state = fold_events(events)
        if state.project_id != project_id:
            raise ValueError("project_id does not match event stream")
        connection = self._connect()
        try:
            with connection:
                connection.execute("DELETE FROM project_state WHERE project_id = ?", (project_id,))
                connection.execute(
                    """
                    INSERT INTO project_state(
                        project_id, revision, phase, last_event_hash, archived_at
                    )
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        state.project_id,
                        state.revision,
                        state.phase.value,
                        state.last_event_hash,
                        state.archived_at.isoformat() if state.archived_at is not None else None,
                    ),
                )
        finally:
            connection.close()
        return state

    def get(self, project_id: str) -> ProjectState | None:
        connection = self._connect()
        try:
            row = connection.execute(
                """
                SELECT project_id, revision, phase, last_event_hash, archived_at
                FROM project_state WHERE project_id = ?
                """,
                (project_id,),
            ).fetchone()
        finally:
            connection.close()
        if row is None:
            return None
        return ProjectState(
            project_id=row[0],
            revision=row[1],
            phase=WorkflowPhase(row[2]),
            last_event_hash=row[3],
            archived_at=datetime.fromisoformat(row[4]) if row[4] is not None else None,
        )
