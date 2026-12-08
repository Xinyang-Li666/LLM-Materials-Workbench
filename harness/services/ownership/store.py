"""SQLite persistence for the ownership service's local registry."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, NotRequired, TypedDict

Kernel = Literal["dsh", "llm_materials"]
BindingState = Literal["pending", "active", "revoked"]


class ExecutionLedgerRef(TypedDict):
    kind: Literal["sqlite"]
    path: str


class ExactManifest(TypedDict):
    artifact_type: Literal["submission"]
    artifact_version: int
    algorithm: Literal["sha256"]
    content_hash: str
    artifact_ref: str


class Binding(TypedDict):
    workspace_id: str
    project_id: str
    authoritative_project_root: str
    execution_ledger: ExecutionLedgerRef
    owner_kernel: Kernel
    instance_id: str
    data_directory: str
    binding_version: int
    binding_ref: str
    progress_session_id: NotRequired[str]
    batches: dict[str, ExactManifest]


@dataclass(frozen=True)
class RegistryRecord:
    request_id: str
    input_digest: str
    binding: Binding
    binding_state: BindingState
    persisted_state_ref: str | None
    revocation_ref: str | None


class StoreUnavailable(RuntimeError):
    """The registry could not complete a SQLite transaction."""


class OwnershipStore:
    def __init__(self, database: Path, *, read_only: bool = False) -> None:
        """Open an explicit registry; read-only mode never initializes its schema.

        SQLite still uses its normal locking and journal/WAL behavior. The supplied
        database must be trusted; this mode is not a sandbox for arbitrary SQLite files.
        """
        self._database_uri = database.resolve().as_uri()
        self._read_only = read_only
        if read_only:
            # Check that SQLite can open the existing file without creating or migrating it.
            with self._open_transaction(write=False, mode="ro"):
                pass
        else:
            with self._open_transaction(write=True, mode="rwc") as tx:
                tx.initialize()

    @contextmanager
    def transaction(self, *, write: bool = False) -> Iterator[RegistryTransaction]:
        if write and self._read_only:
            raise StoreUnavailable("ownership registry is read-only")
        with self._open_transaction(write=write, mode="ro" if self._read_only else "rw") as tx:
            yield tx

    @contextmanager
    def _open_transaction(
        self,
        *,
        write: bool,
        mode: Literal["ro", "rw", "rwc"],
    ) -> Iterator[RegistryTransaction]:
        try:
            connection = sqlite3.connect(
                f"{self._database_uri}?mode={mode}", uri=True, isolation_level=None
            )
        except sqlite3.Error:
            raise StoreUnavailable("ownership registry transaction unavailable") from None
        with closing(connection):
            connection.row_factory = sqlite3.Row
            tx = RegistryTransaction(connection, read_only=mode == "ro")
            if mode == "ro":
                tx._execute("PRAGMA query_only = ON")
            elif write:
                tx._execute("PRAGMA synchronous = FULL")
            tx._execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield tx
            tx._execute("COMMIT")


class RegistryTransaction:
    def __init__(self, connection: sqlite3.Connection, *, read_only: bool = False) -> None:
        self._connection = connection
        self._read_only = read_only

    def _execute(self, sql: str, parameters: tuple[str | None, ...] = ()) -> sqlite3.Cursor:
        try:
            return self._connection.execute(sql, parameters)
        except sqlite3.Error:
            raise StoreUnavailable("ownership registry statement unavailable") from None

    def initialize(self) -> None:
        if self._read_only:
            raise StoreUnavailable("ownership registry is read-only")
        self._execute("""
            CREATE TABLE IF NOT EXISTS ownership_request (
                request_id TEXT PRIMARY KEY NOT NULL,
                input_digest TEXT NOT NULL,
                workspace_id TEXT NOT NULL,
                project_id TEXT NOT NULL,
                project_root_key TEXT NOT NULL,
                data_directory_key TEXT NOT NULL,
                owner_kernel TEXT NOT NULL,
                instance_id TEXT NOT NULL,
                progress_session_id TEXT,
                binding_version TEXT NOT NULL,
                binding_json TEXT NOT NULL,
                binding_state TEXT NOT NULL DEFAULT 'pending',
                persisted_state_ref TEXT,
                revocation_ref TEXT,
                CHECK (
                    (binding_state = 'pending' AND persisted_state_ref IS NULL
                        AND revocation_ref IS NULL)
                    OR (binding_state = 'active' AND persisted_state_ref IS NOT NULL
                        AND revocation_ref IS NULL)
                    OR (binding_state = 'revoked' AND persisted_state_ref IS NULL
                        AND revocation_ref IS NOT NULL)
                )
            )
        """)
        self._execute("""
            CREATE INDEX IF NOT EXISTS ownership_project
            ON ownership_request(workspace_id, project_id)
        """)
        self._execute("""
            CREATE UNIQUE INDEX IF NOT EXISTS ownership_active_project
            ON ownership_request(workspace_id, project_id) WHERE binding_state = 'active'
        """)

    @staticmethod
    def _record(row: sqlite3.Row) -> RegistryRecord:
        try:
            binding = json.loads(row["binding_json"])
        except (ValueError, TypeError):
            raise StoreUnavailable("ownership registry binding unavailable") from None
        return RegistryRecord(
            request_id=row["request_id"],
            input_digest=row["input_digest"],
            binding=binding,
            binding_state=row["binding_state"],
            persisted_state_ref=row["persisted_state_ref"],
            revocation_ref=row["revocation_ref"],
        )

    def request(self, request_id: str) -> RegistryRecord | None:
        row = self._execute(
            "SELECT * FROM ownership_request WHERE request_id = ?", (request_id,)
        ).fetchone()
        return self._record(row) if row is not None else None

    def project(self, workspace_id: str, project_id: str) -> RegistryRecord | None:
        row = self._execute(
            """
            SELECT * FROM ownership_request WHERE workspace_id = ? AND project_id = ?
            ORDER BY (binding_state = 'active') DESC, rowid DESC LIMIT 1
            """,
            (workspace_id, project_id),
        ).fetchone()
        return self._record(row) if row is not None else None

    def scan_pending(self) -> tuple[RegistryRecord, ...]:
        rows = self._execute(
            "SELECT * FROM ownership_request WHERE binding_state = 'pending' ORDER BY rowid"
        )
        return tuple(self._record(row) for row in rows)

    def insert_pending(
        self,
        request_id: str,
        input_digest: str,
        binding: Binding,
        *,
        project_root_key: str,
        data_directory_key: str,
    ) -> RegistryRecord:
        self._execute(
            """
            INSERT INTO ownership_request (
                request_id, input_digest, workspace_id, project_id, project_root_key,
                data_directory_key, owner_kernel, instance_id, progress_session_id,
                binding_version, binding_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                request_id,
                input_digest,
                binding["workspace_id"],
                binding["project_id"],
                project_root_key,
                data_directory_key,
                binding["owner_kernel"],
                binding["instance_id"],
                binding.get("progress_session_id"),
                str(binding["binding_version"]),
                json.dumps(binding, ensure_ascii=False),
            ),
        )
        return self._require_request(request_id)

    def has_active_conflict(self, request_id: str) -> bool:
        row = self._execute(
            """
            SELECT 1 FROM ownership_request AS active
            JOIN ownership_request AS pending ON pending.request_id = ?
            WHERE active.binding_state = 'active' AND (
                (active.workspace_id = pending.workspace_id
                    AND active.project_id = pending.project_id)
                OR active.project_root_key = pending.project_root_key
                OR (active.data_directory_key = pending.data_directory_key
                    AND (active.owner_kernel <> pending.owner_kernel
                         OR active.instance_id <> pending.instance_id))
                OR (active.owner_kernel = pending.owner_kernel
                    AND active.instance_id = pending.instance_id
                    AND (active.data_directory_key <> pending.data_directory_key
                         OR active.progress_session_id = pending.progress_session_id))
            ) LIMIT 1
            """,
            (request_id,),
        ).fetchone()
        return row is not None

    def transition_pending(
        self,
        request_id: str,
        *,
        version: int,
        state: Literal["active", "revoked"],
        reference: str,
    ) -> RegistryRecord:
        changed = self._execute(
            """
            UPDATE ownership_request SET binding_state = ?, persisted_state_ref = ?,
                revocation_ref = ?
            WHERE request_id = ? AND binding_state = 'pending' AND binding_version = ?
            """,
            (
                state,
                reference if state == "active" else None,
                reference if state == "revoked" else None,
                request_id,
                str(version),
            ),
        ).rowcount
        if changed != 1:
            raise StoreUnavailable("pending transition precondition failed")
        return self._require_request(request_id)

    def _require_request(self, request_id: str) -> RegistryRecord:
        record = self.request(request_id)
        if record is None:
            raise StoreUnavailable("ownership registry request unavailable")
        return record
