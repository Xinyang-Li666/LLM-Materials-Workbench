"""Transactional scratch TiMem checkpoints with a replayable Qdrant projection."""

from __future__ import annotations

import json
import re
from contextlib import asynccontextmanager
from datetime import UTC
from math import hypot, isclose, isfinite
from pathlib import Path
from urllib.parse import urlsplit
from uuid import UUID

import asyncpg
from qdrant_client import QdrantClient, models

from ..formal_read_registry import FORMAL_BINDING
from ..mcp import Rejection


def _reject(code):
    raise Rejection(code, "memory:rollback")


def _epoch(value):
    if (
        not isinstance(value, str) or not re.fullmatch(r"[1-9][0-9]{0,18}", value)
        or int(value) > 2**63 - 1
    ):
        _reject("INVALID_PARAMETER")
    return int(value)


def _uuid(value, *, version=None):
    try:
        parsed = UUID(value)
    except (TypeError, ValueError, AttributeError):
        _reject("INVALID_PARAMETER")
    if str(parsed) != value or (version is not None and parsed.version != version):
        _reject("INVALID_PARAMETER")
    return parsed


async def history_state(conn, schema, project):
    """Read the rollback watermark, PG head and pending epoch on the caller's snapshot."""
    prefix = f'"{schema}".'
    tables = ("memory_snapshot", "memory_journal", "memory_tag", "memory_projection")
    installed = await conn.fetchval(
        "SELECT count(to_regclass(name)) FROM unnest($1::text[]) AS t(name)",
        [prefix + name for name in tables],
    )
    if not installed:
        return None, None, None
    if installed != len(tables):
        _reject("MEMORY_SNAPSHOT_UNAVAILABLE")
    state = await conn.fetchrow(
        f"""
        SELECT (SELECT max(epoch) FROM {prefix}memory_snapshot WHERE project_id=$1) AS head,
               (SELECT max(epoch) FROM {prefix}memory_journal
                WHERE project_id=$1 AND op='rollback') AS rollback,
               (SELECT epoch FROM {prefix}memory_projection WHERE project_id=$1) AS pending
        """,
        project,
    )
    return state["head"], state["rollback"], state["pending"]


async def history_rows(conn, schema, project, *, before_epoch=None, limit=26):
    from .workbench_memory import safe_text

    prefix = f'"{schema}".'
    rows = await conn.fetch(
        f"""
        SELECT s.epoch,s.snapshot_id,j.op,j.target,j.ts,
            ARRAY(SELECT tag FROM {prefix}memory_tag t WHERE t.project_id=s.project_id
                  AND t.epoch=s.epoch ORDER BY tag COLLATE "C") AS tags
        FROM {prefix}memory_snapshot s JOIN {prefix}memory_journal j USING(project_id,epoch)
        WHERE s.project_id=$1 AND ($2::bigint IS NULL OR s.epoch<$2)
        ORDER BY s.epoch DESC LIMIT $3
        """,
        project, before_epoch, limit,
    )
    result = []
    for row in rows:
        tags = [tag for tag in row["tags"] if safe_text(tag) and len(tag) <= 100]
        result.append({
            "epoch": str(row["epoch"]),
            "snapshot_id": str(_uuid(row["snapshot_id"])),
            "op": row["op"] if row["op"] in {
                "baseline", "snapshot", "summarize", "promote", "archive", "quarantine",
                "discard", "rollback",
            } else None,
            "target": row["target"][:256] if safe_text(row["target"]) else None,
            "ts": row["ts"].astimezone(UTC).isoformat().replace("+00:00", "Z"),
            "tags": tags[:8],
            "omitted_tags": len(row["tags"]) - min(8, len(tags)),
        })
    return result


async def project_history(conn, schema, project, head, pending, *, actor=None,
                          ownership_version=None):
    from .workbench_memory import checked_projection

    if head is None:
        return {"code": "MEMORY_SNAPSHOT_MISSING"}
    rows = []
    before = None
    while batch := await history_rows(conn, schema, project, before_epoch=before):
        rows.extend(batch)
        checked_projection(rows)
        before = int(batch[-1]["epoch"])
    if not rows or int(rows[0]["epoch"]) != head:
        _reject("MEMORY_SNAPSHOT_UNAVAILABLE")
    if (pending == head and actor and ownership_version and rows[0]["op"] == "rollback"
            and await conn.fetchval("SELECT to_regclass($1) IS NOT NULL",
                                    f'"{schema}".rollback_request')):
        request = await conn.fetchrow(
            f"""
            SELECT operation_id,expected_head,target_epoch,target_snapshot_id
            FROM "{schema}".rollback_request
            WHERE project_id=$1 AND actor=$2 AND ownership_version=$3
                AND result_epoch=$4 AND NOT projection_complete AND target_snapshot_id=$5
            """,
            project, actor, ownership_version, pending, rows[0]["target"],
        )
        if request:
            rows[0]["resume"] = {key: str(value) for key, value in request.items()}
    return {"head_epoch": str(head), "projection_pending": pending is not None, "snapshots": rows}


def history_view(history, *, before_epoch=None, limit=25, envelope=None):
    from .workbench_memory import bounded_page

    if "code" in history:
        _reject(history["code"])
    fixed = {key: history[key] for key in ("head_epoch", "projection_pending")}
    return bounded_page(
        (envelope or {}) | fixed, history["snapshots"], "snapshots", "next_before", "epoch",
        before_epoch, limit, maximum=25,
    )


def _json(value):
    return json.dumps(value, allow_nan=False, separators=(",", ":"))


def _point(record):
    point = models.PointStruct(id=record.id, vector=record.vector, payload=record.payload)
    return point.model_dump(mode="json", exclude_none=True)


def _same_point(observed, expected):
    if observed.get("payload") != expected.get("payload") or observed["id"] != expected["id"]:
        return False
    left, right = observed["vector"], expected["vector"]
    if left == right:
        return True
    return (
        isinstance(left, list)
        and isinstance(right, list)
        and len(left) == len(right)
        and all(
            isclose(a, b, rel_tol=1e-5, abs_tol=1e-7) for a, b in zip(left, right, strict=False)
        )
    )


class RollbackStore:
    def __init__(self, project, schema, postgres, vectors, *, registry=None):
        pilot = (project, schema, postgres.get("database"), postgres.get("port")) == (
            "boride-migration-pilot",
            "boride_migration_pilot",
            "k3_timem_db",
            5433,
        )
        if (
            not re.fullmatch(r"[a-z][a-z0-9_-]{0,127}", project)
            or not re.fullmatch(r"[a-z][a-z0-9_]{0,62}", schema)
            or schema in {"public", "information_schema"}
            or schema.startswith("pg_")
            or postgres.get("host") != "127.0.0.1"
            or not (pilot or re.fullmatch(r"p3_scratch_[a-z0-9_]+", postgres.get("database", "")))
        ):
            raise ValueError("Expected a local scratch project binding")
        self.project, self.schema = project, schema
        self.postgres, self.vectors = postgres, vectors
        self.registry = FORMAL_BINDING if registry is None else registry

    @asynccontextmanager
    async def _connection(self, *, readonly=False):
        conn = await asyncpg.connect(**self.postgres, timeout=10)
        try:
            await conn.execute(f'SET search_path TO "{self.schema}"')
            if await conn.fetchval("SELECT current_schema()") != self.schema:
                raise ValueError("Scratch TiMem schema missing")
            lock = "pg_advisory_lock_shared" if readonly else "pg_advisory_lock"
            await conn.execute(f"SELECT {lock}(hashtextextended($1,0))",
                               self.schema + "/" + self.project)
            yield conn
        finally:
            await conn.close()

    async def _rows(self, conn):
        return json.loads(await conn.fetchval("SELECT memory_rows($1)", self.project))

    def _points(self, ids):
        points = {}
        ids = sorted(set(ids))
        for start in range(0, len(ids), 128):
            records = self.vectors.retrieve(
                self.project, ids[start : start + 128], with_vectors=True, with_payload=True
            )
            for record in records:
                if (record.payload or {}).get("project_id") != self.project:
                    raise ValueError("Vector ID belongs to a different project")
                points[str(record.id)] = _point(record)
        return points

    async def _rollback_point_ids(self, conn):
        # The per-project memory collection can also contain L1 evidence points.
        # Include orphan L2 points left by a failed or out-of-band index writer.
        preserved = {
            r["id"]
            for r in await conn.fetch(
                "SELECT id FROM core_memories WHERE project_id IS DISTINCT FROM $1 OR level<>'L2'",
                self.project,
            )
        }
        owned = set()
        offset = None
        scope = models.Filter(
            must=[
                models.FieldCondition(
                    key="project_id",
                    match=models.MatchValue(value=self.project),
                )
            ]
        )
        while True:
            records, offset = self.vectors.scroll(
                self.project,
                scroll_filter=scope,
                offset=offset,
                limit=256,
                with_payload=["level"],
                with_vectors=False,
            )
            owned.update(str(r.id) for r in records if (r.payload or {}).get("level", "L2") == "L2")
            if offset is None:
                return owned - preserved

    async def _capture(self, conn):
        rows = await self._rows(conn)
        points = self._points(row["id"] for row in rows["core"])
        return rows | {"collection": self.project, "points": [points[k] for k in sorted(points)]}

    async def _save(self, conn, op, target, before, after, remove=(), project_vectors=False):
        epoch = await conn.fetchval(
            "SELECT memory_checkpoint($1,$2,$3,$4::jsonb,$5::jsonb,$6,$7)",
            self.project,
            op,
            target,
            _json(before),
            _json(after),
            sorted(remove),
            project_vectors,
        )
        return await self._snapshot(conn, str(epoch))

    async def _snapshot(self, conn, ref=None):
        if ref is None:
            row = await conn.fetchrow(
                "SELECT * FROM memory_snapshot WHERE project_id=$1 ORDER BY epoch DESC LIMIT 1",
                self.project,
            )
        else:
            row = await conn.fetchrow(
                """
                SELECT s.* FROM memory_snapshot s WHERE s.project_id=$1 AND
                  (s.epoch::text=$2 OR s.epoch=(
                      SELECT epoch FROM memory_tag WHERE project_id=$1 AND tag=$2))
            """,
                self.project,
                ref,
            )
        if not row:
            raise ValueError("Unknown memory snapshot")
        return dict(row) | {"state": json.loads(row["state"])}

    async def install(self):
        async with self._connection() as conn, conn.transaction():
            await conn.execute("SELECT pg_advisory_xact_lock(hashtextextended($1,0))", self.schema)
            ddl = Path(__file__).with_name("memory_rollback.sql").read_text("utf-8")
            if not await conn.fetchval("SELECT to_regclass('memory_snapshot') IS NOT NULL"):
                await conn.execute(ddl)
            elif not await conn.fetchval("SELECT to_regclass('rollback_request') IS NOT NULL"):
                # Reuse the DDL when upgrading a pre-F2 P3 schema.
                await conn.execute(ddl[ddl.index("CREATE TABLE IF NOT EXISTS rollback_request"):
                                       ddl.index("CREATE FUNCTION memory_immutable")])
            if not await conn.fetchval(
                "SELECT EXISTS(SELECT FROM memory_snapshot WHERE project_id=$1)", self.project
            ):
                baseline = await self._capture(conn)
                await self._save(conn, "baseline", self.project, baseline, baseline)
            # Upgrade P2 installations as well as schemas initialized ahead of P2.
            legacy_reviews = await conn.fetchval("""
                SELECT to_regclass('review_decision') IS NOT NULL AND EXISTS (
                    SELECT FROM pg_constraint WHERE conrelid=to_regclass('review_item')
                    AND conname='review_item_l2_id_key')
            """)
            if legacy_reviews:
                await conn.execute("""
                    ALTER TABLE review_item DROP CONSTRAINT review_item_l2_id_key,
                        DROP CONSTRAINT review_item_status_check,
                        ADD CHECK (status IN (
                            'pending','promoted','discarded','quarantined','invalidated'));
                    CREATE UNIQUE INDEX review_item_current_l2 ON review_item(l2_id)
                        WHERE status = 'pending'
                """)

    def _apply_projection(self, state, removals):
        desired = {str(p["id"]): p for p in state["points"]}
        existing = self._points(set(desired) | set(removals))
        obsolete = sorted(existing.keys() - desired.keys())
        for start in range(0, len(obsolete), 128):
            self.vectors.delete(
                self.project, models.PointIdsList(points=obsolete[start : start + 128]), wait=True
            )
        records = [models.PointStruct(**p) for p in desired.values()]
        for start in range(0, len(records), 128):
            self.vectors.upsert(self.project, records[start : start + 128], wait=True)
        observed = self._points(set(desired) | set(removals))
        if observed.keys() != desired.keys() or any(
            not _same_point(observed[k], p) for k, p in desired.items()
        ):
            raise RuntimeError("Vector projection readback differs from snapshot")

    async def _recover(self, conn, *, authorize=None):
        async with conn.transaction():
            if authorize is not None:
                await authorize(conn)
            row = await conn.fetchrow(
                """
                SELECT epoch, state, remove_ids FROM memory_projection
                JOIN memory_snapshot USING(project_id,epoch)
                WHERE project_id=$1
                """,
                self.project,
            )
            if row:
                self._apply_projection(json.loads(row["state"]), row["remove_ids"])
                await conn.execute(
                    "DELETE FROM memory_projection WHERE project_id=$1 AND epoch=$2",
                    self.project, row["epoch"],
                )
                if await conn.fetchval("SELECT to_regclass('rollback_request') IS NOT NULL"):
                    await conn.execute(
                        """
                        UPDATE rollback_request SET projection_complete=true
                        WHERE project_id=$1 AND result_epoch=$2 AND NOT projection_complete
                        """,
                        self.project, row["epoch"],
                    )

    @staticmethod
    def _result(snapshot):
        return {"status": "ok", "snapshot_id": snapshot["snapshot_id"], "epoch": snapshot["epoch"]}

    async def write(self, op, target, mutate, *, points=()):
        """Run a PG memory batch. Its stable operation/target pair identifies retries."""
        if op not in {"promote", "archive", "summarize", "quarantine", "discard"} or not target:
            raise ValueError("Invalid memory operation")
        async with self._connection() as conn:
            await self._recover(conn)
            async with conn.transaction():
                await conn.execute("SET LOCAL workbench.memory_managed='on'")
                existing = await conn.fetchval(
                    """
                    SELECT epoch FROM memory_journal WHERE project_id=$1 AND op=$2 AND target=$3
                    ORDER BY epoch DESC LIMIT 1
                """,
                    self.project,
                    op,
                    target,
                )
                if existing is not None:
                    return self._result(await self._snapshot(conn, str(existing)))
                before = await self._capture(conn)
                await mutate(conn)
                rows = await self._rows(conn)
                ids = {r["id"] for r in rows["core"]}
                old_cores = {r["id"]: r for r in before["core"]}
                unchanged = {
                    r["id"]
                    for r in rows["core"]
                    if r["id"] in old_cores
                    and all(r.get(k) == old_cores[r["id"]].get(k) for k in ("content", "title"))
                }
                old_points = {p["id"]: p for p in before["points"]}
                indexed = {k: v for k, v in old_points.items() if k in unchanged}
                vector_params = (
                    self.vectors.get_collection(self.project).config.params.vectors
                    if points
                    else None
                )
                for record in points:
                    value = _point(record)
                    if (
                        value["id"] not in ids
                        or (value.get("payload") or {}).get("project_id") != self.project
                    ):
                        raise ValueError("Vector outside L2 project")
                    vector = value["vector"]
                    if (
                        not isinstance(vector_params, models.VectorParams)
                        or not isinstance(vector, list)
                        or len(vector) != vector_params.size
                        or not all(isfinite(x) for x in vector)
                    ):
                        raise ValueError("Expected a dense vector matching the scratch collection")
                    if vector_params.distance == models.Distance.COSINE:
                        norm = hypot(*vector)
                        if not norm:
                            raise ValueError("Empty cosine embedding")
                        value["vector"] = [x / norm for x in vector]
                    indexed[value["id"]] = value
                after = rows | {
                    "collection": self.project,
                    "points": [indexed[k] for k in sorted(indexed)],
                }
                snap = await self._save(
                    conn,
                    op,
                    target,
                    before,
                    after,
                    old_points.keys() - indexed.keys(),
                    old_points != indexed,
                )
            await self._recover(conn)
            return self._result(snap)

    async def list(self):
        async with self._connection() as conn:
            rows = await conn.fetch(
                """
                SELECT s.epoch,s.snapshot_id,j.op,j.target,j.ts::text,
                    ARRAY(SELECT tag FROM memory_tag t WHERE t.project_id=s.project_id
                          AND t.epoch=s.epoch ORDER BY tag) AS tags
                FROM memory_snapshot s JOIN memory_journal j USING(project_id,epoch)
                WHERE s.project_id=$1 ORDER BY s.epoch DESC
            """,
                self.project,
            )
            pending = await conn.fetchval(
                "SELECT EXISTS(SELECT FROM memory_projection WHERE project_id=$1)", self.project
            )
            return {"snapshots": [dict(r) for r in rows], "projection_pending": pending}

    async def tag(self, name, ref=None):
        if not re.fullmatch(r"[\w.-]{1,100}", name) or name.isdecimal():
            raise ValueError("Invalid tag")
        async with self._connection() as conn:
            await self._recover(conn)
            async with conn.transaction():
                previous = await conn.fetchval(
                    "SELECT epoch FROM memory_tag WHERE project_id=$1 AND tag=$2",
                    self.project,
                    name,
                )
                if previous is not None and ref is None:
                    return self._result(await self._snapshot(conn, str(previous)))
                snap = await self._snapshot(conn, ref)
                if previous is not None and previous != snap["epoch"]:
                    raise ValueError("Tag already identifies another snapshot")
                if ref is None:
                    current = await self._capture(conn)
                    if current != snap["state"]:
                        snap = await self._save(conn, "snapshot", name, snap["state"], current)
                await conn.execute(
                    "INSERT INTO memory_tag VALUES ($1,$2,$3) ON CONFLICT DO NOTHING",
                    self.project,
                    name,
                    snap["epoch"],
                )
                return self._result(snap)

    async def _restore_rows(self, conn, before, desired):
        ids = [r["id"] for r in before["core"]]
        wanted = [r["id"] for r in desired["core"]]
        missing = set(ids) - set(wanted)
        collision = await conn.fetchval(
            """
            SELECT EXISTS(SELECT FROM core_memories WHERE id=ANY($1::text[])
                          AND (project_id IS DISTINCT FROM $2 OR level IS DISTINCT FROM 'L2'))
        """,
            wanted,
            self.project,
        )
        if collision:
            raise ValueError("Snapshot ID belongs to another scope")
        if await conn.fetchval(
            """SELECT EXISTS (SELECT FROM memory_child_relations
                WHERE child_id=ANY($1::text[]) AND NOT parent_id=ANY($2::text[]))""",
            sorted(missing),
            ids,
        ):
            raise ValueError("L2 has references outside rollback scope")
        await conn.execute(
            "DELETE FROM memory_child_relations WHERE parent_id=ANY($1::text[])", ids
        )
        await conn.execute("DELETE FROM l2_session_memories WHERE memory_id=ANY($1::text[])", ids)
        await conn.execute("DELETE FROM core_memories WHERE id=ANY($1::text[])", sorted(missing))
        for table, rows in (
            ("core_memories", desired["core"]),
            ("l2_session_memories", desired["l2"]),
            ("memory_child_relations", desired["links"]),
        ):
            if not rows:
                continue
            columns = await conn.fetch(
                """
                SELECT quote_ident(attname) AS name FROM pg_attribute WHERE attrelid=$1::regclass
                AND attnum>0 AND NOT attisdropped AND attgenerated='' ORDER BY attnum
            """,
                table,
            )
            names = [r["name"] for r in columns]
            fields = ",".join(names)
            conflict = ""
            if table == "core_memories":
                setters = ",".join(f"{n}=EXCLUDED.{n}" for n in names if n != "id")
                conflict = f" ON CONFLICT (id) DO UPDATE SET {setters}"
            await conn.execute(
                f"INSERT INTO {table} ({fields}) SELECT {fields} FROM "
                f"jsonb_populate_recordset(NULL::{table},$1::jsonb){conflict}",
                _json(rows),
            )
        if await self._rows(conn) != {k: desired[k] for k in ("core", "l2", "links")}:
            raise ValueError("Restored L2 rows differ from snapshot")

    async def _invalidate(self, conn):
        if not await conn.fetchval("SELECT to_regclass('review_item') IS NOT NULL"):
            return 0
        items = await conn.fetch(
            """
            SELECT i.item_id FROM review_item i JOIN review_batch b USING(batch_id)
            WHERE b.project_id=$1 AND i.status='pending' ORDER BY i.item_id FOR UPDATE OF i
        """,
            self.project,
        )
        ids = [r["item_id"] for r in items]
        if await conn.fetchval("SELECT to_regclass('review_decision') IS NOT NULL"):
            await conn.execute(
                """
                INSERT INTO review_decision(item_id,before_value,after_value,decided_by,note)
                SELECT item_id, to_jsonb(i) || '{"review_status":"pending"}'::jsonb,
                       '{"review_status":"invalidated"}'::jsonb, 'memory-rollback','rollback'
                FROM review_item i WHERE item_id=ANY($1::text[])
            """,
                ids,
            )
            await conn.execute(
                """
                UPDATE review_item i SET status='invalidated', decided_by=d.decided_by,
                    decided_at=d.decided_at,note=d.note FROM review_decision d
                WHERE d.item_id=i.item_id AND i.item_id=ANY($1::text[])
            """,
                ids,
            )
            await conn.execute("DELETE FROM review_preview WHERE project_id=$1", self.project)
        else:
            await conn.execute(
                "UPDATE review_item SET status='invalidated' WHERE item_id=ANY($1::text[])", ids
            )
        return len(ids)

    async def history_page(self, *, before_epoch=None, limit=25, actor=None,
                           ownership_version=None, projection=None):
        if before_epoch is not None:
            _epoch(before_epoch)
        if projection is None:
            async with (
                self._connection(readonly=True) as conn,
                conn.transaction(isolation="repeatable_read", readonly=True),
            ):
                head, _, pending = await history_state(conn, self.schema, self.project)
                projection = await project_history(
                    conn, self.schema, self.project, head, pending, actor=actor,
                    ownership_version=ownership_version,
                )
        return history_view(projection, before_epoch=before_epoch, limit=limit)

    async def rollback(self, ref):
        """Local operator entry point with its existing automatic recovery behavior."""
        async with self._connection() as conn:
            await self._recover(conn)
            async with conn.transaction():
                anchor = await self._snapshot(conn, ref)
                latest = await self._snapshot(conn)
                epoch, pending = await self._restore_checkpoint(
                    conn, anchor, latest["epoch"], force_projection=True,
                )
            if pending:
                await self._recover(conn)
            return self._result(anchor) | {"epoch": epoch}

    async def _restore_checkpoint(self, conn, anchor, head, *, force_projection=False):
        await conn.execute("SET LOCAL workbench.memory_managed='on'")
        last_rollback = await conn.fetchval(
            """
            SELECT target FROM memory_journal
            WHERE project_id=$1 AND epoch=$2 AND op='rollback'
            """,
            self.project, head,
        )
        invalidated = await self._invalidate(conn)
        before = await self._capture(conn)
        desired = anchor["state"]
        removals = await self._rollback_point_ids(conn) - {p["id"] for p in desired["points"]}
        same_vectors = (
            not removals and len(before["points"]) == len(desired["points"])
            and all(_same_point(a, b)
                    for a, b in zip(before["points"], desired["points"], strict=True))
        )
        if (last_rollback == anchor["snapshot_id"] and not invalidated and same_vectors
                and all(before[k] == desired[k] for k in ("core", "l2", "links"))):
            return head, False
        await self._restore_rows(conn, before, desired)
        pending = force_projection or not same_vectors
        snap = await self._save(
            conn, "rollback", anchor["snapshot_id"], before, desired, removals, pending,
        )
        return snap["epoch"], pending

    def _desktop_project_dir(self, project_dir, access_mode):
        try:
            path = Path(project_dir).resolve()
            protected = self.registry.snapshot().protects(self.project, path, access_mode)
        except (OSError, ValueError, RuntimeError, Rejection):
            _reject("READ_ONLY")
        if protected:
            _reject("READ_ONLY")
        if not path.is_dir():
            _reject("PROJECT_NOT_FOUND")
        return path

    def _desktop_vectors(self, options, project_dir):
        if options is None:
            if self.vectors is None:
                _reject("MEMORY_UNBOUND")
            return self.vectors
        url = options.get("qdrant_url")
        directory = options.get("qdrant_dir")
        if bool(url) == bool(directory):
            _reject("SCRATCH_MEMORY_REQUIRED")
        if self.postgres["database"] == "k3_timem_db" and url != "http://127.0.0.1:6337":
            _reject("SCRATCH_MEMORY_REQUIRED")
        if directory:
            from ..mcp import scoped_path

            path = scoped_path(Path(directory), project_dir)
            if not (path / "meta.json").is_file():
                _reject("SCRATCH_MEMORY_REQUIRED")
            return QdrantClient(path=path)
        try:
            address = urlsplit(url)
            valid = (address.scheme == "http" and address.hostname == "127.0.0.1" and address.port
                     and not address.username and not address.password and address.path in ("", "/")
                     and not address.query and not address.fragment)
        except ValueError:
            valid = False
        if not valid:
            _reject("SCRATCH_MEMORY_REQUIRED")
        return QdrantClient(url=url, timeout=15)

    async def rollback_desktop(self, *, project_dir, authorize, ownership_version, actor,
                               expected_head, target_epoch, expected_snapshot_id, operation_id,
                               resume=False, access_mode="read_write", vector_options=None):
        """Apply a manual confirmation using Host-owned binding and storage options.

        authorize(None) checks the write grant before connecting. authorize(conn)
        rechecks ownership, project directory, archive state and storage identity
        inside the locked transaction.
        """
        from llm_materials.storage.locking import project_lock

        from ..mcp import Rejection

        if (type(ownership_version) is not int or not 1 <= ownership_version <= 2**53 - 1
                or not isinstance(actor, str) or not actor or type(resume) is not bool
                or not callable(authorize)):
            _reject("INVALID_PARAMETER")
        operation = _uuid(operation_id, version=4)
        _uuid(expected_snapshot_id)
        head, target = _epoch(expected_head), _epoch(target_epoch)
        fingerprint = {
            "ownership_version": ownership_version, "actor": actor, "expected_head": head,
            "target_epoch": target, "target_snapshot_id": expected_snapshot_id,
        }
        directory = self._desktop_project_dir(project_dir, access_mode)
        await authorize(None)
        with project_lock(directory):
            async with self._connection() as conn:
                original_vectors = self.vectors
                try:
                    async with conn.transaction():
                        if self._desktop_project_dir(project_dir, access_mode) != directory:
                            _reject("ACCESS_DENIED")
                        await authorize(conn)
                        request, current, pending = await self._desktop_preconditions(
                            conn, operation, fingerprint, resume,
                        )
                        if request and request["projection_complete"]:
                            epoch = request["result_epoch"]
                        else:
                            self.vectors = self._desktop_vectors(vector_options, directory)
                            if not self.vectors.collection_exists(self.project):
                                _reject("MEMORY_UNBOUND")
                            if request:
                                epoch = request["result_epoch"]
                            else:
                                anchor = await self._snapshot(conn, str(target))
                                epoch, pending = await self._restore_checkpoint(
                                    conn, anchor, current,
                                )
                                await conn.execute(
                                    """
                                    INSERT INTO rollback_request(
                                        project_id,operation_id,ownership_version,actor,expected_head,
                                        target_epoch,target_snapshot_id,result_epoch,projection_complete
                                    ) VALUES($1,$2,$3,$4,$5,$6,$7,$8,$9)
                                    """,
                                    self.project, operation, *fingerprint.values(),
                                    epoch, not pending,
                                )
                    if pending:
                        try:
                            await self._recover(conn, authorize=authorize)
                        except Rejection:
                            raise
                        except Exception:
                            _reject("MEMORY_PROJECTION_PENDING")
                finally:
                    if self.vectors is not original_vectors:
                        try:
                            self.vectors.close()
                        finally:
                            self.vectors = original_vectors
        return {
            "status": "ok", "schema_version": 1, "project_id": self.project,
            "ownership_version": ownership_version, "operation_id": operation_id,
            "epoch": str(epoch), "snapshot_id": expected_snapshot_id,
        }

    async def _desktop_preconditions(self, conn, operation, fingerprint, resume):
        if not await conn.fetchval("SELECT to_regclass('rollback_request') IS NOT NULL"):
            _reject("MEMORY_SNAPSHOT_MISSING")
        request = await conn.fetchrow(
            "SELECT * FROM rollback_request WHERE project_id=$1 AND operation_id=$2",
            self.project, operation,
        )
        if request and any(request[k] != value for k, value in fingerprint.items()):
            _reject("IDEMPOTENCY_CONFLICT")
        if request and request["projection_complete"]:
            return request, request["result_epoch"], False
        if request and not resume:
            _reject("MEMORY_PROJECTION_PENDING")
        if resume and not request:
            _reject("SNAPSHOT_CHANGED")

        head, _, pending = await history_state(conn, self.schema, self.project)
        if head is None:
            _reject("MEMORY_SNAPSHOT_MISSING")
        target_id = fingerprint["target_snapshot_id"]
        if request:
            journal_target = await conn.fetchval(
                "SELECT target FROM memory_journal "
                "WHERE project_id=$1 AND epoch=$2 AND op='rollback'",
                self.project, request["result_epoch"],
            )
            if head != request["result_epoch"] or pending != head or journal_target != target_id:
                _reject("SNAPSHOT_CHANGED")
        else:
            actual_id = await conn.fetchval(
                "SELECT snapshot_id FROM memory_snapshot WHERE project_id=$1 AND epoch=$2",
                self.project, fingerprint["target_epoch"],
            )
            if head != fingerprint["expected_head"] or actual_id != target_id:
                _reject("SNAPSHOT_CHANGED")
            if pending is not None:
                _reject("MEMORY_PROJECTION_PENDING")
        return request, head, pending
