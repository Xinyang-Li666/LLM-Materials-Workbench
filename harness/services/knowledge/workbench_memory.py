"""Read existing TiMem L2 and Qdrant provenance for a bound project."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import unicodedata
from base64 import b64decode, urlsafe_b64encode
from binascii import Error as Base64Error
from contextlib import asynccontextmanager
from datetime import UTC
from pathlib import Path, PurePosixPath
from secrets import token_hex
from time import perf_counter

from ..mcp import Rejection, scoped_path
from .live import BgeM3Embedder
from .memory_classification import INJECTION, SENSITIVE


def memory_read_phase(phase, start=None):
    """Emit locally opted-in diagnostic timings without source text or addresses."""
    now = perf_counter()
    if os.environ.get("MATERIALS_MEMORY_LOCAL_TIMING") == "1":
        marker = "begin" if start is None else str(round((now - start) * 1000))
        print(f"memory-phase {phase} {marker}", file=sys.stderr, flush=True)
    return now


def source_locator(root: Path, project: str, metadata: dict) -> str | None:
    evidence = verified_source(root, project, metadata)
    return evidence[0] if evidence else None


def verified_source(root: Path, project: str, metadata: dict) -> tuple[str, str] | None:
    source = _verified_source(root, project, metadata)
    return (source["location"], source["excerpt"]) if source else None


def _verified_source(root, project, metadata, cache=None):
    name = metadata.get("source_file")
    offsets = metadata.get("char_range")
    if (
        metadata.get("source_project_id") != project
        or not isinstance(name, str)
        or not name
        or name.startswith("/")
        or "\\" in name
        or ":" in name
        or any(ord(char) < 32 for char in name)
        or PurePosixPath(name).as_posix() != name
        or ".." in PurePosixPath(name).parts
        or not isinstance(offsets, list)
        or len(offsets) != 2
        or any(type(offset) is not int for offset in offsets)
    ):
        return None
    if cache is None:
        cache = {}
    key = (project, name)
    if key not in cache:
        try:
            data = scoped_path(root / name, root).read_bytes()
            cache[key] = hashlib.sha256(data).hexdigest(), data.decode("utf-8")
        except (OSError, UnicodeError, Rejection):
            cache[key] = None
    saved = cache[key]
    if saved is None or saved[0] != metadata.get("source_sha256"):
        return None
    sha, text = saved
    start, end = offsets
    if not 0 <= start < end <= len(text):
        return None
    line = len(re.findall(r"\r\n|\r|\n", text[:start])) + 1
    return {"source_file": name, "location": f"{name}:{line}", "source_sha256": sha,
            "excerpt": text[start:end]}


WORKER_BYTES = 120_000
HOST_CODE_UNITS = 131_072
PUBLIC_BYTES = 96 * 1024
ZONES = ("authoritative", "pending", "quarantined")
SOURCE_TYPES = {
    "summary-knowledge.md": "knowledge", "研究主报告.md": "knowledge",
    "summary-engineering.md": "engineering", "execution-status.json": "engineering",
}
TYPED_KINDS = ("knowledge", "engineering")
KINDS = ("all", *TYPED_KINDS, "untyped")
JSON = json.JSONEncoder(ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _reject(code):
    raise Rejection(code, "memory:knowledge")


def safe_text(text):
    return (isinstance(text, str) and bool(text)
            and not SENSITIVE.search(text) and not INJECTION.search(text))


def _bounded_json(value, limit, *, newline=False):
    """Measure the actual encoded JSON, including the final LF when framing."""
    output = bytearray()
    for part in JSON.iterencode(value):
        if len(part) > limit - len(output) - newline:
            return None
        data = part.encode("utf-8")
        if len(data) > limit - len(output) - newline:
            return None
        output.extend(data)
    if newline:
        output.append(10)
    return bytes(output)


def worker_frame(value):
    data = _bounded_json(value, WORKER_BYTES, newline=True)
    if data is None:
        return b'{"status":"unavailable","code":"MEMORY_SNAPSHOT_UNAVAILABLE"}\n'
    return data


def read_worker_frame(frame):
    """Validate a complete worker frame before handing it to a consumer."""
    def unique_object(pairs):
        value = dict(pairs)
        if len(value) != len(pairs):
            raise ValueError("Duplicate key")
        return value

    def invalid_constant(_):
        raise ValueError("Invalid JSON constant")

    if (not isinstance(frame, bytes) or len(frame) > WORKER_BYTES
            or not frame.endswith(b"\n") or b"\n" in frame[:-1] or b"\r" in frame):
        _reject("INVALID_WORKER_RESPONSE")
    try:
        text = frame.decode("utf-8", errors="strict")
        if len(text.encode("utf-16-le")) // 2 > HOST_CODE_UNITS:
            _reject("INVALID_WORKER_RESPONSE")
        value = json.loads(text, object_pairs_hook=unique_object, parse_constant=invalid_constant)
        # JSON escapes can otherwise introduce unpaired surrogates after UTF-8 decoding.
        JSON.encode(value).encode("utf-8")
    except (UnicodeError, ValueError, RecursionError):
        _reject("INVALID_WORKER_RESPONSE")
    if not isinstance(value, dict):
        _reject("INVALID_WORKER_RESPONSE")
    return value


def checked_projection(value):
    if _bounded_json(value, WORKER_BYTES, newline=True) is None:
        _reject("MEMORY_SNAPSHOT_UNAVAILABLE")


def checked_reply(value):
    if _bounded_json(value, PUBLIC_BYTES) is None:
        _reject("RESPONSE_TOO_LARGE")
    return value


def bounded_page(envelope, rows, field, continuation, key, after, limit, *, maximum):
    if type(limit) is not int or not 1 <= limit <= maximum:
        _reject("INVALID_PARAMETER")
    start = 0
    if after is not None:
        for index, row in enumerate(rows):
            if type(after) is type(row[key]) and after == row[key]:
                start = index + 1
                break
        else:
            _reject("INVALID_CURSOR")

    # Reserve the full opaque Host handle whenever another page is needed.
    page = envelope | {field: [], continuation: None}
    checked_reply(page)
    for index, row in enumerate(rows[start:start + limit], start=start):
        page[field].append(row)
        if "returned_count" in page:
            page["returned_count"] = len(page[field])
        page[continuation] = "0" * 64 if index + 1 < len(rows) else None
        if _bounded_json(page, PUBLIC_BYTES) is None:
            page[field].pop()
            if not page[field]:
                _reject("RESPONSE_TOO_LARGE")
            break
    delivered = page[field]
    if "returned_count" in page:
        page["returned_count"] = len(delivered)
    more = start + len(delivered) < len(rows)
    page[continuation] = delivered[-1][key] if delivered and more else None
    return page


def _selector(value):
    if (not isinstance(value, str) or not value.strip() or len(value) > 256
            or any(unicodedata.category(char) in {"Cc", "Cs"} for char in value)
            or len(value.encode("utf-8")) > 256):
        _reject("INVALID_PARAMETER")
    return value


def decode_selector(encoded):
    if not isinstance(encoded, str) or not re.fullmatch(r"[A-Za-z0-9_-]{2,342}", encoded):
        _reject("INVALID_PARAMETER")
    try:
        raw = b64decode(encoded + "=" * (-len(encoded) % 4), altchars=b"-_", validate=True)
        decoded = raw.decode("utf-8")
    except (Base64Error, UnicodeError):
        _reject("INVALID_PARAMETER")
    if urlsafe_b64encode(raw).decode("ascii").rstrip("=") != encoded:
        _reject("INVALID_PARAMETER")
    return _selector(decoded)


def _matches_kind(row, kind):
    return kind == "all" or kind in row["types"] or (kind == "untyped" and not row["types"])


def _safe_record(row, sources, *, complete, cross):
    source_kinds = {SOURCE_TYPES.get(source["source_file"]) for source in sources}
    types = [kind for kind in TYPED_KINDS if kind in source_kinds]
    visible = [source for source in sources
               if safe_text(source["location"] + "\n" + source["excerpt"])
               and len(source["location"]) <= 256]
    locators = list({(source["location"], source["source_sha256"]): {
        "location": source["location"], "source_sha256": source["source_sha256"],
    } for source in visible}.values())
    title, text = (row[key].strip() if row[key] else "" for key in ("title", "content"))
    title_visible, text_visible = safe_text(title), safe_text(text)
    hidden = (bool(title) and not title_visible or bool(text) and not text_visible
              or len(visible) != len(sources))
    reason = ("MEMORY_TEXT_HIDDEN" if hidden else "MEMORY_SOURCE_UNVERIFIED"
              if not complete or cross or not types else None)
    try:
        metadata = json.loads(row["metadata"] or "{}")
    except (TypeError, ValueError):
        metadata = None
    memory_id = _selector(row["memory_id"])
    if not safe_text(memory_id):
        _reject("MEMORY_SNAPSHOT_UNAVAILABLE")
    return {
        "memory_id": memory_id, "memory_status": row["status"], "types": types,
        "title": title[:120] if title_visible else None,
        "snippet": text[:240] if text_visible else None,
        "sources": locators[:8],
        "omitted": {"sources": max(0, len(locators) - 8),
                    "title_truncated": title_visible and len(title) > 120,
                    "snippet_truncated": text_visible and len(text) > 240},
        "reason": reason,
        "semantic_candidate": (row["status"] == "authoritative" and isinstance(metadata, dict)
                               and not metadata.get("pending_embedding", False)),
    }


def _safe_card(card):
    ids = {key: _selector(card[key]) for key in ("item_id", "batch_id", "l2_id")}
    if not all(safe_text(value) for value in ids.values()):
        _reject("MEMORY_SNAPSHOT_UNAVAILABLE")
    details = card["rule_hit_json"]
    rules = details["rules"]
    digest = card["sha256"]
    if (not re.fullmatch(r"[0-9a-f]{64}", digest)
            or details["classification"] not in {"authoritative", "untrusted", "pending"}
            or not isinstance(rules, list)):
        _reject("MEMORY_SNAPSHOT_UNAVAILABLE")
    visible_rules = [
        rule for rule in rules if isinstance(rule, str) and rule in {
            "conflict", "missing_reference", "cross_project", "ungrounded_model",
            "missing_verification", "sensitive", "overclaim", "injection",
            "source_not_allowlisted",
        }
    ]
    snippet = card["snippet"]
    hide_snippet = {"sensitive", "injection"}.intersection(visible_rules) or not safe_text(snippet)
    return ids | {
        "l1_ids": [value for value in card["l1_ids"] if safe_text(value) and len(value) <= 256],
        "source_type": card["source_type"] if card["source_type"] in {
            "user_confirmed", "verified_project_report", "legacy", "model_generated",
            "project_document", "unknown",
        } else "unknown",
        "rule_hit_json": {"classification": details["classification"], "rules": visible_rules},
        "snippet": "" if hide_snippet else snippet[:240],
        "sha256": digest, "status": card["status"],
    }


class WorkbenchMemory:
    def __init__(self, project: str, options: dict, *, ownership_version=None, actor=None,
                 review_projection=None) -> None:
        self.project = project
        self.options = options
        self.ownership_version = ownership_version
        self.actor = actor
        self.review_projection = review_projection
        self.root = Path(options["root"]).resolve(strict=True)
        self.schema = options["schema"]
        if not re.fullmatch(r"[a-z_][a-z0-9_]{0,62}", self.schema):
            raise ValueError("Invalid TiMem schema")

    async def _connect(self):
        import asyncpg

        return await asyncpg.connect(
            **self.options["postgres"], timeout=5, command_timeout=15,
            server_settings={"default_transaction_read_only": "on"},
        )

    async def _rows(self, connection, status: str | None, memory_id: str | None = None,
                    *, after=None, limit=None):
        # An old TiMem table does not have the status column. A missing or null
        # value defaults to pending, independently of TiMem's core active flag.
        return await connection.fetch(
            f"""
            SELECT l.memory_id, l.metadata, c.title, c.content,
                COALESCE(to_jsonb(l)->>'status', 'pending') AS status
            FROM "{self.schema}".l2_session_memories AS l
            JOIN "{self.schema}".core_memories AS c ON c.id = l.memory_id
            WHERE c.project_id = $1 AND c.level = 'L2'
                AND ($2::text IS NULL OR COALESCE(to_jsonb(l)->>'status', 'pending') = $2)
                AND ($3::text IS NULL OR l.memory_id = $3)
                AND ($4::text IS NULL OR l.memory_id COLLATE "C" > $4)
            ORDER BY l.memory_id COLLATE "C" LIMIT $5
            """,
            self.project, status, memory_id, after, limit,
        )

    async def _reference_rows(self, connection, memory_ids):
        rows = await connection.fetch(
            f"""
            SELECT r.parent_id, r.child_id, c.project_id, c.level, f.dialogue_turns_json
            FROM "{self.schema}".memory_child_relations AS r
            LEFT JOIN "{self.schema}".l1_fragment_memories AS f ON f.memory_id = r.child_id
            LEFT JOIN "{self.schema}".core_memories AS c ON c.id = r.child_id
            WHERE r.parent_id=ANY($1::text[])
            ORDER BY r.child_id COLLATE "C"
            """,
            memory_ids,
        )
        grouped = {}
        for row in rows:
            grouped.setdefault(row["parent_id"], []).append(row)
        return grouped

    async def _references(self, connection, memory_id: str):
        rows = await self._reference_rows(connection, [memory_id])
        return self.verified_references(rows.get(memory_id, []))

    def verified_references(self, rows):
        ids, sources, complete, cross = self._verified_references(rows)
        citations = sorted((s["location"], s["excerpt"], s["source_sha256"]) for s in sources)
        return ids, citations, complete, cross

    def _verified_references(self, rows, cache=None):
        l1_ids, sources, missing, cross_project = set(), {}, not rows, False
        for row in rows:
            if row["project_id"] not in (None, self.project):
                cross_project = True
                continue
            if row["level"] != "L1" or row["project_id"] != self.project:
                missing = True
                continue
            l1_ids.add(row["child_id"])
            try:
                turns = json.loads(row["dialogue_turns_json"] or "[]")
            except (TypeError, ValueError):
                turns = None
            if not isinstance(turns, list) or not turns:
                missing = True
                continue
            for turn in turns:
                metadata = turn.get("metadata") if isinstance(turn, dict) else None
                if not isinstance(metadata, dict):
                    missing = True
                    continue
                if metadata.get("source_project_id") not in (None, self.project):
                    cross_project = True
                    continue
                source = _verified_source(self.root, self.project, metadata, cache)
                if source is None or turn.get("content") != source["excerpt"]:
                    missing = True
                else:
                    key = source["location"], source["excerpt"], source["source_sha256"]
                    sources[key] = source
        verified = [sources[key] for key in sorted(sources)]
        return sorted(l1_ids), verified, not missing and bool(verified), cross_project

    async def _locations(self, connection, memory_id: str) -> list[str]:
        _, citations, _, _ = await self._references(connection, memory_id)
        return sorted({location for location, _, _ in citations if not SENSITIVE.search(location)})

    @asynccontextmanager
    async def _read_transaction(self):
        connection = await self._connect()
        try:
            await connection.execute("SELECT pg_advisory_lock_shared(hashtextextended($1,0))",
                                     self.schema + "/" + self.project)
            async with connection.transaction(isolation="repeatable_read", readonly=True):
                yield connection
        finally:
            await connection.close()

    def _envelope(self):
        if type(self.ownership_version) is not int or not 1 <= self.ownership_version <= 2**53 - 1:
            _reject("BINDING_VERSION_MISMATCH")
        return {"status": "ok", "schema_version": 1, "project_id": self.project,
                "ownership_version": self.ownership_version}

    def _binding_key(self):
        postgres = self.options.get("postgres", {})
        identity = [str(self.root), self.schema, self.actor]
        identity.extend(str(postgres.get(key, "")) for key in ("host", "port", "database", "user"))
        identity.extend(str(self.options.get(key, "")) for key in (
            "qdrant_url", "qdrant_dir", "embedding_snapshot",
        ))
        return hashlib.sha256(JSON.encode(identity).encode("utf-8")).hexdigest()

    def _snapshot_envelope(self, projection):
        return self._envelope() | {key: projection[key] for key in ("snapshot_id", "observed_at")}

    async def _project(self, conn, *, history_only=False):
        from .workbench_review import MemoryReview
        from .workbench_rollback import history_state, project_history

        observed = await conn.fetchval("SELECT transaction_timestamp()")
        head, rollback, pending = await history_state(conn, self.schema, self.project)
        history = await project_history(conn, self.schema, self.project, head, pending,
                                        actor=self.actor, ownership_version=self.ownership_version)
        projection = self._envelope() | {
            "snapshot_id": token_hex(32),
            "observed_at": observed.astimezone(UTC).isoformat().replace("+00:00", "Z"),
            "binding_key": self._binding_key(), "mode": "history" if history_only else "full",
            "rollback_epoch": str(rollback) if rollback is not None else None,
            "history": history, "records": [], "cards": {}, "queue": [],
        }
        if history_only:
            return projection

        review = MemoryReview(self, self.actor, self.ownership_version)
        records = projection["records"]
        cards = projection["cards"]
        cache, after = {}, None
        states = {"pending": "pending", "authoritative": "promoted", "quarantined": "quarantined"}
        while batch := await self._rows(conn, None, after=after, limit=64):
            after = batch[-1]["memory_id"]
            active = [row for row in batch if row["status"] in ZONES]
            ids = [row["memory_id"] for row in active]
            references = await self._reference_rows(conn, ids)
            related = {}
            for item in await review.related_rows(conn, ids):
                related.setdefault(item["l2_id"], []).append(item)
            for row in active:
                memory_id = row["memory_id"]
                _, sources, complete, cross = self._verified_references(
                    references.get(memory_id, []), cache,
                )
                record = _safe_record(row, sources, complete=complete, cross=cross)
                record["review_item_ids"] = []
                for item in related.get(memory_id, []):
                    if item["status"] == states[row["status"]]:
                        card = _safe_card(item)
                        cards[card["item_id"]] = card
                        record["review_item_ids"].append(card["item_id"])
                records.append(record)
            checked_projection(projection)

        after = ""
        while batch := await review.page_rows(conn, after=after):
            after = batch[-1]["item_id"]
            projection["queue"].extend(
                item["item_id"] for item in batch if item["item_id"] in cards
            )
        projection["vectors"] = (
            await self._vector_version(conn, projection, head) if pending is None else None
        )
        checked_projection(projection)
        return projection

    def _projection(self, projection=None, *, full=True):
        if projection is None:
            projection = self.review_projection
        if not isinstance(projection, dict):
            _reject("REVIEW_SNAPSHOT_EXPIRED")
        identity = self._envelope()
        if (any(projection.get(key) != value for key, value in identity.items())
                or projection.get("binding_key") != self._binding_key()
                or not isinstance(projection.get("snapshot_id"), str)
                or not re.fullmatch(r"[0-9a-f]{64}", projection["snapshot_id"])
                or not isinstance(projection.get("observed_at"), str)
                or projection.get("mode") not in ("full", "history")
                or full and projection["mode"] != "full"):
            _reject("REVIEW_SNAPSHOT_EXPIRED")
        return projection

    async def validate_snapshot(self, snapshot_id, *, authorize, projection=None):
        """Recheck a Host-owned snapshot after resolving the Host's scoped cursor."""
        from .workbench_rollback import history_state

        projection = self._projection(projection, full=False)
        if snapshot_id != projection["snapshot_id"]:
            _reject("REVIEW_SNAPSHOT_EXPIRED")
        async with self._read_transaction() as conn:
            await authorize(conn)
            _, rollback, _ = await history_state(conn, self.schema, self.project)
            if projection["rollback_epoch"] != (str(rollback) if rollback is not None else None):
                _reject("REVIEW_SNAPSHOT_EXPIRED")

    async def overview(self, *, history_only=False):
        async with self._read_transaction() as conn:
            projection = await self._project(conn, history_only=history_only)
            reply = (self.history_view(projection=projection) if history_only
                     else self.overview_view(projection))
            result = reply | {"review_projection": projection}
            checked_projection(result)
            return result

    def overview_view(self, projection=None):
        projection = self._projection(projection)
        cells, coverage = [], {}
        records = projection["records"]
        for zone in ZONES:
            group = [row for row in records if row["memory_status"] == zone]
            active = len(group)
            typed = sum(bool(row["types"]) for row in group)
            coverage[zone] = {"active": active, "typed": typed, "untyped": active - typed}
            status = "ready" if typed == active else "partial" if typed else "unavailable"
            for kind in TYPED_KINDS:
                count = sum(kind in row["types"] for row in group) if typed or not active else None
                cells.append({"zone": zone, "type": kind, "status": status, "count": count})
        return checked_reply(self._snapshot_envelope(projection) | {
            "unique_active": len(records), "cells": cells, "coverage": coverage,
            "untyped_by_zone": {zone: counts["untyped"] for zone, counts in coverage.items()},
        })

    async def browse(self, zone, kind, *, after=None, limit=25, query=None):
        projection = self._projection()
        if zone not in ZONES or kind not in KINDS or query is not None and zone != "pending":
            _reject("INVALID_PARAMETER")
        term = _selector(query).casefold() if query is not None else None
        rows = []
        for row in projection["records"]:
            if row["memory_status"] != zone or not _matches_kind(row, kind):
                continue
            if term is not None and not any(term in (row[key] or "").casefold()
                                            for key in ("title", "snippet")):
                continue
            rows.append({key: row[key] for key in ("memory_id", "memory_status", "types", "title")})
        reply = self._snapshot_envelope(projection)
        if term is not None:
            reply |= {"returned_count": 0, "total_hits": len(rows), "total_status": "known"}
        return bounded_page(
            reply, rows, "items", "next_after", "memory_id", after, limit, maximum=25,
        )

    async def detail(self, memory_id):
        projection = self._projection()
        _selector(memory_id)
        for row in projection["records"]:
            if row["memory_id"] == memory_id:
                detail = {key: row[key] for key in (
                    "memory_id", "memory_status", "types", "title", "snippet", "sources",
                    "omitted", "reason",
                )}
                detail["review"] = [projection["cards"][key] for key in row["review_item_ids"]]
                return checked_reply(self._snapshot_envelope(projection) | detail)
        _reject("MEMORY_NOT_FOUND")

    async def review_page(self, *, after=None, limit=50):
        projection = self._projection()
        rows = [projection["cards"][key] for key in projection["queue"]]
        return bounded_page(self._snapshot_envelope(projection), rows, "items", "next_after",
                            "item_id", after, limit, maximum=50)

    def history_view(self, *, before_epoch=None, limit=25, projection=None):
        from .workbench_rollback import history_view

        projection = self._projection(projection, full=False)
        return history_view(projection["history"], before_epoch=before_epoch, limit=limit,
                            envelope=self._snapshot_envelope(projection))

    async def summarize(self, *, include_classified: bool = False) -> dict:
        """Resolve the precomputed dual summary only while its two sources match."""
        receipt_path = Path(self.options["summary_receipt"])
        receipt = json.loads(receipt_path.read_bytes())
        sources = receipt["source_files"]
        names = {row["source_file"] for row in sources}
        if receipt["project_id"] != self.project or names != {
            "summary-knowledge.md", "summary-engineering.md"
        }:
            raise ValueError("Summary receipt is outside the project binding")
        for source in sources:
            path = scoped_path(self.root / source["source_file"], self.root)
            if hashlib.sha256(path.read_bytes()).hexdigest() != source["sha256"]:
                return {"status": "unavailable", "code": "SUMMARY_INPUT_CHANGED"}
        connection = await self._connect()
        try:
            async with connection.transaction(readonly=True):
                rows = await self._rows(
                    connection, None if include_classified else "pending", receipt["memory_id"],
                )
                for row in rows:
                    if row["memory_id"] == receipt["memory_id"]:
                        locations = await self._locations(connection, row["memory_id"])
                        source_names = {item.rsplit(":", 1)[0] for item in locations}
                        if include_classified or source_names == names:
                            return {
                                "status": "ok", "memory_status": row["status"],
                                "memory_id": row["memory_id"], "locations": locations,
                            }
        finally:
            await connection.close()
        return {"status": "unavailable", "code": "PENDING_SUMMARY_NOT_FOUND"}

    async def _tracked_vectors(self, conn, projection, head):
        if head is None:
            return None
        ids = [row["memory_id"] for row in projection["records"] if row["semantic_candidate"]]
        rows = await conn.fetch(
            f"""
            SELECT point::text FROM "{self.schema}".memory_snapshot s
            CROSS JOIN LATERAL jsonb_array_elements(s.state->'points') AS p(point)
            WHERE s.project_id=$1 AND s.epoch=$2 AND point->>'id'=ANY($3::text[])
            ORDER BY point->>'id' COLLATE "C"
            """,
            self.project, head, ids,
        )
        return {str(point["id"]): point for row in rows if (point := json.loads(row[0]))}

    @staticmethod
    def _vector_digest(points):
        encoded = json.dumps(points, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    async def _vector_version(self, conn, projection, head):
        points = await self._tracked_vectors(conn, projection, head)
        if points is None:
            return None
        return {"head_epoch": str(head), "digest": self._vector_digest(points)}

    async def find_ranked(self, query, *, projection=None):
        """Freeze a semantic window for the Host to retain under the query and SNAP."""
        from .workbench_rollback import history_state

        query = _selector(query).strip()
        projection = self._projection(projection)
        previous = projection["snapshot_id"]
        async with self._read_transaction() as conn:
            head, rollback, pending = await history_state(conn, self.schema, self.project)
            if pending is not None:
                _reject("MEMORY_PROJECTION_PENDING")
            if projection["rollback_epoch"] != (str(rollback) if rollback is not None else None):
                _reject("REVIEW_SNAPSHOT_EXPIRED")

            version = projection.get("vectors")
            if version is None:
                projection = await self._project(conn)
                version = projection["vectors"]
            expected = await self._tracked_vectors(conn, projection, head)
            if version is not None and (
                version["head_epoch"] != str(head) or expected is None
                or version["digest"] != self._vector_digest(expected)
            ):
                _reject("REVIEW_SNAPSHOT_EXPIRED")
            try:
                ranked = self._rank(query, projection, expected)
            except Rejection:
                raise
            except Exception:
                _reject("MEMORY_SEARCH_UNAVAILABLE")
            result = self.ranked_view(ranked, projection=projection) | {"search_projection": ranked}
            if projection["snapshot_id"] != previous:
                result |= {
                    "replaces_snapshot_id": previous, "overview": self.overview_view(projection),
                    "review_projection": projection,
                }
                checked_reply({key: value for key, value in result.items()
                               if key not in ("review_projection", "search_projection")})
            checked_projection(result)
            return result

    def _rank(self, query, projection, expected):
        from qdrant_client import QdrantClient

        from .workbench_rollback import _point, _same_point

        candidates = {
            row["memory_id"]: sorted({source["location"] for source in row["sources"]})
            for row in projection["records"] if row["semantic_candidate"]
        }
        ranked = {"snapshot_id": projection["snapshot_id"], "query": query,
                  "hits": [], "total_hits": 0, "total_status": "known"}
        if not candidates:
            return ranked
        if "qdrant_url" not in self.options or "embedding_snapshot" not in self.options:
            _reject("MEMORY_SEARCH_UNAVAILABLE")
        client = QdrantClient(url=self.options["qdrant_url"], timeout=15)
        try:
            ids = sorted(candidates)
            available = {}
            for start in range(0, len(ids), 128):
                found = client.retrieve(self.project, ids[start:start + 128],
                                        with_payload=True, with_vectors=True)
                available.update({
                    str(point.id): _point(point) for point in found
                    if str(point.id) in candidates and point.vector
                    and (point.payload or {}).get("project_id") == self.project
                })
            if expected is not None and (
                available.keys() != expected.keys()
                or any(not _same_point(available[key], value) for key, value in expected.items())
            ):
                _reject("REVIEW_SNAPSHOT_EXPIRED")
            if available:
                # Include the entire bounded candidate set so a tie at rank ten
                # is decided by memory_id even if the provider returns tied IDs out of order.
                points = self._query_points(client, query, available, limit=len(available))
                ordered = sorted(points, key=lambda point: (-point.score, str(point.id)))
                window = list(dict.fromkeys(
                    str(point.id) for point in ordered if str(point.id) in available
                ))
                ranked["hits"] = [{"memory_id": key, "locations": candidates[key]}
                                  for key in window[:10] if candidates[key]]
                ranked["total_hits"] = sum(bool(candidates[key]) for key in available)
        finally:
            client.close()
        return ranked

    def ranked_view(self, ranked, *, projection=None, after=None, limit=10, query=None):
        projection = self._projection(projection)
        if (ranked["snapshot_id"] != projection["snapshot_id"]
                or query is not None and _selector(query).strip() != ranked["query"]):
            _reject("INVALID_CURSOR")
        hits = ranked["hits"]
        known = ranked.get("total_status") == "known"
        total = ranked.get("total_hits") if known else None
        if len(hits) > 10 or (known and (type(total) is not int or total < len(hits))):
            _reject("INVALID_WORKER_RESPONSE")
        metadata = self._snapshot_envelope(projection) | {
            "memory_status": "authoritative", "returned_count": 0, "total_hits": total,
            "total_status": "known" if known else "unknown",
        }
        return bounded_page(metadata, hits, "hits", "next_after", "memory_id",
                            after, limit, maximum=10)

    def _query_points(self, client, query, ids, *, limit):
        from qdrant_client import models

        started = memory_read_phase("embedding_load")
        embedder = BgeM3Embedder(Path(self.options["embedding_snapshot"]))
        memory_read_phase("embedding_load", started)
        started = memory_read_phase("embedding_encode")
        (vector,) = embedder.encode([query])
        memory_read_phase("embedding_encode", started)
        started = memory_read_phase("vector_query")
        points = client.query_points(
            collection_name=self.project, query=list(vector),
            query_filter=models.Filter(must=[
                models.HasIdCondition(has_id=sorted(ids)),
                models.FieldCondition(
                    key="project_id", match=models.MatchValue(value=self.project),
                ),
            ]),
            with_payload=False, limit=limit,
        ).points
        memory_read_phase("vector_query", started)
        return points

    async def find(self, query: str, *, include_quarantine: bool = False) -> dict:
        async with self._read_transaction() as connection:
            return await self._find(connection, query, include_quarantine=include_quarantine)

    async def _find(self, connection, query: str, *, include_quarantine: bool = False) -> dict:
        # A recovered L2 must never be searched against a previous vector projection.
        pending_table = f'"{self.schema}".memory_projection'
        if await connection.fetchval("SELECT to_regclass($1) IS NOT NULL", pending_table):
            pending = await connection.fetchval(
                f"SELECT EXISTS(SELECT FROM {pending_table} WHERE project_id=$1)", self.project,
            )
            if pending:
                return {"status": "unavailable", "code": "MEMORY_PROJECTION_PENDING"}
        hits = await self._authoritative_hits(connection, query)
        if include_quarantine:
            rows = await self._rows(connection, "quarantined")
            quarantine_count = 0
            for row in rows:
                content = " ".join((row["title"] or "", row["content"] or ""))
                if query.casefold() not in content.casefold():
                    continue
                _, citations, _, _ = await self._references(connection, row["memory_id"])
                locations = sorted({location for location, excerpt, _ in citations
                                    if not SENSITIVE.search(location + "\n" + excerpt)
                                    and not INJECTION.search(excerpt)})
                hits.append({
                    "memory_id": row["memory_id"], "locations": locations,
                    "memory_status": "quarantined",
                })
                quarantine_count += 1
                if quarantine_count >= 10:
                    break
        memory_status = "authoritative+quarantined" if include_quarantine else "authoritative"
        return {"status": "ok", "memory_status": memory_status, "hits": hits}

    async def _authoritative_hits(self, connection, query: str) -> list[dict]:
        rows = await self._rows(connection, "authoritative")
        ids = {row["memory_id"] for row in rows
               if not json.loads(row["metadata"] or "{}").get("pending_embedding", False)}
        if not ids:
            return []

        from qdrant_client import QdrantClient

        client = QdrantClient(url=self.options["qdrant_url"], timeout=15)
        try:
            points = self._query_points(client, query, ids, limit=10)
        finally:
            client.close()
        hits = []
        for point in points:
            memory_id = str(point.id)
            if memory_id in ids and (locations := await self._locations(connection, memory_id)):
                hits.append({"memory_id": memory_id, "locations": locations})
        return hits
