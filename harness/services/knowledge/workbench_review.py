"""Project-bound classification and manual review on local scratch TiMem."""

from __future__ import annotations

import hashlib
import json
import re
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

from ..mcp import Rejection
from .memory_classification import AUTHORITATIVE_SOURCES, classify, normalized_claims
from .workbench_memory import WorkbenchMemory

DESTINATIONS = {
    "promote": ("promoted", "authoritative"),
    "quarantine": ("quarantined", "quarantined"),
    "discard": ("discarded", "discarded"),
}
DDL = Path(__file__).with_name("memory_review.sql")


def digest(value):
    data = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def reject(code):
    raise Rejection(code, "memory:review")


def claims(row):
    # Compare explicit same-entity assertions. Free prose without a comparable
    # claim provides no independent verification.
    metadata = json.loads(row["metadata"] or "{}")
    # Only compare statements with an explicit subject and predicate boundary.
    pairs = re.findall(
        r"^\s*([^\n:=：.!?。！？]{1,80}?)\s*(?:[:=：]|\s+(?:is|are|was|were)\s+|为|是)\s*"
        r"([^\n]{1,160}?)\s*[。.!！]?\s*$",
        row["content"] or "",
        re.MULTILINE | re.IGNORECASE,
    )
    return normalized_claims(dict(pairs)) | normalized_claims(metadata.get("claims"))


class MemoryReview:
    def __init__(self, memory: WorkbenchMemory, actor: str, version: int):
        self.memory = memory
        self.project = memory.project
        self.actor = actor
        self.version = version

    @asynccontextmanager
    async def transaction(self, *, write):
        options = self.memory.options["postgres"]
        schema = self.memory.schema
        pilot = (
            options.get("database") == "k3_timem_db"
            and options.get("port") == 5433
            and (schema == "boride_migration_pilot" or schema.startswith("p2_scratch_"))
        )
        if options.get("host") not in ("127.0.0.1", "::1") or not (
            pilot or options.get("database", "").startswith(("p2_scratch_", "p3_scratch_"))
        ):
            reject("SCRATCH_MEMORY_REQUIRED")
        conn = await self.memory._connect()
        try:
            async with conn.transaction(readonly=not write):
                await conn.execute(f'SET LOCAL search_path TO "{schema}"')
                if write:
                    await conn.execute("SET TRANSACTION READ WRITE")
                    # Serialize installation and overlapping batches, including
                    # decisions arriving from separate worker processes.
                    await conn.execute(
                        "SELECT pg_advisory_xact_lock(hashtextextended($1,0))",
                        "workbench-review:" + schema,
                    )
                    await conn.execute(
                        "SELECT pg_advisory_xact_lock(hashtextextended($1,0))",
                        schema + "/" + self.project,
                    )
                    if not await conn.fetchval("SELECT to_regclass('review_batch') IS NOT NULL"):
                        await conn.execute(DDL.read_text(encoding="utf-8"))
                yield conn
        finally:
            await conn.close()

    async def assessment(self, conn, row, peers, default_source, *, references=None):
        l2_id = row["memory_id"]
        text = "\n".join((row["title"] or "", row["content"] or ""))
        metadata = json.loads(row["metadata"] or "{}")
        if references is None:
            references = await self.memory._references(conn, l2_id)
        ids, citations, verified, cross = references
        # Trust is assigned by the Host to this exact text and a verified L1
        # source digest. Imported metadata cannot grant itself authority.
        evidence = self.memory.options.get("review_evidence", {}).get(l2_id, {})
        bound = evidence.get("text_sha256") == hashlib.sha256(text.encode()).hexdigest() and any(
            sha == evidence.get("source_sha256") for _, _, sha in citations
        )
        unverified_sources = ("legacy", "model_generated", "project_document")
        fallback = default_source if default_source in unverified_sources else "unknown"
        reported = metadata.get("source_type")
        source = reported if reported in unverified_sources else fallback
        if bound and evidence.get("source_type") in AUTHORITATIVE_SOURCES:
            source = evidence["source_type"]
        current = claims(row)
        conflict = any(
            key in current and current[key] != value
            for peer in peers
            if peer["memory_id"] != l2_id and peer["status"] in ("pending", "authoritative")
            for key, value in claims(peer).items()
        )
        result = classify(
            "\n".join([text, *(loc + "\n" + excerpt for loc, excerpt, _ in citations)]),
            source_type=source,
            reference_verified=verified,
            verification_present=bound,
            cross_project=cross
            or any(
                metadata.get(field, self.project) != self.project
                for field in ("project_id", "source_project_id")
            ),
            conflict=conflict,
        )
        rules = {"classification": result.state, "rules": list(result.rules)}
        snippet = (
            "" if {"sensitive", "injection"}.intersection(result.rules) else text.strip()[:240]
        )
        return (
            ids,
            source,
            rules,
            snippet,
            digest([l2_id, text, ids, citations, current, source, rules]),
        )

    async def enqueue(self, run_id, l2_ids, default_source):
        async with self.transaction(write=True) as conn:
            peers = await self.memory._rows(conn, None)
            by_id = {row["memory_id"]: row for row in peers}
            items = []
            for l2_id in dict.fromkeys(l2_ids):
                row = by_id.get(l2_id)
                if row is None:
                    reject("MEMORY_NOT_FOUND")
                existing = await conn.fetchrow(
                    """
                    SELECT i.item_id,i.batch_id,i.rule_hit_json,i.status,i.sha256,i.source_type
                    FROM review_item i
                    JOIN review_batch b USING(batch_id) WHERE i.l2_id=$1 AND b.project_id=$2
                        AND i.status=$3
                    ORDER BY decided_at DESC NULLS FIRST, item_id LIMIT 1 FOR UPDATE OF i
                """,
                    l2_id,
                    self.project,
                    {"authoritative": "promoted"}.get(row["status"], row["status"]),
                )
                fallback = default_source
                if existing and existing["source_type"] not in AUTHORITATIVE_SOURCES:
                    fallback = existing["source_type"]
                if existing and existing["status"] != "pending":
                    items.append(
                        dict(
                            item_id=existing["item_id"],
                            batch_id=existing["batch_id"],
                            rule_hit_json=json.loads(existing["rule_hit_json"]),
                            status=existing["status"],
                        )
                    )
                    continue
                if row["status"] != "pending":
                    continue
                ids, source, rules, snippet, sha = await self.assessment(conn, row, peers, fallback)
                if existing:
                    batch, item = existing["batch_id"], existing["item_id"]
                    if sha != existing["sha256"]:
                        # Old commands and previews must refer to the old evidence only.
                        item = str(uuid4())
                        await conn.execute(
                            """
                            UPDATE review_item SET item_id=$2,l1_ids=$3,source_type=$4,
                                rule_hit_json=$5,
                                snippet=$6,sha256=$7 WHERE item_id=$1
                        """,
                            existing["item_id"],
                            item,
                            ids,
                            source,
                            json.dumps(rules),
                            snippet,
                            sha,
                        )
                    items.append(
                        dict(item_id=item, batch_id=batch, rule_hit_json=rules, status="pending")
                    )
                    continue
                batch = await conn.fetchval(
                    """
                    INSERT INTO review_batch(batch_id,project_id,run_id) VALUES ($1,$2,$3)
                    ON CONFLICT(project_id,run_id) DO UPDATE SET run_id=EXCLUDED.run_id
                    RETURNING batch_id
                """,
                    str(uuid4()),
                    self.project,
                    run_id,
                )
                item = str(uuid4())
                await conn.execute(
                    """
                    INSERT INTO review_item(item_id,batch_id,l2_id,l1_ids,source_type,
                                            rule_hit_json,snippet,sha256)
                    VALUES ($1,$2,$3,$4,$5,$6,$7,$8)
                """,
                    item,
                    batch,
                    l2_id,
                    ids,
                    source,
                    json.dumps(rules),
                    snippet,
                    sha,
                )
                items.append(
                    dict(item_id=item, batch_id=batch, rule_hit_json=rules, status="pending")
                )
            return items

    async def page_rows(self, conn, *, after="", limit=51) -> list[dict]:
        return await self._read_cards(conn, after=after, limit=limit)

    async def related_rows(self, conn, l2_ids) -> list[dict]:
        return await self._read_cards(conn, l2_ids=list(l2_ids))

    async def _read_cards(self, conn, *, after="", limit=None, l2_ids=None):
        table = f'"{self.memory.schema}".review_item'
        batch = f'"{self.memory.schema}".review_batch'
        if not await conn.fetchval("SELECT to_regclass($1) IS NOT NULL", table):
            return []
        predicate = (
            """i.l2_id=ANY($2::text[]) AND i.status IN ('pending','promoted','quarantined')"""
            if l2_ids is not None else """i.status='pending' AND i.item_id COLLATE "C">$2"""
        )
        rows = await conn.fetch(
            f"""
            SELECT i.item_id,i.batch_id,i.l2_id,i.l1_ids,i.source_type,
                   i.rule_hit_json,i.snippet,i.sha256,i.status
            FROM {table} i JOIN {batch} b USING(batch_id)
            WHERE b.project_id=$1 AND {predicate}
            ORDER BY i.item_id COLLATE "C" LIMIT $3
            """,
            self.project,
            l2_ids if l2_ids is not None else after,
            limit,
        )
        return [dict(row) | {"rule_hit_json": json.loads(row["rule_hit_json"])} for row in rows]

    async def listing(self, after=""):
        async with self.transaction(write=False) as conn:
            rows = await self.page_rows(conn, after=after)
            return {
                "status": "ok",
                "items": rows[:50],
                "next_after": rows[49]["item_id"] if len(rows) > 50 else None,
            }

    async def decide(self, command):
        action = command["action"]
        async with self.transaction(write=True) as conn:
            preview = None
            if action == "confirm":
                preview = await conn.fetchrow(
                    """
                    SELECT * FROM review_preview WHERE token=$1 AND project_id=$2 AND actor=$3
                        AND ownership_version=$4 AND created_at > now()-interval '15 minutes'
                """,
                    command["id"],
                    self.project,
                    self.actor,
                    self.version,
                )
                if not preview:
                    reject("INVALID_PREVIEW")
                decision, ids = preview["action"], preview["item_ids"]
            elif action == "preview":
                decision, ids = command["decision"], command["ids"]
            else:
                decision, ids = action, [command["id"]]
            if decision not in DESTINATIONS or not 1 <= len(ids) <= 50 or len(set(ids)) != len(ids):
                reject("INVALID_PARAMETER")
            rows = await conn.fetch(
                """
                SELECT i.*,l.status AS memory_status FROM review_item i
                JOIN review_batch b USING(batch_id)
                JOIN l2_session_memories l ON l.memory_id=i.l2_id
                JOIN core_memories c ON c.id=l.memory_id
                WHERE i.item_id=ANY($1::text[]) AND b.project_id=$2
                    AND c.project_id=$2 AND c.level='L2'
                ORDER BY i.item_id FOR UPDATE OF i,l,c
            """,
                ids,
                self.project,
            )
            if len(rows) != len(ids):
                reject("REVIEW_ITEM_NOT_FOUND")
            if any(row["status"] != "pending" or row["memory_status"] != "pending" for row in rows):
                reject("REVIEW_ALREADY_DECIDED")
            peers = await self.memory._rows(conn, None)
            by_id = {p["memory_id"]: p for p in peers}
            impact = []
            locations = {}
            for row in rows:
                original_source = row["source_type"]
                fallback = (
                    original_source if original_source not in AUTHORITATIVE_SOURCES else "unknown"
                )
                l2_id = row["l2_id"]
                references = await self.memory._references(conn, l2_id)
                *_, sha = await self.assessment(
                    conn, by_id[l2_id], peers, fallback, references=references
                )
                locations[l2_id] = sorted({loc for loc, _, _ in references[1]})
                if sha != row["sha256"]:
                    reject("REVIEW_EVIDENCE_CHANGED")
                impact.append({"item_id": row["item_id"], "l2_id": row["l2_id"], "sha256": sha})
            review_status, memory_status = DESTINATIONS[decision]
            result = {
                "status": "ok",
                "action": decision,
                "count": len(rows),
                "items": impact,
                "from": "pending",
                "to": memory_status,
            }
            if action == "preview":
                token = str(uuid4())
                await conn.execute(
                    """
                    INSERT INTO review_preview(token,project_id,actor,ownership_version,
                                               action,item_ids,sha256)
                    VALUES ($1,$2,$3,$4,$5,$6,$7)
                """,
                    token,
                    self.project,
                    self.actor,
                    self.version,
                    decision,
                    ids,
                    digest(impact),
                )
                return result | {"confirmation_token": token}
            if preview and preview["sha256"] != digest(impact):
                reject("INVALID_PREVIEW")
            await conn.execute(
                "SELECT set_config('workbench.review_action',$1,true), "
                "set_config('workbench.review_target',$2,true)",
                decision,
                command["id"],
            )
            for row in rows:
                before = {
                    "review_status": "pending",
                    "memory_status": "pending",
                    "sha256": row["sha256"],
                }
                after = before | {"review_status": review_status, "memory_status": memory_status}
                await conn.execute(
                    """
                    INSERT INTO review_decision(item_id,before_value,after_value,decided_by)
                    VALUES ($1,$2,$3,$4)
                """,
                    row["item_id"],
                    json.dumps(before),
                    json.dumps(after),
                    self.actor,
                )
                await conn.execute(
                    """
                    UPDATE review_item SET status=$2,decided_by=$3,decided_at=CURRENT_TIMESTAMP
                    WHERE item_id=$1
                """,
                    row["item_id"],
                    review_status,
                    self.actor,
                )
                if decision == "promote":
                    # Preserve verified line locators in the L2 row captured by P3.
                    await conn.execute(
                        """UPDATE l2_session_memories SET status=$2,
                            metadata=COALESCE(NULLIF(metadata::jsonb, 'null'::jsonb), '{}'::jsonb)
                                     || jsonb_build_object('review_locations', $3::jsonb)
                           WHERE memory_id=$1""",
                        row["l2_id"], memory_status, json.dumps(locations[row["l2_id"]]),
                    )
                else:
                    await conn.execute(
                        "UPDATE l2_session_memories SET status=$2 WHERE memory_id=$1",
                        row["l2_id"], memory_status,
                    )
            if preview:
                await conn.execute("DELETE FROM review_preview WHERE token=$1", preview["token"])
            return result
