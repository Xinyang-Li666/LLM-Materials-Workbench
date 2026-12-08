"""Publish the bound project's PostgreSQL snapshot as a deterministic Markdown view."""

import hashlib
import json
from datetime import UTC
from pathlib import Path

from ..mcp import atomic_write, scoped_path
from .memory_classification import INJECTION, SENSITIVE

CONTEXT = Path("docs/memory/CONTEXT.md")


async def _snapshot(conn, project):
    # Each rollback journal entry points at an older snapshot (possibly another rollback).
    # Use its immutable identity and generation time, never the worker's wall clock.
    return await conn.fetchrow(
        """
        WITH RECURSIVE anchors(epoch, snapshot_id, op, target, ts) AS (
            (SELECT s.epoch,s.snapshot_id,j.op,j.target,j.ts
             FROM memory_snapshot s JOIN memory_journal j USING(project_id,epoch)
             WHERE s.project_id=$1 ORDER BY epoch DESC LIMIT 1)
            UNION ALL
            SELECT s.epoch,s.snapshot_id,j.op,j.target,j.ts
            FROM anchors a JOIN memory_snapshot s ON s.snapshot_id=a.target
            JOIN memory_journal j ON j.project_id=s.project_id AND j.epoch=s.epoch
            WHERE a.op='rollback' AND s.project_id=$1 AND s.epoch<a.epoch
        )
        SELECT a.snapshot_id,a.ts,s.state->'core' AS core,s.state->'l2' AS l2,
               s.state->'links' AS links
        FROM anchors a JOIN memory_snapshot s USING(snapshot_id)
        WHERE a.op<>'rollback'
    """,
        project,
    )


async def _legacy_locations(conn, memory, children):
    # P3 snapshots saved the L2->L1 links. L1 evidence is retained across rollbacks.
    if not children:
        return []
    rows = await conn.fetch(
        """
        SELECT c.id AS child_id,c.project_id,c.level,f.dialogue_turns_json
        FROM core_memories c JOIN l1_fragment_memories f ON f.memory_id=c.id
        WHERE c.project_id=$1 AND c.level='L1' AND c.id=ANY($2::text[])
    """,
        memory.project,
        children,
    )
    ids, citations, verified, cross = memory.verified_references(rows)
    if not verified or cross or set(ids) != set(children):
        return None
    return sorted({loc for loc, _, _ in citations})


def _literal(text):
    # An indented Markdown code block displays source text without executing markup.
    return "\n".join("    " + line for line in text.splitlines())


async def _body(conn, memory, snapshot):
    cores = {
        row["id"]: row
        for row in json.loads(snapshot["core"])
        if row["project_id"] == memory.project and row["level"] == "L2"
    }
    links = {}
    for link in json.loads(snapshot["links"]):
        links.setdefault(link["parent_id"], []).append(link["child_id"])
    sections = ["# 项目权威记忆"]
    for row in sorted(json.loads(snapshot["l2"]), key=lambda r: r["memory_id"]):
        mid = row["memory_id"]
        if row.get("status") != "authoritative" or mid not in cores:
            continue
        core = cores[mid]
        summary = "\n".join(filter(None, [core.get("title"), core.get("content")]))
        locations = (row.get("metadata") or {}).get("review_locations")
        if locations is None:
            locations = await _legacy_locations(conn, memory, links.get(mid, []))
            if locations is None:
                return None
        if SENSITIVE.search(summary) or INJECTION.search(summary):
            summary = "（内容已按审核展示规则隐藏）"
        safe = [loc for loc in locations if not SENSITIVE.search(loc) and not INJECTION.search(loc)]
        sections.extend(
            [
                "## 权威条目",
                "状态：authoritative",
                _literal(summary),
                "来源",
                _literal("\n".join(safe) or "未记录可展示的出处"),
            ]
        )
    if len(sections) == 1:
        sections.append("当前快照没有权威记忆。")
    return ("\n\n".join(sections) + "\n").encode("utf-8")


async def render_context(memory):
    conn = await memory._connect()
    try:
        # Hold the P3 project lock through the atomic replace. A delayed renderer cannot
        # overwrite a newer epoch, including when a review commits during rendering.
        await conn.execute(
            "SELECT pg_advisory_lock(hashtextextended($1,0))", memory.schema + "/" + memory.project
        )
        async with conn.transaction(isolation="repeatable_read", readonly=True):
            await conn.execute(f'SET LOCAL search_path TO "{memory.schema}"')
            if await conn.fetchval("SELECT to_regclass('memory_snapshot')") is None:
                return {"status": "unavailable", "code": "MEMORY_SNAPSHOT_MISSING"}
            snapshot = await _snapshot(conn, memory.project)
            if snapshot is None:
                return {"status": "unavailable", "code": "MEMORY_SNAPSHOT_MISSING"}
            body = await _body(conn, memory, snapshot)
            if body is None:
                return {"status": "unavailable", "code": "SNAPSHOT_SOURCE_UNVERIFIED"}
            digest = hashlib.sha256(body).hexdigest()
            generated = snapshot["ts"].astimezone(UTC).isoformat()
            header = (
                f"---\nsnapshot_id: {snapshot['snapshot_id']}\ngenerated_at: {generated}\n"
                f"content_sha256: {digest}\n---\n\n"
                "> 只读生成，请勿手改。此视图仅供阅读，审核决定与 journal 由 PostgreSQL 保存。\n\n"
            )
            target = scoped_path(memory.root / CONTEXT, memory.root)
            target.parent.mkdir(parents=True, exist_ok=True)
            atomic_write(target, header.encode("utf-8") + body)
            return {
                "status": "ok",
                "path": CONTEXT.as_posix(),
                "snapshot_id": snapshot["snapshot_id"],
                "content_sha256": digest,
            }
    finally:
        await conn.close()
