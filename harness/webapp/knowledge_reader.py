"""Project W1's verified TiMem observation into the web read contracts."""

import asyncio
import json
import math
import socket
import sys
from hashlib import sha256

from harness.services.knowledge.workbench_memory import WorkbenchMemory, bounded_page, memory_read_phase
from harness.services.mcp import Rejection


class ScoredMemory(WorkbenchMemory):
    """Keep provider scores from the same query W1 ranks and provenance-checks."""

    def _query_points(self, client, query, ids, *, limit):
        points = super()._query_points(client, query, ids, limit=limit)
        self.scores = {str(point.id): point.score for point in points}
        return points

    async def search(self, query):
        self.scores = {}
        ranking = await self.find_ranked(query)
        hits = []
        for hit in ranking["hits"]:
            key = hit["memory_id"]
            score = self.scores[key]
            if not math.isfinite(score):
                raise Rejection("MEMORY_SEARCH_UNAVAILABLE", "memory:score")
            hits.append({"id": key, "locations": hit["locations"], "score": score})
        if not self.scores and any(
            row["semantic_candidate"] for row in self.review_projection["records"]
        ):
            raise Rejection("MEMORY_SEARCH_UNAVAILABLE", "memory:vectors")
        return {"hits": hits}


async def recall_details(memory, query, limit):
    """Return ranked authoritative details from this one trusted project reader."""
    if type(limit) is not int or not 1 <= limit <= 5:
        raise Rejection("INVALID_PARAMETER", "memory:limit")
    ranking = await memory.search(query)
    hits = []
    for hit in ranking["hits"][:limit]:
        try:
            detail = await memory.detail(hit["id"])
        except Rejection as exc:
            if exc.error["code"] != "MEMORY_NOT_FOUND":
                raise
            item = {"status": "unavailable", "code": "MEMORY_NOT_FOUND"}
        else:
            if detail["memory_status"] != "authoritative" or not detail["sources"]:
                item = {"status": "unavailable", "code": "MEMORY_NOT_FOUND"}
            else:
                keys = ("title", "snippet", "sources", "omitted", "reason")
                item = {"status": "ok", **{key: detail[key] for key in keys}}
        hits.append({"memory_id": hit["id"], "score": hit["score"],
                     "locations": hit["locations"], "detail": item})
    if not hits:
        status = "no_match"
    elif any(hit["detail"]["status"] != "ok" for hit in hits):
        status = "partial"
    else:
        status = "ok"
    return {**memory._envelope(), "status": status, "hits": hits}


async def read_view(
    project, version, options, view, *, selector=None, status=None, limit=25, after=None
):
    memory = ScoredMemory(project, options, ownership_version=version)
    started = memory_read_phase("postgres_connection")
    async with memory._read_transaction() as conn:
        memory_read_phase("postgres_connection", started)
        started = memory_read_phase("postgres_projection")
        if view == "review":
            # W1 allows older schemas for browsing. A missing queue cannot attest zero pending.
            await conn.fetchval(
                f'SELECT 1 FROM "{memory.schema}".review_item '
                f'JOIN "{memory.schema}".review_batch USING (batch_id) LIMIT 0'
            )
        projection = await memory._project(conn, history_only=view == "history")
    memory_read_phase("postgres_projection", started)
    memory.review_projection = projection
    if view == "overview":
        return memory.overview_view(projection)
    if view == "detail":
        detail = await memory.detail(selector)
        for source in detail["sources"]:
            source["source_file"] = source["location"].rsplit(":", 1)[0]
        return detail
    if view == "search":
        return await memory.search(selector)
    if view == "recall":
        return await recall_details(memory, selector, limit)

    if view == "items":
        rows = [
            {k: row[k] for k in ("memory_id", "memory_status", "types", "title")}
            for row in projection["records"]
            if status in (None, row["memory_status"])
        ]
        page = bounded_page({}, rows, "items", "next_after", "memory_id", after, limit, maximum=25)
    elif view == "review":
        rows = [projection["cards"][key] for key in projection["queue"]]
        page = await memory.review_page(after=after, limit=limit)
    elif view == "history":
        page = memory.history_view(before_epoch=after, limit=limit)
        rows = projection["history"]
        page["next_after"] = page.pop("next_before")
    else:
        raise ValueError("Unknown knowledge view")
    # A new PG transaction can serve the continuation only for the identical visible list.
    identity = [memory._binding_key(), projection["rollback_epoch"], rows]
    page["_page_version"] = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return page


def read_result(arguments):
    """Keep database addresses, credentials and driver exception messages server-side."""
    try:
        import asyncpg
    except ImportError:
        return {"code": "BACKEND_UNAVAILABLE"}
    try:
        postgres = arguments["options"].get("postgres", {})
        host, port = postgres.get("host"), postgres.get("port", 5432)
        if sys.platform == "win32" and host in ("127.0.0.1", "::1") and type(port) is int:
            # Windows asyncio can stall constructing its loopback wakeup sockets
            # when a host sandbox restricts local TCP. Check the configured local
            # endpoint before constructing the loop, with a bounded socket timeout.
            started = memory_read_phase("local_connection_probe")
            with socket.create_connection((host, port), timeout=1):
                pass
            memory_read_phase("local_connection_probe", started)
        return {"data": asyncio.run(read_view(**arguments))}
    except Rejection as exc:
        return {"code": exc.error["code"]}
    except (
        asyncpg.UndefinedTableError,
        asyncpg.UndefinedColumnError,
        asyncpg.InvalidSchemaNameError,
    ):
        return {"code": "MEMORY_SCHEMA_INCOMPLETE"}
    except asyncpg.InsufficientPrivilegeError:
        return {"code": "ACCESS_DENIED"}
    except (OSError, asyncpg.PostgresError, asyncpg.InterfaceError):
        return {"code": "MEMORY_POSTGRES_UNAVAILABLE"}
    except ImportError:
        return {"code": "BACKEND_UNAVAILABLE"}


if __name__ == "__main__":
    # The web and TiMem environments can use different interpreters. One bounded read per worker.
    memory_read_phase("worker")
    result = read_result(json.load(sys.stdin.buffer))
    sys.stdout.buffer.write(json.dumps(result, allow_nan=False).encode("ascii"))
