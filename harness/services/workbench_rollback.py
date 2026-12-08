"""Local operator CLI for P3. Run python -m harness.services.workbench_rollback --help."""

import argparse
import asyncio
import json
import os
import sys
from contextlib import closing
from pathlib import Path
from urllib.parse import urlsplit

from qdrant_client import QdrantClient

from .knowledge.workbench_rollback import RollbackStore


def parser():
    root = argparse.ArgumentParser(description="本地 scratch TiMem 项目快照与回档")
    root.add_argument("--database", required=True)
    root.add_argument("--port", required=True, type=int)
    root.add_argument("--user", required=True)
    root.add_argument("--schema", default="boride_migration_pilot")
    root.add_argument("--project", default="boride-migration-pilot")
    vectors = root.add_mutually_exclusive_group(required=True)
    vectors.add_argument("--qdrant-dir", type=Path, help="已有的本地 scratch Qdrant 目录")
    vectors.add_argument("--qdrant-url", help="本机 scratch Qdrant 服务地址")
    root.add_argument("command", choices=["/rollback"])
    commands = root.add_subparsers(dest="action", required=True)
    commands.add_parser("list", help="列出项目快照、标签与待恢复的向量写入")
    tag = commands.add_parser("tag", help="标记当前或指定 epoch")
    tag.add_argument("name")
    tag.add_argument("epoch", nargs="?")
    commands.add_parser("to", help="回档到标签或 epoch").add_argument("ref")
    return root


async def run(args):
    postgres = dict(
        host="127.0.0.1",
        port=args.port,
        database=args.database,
        user=args.user,
        password=os.environ.get("P3_SCRATCH_PASSWORD"),
    )
    store = RollbackStore(args.project, args.schema, postgres, None)
    if args.database == "k3_timem_db" and args.qdrant_url != "http://127.0.0.1:6337":
        raise ValueError("Pilot requires its bound scratch Qdrant service")
    if args.qdrant_dir:
        path = args.qdrant_dir.resolve(strict=True)
        if not (path / "meta.json").is_file():
            raise ValueError("Expected an existing embedded Qdrant store")
        client = QdrantClient(path=path)
    else:
        url = urlsplit(args.qdrant_url)
        if (
            url.scheme != "http"
            or url.hostname != "127.0.0.1"
            or not url.port
            or url.username
            or url.password
            or url.path not in ("", "/")
            or url.query
            or url.fragment
        ):
            raise ValueError("Expected a loopback scratch Qdrant URL")
        client = QdrantClient(url=args.qdrant_url, timeout=15)
    with closing(client):
        if not client.collection_exists(args.project):
            raise ValueError("Bound scratch collection missing")
        store.vectors = client
        await store.install()
        if args.action == "list":
            return await store.list()
        if args.action == "tag":
            return await store.tag(args.name, args.epoch)
        return await store.rollback(args.ref)


def main():
    args = parser().parse_args()
    try:
        result = asyncio.run(run(args))
    except Exception as exc:
        # Native client errors can contain connection or memory content.
        print(json.dumps({"status": "error", "error_type": type(exc).__name__}), file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
