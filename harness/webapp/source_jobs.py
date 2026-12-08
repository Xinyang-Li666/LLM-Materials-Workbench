"""Read one observation of the execution summary, task ledger and parent receipts."""

import json
import os
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from hashlib import sha256

from .project_files import _directory, _reparse, read_bytes
from .source_catalog import DIGEST, NAME, signature

STATUS = "execution-status.json"
LEDGER = "first-cte-execution.sqlite3"
RECEIPTS = "first-cte-execution"
ACCEPTANCE = "cte-parent-acceptance.json"
COUNTS = (
    "total",
    "scheduler_success",
    "scientifically_accepted",
    "active",
    "needs_attention",
    "unsubmitted",
)
TASK_FIELDS = ("phase", "site", "job_id", "state", "submitted_at", "updated_at")


def receipt_paths(root):
    # Project staging directories hold tasks directly or group them under a campaign.
    pending = [(RECEIPTS, 0)]
    while pending:
        path, depth = pending.pop()
        with _directory(root / path) as directory, os.scandir(directory) as entries:
            for entry in entries:
                child = f"{path}/{entry.name}"
                if entry.name == ACCEPTANCE:
                    yield child
                elif (
                    depth < 2
                    and entry.is_dir(follow_symlinks=False)
                    and not _reparse(entry.stat(follow_symlinks=False))
                ):
                    pending.append((child, depth + 1))


def ledger_tasks(raw, project):
    # Deserializing the pinned bytes avoids opening the project DB with SQLite
    # (including implicit journal recovery and shared-memory creation).
    if raw[18:20] != b"\x01\x01":
        raise ValueError("Ledger requires sidecar state")
    tasks = {}
    with closing(sqlite3.connect(":memory:")) as db:
        db.deserialize(raw)
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("PRAGMA query_only=ON")
        db.execute("PRAGMA temp_store=MEMORY")
        tables = {r[1]: r[2] for r in db.execute("PRAGMA table_list")}
        if tables.get("execution_task") != "table":
            raise ValueError("Missing task ledger")
        for task_id, body in db.execute(
            "SELECT task_id, body FROM execution_task WHERE run_id=?", (project,)
        ):
            record = json.loads(body)
            if (
                record["run_id"] != project
                or record["task_id"] != task_id
                or not NAME.fullmatch(task_id)
            ):
                raise ValueError("Mismatched task")
            tasks[task_id] = {"logical_task_id": task_id, **{k: record.get(k) for k in TASK_FIELDS}}
        if "execution_attempt" in tables:
            if tables["execution_attempt"] != "table":
                raise ValueError("Invalid attempt ledger")
            rows = db.execute(
                """
                SELECT a.task_id, a.cluster_id, a.scheduler_job_id, a.body
                FROM execution_attempt a JOIN execution_task t ON t.task_id=a.task_id
                WHERE t.run_id=? ORDER BY a.retry_index, a.attempt_id
            """,
                (project,),
            )
            for task_id, site, job, body in rows:
                record = json.loads(body)
                tasks[task_id].update(
                    site=site,
                    job_id=job,
                    state=record["normalized_state"],
                    submitted_at=record.get("submitted_at"),
                    updated_at=record.get("updated_at"),
                )
    return tasks


def jobs(root, project, clock):
    files = {}

    def read(path):
        data = read_bytes(root, path)
        files[path] = sha256(data).hexdigest()
        return data

    summary = json.loads(read(STATUS))
    counts = {name: summary[f"{name}_count"] for name in COUNTS}
    if any(type(v) is not int or v < 0 for v in counts.values()):
        raise ValueError("Invalid execution counts")

    # Check for rollback journals on both sides of the bounded, handle-pinned read.
    def check_sidecars():
        with _directory(root) as directory, os.scandir(directory) as entries:
            if any(e.name in (LEDGER + "-wal", LEDGER + "-journal") for e in entries):
                raise ValueError("Ledger has external transaction state")

    check_sidecars()
    ledger = read(LEDGER)
    check_sidecars()
    tasks = ledger_tasks(ledger, project)
    receipts = {}
    for path in sorted(receipt_paths(root)):
        receipt = json.loads(read(path))
        task_id, job = receipt["parent_task_id"], receipt["parent_job_id"]
        if not NAME.fullmatch(task_id) or not NAME.fullmatch(job):
            raise ValueError("Invalid parent identity")
        accepted = receipt["scientific_parent_acceptance_sha256"]
        if not DIGEST.fullmatch(accepted) or receipts.setdefault(task_id, (job, accepted)) != (
            job,
            accepted,
        ):
            raise ValueError("Conflicting parent receipts")
        task = tasks.setdefault(task_id, {"logical_task_id": task_id, **dict.fromkeys(TASK_FIELDS)})
        if task["job_id"] is None or task["job_id"] == job:
            task.update(phase=task["phase"] or "cte", state="parent_accepted", job_id=job)
    if any(
        val is not None and not isinstance(val, str)
        for task in tasks.values()
        for val in task.values()
    ):
        raise ValueError("Invalid task metadata")
    if len(tasks) < counts["total"]:
        raise ValueError("Incomplete task evidence")
    snapshot = {
        "source": f"{STATUS} + {LEDGER} + {ACCEPTANCE}",
        "sha256": signature(files),
        "sources": files,
        "checked_at": datetime.fromtimestamp(clock(), UTC).isoformat(),
    }
    return {"snapshot": snapshot, "counts": counts, "tasks": [tasks[k] for k in sorted(tasks)]}
