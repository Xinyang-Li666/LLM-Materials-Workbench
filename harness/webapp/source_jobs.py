"""Read one observation of the execution summary, task ledger and parent receipts."""

import json
import os
import re
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from hashlib import sha256

from harness.services.mcp import Rejection

from .contracts import Fault
from .project_files import _directory, _reparse, checked_parts, read_bytes, registered_bytes
from .source_catalog import DIGEST, NAME, signature

STATUS = "execution-status.json"
CONTEXT = "execution-context.json"
LEGACY_LEDGER = "first-cte-execution.sqlite3"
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


def simulation_content(record):
    """Use the declared task phase or known calculation output files."""
    outputs = record.get("expected_outputs") or []
    phase = record.get("phase")
    kind = (
        "热膨胀" if phase == "cte" or "cte_final.restart" in outputs else
        "Green–Kubo 热导率" if phase == "gk" or "hcacf.dat" in outputs else
        None
    )
    path = record.get("work_path")
    label = path.rstrip("/").rsplit("/", 1)[-1] if isinstance(path, str) else ""
    # A work directory name is public here only when corroborated by the task ID.
    label = label if (kind and len(label) <= 24 and NAME.fullmatch(label)
                      and any(c.isdigit() for c in label)
                      and label.casefold().replace("-", "") in record["task_id"].casefold().replace("-", "")) else ""
    return " · ".join(part for part in (label, kind) if part) or None


def ledger_tasks(raw, project, identities=None):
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
            if identities is not None:
                identities[task_id] = (record, [])
            content = simulation_content(record)
            if content:
                tasks[task_id]["simulation_content"] = content
        if "execution_attempt" in tables:
            if tables["execution_attempt"] != "table":
                raise ValueError("Invalid attempt ledger")
            rows = db.execute(
                """
                SELECT a.task_id, a.cluster_id, a.scheduler_job_id, a.body, a.attempt_id
                FROM execution_attempt a JOIN execution_task t ON t.task_id=a.task_id
                WHERE t.run_id=? ORDER BY a.retry_index, a.attempt_id
            """,
                (project,),
            )
            for task_id, site, job, body, attempt in rows:
                record = json.loads(body)
                if identities is not None:
                    matches = (record.get("attempt_id") == attempt and record.get("task_id") == task_id
                               and record.get("scheduler_job_id") == job and record.get("cluster_id") == site)
                    identities[task_id][1].append((attempt if matches else None, record["normalized_state"]))
                tasks[task_id].update(
                    site=site,
                    job_id=job,
                    state=record["normalized_state"],
                    submitted_at=record.get("submitted_at"),
                    updated_at=record.get("updated_at"),
                )
    return tasks


def receipt_jobs(source, clock):
    """Display bound submission evidence without promoting it to scheduler state."""
    required = {"root", "path", "sha256", "version", "batch", "site"}
    if not isinstance(source, dict) or not required <= source.keys() <= required | {"terminal_observation"}:
        raise Fault(503, "schema_mismatch")
    if not all(isinstance(source[k], str) and NAME.fullmatch(source[k]) for k in ("batch", "site")):
        raise Fault(503, "schema_mismatch")
    receipt = json.loads(registered_bytes(source, source))
    if not DIGEST.fullmatch(receipt["manifest_sha256"]) or not isinstance(receipt["jobs"], list):
        raise Fault(503, "schema_mismatch")
    observed_at = None
    terminal_jobs = {}
    evidence = source.get("terminal_observation")
    if evidence is not None:
        if (not isinstance(evidence, dict) or set(evidence) != {"observed_at", "source_ref", "sha256", "jobs"}
                or not isinstance(evidence["source_ref"], str) or not DIGEST.fullmatch(evidence["sha256"])
                or not isinstance(evidence["jobs"], dict)):
            raise Fault(503, "schema_mismatch")
        stamp = datetime.fromisoformat(evidence["observed_at"])
        if stamp.tzinfo is None:
            raise Fault(503, "schema_mismatch")
        observed_at = stamp.astimezone(UTC).isoformat()
        terminal_jobs = evidence["jobs"]
    tasks = []
    ids, hashes, names = set(), set(), set()
    for row in receipt["jobs"]:
        name, job, digest = row["task_work_path"], row["job_id"], row["job_hash"]
        if (not NAME.fullmatch(name) or not NAME.fullmatch(job)
                or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{40,64}", digest)
                or job in ids or digest in hashes or name in names
                or type(row["unix"]) not in (float, int)):
            raise Fault(503, "schema_mismatch")
        ids.add(job)
        hashes.add(digest)
        names.add(name)
        submitted = datetime.fromtimestamp(row["unix"], UTC).isoformat()
        terminal = terminal_jobs.get(job)
        label = "r²SCAN 势函数训练 · " + name
        if terminal is not None:
            if (terminal["task"] != name or terminal["state"] != "COMPLETED" or terminal["exit"] != "0:0"
                    or type(terminal["steps"]) is not int or terminal["steps"] <= 0
                    or not NAME.fullmatch(terminal["model"]) or type(terminal["model_bytes"]) is not int
                    or terminal["model_bytes"] <= 0 or observed_at < submitted):
                raise Fault(503, "schema_mismatch")
            label += f" · {terminal['steps']} 步 · {terminal['model']}"
        tasks.append({
            "logical_task_id": source["batch"] + "-" + name,
            "simulation_content": label,
            "site": source["site"], "job_id": job, "state": "FINISHED" if terminal else "SUBMITTED",
            "updated_at": observed_at if terminal else None, "submitted_at": submitted,
        })
    if not terminal_jobs.keys() <= ids:
        raise Fault(503, "schema_mismatch")
    counts = dict.fromkeys(COUNTS)
    counts.update(total=len(tasks), scheduler_success=len(terminal_jobs) if evidence else None)
    return {"snapshot": {"source": "submission-receipt.json" + (" + Slurm 核对" if evidence else ""),
                         "sha256": signature([source["sha256"], evidence["sha256"]]) if evidence else source["sha256"],
                         "checked_at": datetime.fromtimestamp(clock(), UTC).isoformat()},
            "counts": counts, "tasks": tasks}



PARENT_FIELDS = ("parent_task_id", "parent_job_id", "scientific_parent_acceptance_sha256")
ACTIVE_STATES = {"WAITING", "RUNNING", "COMPLETING", "SUBMISSION_UNCERTAIN", "NEEDS_ATTENTION"}


def parent_receipt(receipt):
    nested = receipt.get("parent", {})
    if not isinstance(nested, dict):
        raise ValueError("Invalid parent receipt structure")
    for key in (*PARENT_FIELDS, "accepted"):
        if key in receipt and key in nested and (type(receipt[key]), receipt[key]) != (type(nested[key]), nested[key]):
            raise ValueError(f"Conflicting parent receipt field: {key}")
    task, job, digest = (receipt.get(key, nested.get(key)) for key in PARENT_FIELDS)
    if not all(isinstance(value, str) and NAME.fullmatch(value) for value in (task, job)):
        raise ValueError("Incomplete or invalid parent receipt identity")
    if digest is not None and (not isinstance(digest, str) or not DIGEST.fullmatch(digest)):
        raise ValueError("Invalid parent acceptance digest")
    has_flag = "accepted" in receipt or "accepted" in nested
    accepted = receipt.get("accepted", nested.get("accepted", True))
    if type(accepted) is not bool:
        raise ValueError("Invalid parent acceptance flag")
    if not accepted:
        state = "parent_unaccepted"
    elif digest is None or ("parent" in receipt and not has_flag):
        state = "parent_evidence_incomplete"
    else:
        state = "parent_accepted"
    return task, job, digest, state


def optional_read(read, path):
    try:
        return read(path)
    except (Fault, Rejection) as exc:
        missing = exc.status == 404 if isinstance(exc, Fault) else exc.error["code"] == "RESOURCE_NOT_FOUND"
        if not missing:
            raise
        return None


def _decision_rows(root, project, read, kind):
    """Enumerate through pinned directories and retain the snapshot read boundary."""
    directory = root / "artifacts" / kind
    if not directory.exists():
        return
    with _directory(directory) as checked, os.scandir(checked) as entries:
        versions = sorted(int(e.name[1:-5]) for e in entries if re.fullmatch(r"v[0-9]{4,}\.json", e.name))
    for version in versions:
        row = json.loads(read(f"artifacts/{kind}/v{version:04d}.json"))
        content = row["content"]
        if (row["project_id"] != project or row.get("artifact_type", kind) != kind
                or row.get("version", version) != version or version < 1
                or (kind == "autonomy_event" or "content_hash" in row)
                and row["content_hash"] != signature(content)):
            raise ValueError("Mismatched batch decision evidence")
        yield content


def effective_tasks(root, project, read, observations=None, *, manifests_out=None):
    events = optional_read(read, "events.jsonl")
    approval = None
    for line in (events or b"").splitlines():
        row = json.loads(line)
        if row.get("event_type") == "submission_approved":
            approval = row["payload"]["approval"]
    if approval is None:
        return None

    def manifest(version, digest):
        if type(version) is not int or version < 1 or not isinstance(digest, str) or not DIGEST.fullmatch(digest):
            raise ValueError("Invalid submission identity")
        row = json.loads(read(f"artifacts/submission/v{version:04d}.json"))
        if (row["project_id"], row["version"], row["content_hash"]) != (project, version, digest):
            raise ValueError("Mismatched submission identity")
        return row["content"]

    main_hash = approval["artifact_hash"]
    main = manifest(approval["artifact_version"], main_hash)
    manifests = [(approval["artifact_version"], main_hash, main)]
    decisions = {}
    fill_path = root / "artifacts" / "gk_fill" / "v0001.json"
    if fill_path.exists():
        fill = json.loads(read("artifacts/gk_fill/v0001.json"))
        if fill["project_id"] != project:
            raise ValueError("Mismatched fill project")
        if fill["content"]["scope"]["manifest"] == main_hash:
            decisions.update({d["manifest_hash"]:d for d in fill["content"]["children"]})
    # Match workflow.additional_batches.decisions without opening a writable project.
    reserved = {}
    for event in _decision_rows(root, project, read, "autonomy_event"):
        if event["kind"] != "reserve":
            continue
        digest, data = event["key"], event["data"]
        decision = data["decision"]
        usage = data.get("usage", {})
        if (decision["manifest_hash"] != digest or decision["state"] != "approved"
                or usage.get("manifest_hash", digest) != digest
                or usage.get("manifest_version", decision["manifest_version"]) != decision["manifest_version"]
                or reserved.setdefault(digest, data) != data):
            raise ValueError("Conflicting autonomous reservation")
        decisions[digest] = decision
    for decision in _decision_rows(root, project, read, "batch_decision"):
        decisions[decision["manifest_hash"]] = decision
    for digest, decision in decisions.items():
        if decision["state"] != "approved" or decision["manifest_version"] <= approval["artifact_version"]:
            continue
        child = manifest(decision["manifest_version"], digest)
        parent = child.get("additional_batch", {}).get("parent_manifest_hash")
        if digest in reserved:
            data = reserved[digest]
            if (signature(child) != digest or not parent or data.get("parent", parent) != parent
                    or data.get("package") != child.get("request_hash")):
                raise ValueError("Mismatched autonomous submission")
        if parent == main_hash:
            manifests.append((decision["manifest_version"], digest, child))

    ids = set()
    for version, digest, content in manifests:
        batch = [row["task_id"] for row in content["tasks"]]
        if not all(isinstance(task, str) and NAME.fullmatch(task) for task in batch):
            raise ValueError("Invalid submission task identity")
        ids.update(batch)
        if observations is not None:
            path = f"execution-status-{version}.json" if len(manifests)>1 else STATUS
            observations.append((path, digest, batch))
    if manifests_out is not None:
        manifests_out.update((digest, content) for _, digest, content in manifests)
    return ids


def submission_blocks(observations, read, tasks):
    latest = None
    for path, digest, batch in observations:
        try:
            raw = optional_read(read, path)
            if not raw:
                continue
            data = json.loads(raw)
            if (not isinstance(data, dict) or data.get("submission_hash") != digest
                    or data.get("total_count") != len(batch)):
                continue
            slots = data.get("slot_status")
            if isinstance(slots, dict) and isinstance(slots.get("limits"), dict):
                at = datetime.fromisoformat(data["observed_at"])
                limits = slots["limits"]
                used = slots.get("occupied")
                if (at.tzinfo and limits and limits.keys() <= {"project","trial"}
                        and all(type(v) is int and v>0 for v in limits.values())
                        and type(used) is int and used>=0 and (not latest or at>latest[0])):
                    cap = min(limits.values())
                    sources = "、".join(label + str(limits[k]) for k,label in
                                       (("project","项目"),("trial","授权")) if k in limits)
                    latest = (at,f"并发上限 {cap}（{sources}） · 占用 {used} · 剩余 {max(0,cap-used)}")
                reason = slots.get("waiting_for")
                if reason in ("project_slots","trial_slots","batch_window"):
                    for k in batch:
                        if tasks[k]["state"] == "UNSUBMITTED" and not tasks[k].get("job_id"):
                            tasks[k]["slot_wait"] = reason
            if (data.get("refill_paused") is not True
                    or data.get("trial_block") not in ("clock_unavailable", "trial_inactive",
                        "task_limit", "approval_rejected", "validation_unavailable")):
                continue
            at = datetime.fromisoformat(data["observed_at"])
            if at.tzinfo is None:
                continue
        except (TypeError, ValueError, KeyError, OverflowError):
            continue
        pending = [tasks[k] for k in batch if (tasks[k]["state"] or "").upper()=="UNSUBMITTED"
                   and not tasks[k].get("job_id")]
        if len(pending) != data.get("unsubmitted_count"):
            continue
        for task in pending:
            task.update(submission_block=data["trial_block"], block_observed_at=at.astimezone(UTC).isoformat())
    return latest[1] if latest else None


def task_counts(states, tasks):
    return dict(
        total=len(tasks),
        scheduler_success=states.count("FINISHED"),
        scientifically_accepted=sum(
            task["stage_status"] == "passed" if "stage_status" in task else task["state"] == "parent_accepted"
            for task in tasks.values()
        ),
        active=sum(state in ACTIVE_STATES for state in states),
        needs_attention=sum(state in {"SUBMISSION_UNCERTAIN", "NEEDS_ATTENTION"} for state in states),
        unsubmitted=states.count("UNSUBMITTED"),
    )


def jobs(root, project, clock, *, submission_receipt=None):
    files = {}

    def read(path):
        data = read_bytes(root, path)
        files[path] = sha256(data).hexdigest()
        return data

    try:
        context_bytes = read(CONTEXT)
    except (Fault, Rejection) as exc:
        missing = exc.status == 404 if isinstance(exc, Fault) else exc.error["code"] == "RESOURCE_NOT_FOUND"
        if not missing:
            raise
        if submission_receipt is not None:
            return receipt_jobs(submission_receipt, clock)
        # Only projects predating the execution context use the historical default.
        ledger_path = LEGACY_LEDGER
    else:
        ledger_path = json.loads(context_bytes)["ledger_path"]

    observations = []
    manifests = {}
    current = effective_tasks(root, project, read, observations, manifests_out=manifests)
    summary = {}
    if current is None:
        summary = json.loads(read(STATUS))
        counts = {name: summary[f"{name}_count"] for name in COUNTS}
        if any(type(v) is not int or v < 0 for v in counts.values()):
            raise ValueError("Invalid execution counts")
    parts = checked_parts(ledger_path)
    ledger_dir = root.joinpath(*parts[:-1])
    ledger_name = parts[-1]

    # Check for sidecars beside the chosen ledger on both sides of the pinned read.
    def check_sidecars():
        with _directory(ledger_dir) as directory, os.scandir(directory) as entries:
            if any(e.name in (ledger_name + "-wal", ledger_name + "-journal") for e in entries):
                raise ValueError("Ledger has external transaction state")

    check_sidecars()
    ledger = read(ledger_path)
    check_sidecars()
    identities = {}
    tasks = ledger_tasks(ledger, project, identities)
    if current is not None:
        if not current <= tasks.keys():
            raise ValueError("Incomplete task evidence for approved submissions")
        tasks = {task_id: tasks[task_id] for task_id in current}
    states = [(task["state"] or "").upper() for task in tasks.values()]
    receipts = {}
    for path in sorted(receipt_paths(root)):
        task_id, job, digest, state = parent_receipt(json.loads(read(path)))
        if current is not None and task_id not in current:
            continue
        evidence = (job, digest, state)
        if receipts.setdefault(task_id, evidence) != evidence:
            raise ValueError("Conflicting parent receipts")
        task = tasks.setdefault(task_id, {"logical_task_id": task_id, **dict.fromkeys(TASK_FIELDS)})
        if task["job_id"] is None or task["job_id"] == job:
            if (task["state"] or "").upper() not in {"", "FINISHED"}:
                continue
            task.update(phase=task["phase"] or "cte", state=state, job_id=job)
            if task["phase"] == "cte" and not task.get("simulation_content"):
                task["simulation_content"] = "热膨胀"
    if current is not None:
        from .source_stages import stage_states

        try:
            stages = stage_states(root, project, read, manifests, identities)
        except (Fault, Rejection, ValueError, OSError, KeyError, TypeError, AttributeError):
            # Preserve scheduler evidence when a stage cannot be verified.
            stages = {tid: "conflict" for tid in current}
        for tid, state in stages.items():
            tasks[tid]["stage_status"] = state
        counts = task_counts(states, tasks)
        slot_summary = submission_blocks(observations, read, tasks)
    if any(
        val is not None and not isinstance(val, str)
        for task in tasks.values()
        for val in task.values()
    ):
        raise ValueError("Invalid task metadata")
    if len(tasks) < counts["total"]:
        raise ValueError("Incomplete task evidence")
    snapshot = {
        "source": f"{STATUS if current is None else 'approved submissions'} + {ledger_path} + {ACCEPTANCE}",
        "sha256": signature(files),
        "sources": files,
        "checked_at": datetime.fromtimestamp(clock(), UTC).isoformat(),
    }
    if current is not None and slot_summary:
        snapshot["slot_summary"] = slot_summary
    if isinstance(summary.get("observed_at"), str):
        observed = datetime.fromisoformat(summary["observed_at"])
        if observed.tzinfo is not None:
            snapshot["observed_at"] = observed.astimezone(UTC).isoformat()
    return {"snapshot": snapshot, "counts": counts, "tasks": [tasks[k] for k in sorted(tasks)]}
