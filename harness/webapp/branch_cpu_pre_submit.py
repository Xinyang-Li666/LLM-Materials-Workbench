"""Read-only proof for interrupted first submissions. Never deserialize a machine here."""

import json
import sqlite3
from contextlib import closing
from hashlib import sha1
from uuid import UUID

from llm_materials.contracts.execution import SubmissionBinding
from llm_materials.execution.dispatcher import (
    execution_input_hash,
    execution_resources_hash,
    execution_task_hash,
)
from llm_materials.execution.ledger import ExecutionLedger, ExecutionStateEvent, SubmissionIntent
from llm_materials.execution.models import ExecutionAttempt, ExecutionTask, ResourceRequest

from harness.services.mcp import scoped_path

from .branch_cpu import _read


def _received(db, a, job):
    aid = a.attempt_id
    intent = db.execute(
        "SELECT idempotency_key,body FROM submission_intent WHERE attempt_id=?", (aid,)
    ).fetchone()
    events = db.execute(
        "SELECT sequence,body FROM execution_event WHERE attempt_id=? ORDER BY sequence", (aid,)
    ).fetchall()
    if (
        not job
        or a.scheduler_job_id != job
        or not intent
        or not events
        or a.normalized_state.value not in {"WAITING", "RUNNING", "COMPLETING", "FINISHED"}
    ):
        raise ValueError("BRANCH_RECONCILE_REQUIRED")
    stored = SubmissionIntent.model_validate_json(intent[1])
    if (
        stored.phase.value != "RECEIVED"
        or stored.scheduler_job_id != job
        or stored.attempt_id != aid
        or stored.idempotency_key != intent[0]
        or intent[0] != ExecutionLedger._submission_intent_key(a)
    ):
        raise ValueError("BRANCH_RECEIPT_MISMATCH")
    for i, (seq, body) in enumerate(events, 1):
        event = ExecutionStateEvent.model_validate_json(body)
        if event.attempt_id != aid or event.sequence != seq or seq != i:
            raise ValueError("BRANCH_EVENT_MISMATCH")
    if event.normalized_state != a.normalized_state or event.raw_state != a.raw_state:
        raise ValueError("BRANCH_EVENT_MISMATCH")


def verify(cpu, batch, base, grant, *, partial=False):
    status = _read(base / "status.json")
    if (
        status.get("grant") != grant
        or not (
            (status.get("state") == "stopped" and status.get("error") == "SSHException")
            or (partial and status.get("state") == "monitoring")
        )
        or _read(base / "grant.json") != {"grant": grant}
    ):
        raise ValueError("BRANCH_NOT_PRE_SUBMIT_INTERRUPTION")
    cpu.registry.require_claim(cpu.pid, cpu.profile)
    files = list(base.glob("package-*.json"))
    if len(files) != len(batch["items"]):
        raise ValueError("BRANCH_INCOMPLETE_PACKAGES")
    attempts = []
    received = {}
    cold = []
    with closing(sqlite3.connect(cpu.raw["ledger_path"].as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("BEGIN")
        for i, row in enumerate(batch["items"]):
            pack = _read(scoped_path(base / f"package-{i}.json", base))
            if (
                pack["inputs"] != row["inputs"]
                or pack["scope"] != cpu.scope
                or pack["preparation"] != cpu.prepare_request(**row["inputs"])["digest"]
                or (row["prepared"] is not None and row["prepared"] != pack)
                or len(pack["attempts"]) != 1
            ):
                raise ValueError("BRANCH_PACKAGE_CHANGED")
            ref = pack["attempts"][0]
            aid = str(UUID(ref["attempt_id"]))
            task = ExecutionTask.model_validate(row["inputs"]["tasks"][0])
            req = ResourceRequest.model_validate(row["inputs"]["resources"])
            records = db.execute(
                """SELECT t.body,a.body,a.scheduler_job_id,a.attempt_id,a.retry_index
                FROM execution_task t JOIN execution_attempt a ON t.task_id=a.task_id
                WHERE t.task_id=?""",
                (task.task_id,),
            ).fetchall()
            if (
                len(records) != 1
                or ref != {"attempt_id": aid, "task_id": task.task_id}
                or aid in attempts
            ):
                raise ValueError("BRANCH_ATTEMPT_MISMATCH")
            stored, raw, job, actual, retry = records[0]
            a = ExecutionAttempt.model_validate_json(raw)
            if (
                actual != aid
                or a.attempt_id != aid
                or a.task_id != task.task_id
                or a.cluster_id != cpu.profile.cluster_id
                or ExecutionTask.model_validate_json(stored) != task
                or retry
                or a.retry_index
                or db.execute(
                    "SELECT 1 FROM cancellation_intent WHERE attempt_id=?", (aid,)
                ).fetchone()
            ):
                raise ValueError("BRANCH_ATTEMPT_MISMATCH")
            if partial and job is not None:
                _received(db, a, job)
                if job in received.values():
                    raise ValueError("BRANCH_DUPLICATE_JOB")
                _snapshot(cpu, a, task, req, job)
                received[aid] = job
                attempts.append(aid)
                continue
            if (
                job is not None
                or a.scheduler_job_id is not None
                or a.normalized_state.value != "UNSUBMITTED"
                or a.raw_state != "unsubmitted"
                or db.execute(
                    """SELECT 1 FROM submission_intent WHERE attempt_id=?
                    UNION ALL SELECT 1 FROM cancellation_intent WHERE attempt_id=?
                    UNION ALL SELECT 1 FROM execution_event WHERE attempt_id=?
                    UNION ALL SELECT 1 FROM execution_lease WHERE attempt_id=?""",
                    (aid,) * 4,
                ).fetchone()
            ):
                raise ValueError("BRANCH_RECONCILE_REQUIRED")
            _snapshot(cpu, a, task, req)
            cold.append(aid)
            attempts.append(aid)
    if partial:
        if not received:
            raise ValueError("BRANCH_USE_BEFORE_SUBMIT")
        return dict(
            state="verified_partial_submission",
            grant=grant,
            count=len(attempts),
            attempts=attempts,
            received=received,
            unsubmitted=cold,
        )
    return dict(
        state="verified_before_submission", grant=grant, count=len(attempts), attempts=attempts
    )


def _snapshot(cpu, a, task, req, received=None):
    workspace = cpu.raw["workspace_root"]
    folder = scoped_path(workspace / "artifacts" / "execution" / a.attempt_id, workspace)
    if received is None and (folder / "submission.json.bak").exists():
        raise ValueError("BRANCH_CHECKPOINT_RECONCILE")
    bound = SubmissionBinding.model_validate(
        _read(scoped_path(folder / "submission-binding.json", folder))
    )
    snapshot = _read(scoped_path(folder / "submission.json", folder))
    jobs = snapshot["belonging_jobs"]
    if len(jobs) != 1 or set(jobs[0]) != {a.job_hash}:
        raise ValueError("BRANCH_JOB_MISMATCH")
    job = jobs[0][a.job_hash]
    saved_id = job.pop("job_id")
    saved_state = job.pop("job_state")
    if (
        (received is None and (saved_id not in ("", None) or saved_state is not None))
        or (received is not None and str(saved_id) != received)
        or job.pop("fail_count") != 0
    ):
        raise ValueError("BRANCH_CHECKPOINT_RECONCILE")
    expected = SubmissionBinding.create(
        task_hash=execution_task_hash(task),
        resources_hash=execution_resources_hash(req),
        input_hash=task.input_hash,
        approval_hash=task.approval_hash,
        preflight_hash=bound.preflight_hash,
        profile_hash=cpu.profile.config_hash,
    )

    # DPDispatcher uses ordered JSON and SHA-1 for these two local identifiers.
    def identity(value):
        return sha1(json.dumps(value).encode("utf8")).hexdigest()

    if (
        identity(job) != a.job_hash
        or identity(snapshot) != a.submission_hash
        or bound != expected
        or execution_input_hash(workspace / task.work_path, task.forward_files) != task.input_hash
    ):
        raise ValueError("BRANCH_PREPARED_BYTES_CHANGED")
