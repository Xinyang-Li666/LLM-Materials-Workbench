"""Windows design-worker backend within the durable ExecutionWorker protocol."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from .windows_process import process_identity
from .worker import BackendObservation, BackendStatusUnavailableError, SubmissionUncertainError


class WindowsLocalExecutionBackend:
    def __init__(self, adapter):
        self.adapter = adapter

    def _paths(self, attempt):
        self.adapter.validate_prepared(attempt.attempt_id)
        task = self.adapter.prepared(attempt.attempt_id).task
        # DPDispatcher Task uses task_work_path; authoritative input is durable task.
        work = (self.adapter.workspace_root / task.task_work_path).resolve()
        if not work.is_relative_to(self.adapter.workspace_root.resolve()):
            raise ValueError("local execution escape")
        launch = work / "inputs/local-launch.json"
        state = work / "local-execution-receipt.json"
        return work, launch, state

    def submit(self, attempt):
        work, launch, state = self._paths(attempt)
        if os.name != "nt":
            raise ValueError("Windows local backend requires Windows")
        raw = json.loads(launch.read_text(encoding="utf8"))
        if raw.get("kind") != "material-design-worker/1.0":
            raise ValueError("frozen design launch required")
        if state.exists():
            return self.reconcile(attempt)
        identity = dict(
            attempt_id=attempt.attempt_id,
            input_hash=raw["input_hash"],
            launch_sha256=hashlib.sha256(launch.read_bytes()).hexdigest(),
        )
        # Exclusive durable marker BEFORE spawn. A crash leaves unknown, never replay.
        with state.open("x", encoding="utf8") as f:
            json.dump({**identity, "state": "launching"}, f)
        clean = {
            k: v
            for k, v in os.environ.items()
            if k.upper() in {"PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "COMSPEC", "PATHEXT"}
        }
        args = [
            sys.executable,
            "-X",
            "utf8",
            "-B",
            str(Path(__file__).with_name("windows_supervisor.py")),
            str(launch),
            str(state),
        ]
        try:
            with (work / "supervisor.log").open("wb") as log:
                subprocess.Popen(
                    args,
                    cwd=work,
                    env=clean,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    creationflags=subprocess.CREATE_NO_WINDOW,
                )
        except OSError as exc:
            raise SubmissionUncertainError("local supervisor launch unknown") from exc
        return BackendObservation(attempt.attempt_id, "running")

    def reconcile_intent(self, attempt, _intent):
        _, _, state = self._paths(attempt)
        return self.reconcile(attempt) if state.exists() else None

    def reconcile(self, attempt):
        _, launch, state = self._paths(attempt)
        for phase in ("finished", "running"):
            candidate = state.with_suffix("." + phase + ".json")
            if candidate.exists():
                state = candidate
                break
        try:
            raw = json.loads(state.read_text(encoding="utf8"))
        except (OSError, ValueError) as exc:
            raise BackendStatusUnavailableError("local receipt missing") from exc
        if (
            raw.get("attempt_id") != attempt.attempt_id
            or raw.get("launch_sha256") != hashlib.sha256(launch.read_bytes()).hexdigest()
        ):
            raise BackendStatusUnavailableError("local receipt identity differs")
        if raw["state"] == "finished":
            return BackendObservation(
                attempt.attempt_id, "finished" if raw["exit_code"] == 0 else "terminated"
            )
        if raw["state"] != "running":
            raise BackendStatusUnavailableError("local launch state unknown")
        current = process_identity(raw["supervisor_pid"])
        if current is None or current[0] != raw["supervisor_created"] or current[1] != 259:
            raise BackendStatusUnavailableError("local supervisor identity lost")
        return BackendObservation(attempt.attempt_id, "running")
