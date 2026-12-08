"""Opt-in, in-memory ordinary Slurm rendering and recovery in the historical SSH shape.

The caller must initialize DPDispatcher 1.0.3 separately: its first import writes
local log/record files. This module neither imports it at runtime nor loads a
context from options or checkpoints. Tasks/resources are already-approved,
credential-free script inputs; this is not a script sandbox or a live backend.
"""

import json
import os
import re
import sys
from copy import copy
from pathlib import PurePath, PurePosixPath
from types import ModuleType
from typing import Any

from .dispatcher import validate_slurm_array_policy

DPDISPATCHER_VERSION = "1.0.3"
_DIGEST = re.compile(r"[0-9a-f]{40}")
_REMOTE_ROOT = re.compile(r"(?:/[A-Za-z0-9_.-]+)+")
_HOST = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9.-]*[A-Za-z0-9])?")
_USER = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*")
_MACHINE_FIELDS = {
    "batch_type",
    "context_type",
    "local_root",
    "remote_root",
    "remote_profile",
    "retry_count",
}
# DPDispatcher 1.0.3 appends absent fields in this order without reordering supplied
# fields. These null placeholders are part of the stock hash; password has no default.
_PROFILE_DEFAULTS = {
    "port": 22,
    "key_filename": None,
    "passphrase": None,
    "timeout": 10,
    "totp_secret": None,
    "tar_compress": True,
    "look_for_keys": True,
    "execute_command": None,
    "proxy_command": None,
}
_PROFILE_REQUIRED = {"hostname", "username"}
_PROFILE_FIELDS = _PROFILE_REQUIRED | _PROFILE_DEFAULTS.keys()


def _backend() -> tuple[ModuleType, ModuleType]:
    dispatcher = sys.modules.get("dpdispatcher")
    slurm = sys.modules.get("dpdispatcher.machines.slurm")
    if (
        dispatcher is None
        or slurm is None
        or dispatcher.__dict__.get("__version__") != DPDISPATCHER_VERSION
    ):
        raise RuntimeError("offline SSH requires an already-loaded DPDispatcher 1.0.3")
    return dispatcher, slurm


def _local_path(value: object) -> str:
    if (
        type(value) is not str
        or not value
        or value.replace("\\", "/").startswith("//")
        or "://" in value
        or any(ord(char) < 32 for char in value)
    ):
        raise ValueError("offline SSH requires an ordinary local path")
    return value


def _json_bytes(value: object) -> bytes:
    return json.dumps(value, allow_nan=False).encode("utf-8")


def _serialize_options(options: dict[str, Any]) -> dict[str, Any]:
    if (
        type(options) is not dict
        or any(type(key) is not str for key in options)
        or not _MACHINE_FIELDS <= options.keys() <= _MACHINE_FIELDS | {"clean_asynchronously"}
    ):
        raise ValueError("unsupported offline SSH machine fields")
    if (
        type(options["batch_type"]) is not str
        or options["batch_type"] != "Slurm"
        or type(options["context_type"]) is not str
        or options["context_type"] != "SSHContext"
        or type(options["retry_count"]) is not int
        or options["retry_count"] != 0
        or options.get("clean_asynchronously", False) is not False
    ):
        raise ValueError("offline SSH requires exact ordinary Slurm/SSHContext with zero retries")
    local_root = _local_path(options["local_root"])
    remote_root = options["remote_root"]
    if (
        type(remote_root) is not str
        or not _REMOTE_ROOT.fullmatch(remote_root)
        or any(part in {".", ".."} for part in remote_root.split("/"))
    ):
        raise ValueError("offline SSH requires a canonical absolute POSIX remote root")
    profile = options["remote_profile"]
    if (
        type(profile) is not dict
        or any(type(key) is not str for key in profile)
        or not _PROFILE_REQUIRED <= profile.keys() <= _PROFILE_FIELDS
    ):
        raise ValueError("unsupported offline SSH profile fields")
    for key, pattern in (("hostname", _HOST), ("username", _USER)):
        if type(profile[key]) is not str or not pattern.fullmatch(profile[key]):
            raise ValueError("offline SSH requires an ordinary hostname and username")
    for key, default in _PROFILE_DEFAULTS.items():
        value = profile.get(key, default)
        if type(value) is not type(default):
            raise ValueError("unsupported offline SSH profile value")
    if not (1 <= profile.get("port", 22) <= 65535 and profile.get("timeout", 10) > 0):
        raise ValueError("invalid offline SSH port or timeout")
    return {
        "batch_type": "Slurm",
        "context_type": "SSHContext",
        "local_root": local_root,
        "remote_root": remote_root,
        "remote_profile": {
            **profile,
            **{k: v for k, v in _PROFILE_DEFAULTS.items() if k not in profile},
        },
        "retry_count": 0,
        "clean_asynchronously": False,
    }


class _OfflineContext:
    """Path binding only: no transport, command, filesystem, or scheduler API."""

    def __init__(self, local_root: str, remote_root: str):
        self.temp_local_root = os.path.abspath(local_root)  # Lexical, unlike Path.resolve().
        self.init_remote_root = remote_root
        self.remote_root: str | None = None
        self.submission: Any = None

    def bind_submission(self, submission: Any) -> None:
        self.local_root = (
            PurePath(self.temp_local_root) / _local_path(submission.work_base)
        ).as_posix()
        self.remote_root = (
            PurePosixPath(self.init_remote_root) / submission.submission_hash
        ).as_posix()
        self.submission = submission


class OfflineSSHMachine:
    """Small DPDispatcher-compatible surface, with no live machine methods."""

    def __init__(self, options: dict[str, Any]):
        config = _serialize_options(options)
        _, slurm = _backend()
        self._identity = _json_bytes(config)
        self._context = _OfflineContext(config["local_root"], config["remote_root"])
        self._renderer = slurm.Slurm(context=self._context, retry_count=0)

    @property
    def context(self) -> _OfflineContext:
        return self._context

    def serialize(self, if_empty_remote_profile: bool = False) -> dict[str, Any]:
        config: dict[str, Any] = json.loads(self._identity)
        if if_empty_remote_profile:
            config["remote_profile"] = dict(_PROFILE_DEFAULTS)
        return config

    def _check_job_binding(self, job: Any) -> None:
        submission = self.context.submission
        if (
            submission is None
            or submission.machine is not self
            or job.machine is not self
            or not any(candidate is job for candidate in submission.belonging_jobs)
            or submission.submission_hash != submission.get_hash()
            or job.job_hash != job.get_hash()
        ):
            raise ValueError("offline SSH submission/job identity mismatch")
        expected_remote = f"{self.serialize()['remote_root']}/{submission.submission_hash}"
        if (
            self._renderer.context is not self.context
            or self.context.remote_root != expected_remote
            or job.script_file_name != f"{job.job_hash}.sub"
        ):
            raise ValueError("offline SSH digest-derived path mismatch")

    def gen_script(self, job: Any) -> str:
        self._check_job_binding(job)
        if job.resources.strategy.get("customized_script_header_template_file") is not None:
            raise ValueError("offline SSH does not read custom Slurm header files")
        if "SBATCH_ARRAY_INX" in job.resources.envs:
            raise ValueError("offline SSH does not support Slurm arrays")
        script: str = self._renderer.gen_script(job)
        validate_slurm_array_policy(script)
        return script

    def gen_script_command(self, job: Any) -> str:
        self._check_job_binding(job)
        # 1.0.3 mutates per-render counters. Start from the stock initial counters
        # on a copy, so repeated rendering gets the same bytes as the first render.
        render_job = copy(job)
        render_job.resources = copy(job.resources)
        render_job.resources.task_in_para = render_job.resources.gpu_in_use = 0
        script: str = self._renderer.gen_script_command(render_job)
        return script


def restore_offline_ssh_submission(
    snapshot: dict[str, Any],
    options: dict[str, Any],
    *,
    expected_submission_hash: str,
    expected_job_hash: str,
) -> Any:
    """Restore a stock one-job JSON checkpoint against independently trusted static digests.

    Runtime metadata such as the reported scheduler job ID is carried through, not
    authenticated by the stock hashes. No scheduler or remote lookup is performed.
    """
    if any(
        type(value) is not str or not _DIGEST.fullmatch(value)
        for value in (expected_submission_hash, expected_job_hash)
    ):
        raise ValueError("offline SSH recovery requires trusted submission and job digests")
    machine = OfflineSSHMachine(options)
    dispatcher, _ = _backend()
    if type(snapshot) is not dict or "machine" not in snapshot:
        raise ValueError("invalid offline SSH checkpoint")
    _serialize_options(snapshot["machine"])  # Reject unsafe fields before serializing the payload.
    if _json_bytes(snapshot["machine"]) != machine._identity:
        raise ValueError("offline SSH checkpoint machine does not match validated options")
    jobs = snapshot.get("belonging_jobs")
    if (
        type(jobs) is not list
        or len(jobs) != 1
        or type(jobs[0]) is not dict
        or list(jobs[0]) != [expected_job_hash]
    ):
        raise ValueError("offline SSH checkpoint job digest mismatch")
    _local_path(snapshot.get("work_base"))
    try:
        payload = _json_bytes(snapshot)
        restored = dispatcher.Submission.deserialize(json.loads(payload), machine=machine)
    except (AssertionError, AttributeError, KeyError, TypeError, ValueError, RuntimeError):
        raise ValueError("invalid offline SSH checkpoint payload") from None
    # Stock 1.0.3 computes the first hash before assigning the supplied machine.
    restored.bind_machine(machine)
    job = restored.belonging_jobs[0]
    if restored.submission_hash != expected_submission_hash or job.job_hash != expected_job_hash:
        raise ValueError("offline SSH checkpoint submission/job digest mismatch")
    if _json_bytes(restored.serialize()) != payload:
        raise ValueError("offline SSH checkpoint did not round-trip as stock serialization")
    machine.gen_script(job)  # Recheck binding, digest-derived paths, and ordinary Slurm policy.
    restored.belonging_tasks = list(job.job_task_list)
    return restored
