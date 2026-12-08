"""Validate a completed ordinary Slurm submission response without transport or I/O."""

import re

from .worker import SubmissionUncertainError

# Conservative limits, independent of the site's configured job ID range.
_MAX_JOB_ID = 67_043_328
_MAX_CLUSTER_BYTES = 64
_MAX_RECEIPT_BYTES = 8 + 1 + _MAX_CLUSTER_BYTES + 1  # id, semicolon, cluster, LF
_CLUSTER_TOKEN = rb"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}"
_CLUSTER = re.compile(_CLUSTER_TOKEN)
_RECEIPT = re.compile(rb"([1-9][0-9]{0,7})(?:;(" + _CLUSTER_TOKEN + rb"))?\n")


def parse_ordinary_slurm_receipt(
    *,
    exit_status: int | None,
    stdout: bytes,
    stderr: bytes,
    capture_complete: bool,
    expected_cluster: str | None = None,
) -> str:
    """Return only the canonical decimal ID from a complete parsable response.

    Require exit status zero, empty stderr, and one raw ASCII line ending in LF.
    A cluster suffix is optional; when present it must exactly match the trusted
    expected cluster. The caller must confirm both streams were captured fully,
    without trimming, conversion, truncation, or read failure. This validates
    format, not provenance or job type: a numeric array parent can look the same,
    so the caller must already have independently established ordinary mode.

    Anything else raises a redacted SubmissionUncertainError: keep the original
    intent and reconcile, never infer that the operation is safe to repeat.
    """
    job_id = None
    if (
        capture_complete is True
        and type(exit_status) is int
        and exit_status == 0
        and type(stdout) is bytes
        and len(stdout) <= _MAX_RECEIPT_BYTES
        and type(stderr) is bytes
        and not stderr
    ):
        job_id = _validated_job_id(stdout, expected_cluster)
    if job_id is None:
        # Do not retain the response in this function's exception frame either.
        del exit_status, stdout, stderr, capture_complete, expected_cluster
        raise SubmissionUncertainError("ordinary Slurm submission receipt is uncertain") from None
    return job_id


def _validated_job_id(stdout: bytes, expected_cluster: str | None) -> str | None:
    cluster = None
    if expected_cluster is not None:
        if (
            type(expected_cluster) is not str
            or len(expected_cluster) > _MAX_CLUSTER_BYTES
            or not expected_cluster.isascii()
        ):
            return None
        cluster = expected_cluster.encode("ascii")
        if _CLUSTER.fullmatch(cluster) is None:
            return None

    match = _RECEIPT.fullmatch(stdout)
    if match is None:
        return None
    raw_job_id, raw_cluster = match.groups()
    if raw_cluster is not None and raw_cluster != cluster:
        return None
    if int(raw_job_id) > _MAX_JOB_ID:
        return None
    return raw_job_id.decode("ascii")
