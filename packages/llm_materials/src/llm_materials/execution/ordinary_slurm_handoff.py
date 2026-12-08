"""In-memory, opt-in guard at the ordinary Slurm submission handoff."""

from collections.abc import Callable
from dataclasses import dataclass
from io import BytesIO, StringIO
from threading import Lock
from typing import Literal

from .ordinary_slurm_receipt import parse_ordinary_slurm_receipt
from .worker import SubmissionUncertainError


@dataclass(frozen=True, slots=True, repr=False)
class OrdinarySlurmCommandReceipt:
    """Unmodified response data supplied by the trusted forwarding callback."""

    exit_status: int | None
    stdout: bytes
    stderr: bytes
    capture_complete: bool


class OrdinarySlurmHandoff:
    """Allow at most one handoff for the bound command, without interpreting it.

    The trusted owner supplies a frozen ordinary submission command, a forwarder,
    and a callback that checks the current lease and frozen intent. This guard
    enforces neither authority nor ordinary-job provenance by itself. It is not
    a transport or scheduler context and provides no cross-instance guarantee.
    """

    def __init__(
        self,
        *,
        expected_command: str,
        forward: Callable[[str], OrdinarySlurmCommandReceipt],
        authorize: Callable[[], bool],
        expected_cluster: str | None = None,
    ) -> None:
        error: Exception | None = None
        if type(expected_command) is not str:
            error = TypeError("expected command must be a plain string")
        elif not expected_command.strip():
            error = ValueError("expected command must not be blank")
        elif expected_cluster is not None and type(expected_cluster) is not str:
            error = TypeError("expected cluster must be a plain string or None")
        elif not callable(forward) or not callable(authorize):
            error = TypeError("handoff requires forwarding and authorization callbacks")
        elif expected_cluster is not None:
            # Exercise the parser's cluster policy on a constant in-memory receipt;
            # reject a bad binding before allowing any real callback invocation.
            try:
                parse_ordinary_slurm_receipt(
                    exit_status=0,
                    stdout=b"1\n",
                    stderr=b"",
                    capture_complete=True,
                    expected_cluster=expected_cluster,
                )
            except SubmissionUncertainError:
                error = ValueError("expected cluster is invalid")
        if error is not None:
            del self, expected_command, expected_cluster, forward, authorize
            raise error from None

        self._expected_command = expected_command
        self._expected_cluster = expected_cluster
        self._authorize = authorize
        self._forward = forward
        self._lock = Lock()
        self._used = False
        self._verified_job_id: str | None = None

    @property
    def verified_job_id(self) -> str | None:
        """The canonical ID, observable only after the response was verified."""
        with self._lock:
            return self._verified_job_id

    def block_call(self, command: str) -> tuple[Literal[0], None, StringIO, BytesIO]:
        """Consume this instance, exposing streams only on a verified receipt."""
        with self._lock:
            unused = not self._used
            self._used = True
        if not unused or type(command) is not str or command != self._expected_command:
            del self, command
            raise SubmissionUncertainError("ordinary Slurm handoff rejected") from None

        # Don't hold the lock across external callbacks. Concurrent or reentrant
        # calls see a consumed guard even if a callback has not finished.
        try:
            authorized = self._authorize() is True
        except Exception:
            authorized = False
        if not authorized:
            del self, command
            raise SubmissionUncertainError(
                "ordinary Slurm handoff authorization not confirmed"
            ) from None

        receipt: OrdinarySlurmCommandReceipt | None
        try:
            receipt = self._forward(command)
        except Exception:
            receipt = None
        # Raise outside the callback's exception handler so its exception and
        # traceback (potentially containing raw transport data) are not attached.
        del command
        if type(receipt) is not OrdinarySlurmCommandReceipt:
            del self, receipt
            raise SubmissionUncertainError(
                "ordinary Slurm submission receipt is uncertain"
            ) from None
        try:
            job_id = parse_ordinary_slurm_receipt(
                exit_status=receipt.exit_status,
                stdout=receipt.stdout,
                stderr=receipt.stderr,
                capture_complete=receipt.capture_complete,
                expected_cluster=self._expected_cluster,
            )
        except SubmissionUncertainError:
            del self, receipt
            raise

        with self._lock:
            self._verified_job_id = job_id
        return 0, None, StringIO(receipt.stdout.decode("ascii")), BytesIO(receipt.stderr)
