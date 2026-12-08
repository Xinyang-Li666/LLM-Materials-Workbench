"""Cross-process project locks with bounded waiting."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from filelock import FileLock, Timeout


class ProjectLockTimeout(RuntimeError):
    """Raised when another process holds a project mutation lock too long."""


@contextmanager
def project_lock(project_dir: Path, *, timeout: float = 10.0) -> Iterator[None]:
    project_dir.mkdir(parents=True, exist_ok=True)
    lock_path = project_dir / ".project.lock"
    try:
        with FileLock(lock_path, timeout=timeout):
            yield
    except Timeout as exc:
        raise ProjectLockTimeout(
            f"timed out waiting for project lock: {project_dir.name}"
        ) from exc
