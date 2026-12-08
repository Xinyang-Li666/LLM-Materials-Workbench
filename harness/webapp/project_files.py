"""Handle-pinned, read-only paths shared by the document and asset readers."""

import errno
import os
import re
import stat
from contextlib import ExitStack, contextmanager
from hashlib import sha256
from io import BytesIO
from pathlib import Path, PureWindowsPath

from harness.services.mcp import Rejection
from harness.services.workbench_files import _open_windows, _relative

from .contracts import Fault

EXCLUDED = {
    ".analysis-venv",
    "node_modules",
    ".git",
    "__pycache__",
    "site-packages",
    ".llm-materials",
}
SIZE_LIMIT = 2 * 1024**2
ESCAPE = re.compile(r"%[0-9a-fA-F]{2}")


def _reparse(info):
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


@contextmanager
def _directory(path):
    """Pin every ancestor during enumeration. scandir accepts a dir fd on POSIX."""
    with ExitStack() as handles:
        if os.name == "nt":
            import _winapi

            import win32file

            current = Path(path.anchor)
            for part in path.parts[1:]:
                current /= part
                # FILE_READ_ATTRIBUTES, share-read, BACKUP_SEMANTICS | OPEN_REPARSE_POINT.
                handle = _winapi.CreateFile(
                    "\\\\?\\" + str(current), 0x80, 1, 0, _winapi.OPEN_EXISTING, 0x02200000, 0
                )
                handles.callback(_winapi.CloseHandle, handle)
                attrs = win32file.GetFileInformationByHandle(handle)[0]
                if attrs & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                    raise Fault(403, "reparse_point")
                if not attrs & stat.FILE_ATTRIBUTE_DIRECTORY:
                    raise NotADirectoryError()
            yield path
        else:
            flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
            fd = os.open(path.anchor, flags)
            handles.callback(os.close, fd)
            for part in path.parts[1:]:
                try:
                    fd = os.open(part, flags, dir_fd=fd)
                except OSError as exc:
                    if exc.errno in (errno.ELOOP, errno.ENOTDIR) and _reparse(
                        os.stat(part, dir_fd=fd, follow_symlinks=False)
                    ):
                        raise Fault(403, "reparse_point") from None
                    raise
                handles.callback(os.close, fd)
            yield fd


def project_files(root):
    pending = [root]
    while pending:
        directory = pending.pop()
        try:
            with _directory(directory) as pinned, os.scandir(pinned) as entries:
                for entry in entries:
                    try:
                        info = entry.stat(follow_symlinks=False)
                        path = (directory / entry.name).relative_to(root).as_posix()
                        checked_parts(path)
                    except (FileNotFoundError, PermissionError, Fault):
                        continue
                    if _reparse(info):
                        continue
                    name = entry.name.casefold()
                    if stat.S_ISDIR(info.st_mode):
                        if name not in EXCLUDED:
                            pending.append(directory / entry.name)
                    elif stat.S_ISREG(info.st_mode) and (os.name == "nt" or info.st_nlink == 1):
                        yield path, info
        except (FileNotFoundError, NotADirectoryError, PermissionError, Fault):
            # A child can disappear or become a link between enumeration and open.
            if directory == root:
                raise


def _bounded_read(stream):
    info = os.fstat(stream.fileno())
    if not stat.S_ISREG(info.st_mode):
        raise Fault(404)
    if info.st_nlink != 1:
        raise Fault(403)
    if info.st_size > SIZE_LIMIT:
        raise Fault(413, "too_large")
    body = stream.read(SIZE_LIMIT + 1)
    if len(body) > SIZE_LIMIT:
        raise Fault(413, "too_large")
    return body


@contextmanager
def _open_leaf(target):
    if os.name == "nt":
        # W1 pins ancestors and the leaf, verifies the final handle name and denies aliases.
        try:
            with _open_windows(target, final=True) as (stream, _):
                yield stream
                return
        except Rejection as exc:
            if exc.error["code"] == "ACCESS_DENIED":
                raise Fault(403, "reparse_point") from None
            raise
    with _directory(target.parent) as directory:
        try:
            fd = os.open(target.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise Fault(403, "reparse_point") from None
            raise
        with os.fdopen(fd, "rb") as stream:
            yield stream


def _read_bytes(target):
    with _open_leaf(target) as stream:
        return _bounded_read(stream)


def checked_parts(relpath):
    try:
        parts = _relative(relpath)
    except Rejection:
        raise Fault(400, "invalid_path") from None
    if ESCAPE.search(relpath):
        raise Fault(400, "invalid_path")
    if any(part.casefold() in EXCLUDED for part in parts):
        raise Fault(403)
    return parts


def read_bytes(root, relpath, *, error_code="file_read_failed"):
    target = root.joinpath(*checked_parts(relpath))
    try:
        return _read_bytes(target)
    except (FileNotFoundError, NotADirectoryError, IsADirectoryError):
        raise Fault(404) from None
    except PermissionError:
        raise Fault(403) from None
    except OSError:
        raise Fault(500, error_code) from None


def registered_catalog(pin, workspace, key):
    """Catalog registrations inherit the project and ownership version from the pin."""
    catalog = pin.as_dict().get(key)
    if not isinstance(catalog, dict) or catalog.get("workspace_id") != workspace:
        return {}
    return catalog


def registered_root(catalog, source):
    root = Path(catalog["root"])
    if (
        not root.is_absolute()
        or PureWindowsPath(root).drive.startswith("\\\\")
        or ".." in root.parts
    ):
        raise ValueError("Invalid local source root")
    if not re.fullmatch(r"[0-9a-f]{64}", source["sha256"]) or not source["version"]:
        raise ValueError("Invalid source version")
    return root


def registered_pdf(catalog, source, *, return_bytes=False):
    root = registered_root(catalog, source)
    target = root.joinpath(*checked_parts(source["path"]))
    with _open_leaf(target) as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise Fault(403)
        if info.st_size > 128 * 1024**2:
            raise Fault(413)
        digest = sha256()
        body = BytesIO() if return_bytes else None
        size = 0
        while chunk := stream.read(256 * 1024):
            digest.update(chunk)
            if body is not None:
                body.write(chunk)
            size += len(chunk)
            if size > info.st_size:
                raise Fault(409)
        if size != info.st_size or digest.hexdigest() != source["sha256"]:
            raise Fault(409)
        if body is not None:
            return body.getvalue()


def registered_bytes(catalog, source):
    root = registered_root(catalog, source)
    body = read_bytes(root, source["path"])
    if sha256(body).hexdigest() != source["sha256"]:
        raise Fault(409)
    return body
