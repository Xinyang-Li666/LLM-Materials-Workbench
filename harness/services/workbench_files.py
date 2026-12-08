"""In-process, read-only Host backend for registered workbench files.

The Host owns bindings and calls the public methods with a server-side ReadBinding.
Publication happens before these methods return or settle a Future. A transport
that delegates to a subprocess must provide its own protection at publication.
"""

from __future__ import annotations

import ctypes
import json
import os
import re
from collections import OrderedDict, deque
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, nullcontext
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path, PureWindowsPath
from secrets import token_hex
from threading import RLock
from time import monotonic
from uuid import uuid4

from llm_materials.execution.collection import ExecutionArtifactManifest, LocalSyncReceipt
from llm_materials.storage.layout import PROJECT_ID, StorageLayout

from .mcp import Rejection, receipt
from .mcp.deployment_bindings import create_project_server
from .mcp.workbench_read import (
    FILE_LIMIT,
    SOURCES,
    ArtifactSnapshot,
    _breaks,
    describe_snapshot,
    slice_page,
)

PROJECT_READ = "materials.project.read"
MANIFEST_READ = "materials.workbench.files.list"
COUNTERS = ("project_write_count", "external_write_count", "external_submit_count")
GROUPS = ("inputs", "collected")
MAX_SAFE = 2**53 - 1
H = re.compile(r"[0-9a-f]{64}")
REF = re.compile(r"[a-zA-Z0-9_.:@+-]{1,256}")
MEDIA = re.compile(r"[a-zA-Z0-9.+-]{1,64}/[a-zA-Z0-9.+-]{1,64}")
UNSAFE_COMPONENT = re.compile(r'[<>:"\\|?*\x00-\x1f\x7f]')
DOS_DEVICE = re.compile(r"CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|(?:COM|LPT)[0-9¹²³]", re.I)
DENIED = "ACCESS_DENIED"
CHANGED = "CONTENT_CHANGED"


def _json_bytes(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def _hash(value):
    return sha256(_json_bytes(value)).hexdigest()


def _fail(code=DENIED):
    raise Rejection(code, "workbench:files")


def _error(code):
    return {"status": "rejected", "code": code}


def _integer(value, minimum=1, maximum=MAX_SAFE):
    return type(value) is int and minimum <= value <= maximum


def _matches(pattern, value):
    return isinstance(value, str) and pattern.fullmatch(value) is not None


def _relative(name):
    if not isinstance(name, str) or not 0 < len(name) <= 4096:
        _fail()
    parts = name.split("/")
    if any(
        not part
        or part.endswith((" ", "."))
        or len(part) > 255
        or UNSAFE_COMPONENT.search(part)
        or DOS_DEVICE.fullmatch(part.split(".")[0].rstrip())
        or any(0xD800 <= ord(char) <= 0xDFFF for char in part)
        for part in parts
    ):
        _fail()
    return parts


def _receipt(raw, request_id, capability, result):
    if (
        not isinstance(raw, dict)
        or raw.get("status") != "succeeded"
        or type(raw.get("schema_version")) is not int
        or raw["schema_version"] != 1
        or raw.get("request_id") != request_id
        or raw.get("capability_id") != capability
        or any(type(raw.get(key)) is not int or raw[key] != 0 for key in COUNTERS)
        or not isinstance(raw.get("result"), dict)
    ):
        _fail()
    actual = raw["result"]
    if any(
        type(actual.get(key)) is not type(value) or actual[key] != value
        for key, value in result.items()
    ):
        _fail()
    return {key: raw[key] for key in ("request_id", "capability_id", "status", *COUNTERS)}


class RegisteredArtifacts:
    """Use a trusted formal registration and the existing project read capability.

    Replacing the registration creates a new binding. The Host retires the
    binding on revocation, and can supply a guard to pin an external registry
    across a publication. The MCP artifact resolver only resolves logical
    registration, leaving all filesystem opens to the verified file reader.
    """

    def __init__(self, config, read_entry):
        self.project_id = config["project_id"]
        self.ownership_version = config["ownership_version"]
        if (
            not _matches(PROJECT_ID, self.project_id)
            or self.project_id.endswith(".")
            or not _integer(self.ownership_version)
        ):
            _fail()
        layout = StorageLayout(Path(config["state_root"]))
        self.root = layout.project_dir(self.project_id)
        entries = config.get("artifacts")
        self._entries = deepcopy(entries) if isinstance(entries, dict) else {}
        self._protected = set()
        self._lock = RLock()

        def observed_entry(key):
            value = read_entry(key)
            if isinstance(value, str) and value:
                with self._lock:
                    self._protected.update((key.encode(), value.encode()))
            return value

        self._server = create_project_server(
            state_root=layout.root,
            project_id=self.project_id,
            binding_version=self.ownership_version,
            read_resource=self._resolve,
            read_entry=observed_entry,
        )

    def protected_literals(self):
        with self._lock:
            return tuple(self._protected)

    def registered_version(self, kind):
        entry = self._entries.get(kind)
        if (
            isinstance(entry, dict)
            and entry.get("path") == SOURCES[kind][0]
            and _integer(entry.get("version"))
        ):
            return entry["version"]
        return None

    def _resolve(self, binding, view, scope, version):
        if view != "artifact" or set(scope) != {"artifact_ref"}:
            return None
        if (
            binding.get("project_id") != self.project_id
            or Path(binding["authoritative_project_root"]) != self.root
        ):
            _fail()
        for kind in SOURCES:
            ref = f"mcp:workbench/{kind}"
            expected = self.registered_version(kind)
            if expected is not None and scope["artifact_ref"] == ref and version == expected:
                return ref, version
        return None

    def authorize(self, kind):
        if kind == "identity":
            version = self.ownership_version
            ref = f"workflow:project/{self.project_id}/v{version}"
            data = {"view": "identity", "query_scope": {}}
        else:
            version = self.registered_version(kind)
            if version is None:
                _fail()
            ref = f"mcp:workbench/{kind}"
            data = {"view": "artifact", "version": version, "query_scope": {"artifact_ref": ref}}
        request_id = str(uuid4())
        raw = self._server.call(
            PROJECT_READ,
            {
                "schema_version": 1,
                "request_id": request_id,
                "capability_id": PROJECT_READ,
                "deadline_at": (datetime.now(UTC) + timedelta(seconds=45)).isoformat(),
                "identity": {
                    "schema_version": 1,
                    "workspace_id": "llm-materials",
                    "project_id": self.project_id,
                    "expected_binding_version": self.ownership_version,
                },
                "input": data,
            },
        )
        return _receipt(raw, request_id, PROJECT_READ, {"resource_ref": ref, "version": version})


@dataclass(frozen=True)
class ManifestRow:
    """One authorized metadata row, projected by a trusted manifest provider.

    Input providers supply the frozen task's forward_files. Collected preview
    also requires the original attempt manifest and the matching sync receipt.
    local_path is a private path relative to the authoritative project root.
    """

    row_id: str
    display_name: str
    task_ref: str
    attempt_ref: str
    version: int
    category: str
    media_type: str
    size_bytes: int
    manifest_id: str
    content_allowed: bool = False
    local_path: str | None = None
    sha256: str | None = None
    sync_receipt: LocalSyncReceipt | None = None
    execution_manifest: ExecutionArtifactManifest | None = None
    forward_files: tuple[str, ...] = ()


@dataclass(frozen=True)
class ManifestRegistration:
    project_id: str
    ownership_version: int
    group: str
    manifest_ref: str
    revision: int
    rows: tuple[ManifestRow, ...]
    read_receipt: dict


def _manifest_scope(binding, group, ref, revision):
    return {
        "project_id": binding.project_id,
        "ownership_version": binding.ownership_version,
        "group": group,
        "resource_ref": ref,
        "version": revision,
    }


def manifest_receipt(request_id, binding, group, manifest_ref, revision):
    """Build the zero-side-effect receipt after the trusted provider authorizes its rows."""
    return receipt(
        {"request_id": request_id, "capability_id": MANIFEST_READ},
        result=_manifest_scope(binding, group, manifest_ref, revision),
    )


def _eligible_path(binding, group, row):
    if row.local_path is None or row.content_allowed is not True or row.sha256 is None:
        return None
    if row.size_bytes > FILE_LIMIT or not (
        row.media_type.startswith("text/")
        or row.media_type in ("application/json", "application/xml")
    ):
        return None
    target = binding.reader.root.joinpath(*_relative(row.local_path))
    if group == "inputs":
        return target if row.display_name in row.forward_files else None
    sync, manifest = row.sync_receipt, row.execution_manifest
    if (
        not isinstance(sync, LocalSyncReceipt)
        or not isinstance(manifest, ExecutionArtifactManifest)
        or sync.manifest_id != row.manifest_id
        or manifest.manifest_id != row.manifest_id
        or row.attempt_ref != f"attempt:{manifest.attempt_id}"
        or row.display_name not in sync.synced_files
        or row.display_name in sync.server_only_files
        or not any(
            (item.relative_path, item.category, item.sha256, item.size_bytes)
            == (row.display_name, row.category, row.sha256, row.size_bytes)
            for item in manifest.artifacts
        )
    ):
        return None
    sync_root = Path(sync.local_root)
    return (
        target
        if (
            sync_root.is_absolute()
            and sync_root.is_relative_to(binding.reader.root)
            and sync_root.joinpath(*_relative(row.display_name)) == target
        )
        else None
    )


@contextmanager
def _open_windows(path, *, final):
    """Pin each component without following reparse points, then pin the leaf.

    Directory handles deny delete sharing. Final leaf handles share reads only,
    so Windows rejects an outstanding or new conflicting write/delete open.
    """
    if os.name != "nt" or not re.fullmatch(r"[A-Za-z]:\\", path.anchor):
        _fail("PREVIEW_UNAVAILABLE")
    import msvcrt
    from ctypes import wintypes as w

    class FileInfo(ctypes.Structure):
        _fields_ = [
            ("attributes", w.DWORD),
            ("created", w.FILETIME),
            ("accessed", w.FILETIME),
            ("modified", w.FILETIME),
            ("volume", w.DWORD),
            ("size_high", w.DWORD),
            ("size_low", w.DWORD),
            ("links", w.DWORD),
            ("id_high", w.DWORD),
            ("id_low", w.DWORD),
        ]

    class FileId(ctypes.Structure):
        _fields_ = [("volume", ctypes.c_ulonglong), ("identifier", ctypes.c_ubyte * 16)]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    identifier = kernel.GetFileInformationByHandleEx
    identifier.argtypes = (w.HANDLE, ctypes.c_int, w.LPVOID, w.DWORD)
    identifier.restype = w.BOOL
    create = kernel.CreateFileW
    create.argtypes = (w.LPCWSTR, w.DWORD, w.DWORD, w.LPVOID, w.DWORD, w.DWORD, w.HANDLE)
    create.restype = w.HANDLE
    info = kernel.GetFileInformationByHandle
    info.argtypes = (w.HANDLE, ctypes.POINTER(FileInfo))
    info.restype = w.BOOL
    final_name = kernel.GetFinalPathNameByHandleW
    final_name.argtypes = (w.HANDLE, w.LPWSTR, w.DWORD, w.DWORD)
    final_name.restype = w.DWORD
    close = kernel.CloseHandle
    close.argtypes = (w.HANDLE,)
    close.restype = w.BOOL

    read, write, delete = 1, 2, 4
    attributes, generic_read = 0x80, 0x80000000
    directory, reparse, device = 0x10, 0x400, 0x40
    backup_semantics, open_reparse_point = 0x02000000, 0x00200000
    extended_prefix = "\\\\?\\"
    with ExitStack() as handles:
        prefix = Path(path.anchor)
        for index, component in enumerate(path.parts[1:], 1):
            _relative(component)
            prefix /= component
            is_dir = index < len(path.parts) - 1
            share = read if is_dir or final else read | write | delete
            handle = create(
                extended_prefix + str(prefix),
                attributes if is_dir else generic_read,
                share,
                None,
                3,
                backup_semantics | open_reparse_point,
                None,
            )
            if handle == ctypes.c_void_p(-1).value:
                code = ctypes.get_last_error()
                if code in (2, 3):
                    _fail("RESOURCE_NOT_FOUND")
                _fail("PREVIEW_UNAVAILABLE")
            if is_dir:
                handles.callback(close, handle)
            try:
                data = FileInfo()
                if not info(handle, ctypes.byref(data)):
                    _fail("PREVIEW_UNAVAILABLE")
                if (
                    data.attributes & (reparse | device)
                    or bool(data.attributes & directory) != is_dir
                ):
                    _fail()
                if is_dir:
                    continue
                name = ctypes.create_unicode_buffer(32768)
                length = final_name(handle, name, len(name), 0)
                if not 0 < length < len(name) or PureWindowsPath(name.value) != PureWindowsPath(
                    extended_prefix + str(path)
                ):
                    _fail()
                file_id = FileId()
                if not identifier(handle, 18, ctypes.byref(file_id), ctypes.sizeof(file_id)):
                    _fail("PREVIEW_UNAVAILABLE")
                identity = (file_id.volume, bytes(file_id.identifier))
                if not any(identity[1]):
                    _fail("PREVIEW_UNAVAILABLE")
                descriptor = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
            except BaseException:
                if not is_dir:
                    close(handle)
                raise
            with os.fdopen(descriptor, "rb") as stream:
                yield stream, identity
            return
        _fail()


@dataclass(frozen=True)
class _FileProof:
    identity: tuple[int, bytes]
    size: int
    digest: str
    total_lines: int


def _read_open(stream, identity, kind):
    before = os.fstat(stream.fileno())
    if before.st_size > FILE_LIMIT:
        _fail("CONTENT_TOO_LARGE")
    body = stream.read(FILE_LIMIT + 1)
    after = os.fstat(stream.fileno())
    if before.st_size != len(body) or (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
        after.st_size,
        after.st_mtime_ns,
        after.st_ctime_ns,
    ):
        _fail(CHANGED)
    count = _breaks(body, len(body)) + int(bool(body) and not body.endswith((b"\r", b"\n")))
    digest = sha256(body).hexdigest()
    return _FileProof(identity, len(body), digest, count), ArtifactSnapshot(
        kind, 0, body, digest, count
    )


def _read_snapshot(target, kind, *, final=False):
    with _open_windows(target, final=final) as (stream, identity):
        return _read_open(stream, identity, kind)


def _check_text(snapshot, reader):
    if any(word in snapshot.body for word in reader.protected_literals()):
        _fail("CONTENT_RESTRICTED")
    try:
        snapshot.body.decode("utf-8")
    except UnicodeDecodeError:
        _fail("INVALID_ENCODING")


@dataclass(frozen=True)
class _Entry:
    key: str
    kind: str
    version: int
    target: Path
    proof: _FileProof
    group: str | None = None
    manifest_ref: str | None = None
    snapshot_id: str | None = None
    row: ManifestRow | None = None


@dataclass(frozen=True)
class _Grant:
    nonce: str
    expires: float


@dataclass
class _PendingPage:
    key: tuple[int, int]
    subscribers: list[Future] = field(default_factory=list)


@dataclass
class _Queue:
    pending: deque[_PendingPage] = field(default_factory=deque)
    cached: OrderedDict = field(default_factory=OrderedDict)
    running: bool = False


@dataclass
class _Manifest:
    registration: ManifestRegistration
    snapshot_id: str = field(default_factory=lambda: token_hex(32))
    handles: dict[str, str] = field(default_factory=dict)
    cursors: dict[int, str] = field(default_factory=dict)


@dataclass
class _Generation:
    entries: dict[str, _Entry] = field(default_factory=dict)
    last_used: dict[str, str] = field(default_factory=dict)
    grants: dict[str, _Grant] = field(default_factory=dict)
    queues: dict[str, _Queue] = field(default_factory=dict)
    manifests: dict[str, _Manifest] = field(default_factory=dict)


@dataclass(frozen=True, eq=False)
class ReadBinding:
    session_id: str
    reader: RegisteredArtifacts
    manifest_provider: object
    publication_guard: object

    @property
    def project_id(self):
        return self.reader.project_id

    @property
    def ownership_version(self):
        return self.reader.ownership_version


def _settle(subscribers, reply):
    for future in subscribers:
        if future.set_running_or_notify_cancel():
            future.set_result(deepcopy(reply))


def _ready(reply):
    future = Future()
    future.set_result(reply)
    return future


class WorkbenchFiles:
    """One directory generation per Host session and one page queue per entry.

    A mutable external registration provider can supply publication_guard as
    a context-manager factory. Its writers must honor that same guard. Binding
    replacement, directory refresh and retirement also fence publication.
    """

    def __init__(self, *, clock=monotonic):
        self._clock = clock
        self._lock = RLock()
        self._sessions = {}
        self._stopped = False
        self._executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="workbench-file")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def bind(self, session_id, reader, *, manifest_provider=None, publication_guard=nullcontext):
        if not isinstance(session_id, str) or not session_id:
            _fail()
        binding = ReadBinding(session_id, reader, manifest_provider, publication_guard)
        with self._lock:
            if self._stopped:
                _fail()
            previous = self._sessions.get(session_id)
            retired = self._clear(previous[1]) if previous else []
            self._sessions[session_id] = binding, _Generation()
        _settle(retired, _error(DENIED))
        return binding

    def _generation(self, binding, expected=None):
        current = self._sessions.get(binding.session_id)
        if (
            not current
            or current[0] is not binding
            or self._stopped
            or (expected is not None and current[1] is not expected)
        ):
            _fail()
        return current[1]

    @staticmethod
    def _drop(generation, key):
        generation.entries.pop(key, None)
        generation.grants.pop(key, None)
        generation.last_used.pop(key, None)
        queue = generation.queues.pop(key, None)
        return [sub for pending in queue.pending for sub in pending.subscribers] if queue else []

    def _clear(self, generation):
        retired = []
        for key in tuple(generation.entries):
            retired.extend(self._drop(generation, key))
        generation.manifests.clear()
        return retired

    def retire_binding(self, binding):
        with self._lock:
            try:
                current = self._generation(binding)
            except Rejection:
                return False
            del self._sessions[binding.session_id]
            retired = self._clear(current)
        _settle(retired, _error(DENIED))
        return True

    def close(self):
        with self._lock:
            if self._stopped:
                return
            self._stopped = True
            retired = [
                future
                for _, generation in self._sessions.values()
                for future in self._clear(generation)
            ]
            self._sessions.clear()
        _settle(retired, _error(DENIED))
        self._executor.shutdown(wait=False, cancel_futures=True)

    def invalidate_file(self, binding, key, *, page_token):
        """Abandon the round addressed by the lost or rejected request's nonce."""
        if not isinstance(key, str) or not _matches(H, page_token):
            return False
        with self._lock:
            try:
                generation = self._generation(binding)
            except Rejection:
                return False
            entry = generation.entries.get(key)
        return entry is not None and self._invalidate_if_current(
            binding,
            generation,
            entry,
            page_token,
            _error(DENIED),
            include_grant=True,
        )

    @staticmethod
    def _envelope(binding, view):
        return {
            "status": "ok",
            "schema_version": 1,
            "view": view,
            "project_id": binding.project_id,
            "ownership_version": binding.ownership_version,
        }

    def _issue(self, generation, key):
        nonce = token_hex(32)
        generation.grants[key] = _Grant(nonce, self._clock() + 300)
        return nonce

    def catalog(self, binding):
        try:
            with self._lock:
                previous = self._generation(binding)
                generation = _Generation()
                self._sessions[binding.session_id] = binding, generation
                retired = self._clear(previous)
            _settle(retired, _error(DENIED))
            reader = binding.reader
            receipts = {"identity": reader.authorize("identity")}
            entries, rows, snapshots = {}, {}, {}
            with binding.publication_guard(), ExitStack() as pinned:
                for kind, (name, media) in SOURCES.items():
                    version = reader.registered_version(kind)
                    if version is None:
                        continue
                    try:
                        receipts[kind] = reader.authorize(kind)
                    except Rejection:
                        continue
                    row = {
                        "status": "location_only",
                        "source": name,
                        "media_type": media,
                        "version": version,
                        "resource_ref": f"mcp:workbench/{kind}",
                    }
                    target = reader.root / name
                    try:
                        stream, identity = pinned.enter_context(_open_windows(target, final=True))
                        proof, snap = _read_open(stream, identity, kind)
                        _check_text(snap, reader)
                    except (Rejection, OSError) as exc:
                        row["code"] = (
                            exc.error["code"]
                            if isinstance(exc, Rejection)
                            else "PREVIEW_UNAVAILABLE"
                        )
                    else:
                        entries[kind] = _Entry(kind, kind, version, target, proof)
                        snapshots[kind] = snap
                        row.update(
                            describe_snapshot(
                                ArtifactSnapshot(
                                    kind,
                                    version,
                                    snap.body,
                                    proof.digest,
                                    proof.total_lines,
                                )
                            ),
                            availability="readable",
                        )
                    rows[kind] = row
                receipts["identity_recheck"] = reader.authorize("identity")
                for kind in tuple(rows):
                    try:
                        receipts[kind + "_recheck"] = reader.authorize(kind)
                    except Rejection:
                        rows.pop(kind)
                        entries.pop(kind, None)
                for kind in tuple(entries):
                    try:
                        _check_text(snapshots[kind], reader)
                    except Rejection as exc:
                        rows[kind] = {
                            key: rows[kind][key]
                            for key in ("source", "media_type", "version", "resource_ref")
                        } | {"status": "location_only", "code": exc.error["code"]}
                        entries.pop(kind)
                with self._lock:
                    self._generation(binding, generation)
                    generation.entries.update(entries)
                    for kind in entries:
                        rows[kind]["page_token"] = self._issue(generation, kind)
                    return self._envelope(binding, "files.catalog") | {
                        "artifacts": rows,
                        "read_receipts": receipts,
                        "groups": dict.fromkeys(
                            GROUPS, "registered" if binding.manifest_provider else "unbound"
                        ),
                        "terminal": {
                            "status": "unbound",
                            "label": "交互终端未接入",
                            "pty": "unbound",
                            "ssh": "unbound",
                        },
                        "server_aliases": {"status": "unbound", "aliases": []},
                    }
        except Rejection as exc:
            return _error(exc.error["code"])

    def _read_manifest(self, binding, group):
        if binding.manifest_provider is None:
            return None
        request_id = str(uuid4())
        try:
            reg = deepcopy(binding.manifest_provider(binding, group, request_id))
        except Rejection:
            raise
        except Exception:
            _fail("BACKEND_UNAVAILABLE")
        if reg is None:
            return None
        if (
            not isinstance(reg, ManifestRegistration)
            or reg.project_id != binding.project_id
            or reg.group != group
            or not _integer(reg.ownership_version)
            or reg.ownership_version != binding.ownership_version
            or not _matches(REF, reg.manifest_ref)
            or not _integer(reg.revision)
            or not isinstance(reg.rows, tuple)
        ):
            _fail()
        _receipt(
            reg.read_receipt,
            request_id,
            MANIFEST_READ,
            _manifest_scope(binding, group, reg.manifest_ref, reg.revision),
        )
        seen = set()
        protected = binding.reader.protected_literals()
        for row in reg.rows:
            if (
                not isinstance(row, ManifestRow)
                or not all(
                    _matches(REF, value) for value in (row.row_id, row.task_ref, row.attempt_ref)
                )
                or row.row_id in seen
                or not _integer(row.version)
                or not _integer(row.size_bytes, 0)
                or not _matches(MEDIA, row.media_type)
                or not _matches(H, row.manifest_id)
                or (row.sha256 is not None and not _matches(H, row.sha256))
                or row.category
                not in (("input",) if group == "inputs" else ("output", "diagnostic"))
            ):
                _fail()
            seen.add(row.row_id)
            _relative(row.display_name)
            public_names = _json_bytes(
                [reg.manifest_ref, row.display_name, row.task_ref, row.attempt_ref]
            )
            if any(word in public_names for word in protected):
                _fail()
            if row.local_path is not None:
                _relative(row.local_path)
        return reg

    @staticmethod
    def _same_manifest(a, b):
        return b is not None and (a.manifest_ref, a.revision, a.rows) == (
            b.manifest_ref,
            b.revision,
            b.rows,
        )

    def _list_row(self, binding, reg, row, handle, pinned):
        target = _eligible_path(binding, reg.group, row)
        visible = {
            "file_handle": handle,
            "display_name": row.display_name,
            "task_ref": row.task_ref,
            "attempt_ref": row.attempt_ref,
            "version": row.version,
            "category": row.category,
            "media_type": row.media_type,
            "size_bytes": row.size_bytes,
            "availability": "location_only"
            if reg.group == "inputs" or row.local_path
            else "server_only",
        }
        if target is None:
            if reg.group == "collected" and row.content_allowed and row.sha256 and row.local_path:
                visible["availability"] = (
                    "server_only" if not self._synced(row) else "location_only"
                )
            return visible, None
        try:
            with ExitStack() as opened:
                stream, identity = opened.enter_context(_open_windows(target, final=True))
                proof, snap = _read_open(stream, identity, "manifest")
                if (proof.size, proof.digest) != (row.size_bytes, row.sha256):
                    _fail(CHANGED)
                _check_text(snap, binding.reader)
                pinned.enter_context(opened.pop_all())
        except (Rejection, OSError) as exc:
            visible["code"] = (
                exc.error["code"] if isinstance(exc, Rejection) else "PREVIEW_UNAVAILABLE"
            )
            return visible, None
        visible.update(
            availability="readable",
            encoding="utf-8",
            sha256=proof.digest,
            total_lines=proof.total_lines,
        )
        return visible, _Entry(
            handle, "manifest", row.version, target, proof, reg.group, reg.manifest_ref, row=row
        )

    @staticmethod
    def _synced(row):
        sync = row.sync_receipt
        return (
            isinstance(sync, LocalSyncReceipt)
            and sync.manifest_id == row.manifest_id
            and row.display_name in sync.synced_files
            and row.display_name not in sync.server_only_files
        )

    def _drop_manifest(self, binding, generation, group, *, expected, code=DENIED):
        with self._lock:
            self._generation(binding, generation)
            if generation.manifests.get(group) is not expected:
                return
            del generation.manifests[group]
            retired = [
                sub for key in expected.handles.values() for sub in self._drop(generation, key)
            ]
        _settle(retired, _error(code))

    def list_project_files(self, binding, group, cursor="-", limit=50):
        if (
            group not in GROUPS
            or not _integer(limit, 1, 50)
            or not (cursor == "-" or _matches(H, cursor))
        ):
            return _error("INVALID_PARAMETER")
        generation = saved = None
        selected_snapshot = False
        try:
            with self._lock:
                generation = self._generation(binding)
                saved = generation.manifests.get(group)
                start = 0
                if cursor != "-":
                    start = (
                        next((i for i, nonce in saved.cursors.items() if nonce == cursor), None)
                        if saved
                        else None
                    )
                    if start is None:
                        _fail()
            selected_snapshot = True
            envelope = self._envelope(binding, "files.list")
            binding.reader.authorize("identity")
            with binding.publication_guard(), ExitStack() as pinned:
                reg = self._read_manifest(binding, group)
                if reg is None:
                    if saved:
                        _fail(DENIED)
                    with self._lock:
                        self._generation(binding, generation)
                        return envelope | {
                            "list": {
                                "group": group,
                                "status": "unbound",
                                "rows": [],
                                "next_cursor": None,
                            }
                        }
                if saved and not self._same_manifest(saved.registration, reg):
                    _fail(CHANGED)
                manifest = saved or _Manifest(reg)
                ordered = sorted(
                    reg.rows,
                    key=lambda row: (
                        row.task_ref,
                        row.attempt_ref,
                        row.display_name,
                        row.version,
                        row.row_id,
                    ),
                )
                selected = []
                # Leave headroom for the envelope, cursor, and per-row nonces.
                budget = 116000
                for row in ordered[start : start + limit]:
                    handle = manifest.handles.get(row.row_id) or token_hex(32)
                    visible, entry = self._list_row(binding, reg, row, handle, pinned)
                    cost = len(_json_bytes(visible)) + 90
                    if cost > budget:
                        break
                    budget -= cost
                    selected.append((row.row_id, visible, entry))
                binding.reader.authorize("identity")
                rechecked = self._read_manifest(binding, group)
                if rechecked is None:
                    _fail()
                if not self._same_manifest(reg, rechecked):
                    _fail(CHANGED)
                with self._lock:
                    self._generation(binding, generation)
                    if generation.manifests.get(group) is not saved:
                        _fail()
                    generation.manifests[group] = manifest
                    for row_id, visible, entry in selected:
                        key = visible["file_handle"]
                        first = row_id not in manifest.handles
                        manifest.handles[row_id] = key
                        if entry and first:
                            generation.entries[key] = _Entry(
                                key,
                                entry.kind,
                                entry.version,
                                entry.target,
                                entry.proof,
                                group,
                                reg.manifest_ref,
                                manifest.snapshot_id,
                                entry.row,
                            )
                            self._issue(generation, key)
                        existing = generation.entries.get(key)
                        grant = generation.grants.get(key)
                        if (
                            entry
                            and existing
                            and existing.proof == entry.proof
                            and grant
                            and grant.expires > self._clock()
                        ):
                            visible["page_token"] = grant.nonce
                        elif visible["availability"] == "readable":
                            visible["availability"] = "location_only"
                            visible.pop("sha256")
                            visible.pop("encoding")
                            visible.pop("total_lines")
                    end = start + len(selected)
                    upcoming = (
                        manifest.cursors.setdefault(end, token_hex(32))
                        if end < len(ordered)
                        else None
                    )
                    return envelope | {
                        "list": {
                            "status": "ready",
                            "group": group,
                            "manifest_ref": reg.manifest_ref,
                            "snapshot_id": manifest.snapshot_id,
                            "rows": [item[1] for item in selected],
                            "next_cursor": upcoming,
                            "coverage": {"complete": True, "skipped": []},
                        }
                    }
        except (Rejection, OSError) as exc:
            code = exc.error["code"] if isinstance(exc, Rejection) else "BACKEND_UNAVAILABLE"
            if selected_snapshot and saved is not None and code in (CHANGED, DENIED):
                try:
                    self._drop_manifest(binding, generation, group, expected=saved)
                except Rejection:
                    code = DENIED
            return _error(code)

    @staticmethod
    def _parameters(offset, line_limit):
        if not _integer(offset, 0):
            return "INVALID_OFFSET"
        if not _integer(line_limit, 1, 80):
            return "INVALID_PARAMETER"
        return None

    def _consume(self, generation, entry, nonce):
        grant = generation.grants.get(entry.key)
        if not grant or nonce != grant.nonce or grant.expires <= self._clock():
            _fail()
        del generation.grants[entry.key]
        generation.last_used[entry.key] = nonce

    def _check_active(self, binding, generation, entry, nonce):
        self._generation(binding, generation)
        if (
            generation.entries.get(entry.key) is not entry
            or generation.last_used.get(entry.key) != nonce
        ):
            _fail()

    def _check_authority(self, binding, generation, entry):
        receipts = {"identity": binding.reader.authorize("identity")}
        if entry.row is None:
            receipts[entry.kind] = binding.reader.authorize(entry.kind)
            if entry.version != binding.reader.registered_version(entry.kind):
                _fail(CHANGED)
        else:
            with self._lock:
                self._generation(binding, generation)
                saved = generation.manifests.get(entry.group)
            if saved is None or saved.snapshot_id != entry.snapshot_id:
                _fail()
            reg = self._read_manifest(binding, entry.group)
            if reg is None:
                self._drop_manifest(binding, generation, entry.group, expected=saved)
                _fail()
            selected = next((row for row in reg.rows if row.row_id == entry.row.row_id), None)
            if selected is None or selected.content_allowed is not True:
                self._drop_manifest(binding, generation, entry.group, expected=saved)
                _fail()
            if (
                not self._same_manifest(saved.registration, reg)
                or _eligible_path(binding, entry.group, selected) != entry.target
            ):
                self._drop_manifest(binding, generation, entry.group, expected=saved, code=CHANGED)
                _fail(CHANGED)
        return receipts

    def _read_after_grant(self, binding, generation, entry, nonce, offset, lines, *, commit=None):
        try:
            with self._lock:
                self._check_active(binding, generation, entry, nonce)
            before = self._check_authority(binding, generation, entry)
        except Rejection as exc:
            return _error(exc.error["code"])
        try:
            proof, snapshot = _read_snapshot(entry.target, entry.kind)
            if proof != entry.proof:
                _fail(CHANGED)
            _check_text(snapshot, binding.reader)
            page = slice_page(snapshot, offset=offset, line_limit=lines)
            with (
                binding.publication_guard(),
                _open_windows(entry.target, final=True) as (stream, identity),
            ):
                checked, actual = _read_open(stream, identity, entry.kind)
                try:
                    after = self._check_authority(binding, generation, entry)
                except Rejection as exc:
                    return _error(exc.error["code"])
                if proof != checked:
                    _fail(CHANGED)
                _check_text(actual, binding.reader)
                reply = self._page_reply(binding, entry, nonce, page, lines)
                if entry.row is None:
                    reply["read_receipts"] = before | {
                        key + "_recheck": value for key, value in after.items()
                    }
                with self._lock:
                    self._check_active(binding, generation, entry, nonce)
                    reply["page_token"] = self._issue(generation, entry.key)
                    if commit is not None:
                        commit(reply)
                    return reply
        except (OSError, Rejection) as exc:
            code = exc.error["code"] if isinstance(exc, Rejection) else CHANGED
            if code != DENIED:
                try:
                    self._check_authority(binding, generation, entry)
                except Rejection as failure:
                    code = failure.error["code"]
            if code in ("RESOURCE_NOT_FOUND", "CONTENT_TOO_LARGE"):
                code = CHANGED
            return _error(code)

    def _page_reply(self, binding, entry, nonce, page, lines):
        common = {
            "version": entry.version,
            "size_bytes": entry.proof.size,
            "total_lines": entry.proof.total_lines,
            "sha256": entry.proof.digest,
            "encoding": "utf-8",
        }
        if entry.row is None:
            view = "page"
            name, media = SOURCES[entry.kind]
            selectors = [entry.kind, binding.ownership_version, entry.version, entry.proof.digest]
            command = ["/status", "page", *selectors]
            common.update(kind=entry.kind, source=name, media_type=media)
        else:
            view = "files.page"
            selectors = [
                binding.ownership_version,
                entry.key,
                entry.snapshot_id,
                entry.manifest_ref,
                entry.version,
                entry.proof.digest,
            ]
            command = ["/status", "files", "page", entry.key, entry.snapshot_id]
            common.update(
                handle=entry.key,
                snapshot_id=entry.snapshot_id,
                manifest_ref=entry.manifest_ref,
                media_type=entry.row.media_type,
                source=entry.row.display_name,
            )
        end = [page["offset"], lines, page["page_sha256"]]
        page["request_sha256"] = _hash([binding.project_id, *selectors, *end])
        page["command_sha256"] = _hash(
            [
                binding.project_id,
                *map(str, command),
                str(page["offset"]),
                str(lines),
                nonce,
                page["page_sha256"],
            ]
        )
        return self._envelope(binding, view) | common | {"page": page}

    def _raw_page(self, binding, key, offset, lines, nonce, matches):
        code = self._parameters(offset, lines)
        if code:
            return _error(code)
        if not _matches(H, nonce):
            return _error(DENIED)
        try:
            with self._lock:
                generation = self._generation(binding)
                entry = generation.entries.get(key)
                queue = generation.queues.get(key)
                if entry is None or not matches(entry) or queue is not None:
                    _fail()
                self._consume(generation, entry, nonce)
        except Rejection as exc:
            return _error(exc.error["code"])
        try:
            reply = self._read_after_grant(binding, generation, entry, nonce, offset, lines)
        except Exception:
            reply = _error("BACKEND_UNAVAILABLE")
        if reply["status"] != "ok":
            self._invalidate_if_current(binding, generation, entry, nonce, reply)
        return reply

    def read_artifact_page(
        self, binding, kind, ownership_version, version, sha256, offset, line_limit, page_token
    ):
        if (
            not isinstance(kind, str)
            or kind not in SOURCES
            or not _integer(ownership_version)
            or not _integer(version)
            or not _matches(H, sha256)
        ):
            return _error(DENIED)
        return self._raw_page(
            binding,
            kind,
            offset,
            line_limit,
            page_token,
            lambda entry: (
                (ownership_version, version, sha256)
                == (binding.ownership_version, entry.version, entry.proof.digest)
            ),
        )

    def read_project_file_page(
        self, binding, file_handle, snapshot_id, offset, line_limit, page_token
    ):
        if not _matches(H, file_handle) or not _matches(H, snapshot_id):
            return _error(DENIED)
        return self._raw_page(
            binding,
            file_handle,
            offset,
            line_limit,
            page_token,
            lambda entry: entry.row is not None and entry.snapshot_id == snapshot_id,
        )

    def _invalidate_if_current(
        self, binding, generation, entry, nonce, reply, *, include_grant=False
    ):
        with self._lock:
            try:
                self._generation(binding, generation)
            except Rejection:
                return False
            grant = generation.grants.get(entry.key)
            if generation.entries.get(entry.key) is not entry or (
                nonce != generation.last_used.get(entry.key)
                and not (include_grant and grant and nonce == grant.nonce)
            ):
                return False
            retired = self._drop(generation, entry.key)
        _settle(retired, reply)
        return True

    def request_file_page(self, binding, key, offset, line_limit=80):
        """Subscribe to a shared page. Cancelling the Future only unsubscribes it."""
        code = self._parameters(offset, line_limit)
        if code:
            return _ready(_error(code))
        if not isinstance(key, str):
            return _ready(_error(DENIED))
        try:
            with self._lock:
                generation = self._generation(binding)
                entry = generation.entries.get(key)
                if entry is None:
                    _fail()
                queue = generation.queues.get(key)
                if queue is None:
                    if key not in generation.grants:
                        _fail()
                    queue = generation.queues[key] = _Queue()
                page_key = (offset, line_limit)
                if page_key in queue.cached:
                    queue.cached.move_to_end(page_key)
                    return _ready(deepcopy(queue.cached[page_key]))
                future = Future()
                for pending in queue.pending:
                    if pending.key == page_key:
                        pending.subscribers.append(future)
                        return future
                queue.pending.append(_PendingPage(page_key, [future]))
                if not queue.running:
                    queue.running = True
                    self._executor.submit(self._run_head, binding, generation, entry, queue)
                return future
        except Rejection as exc:
            return _ready(_error(exc.error["code"]))

    def _run_head(self, binding, generation, entry, queue):
        subscribers = []

        def commit(reply):
            # The handle and generation lock are both held here. Claim the
            # subscribers before releasing them to Future callbacks.
            pending = queue.pending.popleft()
            reply.pop("page_token")
            queue.cached[pending.key] = deepcopy(reply)
            if len(queue.cached) > 16:
                queue.cached.popitem(last=False)
            subscribers.extend(
                future for future in pending.subscribers if future.set_running_or_notify_cancel()
            )

        try:
            with self._lock:
                self._generation(binding, generation)
                if generation.queues.get(entry.key) is not queue:
                    return
                pending = queue.pending[0]
                grant = generation.grants.get(entry.key)
                if grant is None:
                    _fail()
                self._consume(generation, entry, grant.nonce)
            reply = self._read_after_grant(
                binding,
                generation,
                entry,
                grant.nonce,
                *pending.key,
                commit=commit,
            )
        except Rejection as exc:
            reply = _error(exc.error["code"])
        except Exception:
            # A failure in the Host's provider still has to release the subscribers.
            reply = _error("BACKEND_UNAVAILABLE")
        if reply["status"] != "ok":
            with self._lock:
                retired = (
                    self._drop(generation, entry.key)
                    if generation.queues.get(entry.key) is queue
                    else []
                )
            _settle(retired, reply)
        for future in subscribers:
            future.set_result(deepcopy(reply))
        with self._lock:
            if generation.queues.get(entry.key) is queue:
                queue.running = bool(queue.pending)
                if queue.running:
                    self._executor.submit(self._run_head, binding, generation, entry, queue)
