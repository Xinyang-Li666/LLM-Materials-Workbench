"""Browser pairing and launcher-managed session persistence."""

from __future__ import annotations

import asyncio
import json
import math
import os
import secrets
import tempfile
import threading
from collections import Counter, deque
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType

from .contracts import Fault
from .local_tls import _private_directory, local_principal, path_owner

COOKIE = "workbench"
PRE_COOKIE = "workbench-pair"


def cookie_names(scheme):
    if scheme == "https":
        return "__Host-" + COOKIE, "__Host-" + PRE_COOKIE
    return COOKIE, PRE_COOKIE


SESSION_LIFETIME = 36525 * 86400


def token():
    return secrets.token_urlsafe(32)


@dataclass(frozen=True)
class Grant:
    ownership_version: int
    scopes: frozenset[str]
    aids: frozenset[str]
    lease: object = field(repr=False)
    authority: tuple[str, ...] = ()
    legacy_documents: bool = True
    project_label: tuple[str, str] | None = None

    def __post_init__(self):
        object.__setattr__(self, "scopes", frozenset(self.scopes))
        object.__setattr__(self, "aids", frozenset(self.aids))
        if type(self.ownership_version) is not int or not 0 < self.ownership_version < 2**53:
            raise ValueError("Invalid ownership version")


@dataclass(frozen=True)
class Session:
    principal: str
    workspace_id: str
    launcher: str
    grants: MappingProxyType
    project_id: str
    expires_at: float
    project_binding_id: str = field(default_factory=token)
    csrf: str = field(default_factory=token, repr=False)
    cursor_key: bytes = field(default_factory=lambda: secrets.token_bytes(32), repr=False)
    generation: int = 1

    @property
    def grant(self):
        return self.grants[self.project_id]

    def binding(self):
        return dict(project_binding_id=self.project_binding_id, generation=self.generation)

    def public(self, projects=None):
        visible = []
        for project in self.grants if projects is None else projects:
            label = self.grants[project].project_label
            visible.append(project if label is None else dict(
                project_id=project, name=label[0], group=label[1],
            ))
        return dict(
            **self.binding(),
            project_id=self.project_id,
            projects=visible,
            csrf_token=self.csrf,
            expires_at=datetime.fromtimestamp(self.expires_at, UTC).isoformat(),
        )


@dataclass
class Pair:
    nonce: str
    csrf: str
    source: str
    expires: float
    code: str | None = None
    session: Session | None = None
    attempts: int = 0


def _sid_key(sid):
    return sha256(sid.encode()).hexdigest() if sid else None


class SessionFile:
    """The launcher's per-origin worker lock serializes access to this file."""

    def __init__(self, origin, grant):
        parent = Path(os.environ.get("LOCALAPPDATA") or Path.home())
        directory = (parent / "LLM-Materials/workbench-sessions").absolute()
        _private_directory(directory)
        self.path = directory / (sha256(origin.encode()).hexdigest() + ".json")
        if self.path.resolve() != self.path or (
            self.path.exists() and (not self.path.is_file() or self.path.stat().st_nlink != 1)
        ):
            raise ValueError("会话文件须为本机专用目录中的普通文件")
        if self.path.exists():
            if os.name == "nt":
                import win32security as sec

                dacl = sec.GetFileSecurity(
                    str(self.path), sec.DACL_SECURITY_INFORMATION
                ).GetSecurityDescriptorDacl()
                sid = local_principal()
                private = dacl is not None and all(
                    sec.ConvertSidToStringSid(dacl.GetAce(i)[2]) == sid
                    for i in range(dacl.GetAceCount())
                )
            else:
                private = self.path.stat().st_mode & 0o077 == 0
            if not private or path_owner(self.path) != local_principal():
                raise ValueError("会话文件需要当前用户独占的访问权限")
        scope = [
            (pid, g.authority, g.ownership_version, sorted(g.scopes), sorted(g.aids))
            for pid, g in sorted(grant["grants"].items())
        ]
        identity = [origin, grant["principal"], grant["workspace_id"], grant["project_id"], scope]
        self.context = sha256(json.dumps(identity).encode()).hexdigest()

    def restore(self, grant, now, reset):
        if reset:
            self.save({})
            return {}
        if not self.path.exists():
            return {}
        try:
            saved = json.loads(self.path.read_bytes())
            if saved["context"] != self.context:
                self.save({})
                return {}
            template = dict(grant, grants=MappingProxyType(dict(grant["grants"])))
            restored = {}
            for key, (project, expires) in saved["sessions"].items():
                expires = min(expires, grant["expires_at"])
                if expires > now and project in template["grants"]:
                    restored[key] = Session(
                        **(template | {"project_id": project, "expires_at": expires})
                    )
            return restored
        except (KeyError, TypeError, ValueError, AttributeError):
            raise ValueError("会话记录无效，请使用 --reset-sessions 重新配对") from None

    def save(self, sessions):
        records = {key: (s.project_id, s.expires_at) for key, s in sessions.items()}
        fd, name = tempfile.mkstemp(dir=self.path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump({"context": self.context, "sessions": records}, stream, allow_nan=False)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(name, self.path)
        finally:
            Path(name).unlink(missing_ok=True)


class Sessions:
    def __init__(self, clock):
        self.clock = clock
        self.lock = asyncio.Lock()  # Includes the ASGI response handoff.
        self._pair_lock = threading.Lock()  # Launcher IPC may run on a different thread.
        self._pairs = {}
        self._sessions = {}
        self._file = None
        self._exchange_times = {}
        self._read_times = {}
        self.inflight = Counter()
        self.audit = Counter()

    def restore(self, origin, grant, *, reset=False):
        self._file = SessionFile(origin, grant)
        self._sessions = self._file.restore(grant, self.clock(), reset)

    def _commit(self, sessions):
        if self._file is not None:
            self._file.save(sessions)
        self._sessions = sessions

    def begin(self, source):
        with self._pair_lock:
            now = self.clock()
            self._pairs = {k: p for k, p in self._pairs.items() if p.expires > now}
            if len(self._pairs) >= 256:
                raise Fault(429)
            key = token()
            pair = Pair(token(), token(), source, now + 120)
            self._pairs[key] = pair
            return key, pair

    def issue(self, nonce, *, principal, workspace_id, launcher, grants, project_id, expires_at):
        """Called by authenticated local IPC with its own principal and lease mapping."""
        with self._pair_lock:
            pair = next((p for p in self._pairs.values() if p.nonce == nonce), None)
            if pair is None or pair.expires <= self.clock() or pair.code is not None:
                raise Fault(403)
            if (
                not all((principal, workspace_id, launcher))
                or project_id not in grants
                or not math.isfinite(expires_at)
                or expires_at <= self.clock()
            ):
                raise ValueError("Invalid launcher grant")
            pair.session = Session(
                principal,
                workspace_id,
                launcher,
                MappingProxyType(dict(grants)),
                project_id,
                expires_at,
            )
            pair.code = f"{secrets.randbelow(100_000_000):08d}"
            return pair.code

    def exchange(self, key, source, csrf, code, previous, validate):
        with self._pair_lock:
            pair = self._pairs.get(key)
            if pair is None or pair.expires <= self.clock() or pair.source != source:
                raise Fault(403)
            pair.attempts += 1
            if pair.attempts >= 5:
                del self._pairs[key]
            if not (
                pair.code
                and pair.session
                and pair.session.expires_at > self.clock()
                and secrets.compare_digest(pair.csrf.encode(), csrf.encode())
                and secrets.compare_digest(pair.code.encode(), code.encode())
            ):
                raise Fault(403)
            session = pair.session
            validate(session)
            if min(session.expires_at, pair.expires) <= self.clock():
                raise Fault(403)
            old = self.lookup(previous)
            if old is not None:
                session = replace(session, generation=old.generation + 1)
            now = self.clock()
            previous_key = _sid_key(previous)
            active = {
                k: s for k, s in self._sessions.items() if s.expires_at > now and k != previous_key
            }
            sid = token()
            active[_sid_key(sid)] = session
            self._commit(active)
            self._pairs.pop(key, None)
            for key in self._read_times.keys() - active.keys():
                self._read_times.pop(key)
            return sid, session

    def lookup(self, sid):
        session = self._sessions.get(_sid_key(sid))
        if session is not None and session.expires_at <= self.clock():
            self.drop(sid)
            return None
        return session

    def require(self, sid):
        if (session := self.lookup(sid)) is None:
            raise Fault(401)
        return session

    @staticmethod
    def expected(session, headers):
        if headers.get("x-project-binding-id") != session.project_binding_id or headers.get(
            "x-binding-generation"
        ) != str(session.generation):
            raise Fault(409, "BINDING_CHANGED")

    def switch(self, sid, session, project, validate):
        if project not in session.grants:
            raise Fault(404)
        candidate = replace(
            session,
            project_id=project,
            project_binding_id=token(),
            generation=session.generation + 1,
        )
        validate(candidate)
        self.require(sid)
        self._commit(self._sessions | {_sid_key(sid): candidate})

    def drop(self, sid):
        key = _sid_key(sid)
        if key in self._sessions:
            active = self._sessions.copy()
            del active[key]
            self._commit(active)
        self._read_times.pop(key, None)

    async def revoke(self, sid):
        async with self.lock:
            self.drop(sid)

    def rate(self, table, key, limit):
        window = table.setdefault(key, deque())
        now = self.clock()
        while window and window[0] <= now - 60:
            window.popleft()
        if len(window) >= limit:
            raise Fault(429)
        window.append(now)

    def start_read(self, sid):
        self.rate(self._read_times, _sid_key(sid), 120)
        if self.inflight[sid] >= 4:
            raise Fault(429)
        self.inflight[sid] += 1

    def finish_read(self, sid):
        self.inflight[sid] -= 1
        if not self.inflight[sid]:
            del self.inflight[sid]
