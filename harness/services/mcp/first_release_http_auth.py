"""Request authentication candidate for a loopback, stateless MCP endpoint.

The trusted host supplies an independent lease verifier. This module does not
issue credentials, run a listener, or authenticate the client OS/process.
"""

import re
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass, replace
from datetime import UTC, datetime

from starlette.types import ASGIApp, Receive, Scope, Send

from . import CallContext
from .first_release_lead import LeadBinding
from .server import CredentialVerifier

_READ = frozenset({"scicrucible:read", "project:read"})
_BEARER = re.compile(rb"Bearer ([A-Za-z0-9._~-]{1,512})", re.IGNORECASE)


@dataclass(slots=True)
class _RequestGrant:
    context: CallContext
    active: bool = True


def _binding(context: CallContext) -> LeadBinding:
    return LeadBinding(
        context.workspace_id,
        context.project_id,
        context.instance_id,
        context.session_id,
        context.principal_role,
    )


class FirstReleaseHttpAuth:
    """Check a fresh host-owned lease on every request, before MCP can read its body."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        port: int,
        expected: LeadBinding,
        verify_lease: CredentialVerifier,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        if type(port) is not int or not 1024 <= port <= 65535:
            raise ValueError("An explicit dedicated loopback port is required")
        if expected.principal_role != "research_lead" or not all(
            item.strip()
            for item in (
                expected.workspace_id,
                expected.project_id,
                expected.instance_id,
                expected.session_id,
            )
        ):
            raise ValueError("An explicit frozen lead binding is required")
        self.app = app
        self.host = f"127.0.0.1:{port}".encode("ascii")
        self.expected = expected
        self.verify_lease = verify_lease
        self.clock = clock
        self._grant: ContextVar[_RequestGrant | None] = ContextVar(
            "first-release-http-grant", default=None
        )

    def current_context(self) -> CallContext | None:
        """Read verified context only within a live request; never retain the bearer."""
        grant = self._grant.get()
        if grant is not None and grant.active and grant.context.expires_at > self.clock():
            return grant.context
        return None

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "lifespan":
            await self.app(scope, receive, send)
            return
        if scope["type"] != "http":
            if scope["type"] == "websocket":
                await send({"type": "websocket.close", "code": 1008})
            return
        if scope.get("path") != "/mcp" or scope.get("query_string", b""):
            await _reject(send, 404)
            return
        if scope.get("method") != "POST":
            await _reject(send, 405, [(b"allow", b"POST")])
            return
        headers = [(name.lower(), value) for name, value in scope.get("headers", [])]
        client = scope.get("client")
        if (
            not client
            or client[0] != "127.0.0.1"
            or [value for name, value in headers if name == b"host"] != [self.host]
            or any(
                name == b"origin" or name == b"forwarded" or name.startswith(b"x-forwarded-")
                for name, _ in headers
            )
        ):
            await _reject(send, 403)
            return
        auth = [value for name, value in headers if name == b"authorization"]
        bearer = _BEARER.fullmatch(auth[0]) if len(auth) == 1 else None
        if bearer is None:
            await _reject(send, 401, [(b"www-authenticate", b"Bearer")])
            return
        try:
            context = self.verify_lease(bearer[1].decode("ascii"))
            if (
                not isinstance(context, CallContext)
                or context.revoked
                or context.expires_at <= self.clock()
                or _binding(context) != self.expected
                or not context.scopes & _READ
            ):
                raise ValueError("Lease not accepted")
            context = replace(context, scopes=context.scopes & _READ)
        except Exception:
            # Do not disclose verifier error details or read rejected request bodies.
            await _reject(send, 401, [(b"www-authenticate", b"Bearer")])
            return
        grant = _RequestGrant(context)
        marker = self._grant.set(grant)
        try:
            await self.app(
                {**scope, "headers": [(k, v) for k, v in headers if k != b"authorization"]},
                receive,
                send,
            )
        finally:
            grant.active = False  # Also closes access for a task that copied this context.
            self._grant.reset(marker)


async def _reject(
    send: Send, status: int, headers: list[tuple[bytes, bytes]] | None = None
) -> None:
    await send({"type": "http.response.start", "status": status, "headers": headers or []})
    await send({"type": "http.response.body", "body": b""})
