"""Controlled local serving for the exact read-only HTTP assembly.

A trusted operator owns the listener, authority, readiness and control markers.
This module does not locate config, issue leases, install a service or switch users.
"""

import asyncio
import socket
from collections.abc import Callable
from math import isfinite

from .first_release_lead_http import FirstReleaseLeadHttp
from .first_release_service_control import supervise_readonly_service


async def serve_first_release_http(
    candidate: FirstReleaseLeadHttp,
    listener: socket.socket,
    *,
    verify_ready: Callable[[], None],
    publish_ready: Callable[[], None],
    heartbeat: Callable[[], None],
    stop_requested: Callable[[], bool],
    startup_timeout: float = 8,
    lifetime: float = 65,
    graceful_shutdown: int = 3,
    drain_timeout: float = 6,
    observe_post_status: Callable[[int], None] | None = None,
) -> None:
    """Serve one caller-owned IPv4 loopback socket; never derive a bind from config."""
    if (
        not isinstance(candidate, FirstReleaseLeadHttp)
        or type(graceful_shutdown) is not int
        or graceful_shutdown < 1
        or any(
            type(value) not in (float, int) or not isfinite(value) or value <= 0
            for value in (startup_timeout, lifetime, drain_timeout)
        )
        or drain_timeout <= graceful_shutdown
    ):
        raise ValueError("Invalid read-only service assembly or timing limits")
    try:
        binding = listener.getsockname()
        valid = (
            listener.family == socket.AF_INET
            and listener.type == socket.SOCK_STREAM
            and len(binding) == 2
            and binding[0] == "127.0.0.1"
            and candidate.auth.host == f"127.0.0.1:{binding[1]}".encode("ascii")
            and listener.getsockopt(socket.SOL_SOCKET, socket.SO_ACCEPTCONN) == 1
        )
    except OSError:
        valid = False
    if not valid:
        raise ValueError("A bound IPv4 loopback listener matching the authority is required")

    from starlette.responses import Response
    from uvicorn import Config, Server

    admitting = False

    async def app(scope, receive, send):
        async def observed(message):
            if (
                observe_post_status is not None
                and scope.get("method") == "POST"
                and message["type"] == "http.response.start"
            ):
                observe_post_status(message["status"])
            await send(message)

        if scope["type"] == "http" and (not admitting or stop_requested()):
            await Response(status_code=503)(scope, receive, observed)
            return
        await candidate.auth(scope, receive, observed)

    server = Server(
        Config(
            app,
            host=binding[0],
            port=binding[1],
            loop="asyncio",
            http="h11",
            interface="asgi3",
            lifespan="off",
            access_log=False,
            log_level="error",
            proxy_headers=False,
            ws="none",
            timeout_graceful_shutdown=graceful_shutdown,
        )
    )

    def accept_after_readiness():
        nonlocal admitting
        publish_ready()
        admitting = True

    def stop_and_drain():
        nonlocal admitting
        admitting = False
        server.should_exit = True

    async with candidate.manager.run():
        await supervise_readonly_service(
            asyncio.create_task(server.serve(sockets=[listener])),
            listening=lambda: server.started,
            verify_ready=verify_ready,
            publish_ready=accept_after_readiness,
            heartbeat=heartbeat,
            stop_requested=stop_requested,
            request_drain=stop_and_drain,
            startup_timeout=startup_timeout,
            lifetime=lifetime,
            drain_timeout=drain_timeout,
        )
