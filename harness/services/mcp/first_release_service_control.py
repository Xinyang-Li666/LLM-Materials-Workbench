"""Supervise a read-only service with caller-owned admission, health and stop signals."""

import asyncio
from collections.abc import Callable
from math import isfinite


class ServiceControlError(RuntimeError):
    """Control failed; the caller must not advertise a clean stop."""


async def supervise_readonly_service(
    server: asyncio.Task[None],
    *,
    listening: Callable[[], bool],
    verify_ready: Callable[[], None],
    publish_ready: Callable[[], None],
    heartbeat: Callable[[], None],
    stop_requested: Callable[[], bool],
    request_drain: Callable[[], None],
    startup_timeout: float,
    lifetime: float,
    drain_timeout: float,
    poll_interval: float = 0.05,
    heartbeat_interval: float = 0.25,
) -> None:
    """Drive injected controls; the caller owns paths, credentials and service identity.

    No signal or heartbeat is trusted as an authority decision. ``verify_ready``
    proves the initial authority; the service still checks each request itself.
    ``request_drain`` must stop acceptance and start shutdown without blocking.
    A timed-out drain leaves any force-stop to the supervising process owner.
    """
    for seconds in (startup_timeout, lifetime, drain_timeout, poll_interval, heartbeat_interval):
        if type(seconds) not in (int, float) or not isfinite(seconds) or seconds <= 0:
            raise ValueError("Service control requires positive finite timing limits")
    loop = asyncio.get_running_loop()
    try:
        try:
            async with asyncio.timeout(startup_timeout):
                while not listening() and not server.done() and not stop_requested():
                    await asyncio.sleep(poll_interval)
        except TimeoutError:
            raise ServiceControlError("STARTUP_TIMEOUT") from None
        if server.done() or stop_requested() or not listening():
            raise ServiceControlError("STOPPED_BEFORE_READY")
        verify_ready()
        if server.done() or stop_requested():
            raise ServiceControlError("STOPPED_BEFORE_READY")
        heartbeat()
        publish_ready()
        next_beat = loop.time() + heartbeat_interval
        try:
            async with asyncio.timeout(lifetime):
                while not stop_requested():
                    if server.done():
                        raise ServiceControlError("EXITED_BEFORE_STOP")
                    if loop.time() >= next_beat:
                        heartbeat()
                        next_beat = loop.time() + heartbeat_interval
                    await asyncio.sleep(poll_interval)
        except TimeoutError:
            raise ServiceControlError("LIFETIME_EXCEEDED") from None
    finally:
        try:
            request_drain()
        finally:
            done, _ = await asyncio.wait((server,), timeout=drain_timeout)
            if not done:
                raise ServiceControlError("DRAIN_TIMEOUT")
            if server.cancelled() or server.exception() is not None:
                raise ServiceControlError("SERVER_EXIT_FAILED")
