"""Local scheduler for projects explicitly granted to the launch host."""

import asyncio
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from logging import getLogger
from typing import Callable

from .rsi import RSIService, RSIScope, run_due

logger = getLogger(__name__)


def periodic_rsi(
    service: RSIService,
    scopes: Callable[[], tuple[RSIScope, ...]],
    *,
    interval_seconds: float = 60,
    clock: Callable[[], datetime] = lambda: datetime.now(UTC),
):
    if not 0 < interval_seconds <= 3600:
        raise ValueError("invalid RSI scheduler interval")

    def tick():
        # Re-read the owner's grants on each tick. A scope list is never inferred
        # from the read-only browser registry.
        for result in run_due(service, scopes(), clock=clock):
            if result.state == "failed":
                logger.warning("Scheduled RSI needs attention for %s", result.scope.project_id)

    @asynccontextmanager
    async def worker():
        stop = asyncio.Event()

        async def run():
            while not stop.is_set():
                try:
                    await asyncio.to_thread(tick)
                except Exception:
                    logger.warning("Could not read authorized RSI schedule")
                if stop.is_set():
                    break
                try:
                    await asyncio.wait_for(stop.wait(), timeout=interval_seconds)
                except TimeoutError:
                    pass

        task = asyncio.create_task(run())
        try:
            yield
        finally:
            stop.set()
            await task

    return worker

