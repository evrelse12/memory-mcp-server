# core/tasks.py
"""Registry for fire-and-forget tasks so they are never garbage-collected."""

from __future__ import annotations

import asyncio
import logging

logger = logging.getLogger(__name__)

_TASKS: set[asyncio.Task] = set()


def spawn(coro, *, name: str | None = None) -> asyncio.Task:
    """Create a background task and keep a strong reference until it finishes."""
    task = asyncio.get_running_loop().create_task(coro, name=name)
    _TASKS.add(task)
    task.add_done_callback(_TASKS.discard)
    return task


async def drain(timeout: float = 5.0) -> None:
    """Wait for THIS loop's background tasks, then cancel the stragglers.

    The registry is module-global, so it can hold tasks owned by other event
    loops (threaded uvicorn in tests). Awaiting or cancelling those from here
    is not thread-safe, so they are filtered out.
    """
    loop = asyncio.get_running_loop()
    tasks = {t for t in set(_TASKS) if t.get_loop() is loop and not t.done()}
    if not tasks:
        return
    _, pending = await asyncio.wait(tasks, timeout=timeout)
    for task in pending:
        task.cancel()
    if pending:
        await asyncio.wait(pending, timeout=1.0)
