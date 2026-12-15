"""In-process delayed job queue (fact extraction, summary folds).

shortcut: jobs live in memory; a restart drops pending ones. That is safe: the fact
watermark and the summary watermark are forward-only and the next turn re-dispatches
what was lost (see spec). Move to a persistent queue when running multiple workers."""

import asyncio
import contextlib
import heapq
import itertools
import logging
import time
from collections.abc import Awaitable, Callable

logger = logging.getLogger("agent-chat.jobs")

Handler = Callable[..., Awaitable[None]]


class JobQueue:
    def __init__(self):
        self._heap: list[tuple[float, int, str, dict]] = []
        self._counter = itertools.count()
        self._handlers: dict[str, Handler] = {}
        self._task: asyncio.Task | None = None
        self._wakeup: asyncio.Future | None = None

    def register(self, name: str, handler: Handler) -> None:
        self._handlers[name] = handler

    def schedule(self, name: str, delay_seconds: float, **kwargs) -> None:
        if name not in self._handlers:
            raise KeyError(f"job handler not registered: {name}")
        heapq.heappush(self._heap, (time.monotonic() + delay_seconds, next(self._counter), name, kwargs))
        self._notify()

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._run(), name="agent-chat-jobs")

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None

    def _notify(self) -> None:
        if self._wakeup and not self._wakeup.done():
            self._wakeup.set_result(None)

    async def _run(self) -> None:
        while True:
            if not self._heap:
                self._wakeup = asyncio.get_running_loop().create_future()
                await self._wakeup
                continue

            due_at, _, name, kwargs = self._heap[0]
            delay = due_at - time.monotonic()
            if delay > 0:
                self._wakeup = asyncio.get_running_loop().create_future()
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(self._wakeup, timeout=delay)
                continue

            heapq.heappop(self._heap)
            await self._execute(name, kwargs)

    async def _execute(self, name: str, kwargs: dict) -> None:
        try:
            await self._handlers[name](**kwargs)
        except Exception:
            logger.exception("job %s failed (args=%s)", name, kwargs)
