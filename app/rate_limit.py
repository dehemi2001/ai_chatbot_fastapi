from __future__ import annotations

import asyncio
import time
from collections import deque
from contextlib import asynccontextmanager
from typing import AsyncIterator


class SlidingWindowRateLimiter:
    """Memory-bounded per-IP sliding-window rate limiter for public deployments."""

    def __init__(self, max_requests: int, window_seconds: int, max_tracked_ips: int = 2000) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.max_tracked_ips = max_tracked_ips
        self._hits: dict[str, deque[float]] = {}

    def check(self, client_key: str) -> tuple[bool, int]:
        """Return (allowed, retry_after_seconds)."""
        now = time.monotonic()
        cutoff = now - self.window_seconds

        if len(self._hits) > self.max_tracked_ips:
            self._prune(cutoff)

        bucket = self._hits.get(client_key)
        if bucket is None:
            bucket = deque()
            self._hits[client_key] = bucket

        while bucket and bucket[0] <= cutoff:
            bucket.popleft()

        if len(bucket) >= self.max_requests:
            retry_after = max(1, int(self.window_seconds - (now - bucket[0])) + 1)
            return False, retry_after

        bucket.append(now)
        return True, 0

    def _prune(self, cutoff: float) -> None:
        stale_keys = [
            key
            for key, bucket in self._hits.items()
            if not bucket or bucket[-1] <= cutoff
        ]
        for key in stale_keys:
            del self._hits[key]


class QueueFullError(Exception):
    """Raised when too many generation requests are already waiting."""


class GenerationQueue:
    """Serializes LLM generations so a 1 OCPU / 1 GB RAM instance never thrashes."""

    def __init__(self, max_concurrent: int = 1, max_queue_size: int = 5) -> None:
        self._semaphore = asyncio.Semaphore(max(1, max_concurrent))
        self.max_concurrent = max(1, max_concurrent)
        self.max_queue_size = max(0, max_queue_size)
        self._active = 0
        self._waiting = 0

    @property
    def active_count(self) -> int:
        return self._active

    @property
    def waiting_count(self) -> int:
        return self._waiting

    def can_enqueue(self) -> bool:
        return self._waiting < self.max_queue_size or self._active < self.max_concurrent

    def estimate_position(self) -> int:
        if self._active < self.max_concurrent and self._waiting == 0:
            return 0
        return self._waiting + 1

    @asynccontextmanager
    async def slot(self) -> AsyncIterator[None]:
        if not self.can_enqueue():
            raise QueueFullError("The local AI server is busy. Please try again in a moment.")

        self._waiting += 1
        try:
            await self._semaphore.acquire()
        except BaseException:
            self._waiting -= 1
            raise

        self._waiting -= 1
        self._active += 1
        try:
            yield
        finally:
            self._active -= 1
            self._semaphore.release()
