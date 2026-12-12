"""Simple bounded in-memory sliding-window rate limiter per client IP."""

from __future__ import annotations

import math
import threading
import time
from collections import deque


class SlidingWindowRateLimiter:
    """Thread-safe per-key sliding window rate limiter."""

    def __init__(
        self,
        max_requests: int = 20,
        window_seconds: int = 60,
        max_tracked_keys: int = 4096,
    ) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.max_tracked_keys = max_tracked_keys
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def is_allowed(self, key: str, now: float | None = None) -> tuple[bool, int]:
        """Return (allowed, retry_after_seconds) for the given client key."""
        ts = time.monotonic() if now is None else now
        cutoff = ts - self.window_seconds

        with self._lock:
            if len(self._hits) >= self.max_tracked_keys and key not in self._hits:
                self._prune_stale(cutoff)

            bucket = self._hits.get(key)
            if bucket is None:
                bucket = deque()
                self._hits[key] = bucket

            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= self.max_requests:
                retry_after = max(1, math.ceil(bucket[0] + self.window_seconds - ts))
                return False, retry_after

            bucket.append(ts)
            return True, 0

    def _prune_stale(self, cutoff: float) -> None:
        stale_keys = [k for k, dq in self._hits.items() if not dq or dq[-1] <= cutoff]
        for k in stale_keys:
            del self._hits[k]
        # If still full, evict oldest entries to prevent unbounded memory growth.
        while len(self._hits) >= self.max_tracked_keys:
            oldest_key = next(iter(self._hits))
            del self._hits[oldest_key]
