"""Per-caller rate limiting.

The original had none, so a single client could drive unbounded spend against
the OpenAI, Cohere, and Pinecone accounts -- on *public* chatbots, with no
authentication at all.

A fixed-window counter held in memory. Adequate for a single-process
deployment; move the counter to Redis if you run multiple workers.
"""

import threading
import time
from typing import Optional

from fastapi import HTTPException, Request, status


class RateLimiter:
    def __init__(self, limit: int, window_seconds: int = 60, name: str = "requests"):
        self.limit = max(1, limit)
        self.window_seconds = window_seconds
        self.name = name
        self._hits: dict[str, list[float]] = {}
        self._lock = threading.Lock()

    def _prune(self, key: str, now: float) -> list[float]:
        timestamps = [
            t for t in self._hits.get(key, []) if now - t < self.window_seconds
        ]
        self._hits[key] = timestamps
        return timestamps

    def check(self, key: str) -> tuple[bool, int]:
        """Record a hit. Returns (allowed, seconds_until_retry)."""
        now = time.monotonic()
        with self._lock:
            timestamps = self._prune(key, now)
            if len(timestamps) >= self.limit:
                oldest = min(timestamps)
                retry_after = int(self.window_seconds - (now - oldest)) + 1
                return False, max(1, retry_after)
            timestamps.append(now)

            # Opportunistic cleanup so idle keys do not accumulate forever.
            if len(self._hits) > 10_000:
                for stale_key in [
                    k
                    for k, v in self._hits.items()
                    if not v or now - max(v) > self.window_seconds
                ]:
                    self._hits.pop(stale_key, None)

            return True, 0

    def enforce(self, key: str) -> None:
        allowed, retry_after = self.check(key)
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=(
                    f"Rate limit exceeded: at most {self.limit} {self.name} per "
                    f"{self.window_seconds}s. Retry in {retry_after}s."
                ),
                headers={"Retry-After": str(retry_after)},
            )

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


def caller_key(request: Request, username: Optional[str] = None) -> str:
    """Identify the caller: username when known, else client IP.

    ``X-Forwarded-For`` is only consulted for its first hop and only matters
    behind a proxy you control -- a client can set it freely, so it is a
    best-effort identifier, not a security boundary.
    """
    if username:
        return f"user:{username}"

    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        client_ip = forwarded.split(",")[0].strip()
        if client_ip:
            return f"ip:{client_ip}"

    client = request.client
    return f"ip:{client.host if client else 'unknown'}"
