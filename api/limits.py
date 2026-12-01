"""In-memory rate limits for the public demo: per-visitor hourly limits and a daily global cap.

Single process only (one uvicorn worker, as on a Hugging Face Space); counts reset when the app
restarts. Good enough to stop casual abuse of a demo, not a substitute for an API gateway.
"""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable
from datetime import UTC, datetime

from fastapi import HTTPException, Request


def client_ip(request: Request, trusted_proxy_hops: int = 0) -> str:
    """The visitor's IP.

    With `trusted_proxy_hops` = N, the Nth X-Forwarded-For entry from the end: the address the
    outermost trusted proxy saw. Earlier entries are ignored because the visitor can set them.
    """
    if trusted_proxy_hops:
        hops = [h.strip() for h in request.headers.get("x-forwarded-for", "").split(",")]
        hops = [h for h in hops if h]
        if len(hops) >= trusted_proxy_hops:
            return hops[-trusted_proxy_hops]
    return request.client.host if request.client else "unknown"


class RateLimiter:
    """Sliding-window counter per (bucket, visitor)."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self.clock = clock
        self._hits: dict[tuple[str, str], deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def hit(self, bucket: str, visitor: str, limit: int | None, window: float = 3600) -> None:
        """Record one request, or raise 429 if the visitor is over `limit` in `window` seconds."""
        if limit is None:
            return
        now = self.clock()
        with self._lock:
            q = self._hits[(bucket, visitor)]
            while q and q[0] <= now - window:
                q.popleft()
            if len(q) >= limit:
                retry = int(q[0] + window - now) + 1
                raise HTTPException(
                    429,
                    f"Demo limit reached: {limit} {bucket} per hour. Try again in "
                    f"{max(1, round(retry / 60))} min.",
                    headers={"Retry-After": str(retry)},
                )
            q.append(now)


class DailyCap:
    """One counter for all visitors that resets at midnight UTC."""

    def __init__(self, today: Callable[[], str] | None = None) -> None:
        self.today = today or (lambda: datetime.now(UTC).date().isoformat())
        self._day, self._n = "", 0
        self._lock = threading.Lock()

    def take(self, cap: int | None, what: str) -> None:
        if cap is None:
            return
        with self._lock:
            day = self.today()
            if day != self._day:
                self._day, self._n = day, 0
            if self._n >= cap:
                raise HTTPException(
                    429,
                    f"The demo's daily {what} limit is used up. It resets at midnight UTC.",
                )
            self._n += 1
