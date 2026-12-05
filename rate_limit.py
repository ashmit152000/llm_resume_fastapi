"""In-memory, per-client sliding-window rate limiting for the LLM endpoints.

State lives in this process only: with several workers or servers, each keeps its own counts.
"""

import math
import os
import time
from collections import defaultdict, deque

from dotenv import load_dotenv
from fastapi import HTTPException, Request

load_dotenv()


class RateLimiter:
    """Allow at most `limit` requests per client in any `window` seconds."""

    def __init__(self, name: str, limit: int, window: float):
        self.name = name
        self.limit = limit
        self.window = window
        self._hits: defaultdict[str, deque[float]] = defaultdict(deque)
        self._last_sweep = time.monotonic()

    def _sweep(self, now: float) -> None:
        """Drop clients with no hits inside the window, so memory doesn't grow without bound."""
        if now - self._last_sweep < self.window:
            return
        self._last_sweep = now
        for key in [k for k, hits in self._hits.items() if not hits or hits[-1] <= now - self.window]:
            del self._hits[key]

    def hit(self, key: str) -> float | None:
        """Record a request for `key`. Return None if allowed, else seconds until it would be."""
        now = time.monotonic()
        self._sweep(now)
        hits = self._hits[key]
        while hits and hits[0] <= now - self.window:
            hits.popleft()
        if len(hits) >= self.limit:
            return hits[0] + self.window - now
        hits.append(now)
        return None

    async def __call__(self, request: Request) -> None:
        """FastAPI dependency: raise 429 when the client is over the limit."""
        if self.limit <= 0:  # 0 disables the limit
            return
        retry_after = self.hit(client_key(request))
        if retry_after is not None:
            seconds = max(1, math.ceil(retry_after))
            raise HTTPException(
                status_code=429,
                detail=f"Too many requests. Try again in {seconds} seconds.",
                headers={"Retry-After": str(seconds)},
            )


def client_key(request: Request) -> str:
    """Identify the client by IP. Trust X-Forwarded-For only when TRUST_PROXY is set."""
    if os.environ.get("TRUST_PROXY", "").lower() in {"1", "true", "yes"}:
        forwarded = request.headers.get("x-forwarded-for")
        if forwarded:
            return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _limiter(name: str, default_limit: int, default_window: int) -> RateLimiter:
    prefix = f"RATE_LIMIT_{name.upper()}"
    return RateLimiter(
        name,
        limit=int(os.environ.get(f"{prefix}_REQUESTS", default_limit)),
        window=float(os.environ.get(f"{prefix}_WINDOW_SECONDS", default_window)),
    )


# Questions are cheap-ish; JD matching sends a whole JD and a long analysis, so it gets a tighter limit.
ask_limiter = _limiter("ask", default_limit=20, default_window=60)
match_limiter = _limiter("match", default_limit=5, default_window=60)
