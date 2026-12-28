"""API key check and a simple per-key rate limit (sliding one-minute window)."""
import time
from collections import defaultdict, deque

from fastapi import Header, HTTPException, status

from app.config import settings

_hits: dict[str, deque] = defaultdict(deque)


def require_api_key(x_api_key: str | None = Header(default=None)) -> str:
    if not x_api_key or x_api_key not in settings.api_keys:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Missing or invalid X-API-Key header.")
    now = time.monotonic()
    window = _hits[x_api_key]
    while window and now - window[0] > 60:
        window.popleft()
    if len(window) >= settings.rate_limit_per_minute:
        raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, "Rate limit exceeded. Try again in a minute.")
    window.append(now)
    return x_api_key
