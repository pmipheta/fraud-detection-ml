"""Security settings, API-key helpers and in-memory sliding-window rate limiting."""
from __future__ import annotations

import hmac
import os
import threading
import time
from collections import deque
from dataclasses import dataclass, field


@dataclass(frozen=True)
class SecuritySettings:
    api_key: str | None = None
    demo_api_key: str | None = None
    rate_limit_per_minute: int = 120
    max_request_bytes: int = 2_000_000
    allowed_origins: tuple[str, ...] = field(default_factory=tuple)

    @classmethod
    def from_env(cls) -> SecuritySettings:
        origins = tuple(x.strip() for x in os.getenv("FRAUD_ALLOWED_ORIGINS", "").split(",") if x.strip())
        return cls(api_key=os.getenv("FRAUD_API_KEY") or None, demo_api_key=os.getenv("FRAUD_DEMO_API_KEY") or None,
                   rate_limit_per_minute=int(os.getenv("FRAUD_RATE_LIMIT_PER_MINUTE", "120")),
                   max_request_bytes=int(os.getenv("FRAUD_MAX_REQUEST_BYTES", "2000000")), allowed_origins=origins)

    @property
    def auth_enabled(self) -> bool:
        return bool(self.api_key or self.demo_api_key)

    def is_admin(self, key: str | None) -> bool:
        return bool(self.api_key and key and hmac.compare_digest(key, self.api_key))

    def is_demo(self, key: str | None) -> bool:
        return bool(self.demo_api_key and key and hmac.compare_digest(key, self.demo_api_key))


class RateLimiter:
    """Sliding-window limiter keyed by client IP; in-process best effort behind a proxy."""

    def __init__(self, limit: int = 120, window_seconds: float = 60.0):
        self.limit = max(0, int(limit)); self.window = float(window_seconds); self._events: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str) -> tuple[bool, int]:
        if self.limit <= 0:
            return True, 0
        now = time.monotonic()
        with self._lock:
            q = self._events.setdefault(key, deque())
            while q and now - q[0] >= self.window:
                q.popleft()
            if len(q) >= self.limit:
                return False, max(1, int(self.window - (now - q[0])) + 1)
            q.append(now)
            return True, 0
