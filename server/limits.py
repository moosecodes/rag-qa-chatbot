"""Abuse and cost protection for the public web app.

In-memory by design (single small instance). Limits reset when the process restarts, so
also set a hard monthly budget on the OpenAI project itself: that is the real backstop.
"""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import datetime, timezone


@dataclass
class Decision:
    allowed: bool
    retry_after: int = 0
    reason: str = ""


class RateLimiter:
    """Sliding-window limits per client key (per minute and per day by default).
    `windows` overrides them with (seconds, limit, name) tuples, each at most a day."""

    def __init__(self, per_minute: int, per_day: int, clock=time.time,
                 windows: tuple[tuple[int, int, str], ...] | None = None):
        self.windows = windows or ((60, per_minute, "minute"), (86_400, per_day, "day"))
        self.clock = clock
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, key: str, record: bool = True) -> Decision:
        """Allow and count a hit, or refuse. record=False only asks (nothing is counted)."""
        now = self.clock()
        with self._lock:
            hits = self._hits[key]
            while hits and now - hits[0] >= 86_400:
                hits.popleft()
            for window, limit, name in self.windows:
                if limit <= 0:
                    continue
                recent = [t for t in hits if now - t < window]
                if len(recent) >= limit:
                    retry = int(window - (now - recent[0])) + 1
                    return Decision(False, retry, f"Rate limit: {limit} questions per {name}.")
            if not record:
                return Decision(True)
            hits.append(now)
            if len(self._hits) > 50_000:  # bound memory under a flood of unique keys
                self._evict(now)
            return Decision(True)

    def _evict(self, now: float) -> None:
        for k in [k for k, v in self._hits.items() if not v or now - v[-1] >= 86_400]:
            del self._hits[k]


class DailyBudget:
    """Global spend cap in USD per UTC day, estimated from token usage."""

    def __init__(self, daily_usd: float, price_in_per_1m: float, price_out_per_1m: float,
                 today=lambda: datetime.now(timezone.utc).date().isoformat()):
        self.daily_usd = daily_usd
        self.price_in = price_in_per_1m / 1_000_000
        self.price_out = price_out_per_1m / 1_000_000
        self.today = today
        self._day = today()
        self._spent = 0.0
        self._lock = threading.Lock()

    def _roll(self) -> None:
        d = self.today()
        if d != self._day:
            self._day, self._spent = d, 0.0

    def cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        return prompt_tokens * self.price_in + completion_tokens * self.price_out

    def check(self) -> Decision:
        if self.daily_usd <= 0:
            return Decision(True)
        with self._lock:
            self._roll()
            if self._spent >= self.daily_usd:
                return Decision(False, 3600, "The demo's daily budget is used up. "
                                             "Please try again tomorrow.")
            return Decision(True)

    def record(self, prompt_tokens: int, completion_tokens: int) -> float:
        c = self.cost(prompt_tokens, completion_tokens)
        with self._lock:
            self._roll()
            self._spent += c
        return c

    @property
    def spent(self) -> float:
        with self._lock:
            self._roll()
            return self._spent
