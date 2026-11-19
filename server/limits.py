"""Abuse and cost protection for the public web app.

Counters live in the server's StateDB (server/state.py): with STATE_DB set they survive
restarts and redeploys, and every check-and-count is one atomic transaction, so concurrent
requests can't slip past a limit together. Still set a hard monthly budget on the OpenAI
project itself: that is the real backstop.

The daily budget is enforced with reservations. Before a question is answered, its
worst-case cost is reserved; when the answer finishes, the reservation is replaced by the
actual cost from the token counts. A question is only allowed if what's already spent
plus everything still reserved plus its own estimate fits under the cap, so a burst of
simultaneous questions can't overshoot it. A reservation that is never settled (the
process died mid-answer) is charged in full after RESERVATION_TTL seconds.

Days are UTC: the budget and the per-day limits reset at 00:00 UTC.
"""

from __future__ import annotations

import secrets
import time
from dataclasses import dataclass
from datetime import UTC, datetime

from .state import StateDB

RESERVATION_TTL = 600  # seconds; longer than any answer can stream


@dataclass
class Decision:
    allowed: bool
    retry_after: int = 0
    reason: str = ""


def utc_today() -> str:
    return datetime.now(UTC).date().isoformat()


def seconds_to_utc_midnight(clock=time.time) -> int:
    return int(86_400 - clock() % 86_400) + 1


class RateLimiter:
    """Sliding-window limits per client key (per minute and per day by default).
    `windows` overrides them with (seconds, limit, name) tuples, each at most a day."""

    def __init__(self, per_minute: int, per_day: int, clock=time.time,
                 windows: tuple[tuple[int, int, str], ...] | None = None,
                 db: StateDB | None = None, name: str = "rate"):
        self.windows = windows or ((60, per_minute, "minute"), (86_400, per_day, "day"))
        self.clock = clock
        self.db = db or StateDB()
        self.name = name
        self._calls = 0

    def check(self, key: str, record: bool = True) -> Decision:
        """Allow and count a hit, or refuse. record=False only asks (nothing is counted)."""
        now = self.clock()
        bucket = f"{self.name}:{key}"
        with self.db.tx() as db:
            self._calls += 1
            if self._calls % 500 == 0:  # bound the table under a flood of unique keys
                db.execute("DELETE FROM rate_hits WHERE ts <= ?", (now - 86_400,))
            for window, limit, name in self.windows:
                if limit <= 0:
                    continue
                n, oldest = db.execute(
                    "SELECT COUNT(*), MIN(ts) FROM rate_hits WHERE bucket = ? AND ts > ?",
                    (bucket, now - window)).fetchone()
                if n >= limit:
                    retry = int(window - (now - oldest)) + 1
                    return Decision(False, retry, f"Rate limit: {limit} questions per {name}.")
            if record:
                db.execute("INSERT INTO rate_hits (bucket, ts) VALUES (?, ?)", (bucket, now))
        return Decision(True)


BUDGET_SPENT = "The demo's daily budget is used up. Please try again tomorrow."
BUDGET_BUSY = ("The demo is close to its daily budget and other questions are still being "
               "answered. Please try again in a minute.")


class DailyBudget:
    """Global spend cap in USD per UTC day, estimated from token usage."""

    def __init__(self, daily_usd: float, price_in_per_1m: float, price_out_per_1m: float,
                 today=utc_today, db: StateDB | None = None, clock=time.time,
                 reservation_ttl: float = RESERVATION_TTL):
        self.daily_usd = daily_usd
        self.price_in = price_in_per_1m / 1_000_000
        self.price_out = price_out_per_1m / 1_000_000
        self.today = today
        self.db = db or StateDB()
        self.clock = clock
        self.reservation_ttl = reservation_ttl

    def cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        return prompt_tokens * self.price_in + completion_tokens * self.price_out

    # ------------------------------------------------------------------ internals
    @staticmethod
    def _add(db, day: str, usd: float) -> None:
        db.execute("INSERT INTO spend (day, usd) VALUES (?, ?) "
                   "ON CONFLICT(day) DO UPDATE SET usd = usd + excluded.usd", (day, usd))

    def _expire(self, db) -> None:
        """Charge reservations that were never settled (crashed mid-answer) in full."""
        cutoff = self.clock() - self.reservation_ttl
        for row in db.execute("SELECT id, day, usd FROM reservations WHERE created < ?",
                              (cutoff,)).fetchall():
            self._add(db, row["day"], row["usd"])
            db.execute("DELETE FROM reservations WHERE id = ?", (row["id"],))

    @staticmethod
    def _totals(db, day: str) -> tuple[float, float]:
        spent = db.execute("SELECT usd FROM spend WHERE day = ?", (day,)).fetchone()
        reserved = db.execute("SELECT COALESCE(SUM(usd), 0) FROM reservations WHERE day = ?",
                              (day,)).fetchone()[0]
        return (spent["usd"] if spent else 0.0), reserved

    # -------------------------------------------------------------------- public
    def check(self) -> Decision:
        """Is anything left today (spent + reserved under the cap)? Counts nothing."""
        if self.daily_usd <= 0:
            return Decision(True)
        with self.db.tx() as db:
            self._expire(db)
            spent, reserved = self._totals(db, self.today())
        if spent >= self.daily_usd:
            return Decision(False, seconds_to_utc_midnight(self.clock), BUDGET_SPENT)
        if spent + reserved >= self.daily_usd:
            return Decision(False, 60, BUDGET_BUSY)
        return Decision(True)

    def reserve(self, usd: float) -> tuple[Decision, str]:
        """Hold `usd` (a worst-case estimate) against today's cap. Returns the decision
        and, if allowed, a reservation id to settle() or release() later."""
        with self.db.tx() as db:
            self._expire(db)
            day = self.today()
            spent, reserved = self._totals(db, day)
            if self.daily_usd > 0:
                if spent >= self.daily_usd:
                    return Decision(False, seconds_to_utc_midnight(self.clock),
                                    BUDGET_SPENT), ""
                if spent + reserved + usd > self.daily_usd:
                    # Nothing in flight: whatever is left can't cover one more question.
                    if reserved == 0:
                        return Decision(False, seconds_to_utc_midnight(self.clock),
                                        BUDGET_SPENT), ""
                    return Decision(False, 60, BUDGET_BUSY), ""
            rid = secrets.token_hex(8)
            db.execute("INSERT INTO reservations (id, day, usd, created) VALUES (?, ?, ?, ?)",
                       (rid, day, usd, self.clock()))
        return Decision(True), rid

    def settle(self, reservation: str, prompt_tokens: int, completion_tokens: int) -> float:
        """Replace a reservation with the actual cost (charged to the reservation's day)."""
        c = self.cost(prompt_tokens, completion_tokens)
        with self.db.tx() as db:
            row = db.execute("SELECT day FROM reservations WHERE id = ?",
                             (reservation,)).fetchone()
            if row is None:
                # Already expired and charged in full; never charge less than the real cost.
                self._add(db, self.today(), c)
            else:
                db.execute("DELETE FROM reservations WHERE id = ?", (reservation,))
                self._add(db, row["day"], c)
        return c

    def release(self, reservation: str) -> None:
        """Drop a reservation that spent nothing (the request was refused before any call)."""
        with self.db.tx() as db:
            db.execute("DELETE FROM reservations WHERE id = ?", (reservation,))

    def record(self, prompt_tokens: int, completion_tokens: int) -> float:
        """Charge usage that had no reservation (e.g. operator scripts, tests)."""
        c = self.cost(prompt_tokens, completion_tokens)
        with self.db.tx() as db:
            self._add(db, self.today(), c)
        return c

    @property
    def spent(self) -> float:
        with self.db.tx() as db:
            return self._totals(db, self.today())[0]

    @property
    def reserved(self) -> float:
        with self.db.tx() as db:
            return self._totals(db, self.today())[1]
