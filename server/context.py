"""State shared by the routers (rate limiters, cookie signers, budget) and the identity
helpers every route uses. One AppContext per app, kept on app.state.ctx."""

from __future__ import annotations

import logging
import secrets
from dataclasses import dataclass, field

from fastapi import HTTPException, Request

from .auth import SESSION_COOKIE, Signer, User
from .jobs import JobManager
from .limits import DailyBudget, RateLimiter
from .settings import WebSettings
from .state import StateDB
from .users import UserRegistry, Workspace

log = logging.getLogger("server")


@dataclass
class AppContext:
    web: WebSettings
    db: StateDB = field(init=False)  # durable counters and jobs (server/state.py)
    sessions: Signer = field(init=False)
    states: Signer = field(init=False)
    limiter: RateLimiter = field(init=False)       # questions per signed-in user
    demo_limiter: RateLimiter = field(init=False)  # guests are anonymous: per IP
    login_limiter: RateLimiter = field(init=False)
    budget: DailyBudget = field(init=False)
    jobs: JobManager = field(init=False)  # background indexing of uploads

    def __post_init__(self) -> None:
        web = self.web
        self.db = db = StateDB(web.state_db)
        if not db.persistent:
            log.warning("STATE_DB not set: rate limits, spend and upload jobs are kept in "
                        "memory and reset on restart")
        self.limiter = RateLimiter(web.rate_per_minute, web.rate_per_day, db=db, name="user")
        self.demo_limiter = RateLimiter(web.demo_rate_per_minute, web.demo_rate_per_day,
                                        db=db, name="demo")
        self.login_limiter = RateLimiter(web.login_per_minute, 0, db=db, name="login")
        self.budget = DailyBudget(web.daily_budget_usd, web.price_in_per_1m,
                                  web.price_out_per_1m, db=db)
        self.jobs = JobManager(db=db)
        if not web.session_secret:
            log.warning("SESSION_SECRET not set: using a random one, so restarts sign everyone out")
        elif len(web.session_secret) < 32:
            log.warning("SESSION_SECRET is shorter than 32 characters; use a long random value")
        self.sessions = Signer(web.session_secret or secrets.token_urlsafe(48), "session")
        self.states = Signer(web.session_secret or secrets.token_urlsafe(48), "oauth-state")

    @property
    def signin_ready(self) -> bool:
        return bool(self.web.google_client_id and self.web.google_client_secret)


def ctx(request: Request) -> AppContext:
    return request.app.state.ctx


def registry(request: Request) -> UserRegistry:
    return request.app.state.users


def client_key(request: Request, trust_proxy: bool) -> str:
    """Client identity for rate limiting. Proxy headers are only honoured when the app is
    known to sit behind a proxy (TRUST_PROXY_HEADERS), since clients can forge them."""
    if trust_proxy:
        # Each proxy appends the address it saw, so only the right-most entry is
        # trustworthy; the left-most can be anything the client sent.
        if xff := request.headers.get("x-forwarded-for"):
            return xff.split(",")[-1].strip()
    return request.client.host if request.client else "unknown"


def public_base(request: Request) -> str:
    return ctx(request).web.public_url or str(request.base_url).rstrip("/")


def cookie_secure(request: Request) -> bool:
    return public_base(request).startswith("https://")


def current_user(request: Request) -> User | None:
    return User.from_session(ctx(request).sessions.loads(request.cookies.get(SESSION_COOKIE)))


def require_user(request: Request) -> User:
    user = current_user(request)
    if user is None or (user.demo and not ctx(request).web.demo_enabled):
        # a guest session ends when the demo is switched off
        raise HTTPException(401, "Please sign in.")
    return user


def workspace(request: Request) -> tuple[User, Workspace]:
    user = require_user(request)
    return user, registry(request).get(user)


def owner_workspace(request: Request) -> tuple[User, Workspace]:
    """Like workspace(), but for changes: demo guests are read-only."""
    user, ws = workspace(request)
    if user.demo:
        raise HTTPException(403, "The demo is read-only. Sign in with Google to upload "
                                 "your own documents.")
    return user, ws


def demo_available(request: Request) -> bool:
    if not ctx(request).web.demo_enabled:
        return False
    return registry(request).demo().bot.store.count() > 0
