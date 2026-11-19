"""Google sign-in, demo guest sessions, sign-out and who-am-I."""

from __future__ import annotations

import hmac
import logging
from urllib.parse import quote

from fastapi import APIRouter, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, RedirectResponse

from .. import auth
from ..auth import SESSION_COOKIE, STATE_COOKIE, AuthError, User
from ..context import (client_key, cookie_secure, ctx, demo_available, public_base,
                       require_user)

log = logging.getLogger("server")
router = APIRouter(prefix="/api")


def _too_many(retry_after: int, what: str = "sign-in attempts") -> JSONResponse:
    return JSONResponse({"detail": f"Too many {what}. Try again shortly."}, status_code=429,
                        headers={"Retry-After": str(retry_after)})


def _back_home(error: str = "") -> RedirectResponse:
    resp = RedirectResponse("/" + (f"?auth_error={quote(error)}" if error else ""),
                            status_code=302)
    resp.delete_cookie(STATE_COOKIE, path="/api/auth")
    return resp


@router.get("/auth/login")
def login(request: Request):
    c = ctx(request)
    if not c.signin_ready:
        return JSONResponse({"detail": "Google sign-in isn't configured on this server."},
                            status_code=503)
    decision = c.login_limiter.check(client_key(request, c.web.trust_proxy_headers))
    if not decision.allowed:
        return _too_many(decision.retry_after)
    attempt = auth.new_login()
    redirect_uri = f"{public_base(request)}/api/auth/callback"
    resp = RedirectResponse(auth.authorize_url(c.web.google_client_id, redirect_uri, attempt),
                            status_code=302)
    resp.set_cookie(STATE_COOKIE, c.states.dumps(attempt, auth.STATE_MAX_AGE),
                    max_age=auth.STATE_MAX_AGE, httponly=True, samesite="lax",
                    secure=cookie_secure(request), path="/api/auth")
    return resp


@router.get("/auth/callback")
async def callback(request: Request):
    c = ctx(request)
    q = request.query_params
    attempt = c.states.loads(request.cookies.get(STATE_COOKIE))
    if q.get("error"):  # e.g. access_denied: not a test user, or cancelled
        return _back_home(q["error"][:40])
    if not attempt or not hmac.compare_digest(q.get("state", ""), attempt.get("state", "")):
        return _back_home("expired")  # stale tab, replayed link, or forged request
    if not c.signin_ready or not q.get("code"):
        return _back_home("failed")
    try:
        tokens = await run_in_threadpool(
            auth.exchange_code, q["code"], c.web.google_client_id, c.web.google_client_secret,
            f"{public_base(request)}/api/auth/callback", attempt["verifier"])
        user = auth.user_from_id_token(tokens.get("id_token", ""), c.web.google_client_id,
                                       attempt["nonce"])
    except AuthError as e:
        log.warning("sign-in failed: %s", e)
        return _back_home("failed")
    log.info("signed in: %s", user.email)
    max_age = c.web.session_days * 86400
    resp = _back_home()
    resp.set_cookie(SESSION_COOKIE, c.sessions.dumps(user.to_session(), max_age),
                    max_age=max_age, httponly=True, samesite="lax",
                    secure=cookie_secure(request), path="/")
    return resp


@router.get("/demo")
def demo_status(request: Request):
    """Public: whether the sign-in page should offer "Try the demo"."""
    return {"available": demo_available(request)}


@router.post("/auth/demo")
def start_demo(request: Request):
    c = ctx(request)
    if not demo_available(request):
        return JSONResponse({"detail": "The demo isn't available right now."}, status_code=404)
    decision = c.login_limiter.check(client_key(request, c.web.trust_proxy_headers))
    if not decision.allowed:
        return _too_many(decision.retry_after, "attempts")
    resp = JSONResponse({"ok": True})
    max_age = c.web.demo_session_hours * 3600
    resp.set_cookie(SESSION_COOKIE, c.sessions.dumps(User.guest().to_session(), max_age),
                    max_age=max_age, httponly=True, samesite="lax",
                    secure=cookie_secure(request), path="/")
    return resp


@router.post("/auth/logout")
def logout():
    resp = JSONResponse({"ok": True})
    resp.delete_cookie(SESSION_COOKIE, path="/")
    return resp


@router.get("/me")
def me(request: Request):
    user = require_user(request)
    return {"email": user.email, "name": user.name, "demo": user.demo}
