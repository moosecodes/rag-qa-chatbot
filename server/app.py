"""FastAPI web server: Google sign-in, a private document library per user, RAG answers
streamed over Server-Sent Events, and the React UI.

    uvicorn server.app:app --reload          (dev; React dev server proxies /api here)

Every /api route except health and the sign-in flow needs a signed-in user, and every
document operation is scoped to that user's own workspace (server/users.py).
"""

from __future__ import annotations

import hmac
import json
import logging
import mimetypes
import os
import secrets
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Callable, Iterator, Literal
from urllib.parse import quote, urlsplit

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import (FileResponse, JSONResponse, RedirectResponse, Response,
                               StreamingResponse)
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from rag_chatbot import __version__
from rag_chatbot.chat import RAGChatbot
from rag_chatbot.config import PROJECT_ROOT
from rag_chatbot.ingest import supported_files
from rag_chatbot.library import ACCEPTED_EXTS, safe_name

from . import auth
from .auth import SESSION_COOKIE, STATE_COOKIE, AuthError, Signer, User
from .limits import DailyBudget, RateLimiter
from .users import UserRegistry, Workspace

log = logging.getLogger("server")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"

# The PDF viewer's worker is an ES module (.mjs). Slim images may lack a system MIME table,
# and with X-Content-Type-Options: nosniff browsers refuse a module served as anything else.
mimetypes.add_type("text/javascript", ".mjs")


def _env_int(name: str, default: int) -> int:
    return int(os.environ.get(name) or default)


def _env_float(name: str, default: float) -> float:
    return float(os.environ.get(name) or default)


@dataclass
class WebSettings:
    rate_per_minute: int = field(default_factory=lambda: _env_int("RATE_LIMIT_PER_MINUTE", 6))
    rate_per_day: int = field(default_factory=lambda: _env_int("RATE_LIMIT_PER_DAY", 60))
    daily_budget_usd: float = field(default_factory=lambda: _env_float("DAILY_BUDGET_USD", 1.0))
    # USD per 1M tokens for CHAT_MODEL; defaults are gpt-6-luna list prices - verify yours.
    price_in_per_1m: float = field(default_factory=lambda: _env_float("PRICE_INPUT_PER_1M", 0.10))
    price_out_per_1m: float = field(
        default_factory=lambda: _env_float("PRICE_OUTPUT_PER_1M", 0.50))
    max_question_chars: int = field(default_factory=lambda: _env_int("MAX_QUESTION_CHARS", 500))
    trust_proxy_headers: bool = field(
        default_factory=lambda: os.environ.get("TRUST_PROXY_HEADERS", "").lower() in
        ("1", "true", "yes"))
    cors_origins: list[str] = field(default_factory=lambda: [
        o.strip() for o in os.environ.get("CORS_ORIGINS", "").split(",") if o.strip()])
    max_upload_mb: int = field(default_factory=lambda: _env_int("MAX_UPLOAD_MB", 100))
    max_upload_files: int = field(default_factory=lambda: _env_int("MAX_UPLOAD_FILES", 50))
    # Per-user library caps.
    max_user_docs: int = field(default_factory=lambda: _env_int("MAX_USER_DOCS", 20))
    max_user_mb: int = field(default_factory=lambda: _env_int("MAX_USER_MB", 50))

    # --- Google sign-in ---
    google_client_id: str = field(default_factory=lambda: os.environ.get("GOOGLE_CLIENT_ID", ""))
    google_client_secret: str = field(
        default_factory=lambda: os.environ.get("GOOGLE_CLIENT_SECRET", ""))
    # Public origin, e.g. https://rag-chatbot.moosecodes.net (the redirect URI is
    # PUBLIC_URL/api/auth/callback). Empty = taken from the request (local dev only).
    public_url: str = field(default_factory=lambda: os.environ.get("PUBLIC_URL", "").rstrip("/"))
    # Signs session cookies. Empty = random per process (everyone is signed out on restart).
    session_secret: str = field(default_factory=lambda: os.environ.get("SESSION_SECRET", ""))
    session_days: int = field(default_factory=lambda: _env_int("SESSION_DAYS", 7))
    # Sign-in attempts per client IP per minute.
    login_per_minute: int = field(default_factory=lambda: _env_int("LOGIN_PER_MINUTE", 20))
    # --- "Try the demo": guests get a shared, read-only library (DOCS_DIR/demo/) ---
    demo_enabled: bool = field(default_factory=lambda: os.environ.get(
        "DEMO_ENABLED", "").lower() in ("1", "true", "yes"))
    demo_rate_per_minute: int = field(default_factory=lambda: _env_int("DEMO_RATE_PER_MINUTE", 3))
    demo_rate_per_day: int = field(default_factory=lambda: _env_int("DEMO_RATE_PER_DAY", 20))
    demo_session_hours: int = field(default_factory=lambda: _env_int("DEMO_SESSION_HOURS", 4))
    # Owner of documents uploaded before sign-in existed; moved to them on first sign-in.
    legacy_owner_email: str = field(
        default_factory=lambda: os.environ.get("LEGACY_OWNER_EMAIL", ""))


# ----------------------------------------------------------------------------- schemas

class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=6000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    history: list[Message] = Field(default_factory=list, max_length=20)


# --------------------------------------------------------------------------------- app

def client_key(request: Request, trust_proxy: bool) -> str:
    """Client identity for rate limiting. Proxy headers are only honoured when the app is
    known to sit behind a proxy (TRUST_PROXY_HEADERS), since clients can forge them."""
    if trust_proxy:
        # Each proxy appends the address it saw, so only the right-most entry is
        # trustworthy; the left-most can be anything the client sent.
        if xff := request.headers.get("x-forwarded-for"):
            return xff.split(",")[-1].strip()
    return request.client.host if request.client else "unknown"


def sse(event: dict) -> str:
    return f"event: {event['type']}\ndata: {json.dumps(event, ensure_ascii=False)}\n\n"


def default_registry(web: "WebSettings") -> UserRegistry:
    from rag_chatbot.config import get_settings
    from rag_chatbot.llm import LLMClient

    settings = get_settings()
    return UserRegistry(settings, LLMClient(settings), legacy_owner=web.legacy_owner_email,
                        max_docs=web.max_user_docs, max_bytes=web.max_user_mb * 1024 * 1024)


def create_app(
    registry_factory: Callable[[], UserRegistry] | None = None,
    web: WebSettings | None = None,
    serve_frontend: bool = True,
) -> FastAPI:
    web = web or WebSettings()
    registry_factory = registry_factory or (lambda: default_registry(web))
    limiter = RateLimiter(web.rate_per_minute, web.rate_per_day)
    # Guests are anonymous and can start new sessions freely, so they are limited per IP.
    demo_limiter = RateLimiter(web.demo_rate_per_minute, web.demo_rate_per_day)
    login_limiter = RateLimiter(web.login_per_minute, 0)
    budget = DailyBudget(web.daily_budget_usd, web.price_in_per_1m, web.price_out_per_1m)

    if not web.session_secret:
        log.warning("SESSION_SECRET not set: using a random one, so restarts sign everyone out")
    elif len(web.session_secret) < 32:
        log.warning("SESSION_SECRET is shorter than 32 characters; use a long random value")
    sessions = Signer(web.session_secret or secrets.token_urlsafe(48), "session")
    states = Signer(web.session_secret or secrets.token_urlsafe(48), "oauth-state")
    signin_ready = bool(web.google_client_id and web.google_client_secret)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.users = registry_factory()
        log.info("Ready; Google sign-in %s", "configured" if signin_ready else
                 "NOT configured (set GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET)")
        yield

    app = FastAPI(title="Document RAG Chatbot", lifespan=lifespan, docs_url="/api/docs",
                  openapi_url="/api/openapi.json", redoc_url=None)
    app.state.limiter, app.state.budget, app.state.web = limiter, budget, web
    app.state.sessions = sessions

    if web.cors_origins:
        app.add_middleware(CORSMiddleware, allow_origins=web.cors_origins, allow_credentials=True,
                           allow_methods=["GET", "POST", "DELETE"],
                           allow_headers=["content-type"])

    def public_base(request: Request) -> str:
        return web.public_url or str(request.base_url).rstrip("/")

    def cookie_secure(request: Request) -> bool:
        return public_base(request).startswith("https://")

    @app.middleware("http")
    async def same_origin_writes(request: Request, call_next):
        """Session cookies are SameSite=Lax; also refuse cross-site writes explicitly."""
        if request.method in ("POST", "PUT", "PATCH", "DELETE") and (
                origin := request.headers.get("origin")):
            own = urlsplit(public_base(request))
            allowed = {f"{own.scheme}://{own.netloc}", *web.cors_origins}
            if host := request.headers.get("host"):
                allowed |= {f"http://{host}", f"https://{host}"}
            if origin not in allowed:
                return JSONResponse({"detail": "Cross-site request refused."}, status_code=403)
        return await call_next(request)

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        resp = await call_next(request)
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        resp.headers.setdefault("X-Frame-Options", "DENY")
        resp.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        if request.url.path.startswith("/api/"):
            resp.headers.setdefault("Cache-Control", "no-store")
        return resp

    # ------------------------------------------------------------------- identity

    def current_user(request: Request) -> User | None:
        return User.from_session(sessions.loads(request.cookies.get(SESSION_COOKIE)))

    def require_user(request: Request) -> User:
        user = current_user(request)
        if user is None:
            raise HTTPException(401, "Please sign in.")
        return user

    def workspace(request: Request) -> tuple[User, Workspace]:
        user = require_user(request)
        if user.demo and not web.demo_enabled:  # demo switched off: guest sessions end
            raise HTTPException(401, "Please sign in.")
        return user, request.app.state.users.get(user)

    def owner_workspace(request: Request) -> tuple[User, Workspace]:
        """Like workspace(), but for changes: demo guests are read-only."""
        user, ws = workspace(request)
        if user.demo:
            raise HTTPException(403, "The demo is read-only. Sign in with Google to upload "
                                     "your own documents.")
        return user, ws

    def demo_available(request: Request) -> bool:
        if not web.demo_enabled:
            return False
        ws = request.app.state.users.demo()
        return ws.bot.store.count() > 0

    @app.get("/api/health")
    def health():
        return {"status": "ok"}

    @app.get("/api/auth/login")
    def login(request: Request):
        if not signin_ready:
            return JSONResponse({"detail": "Google sign-in isn't configured on this server."},
                                status_code=503)
        decision = login_limiter.check(client_key(request, web.trust_proxy_headers))
        if not decision.allowed:
            return JSONResponse({"detail": "Too many sign-in attempts. Try again shortly."},
                                status_code=429, headers={"Retry-After": str(decision.retry_after)})
        attempt = auth.new_login()
        redirect_uri = f"{public_base(request)}/api/auth/callback"
        resp = RedirectResponse(auth.authorize_url(web.google_client_id, redirect_uri, attempt),
                                status_code=302)
        resp.set_cookie(STATE_COOKIE, states.dumps(attempt, auth.STATE_MAX_AGE),
                        max_age=auth.STATE_MAX_AGE, httponly=True, samesite="lax",
                        secure=cookie_secure(request), path="/api/auth")
        return resp

    def back_home(error: str = "") -> RedirectResponse:
        resp = RedirectResponse("/" + (f"?auth_error={quote(error)}" if error else ""),
                                status_code=302)
        resp.delete_cookie(STATE_COOKIE, path="/api/auth")
        return resp

    @app.get("/api/auth/callback")
    async def callback(request: Request):
        q = request.query_params
        attempt = states.loads(request.cookies.get(STATE_COOKIE))
        if q.get("error"):  # e.g. access_denied: not a test user, or cancelled
            return back_home(q["error"][:40])
        if not attempt or not hmac.compare_digest(q.get("state", ""), attempt.get("state", "")):
            return back_home("expired")  # stale tab, replayed link, or forged request
        if not signin_ready or not q.get("code"):
            return back_home("failed")
        try:
            tokens = await run_in_threadpool(
                auth.exchange_code, q["code"], web.google_client_id, web.google_client_secret,
                f"{public_base(request)}/api/auth/callback", attempt["verifier"])
            user = auth.user_from_id_token(tokens.get("id_token", ""), web.google_client_id,
                                           attempt["nonce"])
        except AuthError as e:
            log.warning("sign-in failed: %s", e)
            return back_home("failed")
        log.info("signed in: %s", user.email)
        resp = back_home()
        resp.set_cookie(SESSION_COOKIE, sessions.dumps(user.to_session(),
                                                       web.session_days * 86400),
                        max_age=web.session_days * 86400, httponly=True, samesite="lax",
                        secure=cookie_secure(request), path="/")
        return resp

    @app.get("/api/demo")
    def demo_status(request: Request):
        """Public: whether the sign-in page should offer "Try the demo"."""
        return {"available": demo_available(request)}

    @app.post("/api/auth/demo")
    def start_demo(request: Request):
        if not demo_available(request):
            return JSONResponse({"detail": "The demo isn't available right now."},
                                status_code=404)
        decision = login_limiter.check(client_key(request, web.trust_proxy_headers))
        if not decision.allowed:
            return JSONResponse({"detail": "Too many attempts. Try again shortly."},
                                status_code=429, headers={"Retry-After": str(decision.retry_after)})
        resp = JSONResponse({"ok": True})
        max_age = web.demo_session_hours * 3600
        resp.set_cookie(SESSION_COOKIE, sessions.dumps(User.guest().to_session(), max_age),
                        max_age=max_age, httponly=True, samesite="lax",
                        secure=cookie_secure(request), path="/")
        return resp

    @app.post("/api/auth/logout")
    def logout(request: Request):
        resp = JSONResponse({"ok": True})
        resp.delete_cookie(SESSION_COOKIE, path="/")
        return resp

    @app.get("/api/me")
    def me(request: Request):
        user = require_user(request)
        if user.demo and not web.demo_enabled:
            raise HTTPException(401, "Please sign in.")
        return {"email": user.email, "name": user.name, "demo": user.demo}

    @app.get("/api/info")
    def info(request: Request):
        user, ws = workspace(request)
        return {
            "title": "Document Assistant",
            "version": __version__,
            "user": {"email": user.email, "name": user.name, "demo": user.demo},
            "documents": [d["name"] for d in ws.library.list() if not d["error"]],
            "chat_model": ws.bot.settings.chat_model,
            "embedding_model": ws.bot.settings.embedding_model,
            "chunks": ws.bot.store.count(),
            "max_question_chars": web.max_question_chars,
            "suggestions": request.app.state.users.demo_suggestions() if user.demo else [],
            "sync_error": ws.sync_error,
        }

    # ------------------------------------------------------------ document library

    def library_state(ws: Workspace, read_only: bool = False) -> dict:
        return {
            "read_only": read_only,
            "documents": ws.library.list(),
            "chunks": ws.bot.store.count(),
            "accepted": sorted(ACCEPTED_EXTS),
            "max_upload_mb": web.max_upload_mb,
            "max_docs": web.max_user_docs,
            "max_user_mb": web.max_user_mb,
            "used_bytes": ws.library.used_bytes(),
            "sync_error": ws.sync_error,
        }

    @app.get("/api/documents")
    def list_documents(request: Request):
        user, ws = workspace(request)
        return library_state(ws, read_only=user.demo)

    @app.post("/api/documents")
    async def upload_documents(request: Request):
        # Sign-in and size are checked before the body is read, so anonymous clients can't
        # make the server spool large uploads to disk.
        user, ws = owner_workspace(request)
        limit = web.max_upload_mb * 1024 * 1024
        try:
            length = int(request.headers.get("content-length", ""))
        except ValueError:
            return JSONResponse({"detail": "Content-Length is required."}, status_code=411)
        if length > limit:
            return JSONResponse({"detail": f"Uploads are limited to {web.max_upload_mb} MB "
                                           "per request."}, status_code=413)
        try:
            form = await request.form(max_files=web.max_upload_files, max_fields=10)
        except Exception:  # malformed multipart, too many files
            return JSONResponse({"detail": "Could not read the upload (send multipart "
                                           f"'files', at most {web.max_upload_files})."},
                                status_code=400)
        try:
            files = [f for f in form.getlist("files") if hasattr(f, "read")]
            if not files:
                return JSONResponse({"detail": "No files were uploaded."}, status_code=400)
            results = []
            for f in files:
                data = await f.read()
                for r in await run_in_threadpool(ws.library.add, f.filename or "document", data):
                    results.append(r.to_dict())
                    log.info("upload by %s: %s %s %s", user.email, r.name, r.status, r.message)
        finally:
            await form.close()
        return {"results": results, **library_state(ws)}

    MEDIA_TYPES = {
        ".pdf": "application/pdf",
        ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        ".xlsm": "application/vnd.ms-excel.sheet.macroEnabled.12",
        ".doc": "application/msword",
        ".xls": "application/vnd.ms-excel",
    }

    @app.get("/api/documents/{name}/file")
    def document_file(name: str, request: Request):
        """The original file, from the caller's own library only (demo guests: the demo
        library). PDFs open inline for the citation viewer; other types download."""
        _, ws = workspace(request)
        wanted = safe_name(name)
        path = next((p for p in supported_files(ws.library.docs_dir) if p.name == wanted), None)
        if path is None:
            return JSONResponse({"detail": "No such document."}, status_code=404)
        ext = path.suffix.lower()
        return FileResponse(path, media_type=MEDIA_TYPES.get(ext, "application/octet-stream"),
                            filename=path.name,
                            content_disposition_type="inline" if ext == ".pdf" else "attachment",
                            headers={"Cache-Control": "private, no-store"})

    @app.delete("/api/documents/{name}")
    def delete_document(name: str, request: Request):
        user, ws = owner_workspace(request)
        if not ws.library.remove(name):
            return JSONResponse({"detail": "No such document."}, status_code=404)
        log.info("deleted by %s: %s", user.email, name)
        return library_state(ws)

    @app.post("/api/chat")
    def chat(body: ChatRequest, request: Request):
        user, ws = workspace(request)
        message = body.message.strip()
        if not message:
            return JSONResponse({"detail": "Please enter a question."}, status_code=422)
        if len(message) > web.max_question_chars:
            return JSONResponse(
                {"detail": f"Questions are limited to {web.max_question_chars} characters."},
                status_code=422)

        decision = budget.check()
        if not decision.allowed:
            return JSONResponse({"detail": decision.reason}, status_code=503,
                                headers={"Retry-After": str(decision.retry_after)})
        if user.demo:
            decision = demo_limiter.check(f"demo:{client_key(request, web.trust_proxy_headers)}")
        else:
            decision = limiter.check(f"user:{user.id}")  # per account, not per IP
        if not decision.allowed:
            return JSONResponse({"detail": decision.reason}, status_code=429,
                                headers={"Retry-After": str(decision.retry_after)})

        bot: RAGChatbot = ws.bot
        history = [m.model_dump() for m in body.history]
        return StreamingResponse(
            _stream(bot, budget, message, history),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.api_route("/api/{path:path}", methods=["GET", "POST", "DELETE", "PUT", "PATCH"],
                   include_in_schema=False)
    def api_not_found(path: str):  # unknown API paths must not fall through to the UI
        return Response(status_code=404)

    if serve_frontend and FRONTEND_DIST.is_dir():
        app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="frontend")

    return app


def _stream(bot: RAGChatbot, budget: DailyBudget, message: str,
            history: list[dict]) -> Iterator[str]:
    streamed_chars = 0
    finished = False
    try:
        for event in bot.ask_stream(message, history):
            if event["type"] == "token":
                streamed_chars += len(event["text"])
            elif event["type"] == "done":
                finished = True
                m = event["metrics"]
                cost = budget.record(m.get("prompt_tokens", 0), m.get("completion_tokens", 0))
                if event["error"]:
                    log.warning("chat error: %s", event["error"])
                    event = {**event, "error": "upstream_error"}  # don't leak internals
                event = {**event, "metrics": {k: m.get(k) for k in (
                    "latency_s", "retrieval_s", "generation_s", "retrieved_chunks",
                    "top_similarity", "total_tokens")} | {"cost_usd": round(cost, 6)}}
            yield sse(event)
    finally:
        if not finished:  # client disconnected mid-answer: record a conservative estimate
            budget.record(2500, streamed_chars // 3)


app = create_app()
