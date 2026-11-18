"""FastAPI web server: streams RAG answers over Server-Sent Events, manages the document
library (admin-only uploads) and serves the React UI.

    uvicorn server.app:app --reload          (dev; React dev server proxies /api here)
"""

from __future__ import annotations

import hmac
import json
import logging
import os
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Callable, Iterator, Literal

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from rag_chatbot.chat import RAGChatbot, build_chatbot
from rag_chatbot.config import PROJECT_ROOT
from rag_chatbot.library import ACCEPTED_EXTS, DocumentLibrary

from .limits import DailyBudget, RateLimiter

log = logging.getLogger("server")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"


def _env_int(name: str, default: int) -> int:
    return int(os.environ.get(name) or default)


def _env_float(name: str, default: float) -> float:
    return float(os.environ.get(name) or default)


@dataclass
class WebSettings:
    rate_per_minute: int = field(default_factory=lambda: _env_int("RATE_LIMIT_PER_MINUTE", 6))
    rate_per_day: int = field(default_factory=lambda: _env_int("RATE_LIMIT_PER_DAY", 60))
    daily_budget_usd: float = field(default_factory=lambda: _env_float("DAILY_BUDGET_USD", 1.0))
    # USD per 1M tokens for CHAT_MODEL; defaults are gpt-4o-mini list prices - verify yours.
    price_in_per_1m: float = field(default_factory=lambda: _env_float("PRICE_INPUT_PER_1M", 0.15))
    price_out_per_1m: float = field(
        default_factory=lambda: _env_float("PRICE_OUTPUT_PER_1M", 0.60))
    max_question_chars: int = field(default_factory=lambda: _env_int("MAX_QUESTION_CHARS", 500))
    trust_proxy_headers: bool = field(
        default_factory=lambda: os.environ.get("TRUST_PROXY_HEADERS", "").lower() in
        ("1", "true", "yes"))
    cors_origins: list[str] = field(default_factory=lambda: [
        o.strip() for o in os.environ.get("CORS_ORIGINS", "").split(",") if o.strip()])
    # Uploads/deletes require "Authorization: Bearer <ADMIN_TOKEN>". Unset = disabled.
    admin_token: str = field(default_factory=lambda: os.environ.get("ADMIN_TOKEN", ""))
    max_upload_mb: int = field(default_factory=lambda: _env_int("MAX_UPLOAD_MB", 100))
    max_upload_files: int = field(default_factory=lambda: _env_int("MAX_UPLOAD_FILES", 50))
    # Wrong-token attempts per client IP before it is locked out of the admin endpoints.
    admin_failures_per_hour: int = field(
        default_factory=lambda: _env_int("ADMIN_FAILURES_PER_HOUR", 10))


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


def create_app(
    bot_factory: Callable[[], RAGChatbot] = build_chatbot,
    web: WebSettings | None = None,
    serve_frontend: bool = True,
) -> FastAPI:
    web = web or WebSettings()
    limiter = RateLimiter(web.rate_per_minute, web.rate_per_day)
    # Counts only wrong admin tokens (see admin_error), per client IP.
    auth_failures = RateLimiter(0, 0, windows=((3600, web.admin_failures_per_hour, "hour"),))
    if web.admin_token and len(web.admin_token) < 16:
        log.warning("ADMIN_TOKEN is shorter than 16 characters; use a long random value")
    budget = DailyBudget(web.daily_budget_usd, web.price_in_per_1m, web.price_out_per_1m)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.bot = bot_factory()  # builds the index on first boot if missing
        app.state.library = DocumentLibrary(app.state.bot.store)
        log.info("Ready: %s chunks indexed; uploads %s", app.state.bot.store.count(),
                 "enabled" if web.admin_token else "disabled (ADMIN_TOKEN not set)")
        yield

    app = FastAPI(title="Document RAG Chatbot", lifespan=lifespan, docs_url="/api/docs",
                  openapi_url="/api/openapi.json", redoc_url=None)
    app.state.limiter, app.state.budget, app.state.web = limiter, budget, web

    if web.cors_origins:
        app.add_middleware(CORSMiddleware, allow_origins=web.cors_origins,
                           allow_methods=["GET", "POST", "DELETE"],
                           allow_headers=["content-type", "authorization"])

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        resp = await call_next(request)
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        resp.headers.setdefault("X-Frame-Options", "DENY")
        resp.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        return resp

    @app.get("/api/health")
    def health(request: Request):
        return {"status": "ok", "chunks": request.app.state.bot.store.count()}

    @app.get("/api/info")
    def info(request: Request):
        bot: RAGChatbot = request.app.state.bot
        return {
            "title": "Document Assistant",
            "documents": [d["name"] for d in request.app.state.library.list()
                          if not d["error"]],
            "chat_model": bot.settings.chat_model,
            "embedding_model": bot.settings.embedding_model,
            "chunks": bot.store.count(),
            "max_question_chars": web.max_question_chars,
            "suggestions": [],
            "uploads_enabled": bool(web.admin_token),
        }

    # ------------------------------------------------------------ document library

    def admin_error(request: Request) -> JSONResponse | None:
        """None if the request carries the admin token, else the error response."""
        if not web.admin_token:
            return JSONResponse({"detail": "Uploads are disabled on this server "
                                           "(ADMIN_TOKEN is not set)."}, status_code=403)
        key = client_key(request, web.trust_proxy_headers)
        locked = auth_failures.check(key, record=False)
        if not locked.allowed:
            return JSONResponse({"detail": "Too many wrong admin tokens. Try again later."},
                                status_code=429,
                                headers={"Retry-After": str(locked.retry_after)})
        auth = request.headers.get("authorization", "")
        token = auth[7:].strip() if auth[:7].lower() == "bearer " else ""
        if not hmac.compare_digest(token.encode(), web.admin_token.encode()):
            auth_failures.check(key)  # count the failure
            log.warning("admin auth failed from %s", key)
            return JSONResponse({"detail": "Wrong or missing admin token."}, status_code=401,
                                headers={"WWW-Authenticate": "Bearer"})
        return None

    def library_state(request: Request) -> dict:
        return {
            "documents": request.app.state.library.list(),
            "chunks": request.app.state.bot.store.count(),
            "uploads_enabled": bool(web.admin_token),
            "accepted": sorted(ACCEPTED_EXTS),
            "max_upload_mb": web.max_upload_mb,
        }

    @app.get("/api/documents")
    def list_documents(request: Request):
        return library_state(request)

    @app.get("/api/admin/check")
    def admin_check(request: Request):
        if err := admin_error(request):
            return err
        return {"ok": True}

    @app.post("/api/documents")
    async def upload_documents(request: Request):
        # Auth and size are checked before the body is read, so anonymous clients can't
        # make the server spool large uploads to disk.
        if err := admin_error(request):
            return err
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
            lib: DocumentLibrary = request.app.state.library
            results = []
            for f in files:
                data = await f.read()
                for r in await run_in_threadpool(lib.add, f.filename or "document", data):
                    results.append(r.to_dict())
                    log.info("upload %s: %s %s", r.name, r.status, r.message)
        finally:
            await form.close()
        return {"results": results, **library_state(request)}

    @app.delete("/api/documents/{name}")
    def delete_document(name: str, request: Request):
        if err := admin_error(request):
            return err
        if not request.app.state.library.remove(name):
            return JSONResponse({"detail": "No such document."}, status_code=404)
        log.info("deleted document %s", name)
        return library_state(request)

    @app.post("/api/chat")
    def chat(body: ChatRequest, request: Request):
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
        key = client_key(request, web.trust_proxy_headers)
        decision = limiter.check(key)
        if not decision.allowed:
            return JSONResponse({"detail": decision.reason}, status_code=429,
                                headers={"Retry-After": str(decision.retry_after)})

        bot: RAGChatbot = request.app.state.bot
        history = [m.model_dump() for m in body.history]
        return StreamingResponse(
            _stream(bot, budget, message, history),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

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
