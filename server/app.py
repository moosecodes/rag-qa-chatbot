"""FastAPI web server: streams RAG answers over Server-Sent Events and serves the React UI.

    uvicorn server.app:app --reload          (dev; React dev server proxies /api here)
"""

from __future__ import annotations

import json
import logging
import os
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Callable, Iterator, Literal

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from rag_chatbot.chat import RAGChatbot, build_chatbot
from rag_chatbot.config import PROJECT_ROOT

from .limits import DailyBudget, RateLimiter

log = logging.getLogger("server")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"

SUGGESTIONS = [
    "What is the difference between Power BI Desktop and the Power BI service?",
    "How do I schedule a data refresh?",
    "What is DirectQuery and when should I avoid it?",
    "How does row-level security work?",
]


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
        # Set by Fly.io's edge, which overwrites any client-supplied value.
        if ip := request.headers.get("fly-client-ip"):
            return ip.strip()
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
    budget = DailyBudget(web.daily_budget_usd, web.price_in_per_1m, web.price_out_per_1m)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.bot = bot_factory()  # builds the index on first boot if missing
        log.info("Ready: %s chunks indexed", app.state.bot.store.count())
        yield

    app = FastAPI(title="Power BI RAG Chatbot", lifespan=lifespan, docs_url="/api/docs",
                  openapi_url="/api/openapi.json", redoc_url=None)
    app.state.limiter, app.state.budget, app.state.web = limiter, budget, web

    if web.cors_origins:
        app.add_middleware(CORSMiddleware, allow_origins=web.cors_origins,
                           allow_methods=["GET", "POST"], allow_headers=["content-type"])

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
            "title": "Power BI Documentation Assistant",
            "document": "Introducing Microsoft Power BI (Ferrari & Russo, Microsoft Press, 2016)",
            "chat_model": bot.settings.chat_model,
            "embedding_model": bot.settings.embedding_model,
            "chunks": bot.store.count(),
            "max_question_chars": web.max_question_chars,
            "suggestions": SUGGESTIONS,
        }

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
