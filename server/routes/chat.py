"""POST /api/chat: rate-limited, budgeted RAG answers streamed as Server-Sent Events."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from typing import Literal

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from rag_chatbot.chat import RAGChatbot

from ..context import client_key, ctx, workspace
from ..limits import DailyBudget

log = logging.getLogger("server")
router = APIRouter(prefix="/api")


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=6000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    history: list[Message] = Field(default_factory=list, max_length=20)


def sse(event: dict) -> str:
    return f"event: {event['type']}\ndata: {json.dumps(event, ensure_ascii=False)}\n\n"


@router.post("/chat")
def chat(body: ChatRequest, request: Request):
    c = ctx(request)
    user, ws = workspace(request)
    message = body.message.strip()
    if not message:
        return JSONResponse({"detail": "Please enter a question."}, status_code=422)
    if len(message) > c.web.max_question_chars:
        return JSONResponse(
            {"detail": f"Questions are limited to {c.web.max_question_chars} characters."},
            status_code=422)

    decision = c.budget.check()
    if not decision.allowed:
        return JSONResponse({"detail": decision.reason}, status_code=503,
                            headers={"Retry-After": str(decision.retry_after)})
    if user.demo:
        decision = c.demo_limiter.check(f"demo:{client_key(request, c.web.trust_proxy_headers)}")
    else:
        decision = c.limiter.check(f"user:{user.id}")  # per account, not per IP
    if not decision.allowed:
        return JSONResponse({"detail": decision.reason}, status_code=429,
                            headers={"Retry-After": str(decision.retry_after)})

    history = [m.model_dump() for m in body.history]
    return StreamingResponse(
        _stream(ws.bot, c.budget, message, history),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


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
