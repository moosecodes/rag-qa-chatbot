"""POST /api/chat: rate-limited, budgeted RAG answers streamed as Server-Sent Events."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from typing import Literal

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from rag_chatbot.chat import MAX_QUERIES, RAGChatbot, looks_multi_part
from rag_chatbot.config import Settings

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

    history = [m.model_dump() for m in body.history]
    # Hold the worst-case cost first, so simultaneous questions can't overshoot the cap.
    estimate = c.budget.cost(*worst_case_tokens(ws.bot.settings, message, history))
    decision, reservation = c.budget.reserve(estimate)
    if not decision.allowed:
        log.info("chat refused: budget", extra={"fields": {"reason": decision.reason}})
        return JSONResponse({"detail": decision.reason}, status_code=503,
                            headers={"Retry-After": str(decision.retry_after)})
    if user.demo:
        decision = c.demo_limiter.check(f"demo:{client_key(request, c.web.trust_proxy_headers)}")
    else:
        decision = c.limiter.check(f"user:{user.id}")  # per account, not per IP
    if not decision.allowed:
        c.budget.release(reservation)
        log.info("chat refused: rate limit",
                 extra={"fields": {"demo": user.demo, "retry_after": decision.retry_after}})
        return JSONResponse({"detail": decision.reason}, status_code=429,
                            headers={"Retry-After": str(decision.retry_after)})

    return StreamingResponse(
        _stream(ws.bot, c.budget, reservation, message, history),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def worst_case_tokens(s: Settings, message: str, history: list[dict]) -> tuple[int, int]:
    """(prompt, completion) tokens a question can cost at most, from what it will send:
    system prompt, top_k full-size chunks, the kept history, plus the condense, split and
    rerank calls when they apply. Deliberately generous (~3 characters per token)."""
    kept = history[-2 * s.max_history_turns:]
    prompt = 700 + int(s.top_k * s.chunk_tokens * 1.15) + len(message) // 3
    prompt += sum(len(m["content"]) for m in kept) // 3
    completion = s.max_output_tokens
    if kept:  # condensing the follow-up into a standalone question
        prompt += 300 + sum(min(len(m["content"]), 600) for m in kept) // 3
        completion += 120
    searches = 1
    if s.multi_query != "off" and looks_multi_part(message):  # the split call, then 1-3 searches
        prompt += 400 + len(message) // 3
        completion += 150
        searches = MAX_QUERIES
    if s.retrieval == "hybrid_rerank":  # one rerank call per search
        prompt += searches * (300 + s.rerank_candidates * 300)
        completion += searches * 25 * s.rerank_candidates
    return prompt, completion


def _stream(bot: RAGChatbot, budget: DailyBudget, reservation: str, message: str,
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
                cost = budget.settle(reservation, m.get("prompt_tokens", 0),
                                     m.get("completion_tokens", 0))
                log.info("chat answered", extra={"fields": {
                    "refused": event["refused"], "error": bool(event["error"]),
                    "latency_s": m.get("latency_s"), "retrieval_s": m.get("retrieval_s"),
                    "generation_s": m.get("generation_s"),
                    "prompt_tokens": m.get("prompt_tokens", 0),
                    "completion_tokens": m.get("completion_tokens", 0),
                    "cost_usd": round(cost, 6), "retrieval": bot.settings.retrieval}})
                if event["error"]:
                    log.warning("chat error: %s", event["error"])
                    event = {**event, "error": "upstream_error"}  # don't leak internals
                event = {**event, "metrics": {k: m.get(k) for k in (
                    "latency_s", "retrieval_s", "generation_s", "retrieved_chunks",
                    "top_similarity", "total_tokens")} | {"cost_usd": round(cost, 6)}}
            yield sse(event)
    finally:
        if not finished:  # client disconnected mid-answer: charge a conservative estimate
            budget.settle(reservation, 2500, streamed_chars // 3)
            log.info("chat stream closed early",
                     extra={"fields": {"streamed_chars": streamed_chars}})
