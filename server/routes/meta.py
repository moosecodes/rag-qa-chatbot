"""Health check and the app info the UI shows (version, model, documents)."""

from __future__ import annotations

from fastapi import APIRouter, Request

from rag_chatbot import __version__

from ..context import ctx, registry, workspace

router = APIRouter(prefix="/api")


@router.get("/health")
def health():
    """Public. The version lets a deploy check that the new build is the one serving."""
    return {"status": "ok", "version": __version__}


@router.get("/info")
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
        "max_question_chars": ctx(request).web.max_question_chars,
        "suggestions": registry(request).demo_suggestions() if user.demo else [],
        "sync_error": ws.sync_error,
    }
