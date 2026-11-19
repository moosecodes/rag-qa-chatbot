"""Liveness and readiness checks, and the app info the UI shows (version, model, documents)."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from rag_chatbot import __version__

from ..context import ctx, registry, workspace

log = logging.getLogger("server")
router = APIRouter(prefix="/api")


@router.get("/health")
def health():
    """Public. The version lets a deploy check that the new build is the one serving."""
    return {"status": "ok", "version": __version__}


@router.get("/ready")
def ready(request: Request):
    """Public readiness: can this instance serve requests right now? 503 if a dependency
    it needs is down. Reports only ok/fail per check, never error details."""
    checks = {"state_db": ctx(request).db.ping()}
    try:
        users = getattr(request.app.state, "users", None)
        checks["vector_store"] = users is not None and bool(users.client.heartbeat())
    except Exception as e:  # noqa: BLE001  (any failure means not ready)
        log.warning("readiness: vector store check failed: %s", type(e).__name__)
        checks["vector_store"] = False
    ok = all(checks.values())
    return JSONResponse({"status": "ready" if ok else "not_ready", "version": __version__,
                         "checks": {k: "ok" if v else "fail" for k, v in checks.items()}},
                        status_code=200 if ok else 503)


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
