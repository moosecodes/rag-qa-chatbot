"""FastAPI web server: Google sign-in, a private document library per user, RAG answers
streamed over Server-Sent Events, and the React UI.

    uvicorn server.app:app --reload          (dev; React dev server proxies /api here)

This module only wires things together: middleware, the routers in server/routes/, and the
built UI. Every /api route except health and the sign-in flow needs a signed-in user, and
every document operation is scoped to that user's own workspace (server/users.py).
"""

from __future__ import annotations

import logging
import mimetypes
import time
from collections.abc import Callable
from contextlib import asynccontextmanager
from urllib.parse import urlsplit

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from rag_chatbot.config import PROJECT_ROOT

from .context import AppContext, client_key, public_base  # noqa: F401  (re-exported)
from .observability import configure_logging, new_request_id, request_id
from .routes import auth as auth_routes
from .routes import chat as chat_routes
from .routes import documents as document_routes
from .routes import meta as meta_routes
from .settings import WebSettings
from .users import UserRegistry

__all__ = ["WebSettings", "create_app", "app"]

log = logging.getLogger("server")
access_log = logging.getLogger("server.access")
configure_logging()

QUIET_PATHS = ("/api/health", "/api/ready")  # polled by Docker and the uptime check

FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"

# For the UI's own pages. Everything is self-hosted: the only extras are data: (favicon),
# blob: (pdf.js worker/images) and inline style attributes (highlight boxes). API responses
# don't get it, so an original PDF opened in a new tab keeps the browser's own viewer.
CONTENT_SECURITY_POLICY = "; ".join([
    "default-src 'self'",
    "script-src 'self'",
    "style-src 'self' 'unsafe-inline'",
    "img-src 'self' data: blob:",
    "font-src 'self' data:",
    "connect-src 'self'",
    "worker-src 'self' blob:",
    "object-src 'none'",
    "base-uri 'self'",
    "form-action 'self'",
    "frame-ancestors 'none'",
])

# The PDF viewer's worker is an ES module (.mjs). Slim images may lack a system MIME table,
# and with X-Content-Type-Options: nosniff browsers refuse a module served as anything else.
mimetypes.add_type("text/javascript", ".mjs")


def default_registry(web: WebSettings) -> UserRegistry:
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
    factory = registry_factory or (lambda: default_registry(web))
    context = AppContext(web)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.users = users = factory()
        log.info("Ready; Google sign-in %s", "configured" if context.signin_ready else
                 "NOT configured (set GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET)")
        resumed = context.jobs.recover(lambda owner: users.for_owner(owner).library)
        if resumed:
            log.info("resumed %d upload job(s) interrupted by the last shutdown", resumed)
        yield
        context.jobs.shutdown()

    app = FastAPI(title="Document RAG Chatbot", lifespan=lifespan, docs_url="/api/docs",
                  openapi_url="/api/openapi.json", redoc_url=None)
    app.state.ctx = context
    app.state.budget = context.budget  # convenience for operators and tests

    if web.cors_origins:
        app.add_middleware(CORSMiddleware, allow_origins=web.cors_origins, allow_credentials=True,
                           allow_methods=["GET", "POST", "DELETE"],
                           allow_headers=["content-type"])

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
        else:
            resp.headers.setdefault("Content-Security-Policy", CONTENT_SECURITY_POLICY)
        return resp

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        """Outermost: give the request an id, log one line per request (method, route
        template - never the raw path, which can hold document names - status, time to
        response headers; a streamed answer is logged separately when it finishes)."""
        rid = new_request_id(request.headers.get("x-request-id"))
        token = request_id.set(rid)
        started = time.perf_counter()
        status = 500
        try:
            resp = await call_next(request)
            status = resp.status_code
            resp.headers["X-Request-ID"] = rid
            return resp
        finally:
            route = request.scope.get("route")
            path = getattr(route, "path", None) or (
                "/api/*" if request.url.path.startswith("/api/") else "/ui")
            access_log.log(
                logging.DEBUG if request.url.path in QUIET_PATHS else logging.INFO,
                "%s %s %s", request.method, path, status,
                extra={"fields": {"method": request.method, "route": path, "status": status,
                                  "duration_ms": round((time.perf_counter() - started) * 1000,
                                                       1)}})
            request_id.reset(token)

    for module in (meta_routes, auth_routes, document_routes, chat_routes):
        app.include_router(module.router)

    @app.api_route("/api/{path:path}", methods=["GET", "POST", "DELETE", "PUT", "PATCH"],
                   include_in_schema=False)
    def api_not_found(path: str):  # unknown API paths must not fall through to the UI
        return Response(status_code=404)

    if serve_frontend and FRONTEND_DIST.is_dir():
        app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="frontend")

    return app


app = create_app()
