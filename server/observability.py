"""Request IDs and structured logs.

Every request gets an id: the caller's X-Request-ID if it looks safe, otherwise a fresh
one. It is returned in the X-Request-ID response header and attached to every log line
written while handling the request (including the streamed answer and the upload job it
starts), so one id finds everything about a request.

LOG_FORMAT=json (the Docker image's default) writes one JSON object per line for log
tools; anything else keeps the readable text format. Extra fields go in
`extra={"fields": {...}}`. Logs never include questions, answers, document text, cookies
or tokens: only ids, sizes, timings, token counts and outcomes.
"""

from __future__ import annotations

import json
import logging
import os
import re
import secrets
from contextvars import ContextVar
from datetime import UTC, datetime

request_id: ContextVar[str] = ContextVar("request_id", default="-")

_SAFE_ID = re.compile(r"^[A-Za-z0-9._-]{8,64}$")


def new_request_id(incoming: str | None) -> str:
    """The caller's id if it is a plain token (so it can't inject into logs), else new."""
    if incoming and _SAFE_ID.match(incoming):
        return incoming
    return secrets.token_hex(8)


class RequestIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id.get()
        return True


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        out = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname.lower(),
            "logger": record.name,
            "msg": record.getMessage(),
            "request_id": getattr(record, "request_id", "-"),
        }
        fields = getattr(record, "fields", None)
        if isinstance(fields, dict):
            out.update({k: v for k, v in fields.items() if k not in out})
        if record.exc_info:
            out["exc"] = self.formatException(record.exc_info)
        return json.dumps(out, ensure_ascii=False, default=str)


class TextFormatter(logging.Formatter):
    def __init__(self) -> None:
        super().__init__("%(asctime)s %(levelname)s %(name)s [%(request_id)s]: %(message)s")

    def format(self, record: logging.LogRecord) -> str:
        line = super().format(record)
        fields = getattr(record, "fields", None)
        if isinstance(fields, dict) and fields:
            line += " " + " ".join(f"{k}={v}" for k, v in fields.items())
        return line


def configure_logging(fmt: str | None = None) -> None:
    """Install one handler on the root logger (idempotent: safe to call per app)."""
    fmt = (fmt or os.environ.get("LOG_FORMAT", "text")).lower()
    root = logging.getLogger()
    handler = next((h for h in root.handlers if getattr(h, "_rag_handler", False)), None)
    if handler is None:
        handler = logging.StreamHandler()
        handler._rag_handler = True  # type: ignore[attr-defined]
        handler.addFilter(RequestIdFilter())
        root.addHandler(handler)
    handler.setFormatter(JsonFormatter() if fmt == "json" else TextFormatter())
    root.setLevel(logging.INFO)
