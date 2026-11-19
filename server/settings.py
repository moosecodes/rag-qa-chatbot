"""Web-server settings (rate limits, sign-in, demo, upload caps), read from the
environment. RAG settings (models, chunking, retrieval) live in rag_chatbot.config."""

from __future__ import annotations

import os
from dataclasses import dataclass, field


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
    # --- Durable state (rate limits, spend ledger, upload jobs): a SQLite file ---
    # Empty = in memory (reset on restart). The Docker image sets /app/data/state.sqlite3.
    state_db: str = field(default_factory=lambda: os.environ.get("STATE_DB", ""))
    # Owner of documents uploaded before sign-in existed; moved to them on first sign-in.
    legacy_owner_email: str = field(
        default_factory=lambda: os.environ.get("LEGACY_OWNER_EMAIL", ""))
