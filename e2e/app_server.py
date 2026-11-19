"""The real web app, offline, for the Playwright end-to-end tests.

    npm --prefix frontend run build
    python -m uvicorn e2e.app_server:app --port 8765

Same FastAPI app and React build as production, but the LLM is the tests' FakeLLM
(deterministic bag-of-words embeddings, scripted answers), so it needs no API key. A
temporary demo library holds one small PDF whose page 2 has the cited text.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from rag_chatbot.config import Settings
from server.app import create_app
from server.settings import WebSettings
from server.users import UserRegistry
from tests.conftest import FakeLLM, write_pdf

ANSWER = "The Personal Gateway connects data on your local computer to the cloud service [1]."
SUGGESTION = "What does the Personal Gateway do?"


class E2ELLM(FakeLLM):
    """Answers every question the same way, with a citation."""

    def chat(self, messages, *, temperature=0.0, json_mode=False, model=None):
        self.replies = [ANSWER]
        return super().chat(messages, temperature=temperature, json_mode=json_mode, model=model)

    def chat_stream(self, messages, *, temperature=0.0):
        self.replies = [ANSWER]
        return super().chat_stream(messages, temperature=temperature)


def build_app():
    root = Path(tempfile.mkdtemp(prefix="rag-e2e-"))
    demo = root / "docs" / "demo"
    demo.mkdir(parents=True)
    write_pdf(demo / "gateway-guide.pdf", [
        "Gateway guide",
        "The Personal Gateway connects data on your local computer to the cloud service, "
        "so reports stay up to date. " * 3,  # long enough to be kept as a chunk
    ])
    (demo / "suggestions.txt").write_text(SUGGESTION + "\n")
    settings = Settings(api_key="e2e-offline", docs_dir=root / "docs",
                        persist_dir=root / "index", min_similarity=0.1)
    registry = UserRegistry(settings, E2ELLM())
    web = WebSettings(session_secret="e2e-session-secret-0123456789abcdef", demo_enabled=True,
                      google_client_id="", google_client_secret="", public_url="",
                      cors_origins=[], trust_proxy_headers=False,
                      demo_rate_per_minute=100, demo_rate_per_day=1000, state_db="")
    return create_app(lambda: registry, web)


app = build_app()
