"""Per-user workspaces: each signed-in user gets a private document folder and a private
Chroma collection, so nobody can see or search anyone else's documents.

    DOCS_DIR/users/<user id>/          the user's files
    CHROMA_DIR  collection user-<id>   the user's chunks (+ user-<id>.manifest.json)
    DOCS_DIR/demo/, collection demo    the shared, read-only demo library (guests)

The user id is a hash of the Google account id, so no email addresses appear on disk.
Documents from before sign-in existed (files directly in DOCS_DIR, collection
COLLECTION_NAME) are moved into the LEGACY_OWNER_EMAIL account on its first sign-in.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field

import chromadb
from chromadb.config import Settings as ChromaSettings

from rag_chatbot.chat import RAGChatbot
from rag_chatbot.config import Settings
from rag_chatbot.ingest import supported_files
from rag_chatbot.library import DocumentLibrary
from rag_chatbot.llm import LLMBackend
from rag_chatbot.vectorstore import VectorStore

from .auth import User

log = logging.getLogger("server.users")

SYNC_FAILED = ("Your documents couldn't be indexed right now because the AI service didn't "
               "accept the request. Answers may be incomplete until this is fixed; the app "
               "retries automatically.")


@dataclass
class Workspace:
    bot: RAGChatbot
    library: DocumentLibrary
    ready: bool = False
    sync_error: str = ""  # user-facing; set while the last sync attempt failed
    last_attempt: float = float("-inf")
    lock: threading.Lock = field(default_factory=threading.Lock)


class UserRegistry:
    def __init__(self, settings: Settings, llm: LLMBackend, *, legacy_owner: str = "",
                 max_docs: int = 0, max_bytes: int = 0, client=None, max_cached: int = 256,
                 retry_seconds: float = 30.0):
        self.settings = settings
        self.llm = llm
        self.legacy_owner = legacy_owner.strip().lower()
        self.max_docs, self.max_bytes = max_docs, max_bytes
        settings.persist_dir.mkdir(parents=True, exist_ok=True)
        self.client = client or chromadb.PersistentClient(
            path=str(settings.persist_dir), settings=ChromaSettings(anonymized_telemetry=False))
        self.max_cached = max_cached
        self.retry_seconds = retry_seconds
        self._spaces: OrderedDict[str, Workspace] = OrderedDict()
        self._lock = threading.Lock()

    def settings_for(self, user: User) -> Settings:
        return self._owner_settings(user.id)

    def _owner_settings(self, owner_id: str) -> Settings:
        return self.settings.with_overrides(
            docs_dir=self.settings.docs_dir / "users" / owner_id,
            collection_name=f"user-{owner_id}",
        )

    def for_owner(self, owner_id: str) -> Workspace:
        """A signed-in user's workspace by id alone (resuming their upload jobs after a
        restart, when no request carries their User). Never the demo library."""
        return self._workspace(owner_id, self._owner_settings(owner_id), legacy=False)

    def demo_settings(self) -> Settings:
        return self.settings.with_overrides(docs_dir=self.settings.docs_dir / "demo",
                                            collection_name="demo")

    def demo(self) -> Workspace:
        """The shared demo library. Filled by the operator (files copied into
        DOCS_DIR/demo/); synced once per process, so restart after changing it."""
        return self._workspace("demo", self.demo_settings(), legacy=False)

    def demo_suggestions(self) -> list[str]:
        """Optional starter questions: DOCS_DIR/demo/suggestions.txt, one per line."""
        f = self.demo_settings().docs_dir / "suggestions.txt"
        try:
            lines = f.read_text(encoding="utf-8").splitlines()
        except OSError:
            return []
        return [q.strip()[:200] for q in lines if q.strip() and not q.startswith("#")][:6]

    def get(self, user: User) -> Workspace:
        """The user's workspace, synced with their folder on first use in this process.
        A failed sync (e.g. the embedding API rejecting the key) never raises: it is recorded
        in ws.sync_error and retried at most every retry_seconds."""
        if user.demo:
            return self.demo()
        legacy = bool(self.legacy_owner) and user.email.lower() == self.legacy_owner
        return self._workspace(user.id, self.settings_for(user), legacy)

    def _workspace(self, key: str, s: Settings, legacy: bool) -> Workspace:
        with self._lock:
            ws = self._spaces.get(key)
            if ws is None:
                store = VectorStore(s, self.llm, client=self.client)
                ws = Workspace(RAGChatbot(s, self.llm, store),
                               DocumentLibrary(store, max_docs=self.max_docs,
                                               max_bytes=self.max_bytes))
                self._spaces[key] = ws
                while len(self._spaces) > self.max_cached:
                    self._spaces.popitem(last=False)
            else:
                self._spaces.move_to_end(key)
        if not ws.ready:
            # Per workspace, so one user's first sync doesn't block others. Taking the lock
            # before checking _due() makes a request that arrives mid-sync wait for it,
            # instead of seeing a half-built (empty) library.
            with ws.lock:
                if not ws.ready and self._due(ws):
                    ws.last_attempt = time.monotonic()
                    try:
                        if legacy:
                            self._adopt_legacy(ws.bot.store)
                        ws.bot.store.build(progress=None)
                    except Exception as e:  # keep serving; report instead of a 500
                        log.warning("sync failed for workspace %s: %s: %s", key,
                                    type(e).__name__, e)
                        ws.sync_error = SYNC_FAILED
                    else:
                        ws.ready, ws.sync_error = True, ""
        return ws

    def _due(self, ws: Workspace) -> bool:
        return time.monotonic() - ws.last_attempt >= self.retry_seconds

    def _adopt_legacy(self, store: VectorStore) -> None:
        """Move pre-sign-in documents into this user's folder and drop the shared index.
        They are re-embedded by the build() that follows (a few cents at most)."""
        files = supported_files(self.settings.docs_dir)
        if not files:
            return
        dest = store.settings.docs_dir
        dest.mkdir(parents=True, exist_ok=True)
        moved = 0
        for f in files:
            target = dest / f.name
            if target.exists():  # keep the user's own copy
                continue
            os.replace(f, target)
            moved += 1
        VectorStore(self.settings, self.llm, client=self.client).reset()
        log.info("moved %d legacy document(s) into the owner's private library", moved)
