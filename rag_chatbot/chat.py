"""The RAG chat engine. UI-agnostic: the CLI, the eval harness and the web API all use it.

`ask_stream()` is the single code path; it yields events so a web client can render the
answer token by token. `ask()` just collects the stream into a `ChatResult`.

Event types:
    {"type": "meta",  "standalone_question": str, "sources": [Source dict, ...]}
    {"type": "token", "text": str}
    {"type": "done",  "answer": str, "refused": bool, "error": str | None, "metrics": dict}
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field

from .config import Settings
from .llm import ChatCompletion, LLMBackend
from .prompts import (
    CONDENSE_PROMPT,
    REFUSAL,
    SOURCE_TEMPLATE,
    SPLIT_PROMPT,
    SYSTEM_PROMPT,
    USER_TEMPLATE,
)
from .vectorstore import RetrievedChunk, VectorStore

MAX_QUERIES = 3

# Cheap gate for the split call: a second question mark, ", and which/what/how...", or words
# that ask about several things at once. Plain "X and Y" (one topic) doesn't trigger it.
_MULTI_PART = re.compile(
    r"\?.+\?|\band\s+(what|which|how|why|who|where|when|whether|is|are|does|do|did|can"
    r"|under what|in what)\b|\b(both|each|respectively|compare|comparison|versus|vs\.?)\b",
    re.I | re.S)


def looks_multi_part(question: str) -> bool:
    return bool(_MULTI_PART.search(question))


SEARCH_FAILED = "Sorry, I couldn't search the documents right now. Please try again."
LLM_FAILED = "Sorry, the language model request failed. Please try again."


@dataclass
class Source:
    n: int
    citation: str
    section: str
    pages: str
    similarity: float
    text: str
    document: str = ""  # file name the passage came from
    location: str = ""  # "p. 12", "rows 4–9" or "" (no page numbers, e.g. Word)
    pdf_pages: str = ""  # 1-based physical PDF pages, "54,55" ("" if unknown / not a PDF)


@dataclass
class ChatResult:
    answer: str
    sources: list[Source] = field(default_factory=list)
    standalone_question: str = ""
    refused: bool = False
    error: str | None = None
    metrics: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def format_sources(chunks: list[RetrievedChunk]) -> str:
    return "\n\n".join(
        SOURCE_TEMPLATE.format(n=i, citation=c.citation, text=c.text)
        for i, c in enumerate(chunks, 1)
    )


def is_refusal(text: str) -> bool:
    t = text.strip().lower()
    return t.startswith("i don't know") or t.startswith("i don’t know")


class RAGChatbot:
    def __init__(self, settings: Settings, llm: LLMBackend, store: VectorStore):
        self.settings = settings
        self.llm = llm
        self.store = store

    # ------------------------------------------------------------------ helpers
    def _trim_history(self, history: list[dict] | None) -> list[dict]:
        if not history:
            return []
        msgs = [
            {"role": m["role"], "content": str(m.get("content", ""))}
            for m in history
            if m.get("role") in ("user", "assistant")
        ]
        return msgs[-2 * self.settings.max_history_turns :]

    def condense(self, question: str, history: list[dict]) -> tuple[str, ChatCompletion | None]:
        """Turn a follow-up ("what about the other one?") into a standalone query."""
        if not history:
            return question, None
        convo = "\n".join(f"{m['role']}: {m['content'][:600]}" for m in history)
        out = self.llm.chat(
            [{"role": "user", "content": CONDENSE_PROMPT.format(history=convo, question=question)}],
            temperature=0,
        )
        return (out.text.strip() or question), out

    def split(self, question: str) -> tuple[list[str], ChatCompletion | None]:
        """Search queries for a question: itself, or one per part if it asks for several
        things. Never raises: on any problem the question is searched as it is."""
        if self.settings.multi_query == "off" or not looks_multi_part(question):
            return [question], None
        try:
            out = self.llm.chat([{"role": "user", "content": SPLIT_PROMPT.format(
                question=question, max_queries=MAX_QUERIES)}], temperature=0, json_mode=True)
            queries = [str(q).strip()[:300] for q in json.loads(out.text)["queries"]
                       if str(q).strip()]
        except Exception:  # noqa: BLE001  (a bad split must never break answering)
            return [question], None
        unique = list(dict.fromkeys(queries))[:MAX_QUERIES]
        return (unique or [question]), out

    # --------------------------------------------------------------------- main
    def ask_stream(self, question: str, history: list[dict] | None = None) -> Iterator[dict]:
        question = (question or "").strip()
        if not question:
            yield {"type": "meta", "standalone_question": "", "sources": []}
            yield {"type": "done", "answer": "Please enter a question.", "refused": True,
                   "error": None, "metrics": {}}
            return

        t0 = time.perf_counter()
        m: dict = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0,
                   "condense_tokens": 0}
        history = self._trim_history(history)

        def done(answer, refused=False, error=None):
            m["latency_s"] = round(time.perf_counter() - t0, 3)
            m["total_tokens"] = m["prompt_tokens"] + m["completion_tokens"]
            return {"type": "done", "answer": answer, "refused": refused, "error": error,
                    "metrics": m}

        # 1) condense + retrieve
        try:
            standalone, c = self.condense(question, history)
            if c:
                m["condense_tokens"] = c.total_tokens
                m["prompt_tokens"] += c.prompt_tokens
                m["completion_tokens"] += c.completion_tokens
            t1 = time.perf_counter()
            queries, sp = self.split(standalone)
            if sp:
                m["split_tokens"] = sp.total_tokens
                m["prompt_tokens"] += sp.prompt_tokens
                m["completion_tokens"] += sp.completion_tokens
            m["queries"] = len(queries)
            chunks = self.store.search_many(queries, usage=m)  # a reranker adds tokens
            t2 = time.perf_counter()
        except Exception as e:  # network / API / DB failure -> report, don't crash
            yield {"type": "meta", "standalone_question": question, "sources": []}
            yield done(SEARCH_FAILED, error=f"{type(e).__name__}: {e}")
            return

        m.update(retrieval_s=round(t2 - t1, 3), retrieved_chunks=len(chunks),
                 top_similarity=chunks[0].similarity if chunks else None)
        sources = [
            Source(i, ch.citation, ch.metadata.get("section", ""),
                   ch.metadata.get("page_range", ""), ch.similarity, ch.text,
                   ch.document, ch.location, ch.metadata.get("pdf_pages", ""))
            for i, ch in enumerate(chunks, 1)
        ]
        yield {"type": "meta", "standalone_question": standalone,
               "sources": [asdict(s) for s in sources]}

        # 2) nothing relevant enough -> refuse without spending an LLM call
        if not chunks:
            yield {"type": "token", "text": REFUSAL}
            yield done(REFUSAL, refused=True)
            return

        # 3) generate
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, *history, {
            "role": "user",
            "content": USER_TEMPLATE.format(sources=format_sources(chunks), question=standalone),
        }]
        parts: list[str] = []
        try:
            for piece in self.llm.chat_stream(messages, temperature=self.settings.temperature):
                if isinstance(piece, ChatCompletion):  # final usage summary
                    m["prompt_tokens"] += piece.prompt_tokens
                    m["completion_tokens"] += piece.completion_tokens
                else:
                    parts.append(piece)
                    yield {"type": "token", "text": piece}
        except Exception as e:
            partial = "".join(parts)
            yield done(partial + ("\n\n" if partial else "") + LLM_FAILED,
                       error=f"{type(e).__name__}: {e}")
            return

        m["generation_s"] = round(time.perf_counter() - t2, 3)
        answer = "".join(parts).strip()
        yield done(answer, refused=is_refusal(answer))

    def ask(self, question: str, history: list[dict] | None = None) -> ChatResult:
        res = ChatResult(answer="")
        sources: list[Source] = []
        for ev in self.ask_stream(question, history):
            if ev["type"] == "meta":
                res.standalone_question = ev["standalone_question"]
                sources = [Source(**s) for s in ev["sources"]]
            elif ev["type"] == "done":
                res.answer, res.refused = ev["answer"], ev["refused"]
                res.error, res.metrics = ev["error"], ev["metrics"]
        res.sources = [] if res.refused else sources
        return res


def build_chatbot(settings: Settings | None = None, *, ensure_index: bool = True) -> RAGChatbot:
    """Wire up real dependencies. Builds the index on first use if needed."""
    from .config import get_settings
    from .llm import LLMClient

    settings = settings or get_settings()
    llm = LLMClient(settings)
    store = VectorStore(settings, llm)
    if ensure_index and not store.is_current():
        store.build()
    return RAGChatbot(settings, llm, store)
