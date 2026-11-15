"""The RAG chat engine. UI-agnostic: the CLI uses it now and the web app will reuse it."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

from .config import Settings
from .llm import LLMBackend
from .prompts import (
    CONDENSE_PROMPT,
    REFUSAL,
    SOURCE_TEMPLATE,
    SYSTEM_PROMPT,
    USER_TEMPLATE,
)
from .vectorstore import RetrievedChunk, VectorStore


@dataclass
class Source:
    n: int
    citation: str
    section: str
    pages: str
    similarity: float
    text: str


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
        msgs = [m for m in history if m.get("role") in ("user", "assistant")]
        return msgs[-2 * self.settings.max_history_turns :]

    def condense(self, question: str, history: list[dict]) -> tuple[str, int]:
        """Turn a follow-up ("what about the other one?") into a standalone query."""
        if not history:
            return question, 0
        convo = "\n".join(f"{m['role']}: {m['content'][:600]}" for m in history)
        out = self.llm.chat(
            [{"role": "user", "content": CONDENSE_PROMPT.format(history=convo, question=question)}],
            temperature=0,
        )
        return (out.text.strip() or question), out.total_tokens

    # --------------------------------------------------------------------- main
    def ask(self, question: str, history: list[dict] | None = None) -> ChatResult:
        question = (question or "").strip()
        if not question:
            return ChatResult(answer="Please enter a question.", refused=True)

        t0 = time.perf_counter()
        metrics: dict = {"condense_tokens": 0, "prompt_tokens": 0, "completion_tokens": 0}
        history = self._trim_history(history)

        try:
            standalone, metrics["condense_tokens"] = self.condense(question, history)
            t1 = time.perf_counter()
            chunks = self.store.search(standalone)
            t2 = time.perf_counter()
        except Exception as e:  # network / API / DB failure -> report, don't crash
            return ChatResult(
                answer="Sorry, I couldn't search the documentation right now.",
                error=f"{type(e).__name__}: {e}",
                metrics={"latency_s": round(time.perf_counter() - t0, 3)},
            )

        metrics.update(
            retrieval_s=round(t2 - t1, 3),
            retrieved_chunks=len(chunks),
            top_similarity=chunks[0].similarity if chunks else None,
        )
        sources = [
            Source(i, c.citation, c.metadata.get("section", ""),
                   c.metadata.get("page_range", ""), c.similarity, c.text)
            for i, c in enumerate(chunks, 1)
        ]

        # Nothing relevant enough -> refuse without spending an LLM call.
        if not chunks:
            metrics["latency_s"] = round(time.perf_counter() - t0, 3)
            return ChatResult(REFUSAL, [], standalone, refused=True, metrics=metrics)

        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages += history
        messages.append(
            {
                "role": "user",
                "content": USER_TEMPLATE.format(sources=format_sources(chunks), question=standalone),
            }
        )

        try:
            out = self.llm.chat(messages, temperature=self.settings.temperature)
        except Exception as e:
            metrics["latency_s"] = round(time.perf_counter() - t0, 3)
            return ChatResult(
                answer="Sorry, the language model request failed. Please try again.",
                sources=sources,
                standalone_question=standalone,
                error=f"{type(e).__name__}: {e}",
                metrics=metrics,
            )

        t3 = time.perf_counter()
        metrics.update(
            generation_s=round(t3 - t2, 3),
            latency_s=round(t3 - t0, 3),
            prompt_tokens=out.prompt_tokens,
            completion_tokens=out.completion_tokens,
            total_tokens=out.total_tokens + metrics["condense_tokens"],
        )
        refused = is_refusal(out.text)
        return ChatResult(
            answer=out.text,
            sources=[] if refused else sources,
            standalone_question=standalone,
            refused=refused,
            metrics=metrics,
        )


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
