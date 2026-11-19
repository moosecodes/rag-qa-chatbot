"""Central configuration, loaded from environment variables (and a local .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent

load_dotenv(PROJECT_ROOT / ".env")


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name) or default


def _resolve_api_key() -> str | None:
    return _env("OPENAI_API_KEY") or None


def _resolve_base_url() -> str | None:
    # None -> the OpenAI SDK default (https://api.openai.com/v1).
    return _env("OPENAI_BASE_URL") or None


def _path(name: str, default: str) -> Path:
    p = Path(_env(name, default))
    return p if p.is_absolute() else PROJECT_ROOT / p


@dataclass(frozen=True)
class Settings:
    # --- API ---
    api_key: str | None = field(default_factory=_resolve_api_key)
    base_url: str | None = field(default_factory=_resolve_base_url)
    chat_model: str = field(default_factory=lambda: _env("CHAT_MODEL", "gpt-6-luna"))
    # Grader for `eval`. Defaults to chat_model; a stronger model avoids self-grading bias.
    judge_model: str = field(
        default_factory=lambda: _env("JUDGE_MODEL") or _env("CHAT_MODEL", "gpt-6-luna")
    )
    embedding_model: str = field(
        default_factory=lambda: _env("EMBEDDING_MODEL", "text-embedding-3-small")
    )

    # --- Storage ---
    # Uploaded documents live here (PDF, Word, Excel); the index mirrors this folder.
    docs_dir: Path = field(default_factory=lambda: _path("DOCS_DIR", "documents"))
    persist_dir: Path = field(default_factory=lambda: _path("CHROMA_DIR", "chroma_db"))
    collection_name: str = field(
        default_factory=lambda: _env("COLLECTION_NAME", "documents")
    )

    # --- Chunking ---
    # Chunks are built across page boundaries within a section, so short pages (e.g. the
    # ~330-token pages of the Power BI benchmark book) still produce full-size chunks.
    chunk_tokens: int = field(default_factory=lambda: int(_env("CHUNK_TOKENS", "400")))
    chunk_overlap: int = field(default_factory=lambda: int(_env("CHUNK_OVERLAP", "60")))
    min_chunk_tokens: int = field(
        default_factory=lambda: int(_env("MIN_CHUNK_TOKENS", "30"))
    )

    # --- Retrieval ---
    top_k: int = field(default_factory=lambda: int(_env("TOP_K", "5")))
    # Cosine similarity (1 - cosine distance). Chunks below this are discarded; if
    # nothing survives, the bot refuses without calling the LLM. Calibrate with
    # `python -m rag_chatbot eval` (it prints in-domain vs out-of-domain scores).
    min_similarity: float = field(
        default_factory=lambda: float(_env("MIN_SIMILARITY", "0.30"))
    )

    # "hybrid" (the default: BM25 keywords + embeddings, fused), "dense" (embeddings only) or
    # "hybrid_rerank" (hybrid, then the chat model reorders the candidates). "bm25" (keywords
    # only) exists for comparison.
    # Compare them with `python -m rag_chatbot eval --compare-retrieval`.
    retrieval: str = field(default_factory=lambda: _env("RETRIEVAL", "hybrid").lower())
    # Multi-part questions ("What is X, and which test compares Y?"): "auto" asks the chat
    # model to split them into up to 3 searches whose results share the top_k slots, so
    # every part gets passages (one search tends to fill all slots from one document).
    # Only questions that look multi-part pay for the small extra call. "off" disables it.
    multi_query: str = field(default_factory=lambda: _env("MULTI_QUERY", "auto").lower())
    # Candidates gathered from each retriever before fusion / reranking.
    hybrid_pool: int = field(default_factory=lambda: int(_env("HYBRID_POOL", "20")))
    rerank_candidates: int = field(
        default_factory=lambda: int(_env("RERANK_CANDIDATES", "12"))
    )

    # --- Generation ---
    temperature: float = field(default_factory=lambda: float(_env("TEMPERATURE", "0")))
    # Sent as `reasoning_effort` on every chat call. "none" turns reasoning off, which keeps
    # gpt-6-luna fast and lets it accept temperature=0. "off" omits the parameter, for models
    # that don't take it (e.g. gpt-4o-mini); with "low" or higher, set TEMPERATURE=1.
    reasoning_effort: str = field(
        default_factory=lambda: _env("REASONING_EFFORT", "none").strip().lower()
    )
    # Hard cap on answer length (cost control for the public web app).
    max_output_tokens: int = field(
        default_factory=lambda: int(_env("MAX_OUTPUT_TOKENS", "700"))
    )
    max_history_turns: int = field(
        default_factory=lambda: int(_env("MAX_HISTORY_TURNS", "3"))
    )
    embed_batch_size: int = field(
        default_factory=lambda: int(_env("EMBED_BATCH_SIZE", "100"))
    )

    def with_overrides(self, **kwargs) -> Settings:
        return replace(self, **kwargs)

    def require_api_key(self) -> str:
        if not self.api_key:
            raise RuntimeError(
                "No API key found. Copy .env.example to .env and set OPENAI_API_KEY."
            )
        return self.api_key


def get_settings(**overrides) -> Settings:
    s = Settings()
    return s.with_overrides(**overrides) if overrides else s
