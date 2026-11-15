"""Chroma vector store: idempotent indexing and thresholded retrieval.

Fixes over v0.0.1:
* Only this app's collection is ever deleted (the notebook wiped *every* collection).
* Stable, content-derived chunk IDs + upsert -> re-running ingest never duplicates.
* An ingest manifest (fingerprint of PDFs + chunking settings) lets `ensure_index`
  skip re-embedding when nothing changed.
* Cosine space + a minimum similarity threshold, so off-topic queries return nothing
  instead of the 5 "least bad" chunks.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass

import chromadb
from chromadb.config import Settings as ChromaSettings

# Chroma's anonymous usage telemetry is disabled below; also mute its logger, since some
# chromadb/posthog version combinations log "Failed to send telemetry event" regardless.
logging.getLogger("chromadb.telemetry").setLevel(logging.CRITICAL)

from .config import Settings
from .ingest import Chunk, chunk_pages, load_documents
from .llm import LLMBackend


@dataclass
class RetrievedChunk:
    id: str
    text: str
    metadata: dict
    similarity: float

    @property
    def citation(self) -> str:
        sec = self.metadata.get("section") or self.metadata.get("source", "")
        pr = self.metadata.get("page_range", "")
        return f"{sec}, p. {pr}" if pr else sec

    @property
    def pages(self) -> list[str]:
        p = self.metadata.get("pages", "")
        return p.split(",") if p else []


def _fingerprint(settings: Settings) -> str:
    h = hashlib.sha256()
    for pdf in sorted(settings.docs_dir.glob("*.pdf")):
        st = pdf.stat()
        h.update(f"{pdf.name}|{st.st_size}|{int(st.st_mtime)}".encode())
    h.update(
        f"{settings.chunk_tokens}|{settings.chunk_overlap}|{settings.min_chunk_tokens}|"
        f"{settings.embedding_model}|v2".encode()
    )
    return h.hexdigest()[:16]


class VectorStore:
    def __init__(self, settings: Settings, llm: LLMBackend, client=None):
        self.settings = settings
        self.llm = llm
        settings.persist_dir.mkdir(parents=True, exist_ok=True)
        self.client = client or chromadb.PersistentClient(
            path=str(settings.persist_dir),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._manifest_path = settings.persist_dir / f"{settings.collection_name}.manifest.json"

    # ------------------------------------------------------------------ indexing
    @property
    def collection(self):
        return self.client.get_or_create_collection(
            self.settings.collection_name, metadata={"hnsw:space": "cosine"}
        )

    def count(self) -> int:
        return self.collection.count()

    def read_manifest(self) -> dict:
        try:
            return json.loads(self._manifest_path.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            return {}

    def is_current(self) -> bool:
        m = self.read_manifest()
        return m.get("fingerprint") == _fingerprint(self.settings) and self.count() == m.get(
            "chunks"
        )

    def reset(self) -> None:
        """Delete only this app's collection."""
        names = {getattr(c, "name", c) for c in self.client.list_collections()}
        if self.settings.collection_name in names:
            self.client.delete_collection(self.settings.collection_name)
        self._manifest_path.unlink(missing_ok=True)

    def index_chunks(self, chunks: list[Chunk], progress=print) -> int:
        col = self.collection
        bs = self.settings.embed_batch_size
        for i in range(0, len(chunks), bs):
            batch = chunks[i : i + bs]
            embeddings = self.llm.embed([c.text for c in batch])
            col.upsert(
                ids=[c.id for c in batch],
                embeddings=embeddings,
                documents=[c.text for c in batch],
                metadatas=[c.metadata() for c in batch],
            )
            if progress:
                progress(f"  embedded {min(i + bs, len(chunks))}/{len(chunks)} chunks")
        # remove stale chunks (e.g. text changed) so the count matches exactly
        keep = {c.id for c in chunks}
        existing = col.get(include=[])["ids"]
        stale = [i for i in existing if i not in keep]
        if stale:
            col.delete(ids=stale)
        return col.count()

    def build(self, rebuild: bool = False, progress=print) -> dict:
        if rebuild:
            self.reset()
        elif self.is_current():
            if progress:
                progress(f"Index is up to date ({self.count()} chunks) - skipping.")
            return self.read_manifest()

        pages = load_documents(self.settings.docs_dir)
        chunks = chunk_pages(
            pages,
            self.settings.chunk_tokens,
            self.settings.chunk_overlap,
            self.settings.min_chunk_tokens,
        )
        if progress:
            progress(f"Loaded {len(pages)} pages -> {len(chunks)} chunks. Embedding...")
        n = self.index_chunks(chunks, progress)
        tokens = [c.tokens for c in chunks]
        manifest = {
            "fingerprint": _fingerprint(self.settings),
            "pages": len(pages),
            "chunks": n,
            "avg_tokens": round(sum(tokens) / len(tokens), 1),
            "min_tokens": min(tokens),
            "max_tokens": max(tokens),
            "chunk_tokens": self.settings.chunk_tokens,
            "chunk_overlap": self.settings.chunk_overlap,
            "embedding_model": self.settings.embedding_model,
        }
        self._manifest_path.write_text(json.dumps(manifest, indent=2))
        return manifest

    # ----------------------------------------------------------------- retrieval
    def search(
        self, query: str, k: int | None = None, min_similarity: float | None = None
    ) -> list[RetrievedChunk]:
        """Top-k chunks with cosine similarity >= min_similarity (may be empty)."""
        k = k or self.settings.top_k
        threshold = self.settings.min_similarity if min_similarity is None else min_similarity
        res = self.search_raw(query, k)
        return [r for r in res if r.similarity >= threshold]

    def search_raw(self, query: str, k: int) -> list[RetrievedChunk]:
        [qvec] = self.llm.embed([query])
        res = self.collection.query(
            query_embeddings=[qvec],
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )
        out = []
        for id_, doc, meta, dist in zip(
            res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
        ):
            out.append(RetrievedChunk(id_, doc, meta or {}, round(1.0 - dist, 4)))
        return out
