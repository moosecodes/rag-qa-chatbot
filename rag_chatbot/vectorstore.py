"""Chroma vector store: idempotent indexing and thresholded retrieval.

Fixes over v0.0.1:
* Only this app's collection is ever deleted (the notebook wiped *every* collection).
* Stable, content-derived chunk IDs + upsert -> re-running ingest never duplicates.
* An ingest manifest (fingerprint of PDFs + chunking settings) lets `ensure_index`
  skip re-embedding when nothing changed.
* Cosine space + a minimum similarity threshold, so off-topic queries return nothing
  instead of the 5 "least bad" chunks.

Documents are indexed one file at a time (`add_document` / `remove_document`), and the
manifest records a fingerprint per file, so `build()` only re-embeds files that changed.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings

# Chroma's anonymous usage telemetry is disabled below; also mute its logger, since some
# chromadb/posthog version combinations log "Failed to send telemetry event" regardless.
logging.getLogger("chromadb.telemetry").setLevel(logging.CRITICAL)

from .config import Settings
from .hybrid import BM25, llm_rerank, rrf
from .ingest import Chunk, DocumentError, chunk_pages, load_file, supported_files
from .llm import LLMBackend

log = logging.getLogger(__name__)

# on_embedded(done, total): chunks of the current document embedded so far.
EmbedProgress = Callable[[int, int], None]


@dataclass
class RetrievedChunk:
    id: str
    text: str
    metadata: dict
    similarity: float

    @property
    def document(self) -> str:
        return self.metadata.get("source", "")

    @property
    def location(self) -> str:
        """'p. 12', 'rows 4–9' or '' (Word files have no page numbers)."""
        pr = self.metadata.get("page_range", "")
        if not pr:
            return ""
        unit = self.metadata.get("unit", "page")
        if unit == "row":
            return f"{'rows' if '–' in pr else 'row'} {pr}"
        return f"p. {pr}"

    @property
    def citation(self) -> str:
        """'report.pdf · Chapter 1: Intro, p. 12' (parts that are missing are left out)."""
        doc, sec, loc = self.document, self.metadata.get("section", ""), self.location
        head = " · ".join(x for x in (doc, sec) if x)
        return f"{head}, {loc}" if loc and head else head or loc

    @property
    def pages(self) -> list[str]:
        p = self.metadata.get("pages", "")
        return p.split(",") if p else []


def _settings_key(settings: Settings) -> str:
    return (f"{settings.chunk_tokens}|{settings.chunk_overlap}|{settings.min_chunk_tokens}|"
            f"{settings.embedding_model}|v3")


def _file_fingerprint(path: Path, settings: Settings) -> str:
    st = path.stat()
    h = hashlib.sha256(f"{path.name}|{st.st_size}|{int(st.st_mtime)}|".encode())
    h.update(_settings_key(settings).encode())
    return h.hexdigest()[:16]


def _fingerprint(settings: Settings) -> str:
    h = hashlib.sha256()
    for f in supported_files(settings.docs_dir):
        h.update(_file_fingerprint(f, settings).encode())
    h.update(_settings_key(settings).encode())
    return h.hexdigest()[:16]


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


# Chroma's get_or_create_collection isn't atomic: two threads creating the same new
# collection at once can both try to insert it (UniqueConstraintError). Creation is rare,
# so one process-wide lock is enough.
_CREATE_LOCK = threading.Lock()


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
        # Serializes index writes (uploads, deletes, builds); searches don't take it.
        self.write_lock = threading.RLock()
        self._bm25: tuple[int, BM25] | None = None  # (hash of chunk ids, index)
        self._bm25_lock = threading.Lock()

    # ------------------------------------------------------------------ indexing
    @property
    def collection(self):
        with _CREATE_LOCK:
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

    def _upsert(self, chunks: list[Chunk], progress=print,
                on_embedded: EmbedProgress | None = None) -> None:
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
            done = min(i + bs, len(chunks))
            if progress:
                progress(f"  embedded {done}/{len(chunks)} chunks")
            if on_embedded:
                on_embedded(done, len(chunks))

    def index_chunks(self, chunks: list[Chunk], progress=print) -> int:
        """Make the collection contain exactly `chunks` (stale chunks are deleted)."""
        col = self.collection
        self._upsert(chunks, progress)
        keep = {c.id for c in chunks}
        existing = col.get(include=[])["ids"]
        stale = [i for i in existing if i not in keep]
        if stale:
            col.delete(ids=stale)
        return col.count()

    # --------------------------------------------------------- per-document ops
    def chunk_file(self, path: Path, source: str | None = None) -> tuple[int, list[Chunk]]:
        """(pages, chunks) for one file. Raises DocumentError if it yields no text."""
        pages = load_file(path, source)
        chunks = chunk_pages(pages, self.settings.chunk_tokens, self.settings.chunk_overlap,
                             self.settings.min_chunk_tokens)
        if not chunks:
            raise DocumentError("no extractable text (a scanned PDF needs OCR first)")
        return len(pages), chunks

    def _ids_for(self, source: str) -> list[str]:
        return self.collection.get(where={"source": source}, include=[])["ids"]

    def _replace_source(self, source: str, chunks: list[Chunk], progress=None,
                        on_embedded: EmbedProgress | None = None) -> None:
        """Embed the new chunks first, then drop the old ones, so a failed embedding
        leaves the previous version of the document searchable."""
        self._upsert(chunks, progress, on_embedded)
        keep = {c.id for c in chunks}
        stale = [i for i in self._ids_for(source) if i not in keep]
        if stale:
            self.collection.delete(ids=stale)

    def add_document(self, path: Path, source: str | None = None, progress=None,
                     on_embedded: EmbedProgress | None = None) -> dict:
        """Index (or re-index) one file. `source` is the document name to store, when
        `path` is a temporary copy. `on_embedded(done, total)` reports chunks embedded so
        far. Returns the document's manifest entry."""
        source = source or path.name
        n_pages, chunks = self.chunk_file(path, source)
        if on_embedded:
            on_embedded(0, len(chunks))
        with self.write_lock:
            self._replace_source(source, chunks, progress, on_embedded)
            entry = {"pages": n_pages, "chunks": len(chunks),
                     "tokens": sum(c.tokens for c in chunks), "indexed_at": _now()}
            m = self.read_manifest()
            m.setdefault("documents", {})[source] = entry
            self._write_manifest(m)
        return entry

    def finalize_document(self, final_path: Path) -> None:
        """Record the fingerprint once an uploaded file sits at its final path."""
        with self.write_lock:
            m = self.read_manifest()
            doc = m.get("documents", {}).get(final_path.name)
            if doc is not None:
                doc["fingerprint"] = _file_fingerprint(final_path, self.settings)
                doc["bytes"] = final_path.stat().st_size
                self._write_manifest(m)

    def remove_document(self, source: str) -> int:
        """Delete one document's chunks. Returns how many were removed."""
        with self.write_lock:
            ids = self._ids_for(source)
            if ids:
                self.collection.delete(ids=ids)
            m = self.read_manifest()
            m.get("documents", {}).pop(source, None)
            m.get("errors", {}).pop(source, None)
            self._write_manifest(m)
            return len(ids)

    def documents(self) -> dict[str, dict]:
        return dict(self.read_manifest().get("documents", {}))

    def _write_manifest(self, m: dict) -> None:
        docs = m.get("documents", {})
        tokens = [t for t in (d.get("tokens", 0) for d in docs.values())]
        chunks = sum(d.get("chunks", 0) for d in docs.values())
        m.update({
            "fingerprint": _fingerprint(self.settings),
            "documents": docs,
            "pages": sum(d.get("pages", 0) for d in docs.values()),
            "chunks": self.count(),
            "avg_tokens": round(sum(tokens) / chunks, 1) if chunks else 0,
            "chunk_tokens": self.settings.chunk_tokens,
            "chunk_overlap": self.settings.chunk_overlap,
            "embedding_model": self.settings.embedding_model,
        })
        tmp = self._manifest_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(m, indent=2))
        tmp.replace(self._manifest_path)

    # ------------------------------------------------------------------- build
    def build(self, rebuild: bool = False, progress=print) -> dict:
        """Sync the index with the files in docs_dir: index new or changed files, drop
        chunks of files that are gone. With rebuild=True, re-embed everything."""
        with self.write_lock:
            if rebuild:
                self.reset()
            elif self.is_current():
                if progress:
                    progress(f"Index is up to date ({self.count()} chunks) - skipping.")
                return self.read_manifest()

            m = self.read_manifest()
            docs: dict = m.get("documents", {})
            errors: dict[str, str] = {}
            files = supported_files(self.settings.docs_dir)
            on_disk = {f.name for f in files}

            for name in [n for n in docs if n not in on_disk]:
                ids = self._ids_for(name)
                if ids:
                    self.collection.delete(ids=ids)
                docs.pop(name)
            # chunks whose source isn't tracked (e.g. a manifest lost or from an old build)
            known = set(on_disk)
            ids, metas = self._all_ids_and_meta()
            orphans = [i for i, md in zip(ids, metas, strict=True)
                       if md.get("source") not in known]
            if orphans:
                self.collection.delete(ids=orphans)

            for f in files:
                fp = _file_fingerprint(f, self.settings)
                if docs.get(f.name, {}).get("fingerprint") == fp and self._ids_for(f.name):
                    continue
                try:
                    n_pages, chunks = self.chunk_file(f)
                except DocumentError as e:
                    log.warning("skipping %s: %s", f.name, e)
                    errors[f.name] = str(e)
                    docs.pop(f.name, None)
                    ids = self._ids_for(f.name)
                    if ids:
                        self.collection.delete(ids=ids)
                    continue
                if progress:
                    progress(f"{f.name}: {n_pages} pages -> {len(chunks)} chunks. Embedding...")
                self._replace_source(f.name, chunks, progress)
                docs[f.name] = {"pages": n_pages, "chunks": len(chunks),
                                "tokens": sum(c.tokens for c in chunks), "indexed_at": _now(),
                                "fingerprint": fp, "bytes": f.stat().st_size}

            m["documents"] = docs
            m["errors"] = errors
            self._write_manifest(m)
            if progress and not files:
                progress(f"No documents in {self.settings.docs_dir} - the index is empty.")
            return self.read_manifest()

    def _all_ids_and_meta(self) -> tuple[list[str], list[dict]]:
        res = self.collection.get(include=["metadatas"])
        return res["ids"], [md or {} for md in res["metadatas"]]

    # ----------------------------------------------------------------- retrieval
    def search(
        self, query: str, k: int | None = None, min_similarity: float | None = None,
        usage: dict | None = None,
    ) -> list[RetrievedChunk]:
        """Top-k chunks with cosine similarity >= min_similarity (may be empty). Token usage
        of a rerank call, if any, is added to `usage` (prompt_tokens / completion_tokens)."""
        k = k or self.settings.top_k
        threshold = self.settings.min_similarity if min_similarity is None else min_similarity
        res = self.search_raw(query, k, usage=usage)
        return [r for r in res if r.similarity >= threshold]

    def search_many(self, queries: list[str], k: int | None = None,
                    min_similarity: float | None = None,
                    usage: dict | None = None) -> list[RetrievedChunk]:
        """One search per query, merged round-robin (best of each query first, then second
        best...) and de-duplicated, so every query keeps its share of the k slots."""
        k = k or self.settings.top_k
        if len(queries) == 1:
            return self.search(queries[0], k, min_similarity, usage)
        lists = [self.search(q, k, min_similarity, usage) for q in queries]
        merged: list[RetrievedChunk] = []
        seen: set[str] = set()
        for rank in range(k):
            for results in lists:
                if rank < len(results) and results[rank].id not in seen:
                    seen.add(results[rank].id)
                    merged.append(results[rank])
        return merged[:k]

    def search_raw(self, query: str, k: int, mode: str | None = None,
                   usage: dict | None = None) -> list[RetrievedChunk]:
        """Top-k chunks by the configured retrieval mode, without the threshold. Every
        result carries its cosine similarity, so the refusal threshold means the same
        thing in every mode."""
        mode = mode or self.settings.retrieval
        if self.count() == 0:  # nothing uploaded yet: don't spend an embedding call
            return []
        [qvec] = self.llm.embed([query])
        if mode == "dense":
            return self._dense(qvec, k)
        if mode == "bm25":  # keyword only (for comparison); similarity still cosine
            ids = [id_ for id_, _ in self._keyword_index().top(query, k)]
            found = {c.id: c for c in self._fetch(ids, qvec)} if ids else {}
            return [found[i] for i in ids if i in found]

        pool = max(self.settings.hybrid_pool, k)
        dense = self._dense(qvec, pool)
        keyword = [id_ for id_, _ in self._keyword_index().top(query, pool)]
        fused = rrf([[c.id for c in dense], keyword])
        found = {c.id: c for c in dense}
        missing = [i for i in fused[:pool] if i not in found]
        if missing:
            found.update({c.id: c for c in self._fetch(missing, qvec)})
        candidates = [found[i] for i in fused[:pool] if i in found]

        if mode == "hybrid_rerank":
            head = candidates[: self.settings.rerank_candidates]
            order, out = llm_rerank(self.llm, query, [c.text for c in head])
            if out is not None and usage is not None:
                usage["prompt_tokens"] = usage.get("prompt_tokens", 0) + out.prompt_tokens
                usage["completion_tokens"] = (usage.get("completion_tokens", 0)
                                              + out.completion_tokens)
            candidates = [head[i] for i in order] + candidates[len(head):]
        elif mode != "hybrid":
            raise ValueError(f"unknown RETRIEVAL mode {mode!r}")
        return candidates[:k]

    def _dense(self, qvec: list[float], k: int) -> list[RetrievedChunk]:
        res = self.collection.query(
            query_embeddings=[qvec],
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )
        return [RetrievedChunk(id_, doc, meta or {}, round(1.0 - dist, 4))
                for id_, doc, meta, dist in zip(res["ids"][0], res["documents"][0],
                                                res["metadatas"][0], res["distances"][0],
                                                strict=True)]

    def _fetch(self, ids: list[str], qvec: list[float]) -> list[RetrievedChunk]:
        """Chunks found only by keyword search, with their cosine similarity to the query."""
        res = self.collection.get(ids=ids, include=["documents", "metadatas", "embeddings"])
        qn = sum(x * x for x in qvec) ** 0.5 or 1.0
        out = []
        for id_, doc, meta, emb in zip(res["ids"], res["documents"], res["metadatas"],
                                       res["embeddings"], strict=True):
            en = sum(float(x) * float(x) for x in emb) ** 0.5 or 1.0
            sim = sum(float(a) * b for a, b in zip(emb, qvec, strict=True)) / (en * qn)
            out.append(RetrievedChunk(id_, doc, meta or {}, round(sim, 4)))
        return out

    def _keyword_index(self) -> BM25:
        """BM25 over this collection, rebuilt whenever its set of chunk ids changes. Chunk
        ids are content hashes, so any edit (even by another process) invalidates it."""
        ids = self.collection.get(include=[])["ids"]
        key = hash(tuple(sorted(ids)))
        with self._bm25_lock:
            if self._bm25 is None or self._bm25[0] != key:
                res = self.collection.get(include=["documents"])
                self._bm25 = (key, BM25(res["ids"], res["documents"]))
            return self._bm25[1]
