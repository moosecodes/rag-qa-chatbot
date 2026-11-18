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
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings

# Chroma's anonymous usage telemetry is disabled below; also mute its logger, since some
# chromadb/posthog version combinations log "Failed to send telemetry event" regardless.
logging.getLogger("chromadb.telemetry").setLevel(logging.CRITICAL)

from .config import Settings
from .ingest import Chunk, DocumentError, chunk_pages, load_file, supported_files

log = logging.getLogger(__name__)
from .llm import LLMBackend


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
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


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

    def _upsert(self, chunks: list[Chunk], progress=print) -> None:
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

    def _replace_source(self, source: str, chunks: list[Chunk], progress=None) -> None:
        """Embed the new chunks first, then drop the old ones, so a failed embedding
        leaves the previous version of the document searchable."""
        self._upsert(chunks, progress)
        keep = {c.id for c in chunks}
        stale = [i for i in self._ids_for(source) if i not in keep]
        if stale:
            self.collection.delete(ids=stale)

    def add_document(self, path: Path, source: str | None = None, progress=None) -> dict:
        """Index (or re-index) one file. `source` is the document name to store, when
        `path` is a temporary copy. Returns the document's manifest entry."""
        source = source or path.name
        n_pages, chunks = self.chunk_file(path, source)
        with self.write_lock:
            self._replace_source(source, chunks, progress)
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
            orphans = [i for i, md in zip(*self._all_ids_and_meta()) if md.get("source")
                       not in known]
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
        self, query: str, k: int | None = None, min_similarity: float | None = None
    ) -> list[RetrievedChunk]:
        """Top-k chunks with cosine similarity >= min_similarity (may be empty)."""
        k = k or self.settings.top_k
        threshold = self.settings.min_similarity if min_similarity is None else min_similarity
        res = self.search_raw(query, k)
        return [r for r in res if r.similarity >= threshold]

    def search_raw(self, query: str, k: int) -> list[RetrievedChunk]:
        if self.count() == 0:  # nothing uploaded yet: don't spend an embedding call
            return []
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
