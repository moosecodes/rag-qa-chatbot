"""The document library: files on disk in DOCS_DIR, kept in sync with the vector index.

Shared by the web API (admin uploads) and the CLI (`add`, `remove`, `list`). Each upload is
parsed and embedded from a temporary file first and only moved into DOCS_DIR once it has
been indexed, so a bad file never lands in the library and a failed re-upload leaves the
previous version in place.
"""

from __future__ import annotations

import os
import re
import tempfile
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path

from .ingest import SUPPORTED_EXTS, DocumentError, extract_zip, is_supported
from .vectorstore import VectorStore

ACCEPTED_EXTS = SUPPORTED_EXTS | {".zip"}


@dataclass
class AddResult:
    name: str
    status: str  # "added" | "replaced" | "error"
    pages: int = 0
    chunks: int = 0
    message: str = ""
    from_zip: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def safe_name(name: str) -> str:
    """A plain basename that is safe on disk and in URLs: no folders, no control or
    shell-hostile characters, at most 120 characters, extension kept."""
    base = unicodedata.normalize("NFKC", Path(str(name).replace("\\", "/")).name)
    stem, ext = os.path.splitext(base)
    if not ext and stem.startswith("."):  # ".pdf"
        stem, ext = "", stem
    ext = re.sub(r"[^\w.]", "", ext).lower()
    stem = re.sub(r"[^\w.\- ()&+,]", "_", stem).strip(" .")
    stem = stem[: 120 - len(ext)] or "document"
    return f"{stem}{ext}"


class DocumentLibrary:
    def __init__(self, store: VectorStore, max_zip_files: int = 200,
                 max_zip_bytes: int = 500_000_000):
        self.store = store
        self.docs_dir = store.settings.docs_dir
        self.max_zip_files = max_zip_files
        self.max_zip_bytes = max_zip_bytes

    # ------------------------------------------------------------------- read
    def list(self) -> list[dict]:
        indexed = self.store.documents()
        errors = self.store.read_manifest().get("errors", {})
        out = []
        for name, d in sorted(indexed.items(), key=lambda kv: kv[0].lower()):
            out.append({"name": name, "type": Path(name).suffix.lstrip(".").lower(),
                        "pages": d.get("pages", 0), "chunks": d.get("chunks", 0),
                        "bytes": d.get("bytes", 0), "indexed_at": d.get("indexed_at", ""),
                        "error": ""})
        for name, err in sorted(errors.items()):
            if name not in indexed:
                out.append({"name": name, "type": Path(name).suffix.lstrip(".").lower(),
                            "pages": 0, "chunks": 0, "bytes": 0, "indexed_at": "",
                            "error": err})
        return out

    # ------------------------------------------------------------------ write
    def add(self, filename: str, data: bytes, progress=None) -> list[AddResult]:
        """Add one uploaded file (a ZIP expands to several). Never raises for a bad file:
        problems are reported per file in the results."""
        name = safe_name(filename)
        if Path(name).suffix.lower() == ".zip":
            try:
                members = list(extract_zip(data, self.max_zip_files, self.max_zip_bytes))
            except DocumentError as e:
                return [AddResult(name, "error", message=str(e))]
            if not members:
                return [AddResult(name, "error",
                                  message="ZIP has no PDF, Word or Excel files")]
            return [self._add_one(safe_name(m), b, progress, from_zip=name)
                    for m, b in members]
        return [self._add_one(name, data, progress)]

    def add_path(self, path: Path, progress=None) -> list[AddResult]:
        return self.add(path.name, path.read_bytes(), progress)

    def _add_one(self, name: str, data: bytes, progress, from_zip: str = "") -> AddResult:
        if not is_supported(name):
            ext = Path(name).suffix or "(none)"
            return AddResult(name, "error", message=f"unsupported file type {ext}",
                             from_zip=from_zip)
        if not data:
            return AddResult(name, "error", message="file is empty", from_zip=from_zip)

        self.docs_dir.mkdir(parents=True, exist_ok=True)
        final = self.docs_dir / name
        existed = final.exists()
        fd, tmp_name = tempfile.mkstemp(prefix=".upload-", suffix=Path(name).suffix,
                                        dir=self.docs_dir)
        tmp = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
            with self.store.write_lock:
                entry = self.store.add_document(tmp, source=name, progress=progress)
                os.replace(tmp, final)
                self.store.finalize_document(final)
        except DocumentError as e:
            return AddResult(name, "error", message=str(e), from_zip=from_zip)
        except Exception as e:  # embedding/API failure: report, keep the old version
            return AddResult(name, "error", message=f"indexing failed ({type(e).__name__})",
                             from_zip=from_zip)
        finally:
            tmp.unlink(missing_ok=True)
        return AddResult(name, "replaced" if existed else "added", entry["pages"],
                         entry["chunks"], from_zip=from_zip)

    def remove(self, name: str) -> bool:
        """Delete a document's file and chunks. False if it isn't in the library."""
        name = safe_name(name)
        path = self.docs_dir / name
        with self.store.write_lock:
            known = name in self.store.documents() or path.exists()
            if not known:
                return False
            path.unlink(missing_ok=True)  # first, so the manifest fingerprint excludes it
            self.store.remove_document(name)
        return True
