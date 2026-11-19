"""Document loading, cleaning and chunking.

Fixes over the v0.0.1 notebook:
* Running page headers ("55 C H A P T E R 1 | Introducing Power BI") are stripped from
  the text and turned into metadata (printed page, chapter number, chapter title), which
  makes real citations possible.
* Words broken across lines by the PDF extractor ("visu\\nalizations") are rejoined.
* Front matter, ads and blank pages are dropped (pages without a body header), as are
  tiny fragments.
* Chunks are built across page boundaries within a chapter, so chunk size actually
  matters (previously every page was smaller than the chunk size -> 1 chunk per page).

Supported inputs: PDF, Word (.docx, legacy .doc) and Excel (.xlsx/.xlsm, legacy .xls).
Legacy formats are converted with LibreOffice (`soffice`) when it is installed. ZIP
archives are unpacked by `extract_zip` before ingestion.
"""

from __future__ import annotations

import hashlib
import io
import re
import shutil
import subprocess
import tempfile
import zipfile
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import tiktoken
from pypdf import PdfReader

ENCODING = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    return len(ENCODING.encode(text))


# --------------------------------------------------------------------------- cleaning

_CHAPTER_HEADER = re.compile(
    r"^\s*(?P<label>\S+)\s+C\s*H\s*A\s*P\s*T\s*E\s*R\s+(?P<num>\d+)\s*\|\s*(?P<title>.+?)\s*$"
)
_SECTION_HEADER = re.compile(
    r"^\s*(?P<label>[ivxlcdm]+)\s+(?P<title>Introduction|Foreword|Contents)\s*$", re.I
)
# Sections (from un-numbered headers) worth keeping as content.
KEEP_SECTIONS = {"introduction"}


@dataclass
class PageHeader:
    label: str  # printed page number, e.g. "55" or "ix"
    chapter: int | None
    title: str


@dataclass
class Page:
    text: str
    source: str
    pdf_index: int  # 0-based index in the PDF
    label: str
    chapter: int | None
    section: str
    unit: str = "page"  # what `label` counts: "page", "row" (spreadsheets) or "" (none)


class DocumentError(ValueError):
    """A file that cannot be read (unsupported, corrupt, encrypted, no text...)."""


PDF_EXTS = {".pdf"}
WORD_EXTS = {".docx"}
EXCEL_EXTS = {".xlsx", ".xlsm"}
LEGACY_EXTS = {".doc": "docx", ".xls": "xlsx"}  # converted with LibreOffice
SUPPORTED_EXTS = PDF_EXTS | WORD_EXTS | EXCEL_EXTS | set(LEGACY_EXTS)


def is_supported(name: str) -> bool:
    return Path(name).suffix.lower() in SUPPORTED_EXTS


def parse_header(raw: str) -> tuple[PageHeader | None, str]:
    """Split a raw page into (header, body). Header is None if the page has none."""
    lines = raw.split("\n")
    # skip leading blank lines
    i = 0
    while i < len(lines) and not lines[i].strip():
        i += 1
    if i >= len(lines):
        return None, ""

    m = _CHAPTER_HEADER.match(lines[i])
    if m:
        title = m.group("title").strip()
        rest = lines[i + 1 :]
        # Long titles wrap: "Getting data from services and \n content packs"
        if rest and re.match(r"^\s+[a-z][\w ]{0,40}\s*$", rest[0]) and title.split()[-1] in {
            "and", "your", "of", "the", "in", "with", "for", "to"
        }:
            title = f"{title} {rest[0].strip()}"
            rest = rest[1:]
        header = PageHeader(m.group("label"), int(m.group("num")), title)
        body = "\n".join(rest)
        # Chapter opening pages repeat a big "C H A P T E R  1" title block.
        body = re.sub(r"^\s*C\s*H\s*A\s*P\s*T\s*E\s*R\s+\d+\s*$", "", body, flags=re.M)
        return header, body

    m = _SECTION_HEADER.match(lines[i])
    if m:
        header = PageHeader(m.group("label"), None, m.group("title").strip().title())
        return header, "\n".join(lines[i + 1 :])

    return None, raw


def clean_text(text: str) -> str:
    """Normalize PDF-extracted text into readable paragraphs."""
    t = text.replace("\r", "")
    t = t.replace("", "•").replace("\t", " ")
    # Mid-word line breaks: the extractor emits "visu\nalizations" (no trailing space)
    # whereas genuine line wraps end with " \n".
    t = re.sub(r"(?<=[A-Za-z])\n(?=[a-z])", "", t)
    # Hyphenated wraps: "up-\narrow" -> "up-arrow"
    t = re.sub(r"(?<=\w)-\n(?=\w)", "-", t)
    # Paragraph breaks are lines containing only whitespace.
    t = re.sub(r"\n[ \t]*\n\s*", "\n\n", t)
    # Bullets start a new line.
    t = re.sub(r"\s*•\s*", "\n• ", t)
    # Remaining single newlines are soft wraps.
    t = re.sub(r"(?<!\n)[ \t]*\n(?!\n)(?!• )[ \t]*", " ", t)
    t = re.sub(r"[ \t]{2,}", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def load_pdf(path: Path, keep_unheaded: bool | None = None,
             source: str | None = None) -> list[Page]:
    """Load one PDF into cleaned pages.

    If the PDF has running headers, only pages with a body header are kept (drops
    covers, ads, copyright and TOC). If it has none at all, every page is kept.
    """
    reader = PdfReader(str(path))
    parsed = [parse_header(p.extract_text() or "") for p in reader.pages]
    has_headers = any(h is not None for h, _ in parsed)
    if keep_unheaded is None:
        keep_unheaded = not has_headers

    pages: list[Page] = []
    for idx, (header, body) in enumerate(parsed):
        if header is None and not keep_unheaded:
            continue
        if (header is not None and header.chapter is None
                and header.title.lower() not in KEEP_SECTIONS):
            continue
        text = clean_text(body)
        if not text:
            continue
        if header is None:
            label, chapter, section = str(idx + 1), None, ""
        else:
            label, chapter = header.label, header.chapter
            section = (
                f"Chapter {chapter}: {header.title}" if chapter is not None else header.title
            )
        pages.append(Page(text, source or path.name, idx, label, chapter, section))
    return pages


# ------------------------------------------------------------------------ Word / Excel

def _cell_text(v) -> str:
    if v is None:
        return ""
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    if hasattr(v, "isoformat"):  # datetime / date / time
        s = v.isoformat()
        return s[:-9] if s.endswith("T00:00:00") else s
    return re.sub(r"\s+", " ", str(v)).strip()


def _row_text(header: list[str], cells: list[str]) -> str:
    """'Region: West; Sales: 120' - repeating headers keeps each row meaningful alone."""
    parts = []
    for i, v in enumerate(cells):
        if not v:
            continue
        h = header[i] if i < len(header) else ""
        parts.append(f"{h}: {v}" if h and h != v else v)
    return "; ".join(parts)


def _table_lines(rows: list[list[str]]) -> list[str]:
    rows = [r for r in rows if any(r)]
    if len(rows) < 2:
        return [" | ".join(c for c in r if c) for r in rows]
    header, *body = rows
    return [t for r in body if (t := _row_text(header, r))]


_MIN_SECTION_TOKENS = 30


def load_docx(path: Path, source: str | None = None) -> list[Page]:
    """One Page per top-level heading (Title / Heading 1); sub-headings stay inline.
    Word files have no reliable page numbers, so pages carry no label."""
    from docx import Document
    from docx.table import Table

    try:
        doc = Document(str(path))
    except Exception as e:  # zipfile.BadZipFile, KeyError, lxml errors...
        raise DocumentError(f"not a readable Word document ({type(e).__name__})") from e

    sections: list[tuple[str, list[str]]] = [("", [])]
    for block in doc.iter_inner_content():
        if isinstance(block, Table):
            rows = []
            for row in block.rows:
                cells: list[str] = []
                for c in row.cells:  # merged cells repeat; keep one copy
                    t = _cell_text(c.text)
                    cells.append("" if cells and t == cells[-1] else t)
                rows.append(cells)
            sections[-1][1].extend(_table_lines(rows))
            continue
        text = re.sub(r"\s+", " ", block.text).strip()
        if not text:
            continue
        style = ((block.style.name if block.style is not None else "") or "").lower()
        if style in ("title", "heading 1"):
            sections.append((text, [text]))
        elif style.startswith("heading"):
            sections[-1][1].append(text)
        elif style.startswith("list"):
            sections[-1][1].append(f"• {text}")
        else:
            sections[-1][1].append(text)

    # Merge sections too small to survive chunking into the next one.
    merged: list[tuple[str, list[str]]] = []
    carry: list[str] = []
    carry_title = ""
    for title, paras in sections:
        paras = carry + paras
        title = carry_title or title
        if count_tokens("\n".join(paras)) < _MIN_SECTION_TOKENS:
            carry, carry_title = paras, title
            continue
        merged.append((title, paras))
        carry, carry_title = [], ""
    if carry:
        if merged:
            merged[-1][1].extend(carry)
        else:
            merged.append((carry_title, carry))

    src = source or path.name
    return [Page("\n".join(paras), src, i, "", None, title, unit="")
            for i, (title, paras) in enumerate(merged) if paras]


def load_xlsx(path: Path, source: str | None = None) -> list[Page]:
    """One Page per data row. The first row with 2+ filled cells is the header; each row is
    rendered as 'Header: value; ...' and labelled with its spreadsheet row number."""
    from openpyxl import load_workbook

    try:
        wb = load_workbook(str(path), read_only=True, data_only=True)
    except Exception as e:
        raise DocumentError(f"not a readable Excel workbook ({type(e).__name__})") from e

    src = source or path.name
    pages: list[Page] = []
    try:
        for ws in wb.worksheets:
            if not hasattr(ws, "iter_rows"):  # chartsheet
                continue
            section = f"Sheet: {ws.title}"
            header: list[str] | None = None
            for r, row in enumerate(ws.iter_rows(values_only=True), 1):
                cells = [_cell_text(v) for v in row]
                filled = [c for c in cells if c]
                if not filled:
                    continue
                if header is None and len(filled) >= 2:
                    header = cells
                    continue
                text = _row_text(header or [], cells)
                pages.append(Page(text, src, r - 1, str(r), None, section, unit="row"))
    finally:
        wb.close()
    return pages


# ----------------------------------------------------------------- legacy (.doc/.xls)

def find_soffice() -> str | None:
    for name in ("soffice", "libreoffice"):
        if exe := shutil.which(name):
            return exe
    mac = Path("/Applications/LibreOffice.app/Contents/MacOS/soffice")
    return str(mac) if mac.exists() else None


def convert_legacy(path: Path, out_dir: Path, timeout: int = 180) -> Path:
    """Convert .doc -> .docx or .xls -> .xlsx with headless LibreOffice."""
    target = LEGACY_EXTS[path.suffix.lower()]
    exe = find_soffice()
    if not exe:
        raise DocumentError(
            f"{path.suffix} files need LibreOffice to convert them (not installed here); "
            f"re-save the file as .{target} or install LibreOffice")
    with tempfile.TemporaryDirectory() as profile:
        try:
            subprocess.run(
                [exe, f"-env:UserInstallation={Path(profile).as_uri()}", "--headless",
                 "--norestore", "--convert-to", target, "--outdir", str(out_dir), str(path)],
                capture_output=True, timeout=timeout, check=False)
        except subprocess.TimeoutExpired as e:
            raise DocumentError("conversion timed out") from e
    out = out_dir / f"{path.stem}.{target}"
    if not out.exists():
        raise DocumentError(f"LibreOffice could not convert this {path.suffix} file")
    return out


# ------------------------------------------------------------------------ dispatch

def load_file(path: Path, source: str | None = None) -> list[Page]:
    """Load any supported file into Pages. `source` overrides the name stored in metadata
    (used when parsing a temporary copy of an upload)."""
    source = source or path.name
    ext = path.suffix.lower()
    if ext in PDF_EXTS:
        try:
            return load_pdf(path, source=source)
        except DocumentError:
            raise
        except Exception as e:  # pypdf errors: encrypted, truncated, not a PDF...
            raise DocumentError(f"not a readable PDF ({type(e).__name__})") from e
    if ext in WORD_EXTS:
        return load_docx(path, source)
    if ext in EXCEL_EXTS:
        return load_xlsx(path, source)
    if ext in LEGACY_EXTS:
        with tempfile.TemporaryDirectory() as tmp:
            return load_file(convert_legacy(path, Path(tmp)), source)
    raise DocumentError(f"unsupported file type {ext or '(none)'}")


def supported_files(docs_dir: Path) -> list[Path]:
    """Supported documents directly inside docs_dir (hidden/temporary files ignored)."""
    if not docs_dir.is_dir():
        return []
    return sorted(p for p in docs_dir.iterdir()
                  if p.is_file() and not p.name.startswith(".") and is_supported(p.name))


def load_documents(docs_dir: Path) -> list[Page]:
    files = supported_files(docs_dir)
    if not files:
        raise FileNotFoundError(f"No supported documents found in {docs_dir}")
    pages: list[Page] = []
    for f in files:
        pages.extend(load_file(f))
    return pages


# ------------------------------------------------------------------------------ ZIP

def extract_zip(data: bytes, max_files: int = 200, max_total_bytes: int = 500_000_000
                ) -> Iterator[tuple[str, bytes]]:
    """Yield (basename, bytes) for each supported file in a ZIP. Folders are flattened;
    nested archives, hidden files and macOS metadata are skipped. Sizes are checked
    against what is actually decompressed, not the (forgeable) header values."""
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as e:
        raise DocumentError("not a valid ZIP archive") from e
    total = count = 0
    with zf:
        for info in zf.infolist():
            name = Path(info.filename.replace("\\", "/")).name
            if (info.is_dir() or not name or name.startswith(".")
                    or "__MACOSX" in info.filename or not is_supported(name)):
                continue
            count += 1
            if count > max_files:
                raise DocumentError(f"ZIP contains more than {max_files} documents")
            buf = bytearray()
            with zf.open(info) as fh:
                while chunk := fh.read(1 << 20):
                    buf += chunk
                    if total + len(buf) > max_total_bytes:
                        raise DocumentError("ZIP contents are too large")
            total += len(buf)
            yield name, bytes(buf)


# --------------------------------------------------------------------------- chunking


@dataclass
class Chunk:
    text: str
    source: str
    section: str
    chapter: int | None
    pages: list[str] = field(default_factory=list)  # printed page labels / row numbers
    index: int = 0
    tokens: int = 0
    unit: str = "page"
    # 1-based physical PDF page numbers (printed labels like "ix" or "55" often differ);
    # used to open the original PDF at the cited passage. Empty for Word/Excel.
    pdf_pages: list[int] = field(default_factory=list)

    @property
    def id(self) -> str:
        h = hashlib.sha1(f"{self.source}|{self.index}|{self.text}".encode()).hexdigest()
        return h[:20]

    @property
    def page_range(self) -> str:
        if not self.pages:
            return ""
        return self.pages[0] if len(self.pages) == 1 else f"{self.pages[0]}–{self.pages[-1]}"

    def metadata(self) -> dict:
        return {
            "source": self.source,
            "section": self.section,
            "chapter": self.chapter if self.chapter is not None else -1,
            "pages": ",".join(self.pages),
            "page_range": self.page_range,
            "chunk_index": self.index,
            "tokens": self.tokens,
            "unit": self.unit,
            "pdf_pages": ",".join(str(n) for n in self.pdf_pages),
        }


_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z“\"(])")


def _units(page: Page, max_tokens: int) -> Iterable[tuple[str, str, int]]:
    """Yield (text, page_label, tokens) pieces no larger than max_tokens."""
    for para in page.text.split("\n"):
        para = para.strip()
        if not para:
            continue
        n = count_tokens(para)
        if n <= max_tokens:
            yield para, page.label, n
            continue
        for sent in _SENTENCE_SPLIT.split(para):
            n = count_tokens(sent)
            if n <= max_tokens:
                yield sent, page.label, n
            else:  # pathological: hard split on tokens
                toks = ENCODING.encode(sent)
                for j in range(0, len(toks), max_tokens):
                    piece = ENCODING.decode(toks[j : j + max_tokens])
                    yield piece, page.label, count_tokens(piece)


def chunk_pages(
    pages: list[Page], chunk_tokens: int = 400, chunk_overlap: int = 60, min_tokens: int = 30
) -> list[Chunk]:
    """Pack paragraphs into ~chunk_tokens chunks, continuing across pages of the same
    section, with ~chunk_overlap tokens of trailing context carried into the next chunk."""
    if chunk_overlap >= chunk_tokens:
        raise ValueError("chunk_overlap must be smaller than chunk_tokens")

    chunks: list[Chunk] = []

    def emit(buf, source, section, chapter, kind):
        text = "\n".join(u[0] for u in buf).strip()
        n = count_tokens(text)
        # Tiny PDF fragments are extraction noise; a small sheet or short Word section is
        # real content (Word sections are already merged to a useful size).
        if n < min_tokens and (kind == "page" or not text):
            return
        labels: list[str] = []
        pdf_pages: list[int] = []
        for _, lbl, _, idx in buf:
            if lbl and lbl not in labels:
                labels.append(lbl)
            if kind == "page" and idx + 1 not in pdf_pages:
                pdf_pages.append(idx + 1)
        chunks.append(Chunk(text, source, section, chapter, labels, len(chunks), n,
                            kind if labels else "", pdf_pages))

    # group consecutive pages by (source, section)
    groups: list[list[Page]] = []
    for p in pages:
        if groups and (groups[-1][0].source, groups[-1][0].section) == (p.source, p.section):
            groups[-1].append(p)
        else:
            groups.append([p])

    for group in groups:
        src, sec, ch, kind = group[0].source, group[0].section, group[0].chapter, group[0].unit
        buf: list[tuple[str, str, int, int]] = []  # (text, label, tokens, pdf_index)
        size = 0
        new_since_emit = False
        for page in group:
            # each unit costs its tokens + 1 for the "\n" that joins it to the next
            for unit in _units(page, chunk_tokens - 1):
                if buf and size + unit[2] + 1 > chunk_tokens:
                    emit(buf, src, sec, ch, kind)
                    # carry overlap from the tail
                    tail: list = []
                    t = 0
                    for u in reversed(buf):
                        if t + u[2] + 1 > chunk_overlap:
                            break
                        tail.insert(0, u)
                        t += u[2] + 1
                    # a large next unit may not fit beside the overlap: shrink it
                    while tail and t + unit[2] + 1 > chunk_tokens:
                        t -= tail.pop(0)[2] + 1
                    buf, size = tail, t
                    new_since_emit = False
                buf.append((*unit, page.pdf_index))
                size += unit[2] + 1
                new_since_emit = True
        if buf and new_since_emit:
            emit(buf, src, sec, ch, kind)

    for i, c in enumerate(chunks):
        c.index = i
    return chunks
