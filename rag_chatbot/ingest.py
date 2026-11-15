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
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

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


def load_pdf(path: Path, keep_unheaded: bool | None = None) -> list[Page]:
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
        if header is not None and header.chapter is None and header.title.lower() not in KEEP_SECTIONS:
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
        pages.append(Page(text, path.name, idx, label, chapter, section))
    return pages


def load_documents(docs_dir: Path) -> list[Page]:
    pdfs = sorted(docs_dir.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"No PDF files found in {docs_dir}")
    pages: list[Page] = []
    for pdf in pdfs:
        pages.extend(load_pdf(pdf))
    return pages


# --------------------------------------------------------------------------- chunking


@dataclass
class Chunk:
    text: str
    source: str
    section: str
    chapter: int | None
    pages: list[str] = field(default_factory=list)  # printed page labels
    index: int = 0
    tokens: int = 0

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

    def emit(buf, source, section, chapter):
        text = "\n".join(u[0] for u in buf).strip()
        n = count_tokens(text)
        if n < min_tokens:
            return
        labels: list[str] = []
        for _, lbl, _ in buf:
            if lbl not in labels:
                labels.append(lbl)
        chunks.append(Chunk(text, source, section, chapter, labels, len(chunks), n))

    # group consecutive pages by (source, section)
    groups: list[list[Page]] = []
    for p in pages:
        if groups and (groups[-1][0].source, groups[-1][0].section) == (p.source, p.section):
            groups[-1].append(p)
        else:
            groups.append([p])

    for group in groups:
        src, sec, ch = group[0].source, group[0].section, group[0].chapter
        buf: list[tuple[str, str, int]] = []
        size = 0
        new_since_emit = False
        for page in group:
            # each unit costs its tokens + 1 for the "\n" that joins it to the next
            for unit in _units(page, chunk_tokens - 1):
                if buf and size + unit[2] + 1 > chunk_tokens:
                    emit(buf, src, sec, ch)
                    # carry overlap from the tail
                    tail, t = [], 0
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
                buf.append(unit)
                size += unit[2] + 1
                new_since_emit = True
        if buf and new_since_emit:
            emit(buf, src, sec, ch)

    for i, c in enumerate(chunks):
        c.index = i
    return chunks
