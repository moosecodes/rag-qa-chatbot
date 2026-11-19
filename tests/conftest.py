"""Shared fixtures. Tests run fully offline: FakeLLM produces deterministic bag-of-words
embeddings (so similarity search is meaningful) and scripted chat replies."""

from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path

import pytest

from rag_chatbot.config import PROJECT_ROOT, Settings
from rag_chatbot.ingest import Chunk
from rag_chatbot.llm import ChatCompletion

PDF_DIR = PROJECT_ROOT / "powerbi_docs"
HAS_PDF = any(PDF_DIR.glob("*.pdf"))

DIM = 512
STOP = {"the", "a", "an", "of", "to", "and", "in", "is", "what", "how", "do", "i", "can",
        "for", "you", "it", "on", "with", "does", "my", "are", "be", "that", "this"}


def bow_embed(text: str) -> list[float]:
    v = [0.0] * DIM
    for w in re.findall(r"[a-z]+", text.lower()):
        if w in STOP:
            continue
        v[int(hashlib.md5(w.encode()).hexdigest(), 16) % DIM] += 1.0
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


class FakeLLM:
    def __init__(self, replies=None, fail_chat: Exception | None = None,
                 fail_embed: Exception | None = None, fail_midstream: Exception | None = None):
        self.replies = list(replies or [])
        self.fail_chat = fail_chat
        self.fail_embed = fail_embed
        self.fail_midstream = fail_midstream
        self.embed_calls = 0
        self.embedded_texts = 0
        self.chat_calls: list[list[dict]] = []

    def embed(self, texts):
        if self.fail_embed:
            raise self.fail_embed
        self.embed_calls += 1
        self.embedded_texts += len(texts)
        return [bow_embed(t) for t in texts]

    def chat(self, messages, *, temperature=0.0, json_mode=False, model=None):
        self.chat_calls.append(messages)
        if self.fail_chat:
            raise self.fail_chat
        text = self.replies.pop(0) if self.replies else "Power BI is a cloud service [1]."
        return ChatCompletion(text, prompt_tokens=100, completion_tokens=20)

    def chat_stream(self, messages, *, temperature=0.0):
        self.chat_calls.append(messages)
        if self.fail_chat:
            raise self.fail_chat
        text = self.replies.pop(0) if self.replies else "Power BI is a cloud service [1]."
        words = text.split(" ")
        for i, w in enumerate(words):
            yield w if i == len(words) - 1 else w + " "
            if self.fail_midstream and i == 1:
                raise self.fail_midstream
        yield ChatCompletion(text, prompt_tokens=100, completion_tokens=20)


@pytest.fixture(autouse=True)
def _hermetic_server_env(monkeypatch):
    """A developer's .env must not point tests at a real state file or change log output."""
    monkeypatch.setenv("STATE_DB", "")
    monkeypatch.setenv("LOG_FORMAT", "text")


@pytest.fixture
def fake_llm():
    return FakeLLM()


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        api_key="test-key", base_url=None, docs_dir=PDF_DIR, persist_dir=tmp_path / "db",
        collection_name="test-collection", min_similarity=0.2, top_k=3,
    )


def make_chunk(text: str, pages=("1",), section="Chapter 1: Intro", index=0) -> Chunk:
    return Chunk(text, "book.pdf", section, 1, list(pages), index, len(text.split()))


@pytest.fixture
def sample_chunks():
    texts = [
        "The Personal Gateway connects the Power BI cloud service to data on a local PC.",
        "The Enterprise Gateway offers monitoring and security for multiple users.",
        "Quick Insights searches a dataset for interesting patterns using algorithms.",
        "Drill down mode shows subcategories when you click a column in a chart.",
        "Row-level security restricts the rows a user can see with security roles.",
    ]
    return [make_chunk(t, pages=(str(100 + i),), index=i) for i, t in enumerate(texts)]


# ------------------------------------------------------------------ document builders

def write_docx(path: Path, sections, table=None) -> Path:
    """sections: [(heading, [paragraph, ...]), ...]; table: optional list of rows."""
    from docx import Document

    doc = Document()
    for heading, paras in sections:
        if heading:
            doc.add_heading(heading, level=1)
        for p in paras:
            doc.add_paragraph(p)
    if table:
        t = doc.add_table(rows=len(table), cols=len(table[0]))
        for r, row in enumerate(table):
            for c, val in enumerate(row):
                t.cell(r, c).text = val
    doc.save(str(path))
    return path


def write_xlsx(path: Path, sheets: dict) -> Path:
    """sheets: {title: [row, ...]} (first sheet replaces the default one)."""
    from openpyxl import Workbook

    wb = Workbook()
    wb.remove(wb.active)
    for title, rows in sheets.items():
        ws = wb.create_sheet(title)
        for row in rows:
            ws.append(row)
    wb.save(str(path))
    return path


def write_pdf(path: Path, pages: list[str]) -> Path:
    """A small PDF with one line of real (extractable) text per page; "" = blank page."""
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    w = PdfWriter()
    for text in pages:
        page = w.add_blank_page(612, 792)
        font = DictionaryObject({NameObject("/Type"): NameObject("/Font"),
                                 NameObject("/Subtype"): NameObject("/Type1"),
                                 NameObject("/BaseFont"): NameObject("/Helvetica")})
        page[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"): DictionaryObject(
            {NameObject("/F1"): w._add_object(font)})})
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 10 Tf 20 700 Td ({text}) Tj ET".encode())
        page[NameObject("/Contents")] = w._add_object(stream)
    with open(path, "wb") as fh:
        w.write(fh)
    return path
