"""Checks against the real book (skipped if the PDF isn't present). No API calls."""

import re

import pytest

from rag_chatbot.ingest import chunk_pages, load_documents
from rag_chatbot.vectorstore import VectorStore

from .conftest import HAS_PDF, PDF_DIR, FakeLLM

pytestmark = pytest.mark.skipif(not HAS_PDF, reason="PDF not available")


@pytest.fixture(scope="module")
def pages():
    return load_documents(PDF_DIR)


def test_front_matter_and_ads_dropped(pages):
    assert 380 <= len(pages) <= 400  # 407 raw pages minus cover/TOC/ads/blank
    assert not any("MicrosoftPressStore.com" in p.text for p in pages)
    assert {p.section for p in pages} >= {"Introduction", "Chapter 1: Introducing Power BI"}


def test_no_running_headers_left(pages):
    pattern = re.compile(r"C\s?H\s?A\s?P\s?T\s?E\s?R")
    assert [p.label for p in pages if pattern.search(p.text)] == []


def test_broken_words_fixed(pages):
    text = " ".join(p.text for p in pages)
    assert "visu alizations" not in text and "visu\nalizations" not in text
    assert "visualizations" in text


def test_chunk_size_now_changes_the_result(pages):
    """v0.0.1 produced 407 chunks for every size >= 500 because chunks never spanned pages."""
    counts = [len(chunk_pages(pages, size, size // 7)) for size in (200, 400, 800)]
    assert counts[0] > counts[1] > counts[2]
    for size, overlap in ((150, 30), (200, 30), (400, 60)):
        assert max(c.tokens for c in chunk_pages(pages, size, overlap)) <= size


def test_offline_retrieval_finds_the_right_page(tmp_path, settings):
    # Bag-of-words embeddings + approximate (HNSW) search: assert the gateway pages
    # (120-123) are in the top 8 rather than relying on an exact rank between near-ties.
    s = settings.with_overrides(persist_dir=tmp_path / "db", min_similarity=0.0, top_k=8)
    store = VectorStore(s, FakeLLM())
    store.build(progress=None)
    hits = store.search("Personal Gateway Enterprise Gateway personal datasets monitoring")
    assert any({"120", "121", "122", "123"} & set(h.pages) for h in hits)
