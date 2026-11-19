import chromadb

from rag_chatbot.vectorstore import VectorStore

from .conftest import FakeLLM, write_docx


def test_upsert_is_idempotent(settings, sample_chunks):
    store = VectorStore(settings, FakeLLM())
    store.index_chunks(sample_chunks, progress=None)
    store.index_chunks(sample_chunks, progress=None)
    assert store.count() == len(sample_chunks)


def test_stale_chunks_removed(settings, sample_chunks):
    store = VectorStore(settings, FakeLLM())
    store.index_chunks(sample_chunks, progress=None)
    store.index_chunks(sample_chunks[:2], progress=None)
    assert store.count() == 2


def test_reset_only_deletes_own_collection(settings, sample_chunks):
    client = chromadb.PersistentClient(path=str(settings.persist_dir))
    other = client.get_or_create_collection("someone-elses-data")
    other.add(ids=["x"], embeddings=[[1.0] * 3], documents=["keep me"])

    store = VectorStore(settings, FakeLLM(), client=client)
    store.index_chunks(sample_chunks, progress=None)
    store.reset()

    names = {getattr(c, "name", c) for c in client.list_collections()}
    assert "someone-elses-data" in names
    assert client.get_collection("someone-elses-data").count() == 1


def test_build_skips_when_index_is_current(settings, tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    write_docx(docs / "a.docx", [("Dashboards", ["Power BI dashboards and reports. " * 10])])
    s = settings.with_overrides(docs_dir=docs)

    llm = FakeLLM()
    store = VectorStore(s, llm)
    store.build(progress=None)
    calls = llm.embed_calls
    assert calls and store.count() > 0
    store.build(progress=None)  # nothing changed -> no re-embedding
    assert llm.embed_calls == calls
    store.build(rebuild=True, progress=None)
    assert llm.embed_calls > calls


def test_build_only_embeds_changed_files_and_drops_deleted(settings, tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    write_docx(docs / "a.docx", [("Alpha", ["Alpha gateway refresh schedules. " * 10])])
    write_docx(docs / "b.docx", [("Beta", ["Beta quick insights patterns. " * 10])])
    llm = FakeLLM()
    store = VectorStore(settings.with_overrides(docs_dir=docs), llm)
    store.build(progress=None)
    assert set(store.documents()) == {"a.docx", "b.docx"}

    before = llm.embedded_texts
    (docs / "b.docx").unlink()
    write_docx(docs / "c.docx", [("Gamma", ["Gamma row level security roles. " * 10])])
    store.build(progress=None)
    assert set(store.documents()) == {"a.docx", "c.docx"}
    assert llm.embedded_texts - before == store.documents()["c.docx"]["chunks"]  # only c
    assert {h.document for h in store.search_raw("beta quick insights", 10)} <= {"a.docx", "c.docx"}


def test_build_with_no_documents_gives_empty_index(settings, tmp_path):
    llm = FakeLLM()
    store = VectorStore(settings.with_overrides(docs_dir=tmp_path / "none"), llm)
    manifest = store.build(progress=None)
    assert manifest["chunks"] == 0 and store.count() == 0
    assert store.search("anything") == [] and llm.embed_calls == 0
    assert store.is_current()


def test_unreadable_file_is_reported_not_fatal(settings, tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "broken.pdf").write_bytes(b"not a pdf")
    write_docx(docs / "ok.docx", [("Ok", ["Readable content about gateways. " * 10])])
    store = VectorStore(settings.with_overrides(docs_dir=docs), FakeLLM())
    m = store.build(progress=None)
    assert "ok.docx" in m["documents"] and "broken.pdf" in m["errors"]


def test_citation_formats():
    from rag_chatbot.vectorstore import RetrievedChunk
    c = lambda **md: RetrievedChunk("x", "t", md, 0.5).citation  # noqa: E731
    assert c(source="b.pdf", section="Ch 1", page_range="3–4") == "b.pdf · Ch 1, p. 3–4"
    assert c(source="s.xlsx", section="Sheet: Q1", page_range="2–9", unit="row") == (
        "s.xlsx · Sheet: Q1, rows 2–9")
    assert c(source="s.xlsx", section="Sheet: Q1", page_range="5", unit="row") == (
        "s.xlsx · Sheet: Q1, row 5")
    assert c(source="memo.docx", section="", page_range="", unit="") == "memo.docx"


def test_threshold_filters_irrelevant_results(settings, sample_chunks):
    store = VectorStore(settings.with_overrides(min_similarity=0.3), FakeLLM())
    store.index_chunks(sample_chunks, progress=None)

    relevant = store.search("Personal Gateway local PC")
    assert relevant and "Personal Gateway" in relevant[0].text
    assert relevant[0].citation == "book.pdf · Chapter 1: Intro, p. 100"

    assert store.search("purple elephant sandwich quantum banana") == []
    # raw search still returns k "least bad" results - what v0.0.1 sent to the LLM
    assert len(store.search_raw("purple elephant sandwich quantum banana", 3)) == 3


def test_concurrent_first_use_creates_the_collection_once(settings):
    """Two requests touching a brand-new library at once used to race in Chroma's
    get_or_create_collection (UniqueConstraintError) and fail the sync."""
    import threading

    from rag_chatbot.vectorstore import VectorStore

    from .conftest import FakeLLM

    for attempt in range(5):
        s = settings.with_overrides(collection_name=f"race-{attempt}")
        store = VectorStore(s, FakeLLM())
        barrier, errors = threading.Barrier(8), []

        def touch(barrier=barrier, store=store, errors=errors):
            barrier.wait()
            try:
                store.count()
            except Exception as e:  # pragma: no cover - the bug being guarded against
                errors.append(e)

        threads = [threading.Thread(target=touch) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert errors == []
