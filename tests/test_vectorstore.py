import chromadb

from rag_chatbot.vectorstore import VectorStore

from .conftest import FakeLLM, make_chunk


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


def test_build_skips_when_index_is_current(settings, tmp_path, monkeypatch):
    import rag_chatbot.vectorstore as vs

    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "fake.pdf").write_bytes(b"%PDF-fake")
    s = settings.with_overrides(docs_dir=docs)
    chunks = [make_chunk("Power BI dashboards and reports " * 10, index=i) for i in range(3)]
    monkeypatch.setattr(vs, "load_documents", lambda _d: [])
    monkeypatch.setattr(vs, "chunk_pages", lambda *a, **k: chunks)

    llm = FakeLLM()
    store = VectorStore(s, llm)
    store.build(progress=None)
    calls = llm.embed_calls
    store.build(progress=None)  # nothing changed -> no re-embedding
    assert llm.embed_calls == calls
    store.build(rebuild=True, progress=None)
    assert llm.embed_calls > calls


def test_threshold_filters_irrelevant_results(settings, sample_chunks):
    store = VectorStore(settings.with_overrides(min_similarity=0.3), FakeLLM())
    store.index_chunks(sample_chunks, progress=None)

    relevant = store.search("Personal Gateway local PC")
    assert relevant and "Personal Gateway" in relevant[0].text
    assert relevant[0].citation == "Chapter 1: Intro, p. 100"

    assert store.search("purple elephant sandwich quantum banana") == []
    # raw search still returns k "least bad" results - what v0.0.1 sent to the LLM
    assert len(store.search_raw("purple elephant sandwich quantum banana", 3)) == 3
