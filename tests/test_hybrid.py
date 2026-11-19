"""Hybrid retrieval: BM25, rank fusion, LLM reranking and their wiring in the store."""

import pytest

from rag_chatbot.hybrid import BM25, llm_rerank, rrf, tokenize
from rag_chatbot.vectorstore import VectorStore

from .conftest import FakeLLM


def test_tokenize_drops_stopwords_and_folds_plurals():
    assert tokenize("What are the Gateways' policies, and DAX measures?") == [
        "gateway", "policy", "dax", "measure"]


def test_bm25_prefers_rare_exact_terms():
    ids = ["a", "b", "c"]
    texts = ["Power BI reports and dashboards for everyone.",
             "The CALCULATE function changes filter context in DAX.",
             "Reports can be shared with dashboards in Power BI."]
    bm = BM25(ids, texts)
    assert bm.top("How does CALCULATE work?", 3)[0][0] == "b"
    assert bm.top("unrelated words entirely", 3) == []
    assert BM25([], []).top("anything", 3) == []


def test_rrf_rewards_agreement():
    assert rrf([["a", "b", "c"], ["b", "c", "a"]])[0] == "b"
    assert rrf([["x"], []]) == ["x"]


def test_llm_rerank_orders_by_score_and_falls_back():
    llm = FakeLLM(['{"scores": [{"n": 1, "score": 2}, {"n": 2, "score": 9}, {"n": 3, "score": 5}]}'])
    order, usage = llm_rerank(llm, "q", ["p1", "p2", "p3"])
    assert order == [1, 2, 0] and usage.prompt_tokens == 100
    order, usage = llm_rerank(FakeLLM(["not json"]), "q", ["p1", "p2"])
    assert order == [0, 1] and usage is None  # a bad reply never breaks search
    order, usage = llm_rerank(FakeLLM(fail_chat=RuntimeError("down")), "q", ["p1", "p2"])
    assert order == [0, 1]


@pytest.fixture
def keyword_store(settings, sample_chunks):
    """Sample chunks plus one whose only link to the query is a rare exact term."""
    from .conftest import make_chunk
    chunks = sample_chunks + [make_chunk(
        "Use the XYZZY-77 connector setting for legacy mainframe sources.", pages=("200",),
        index=9)]
    def _make(mode, llm=None):
        s = settings.with_overrides(retrieval=mode, hybrid_pool=6, rerank_candidates=6)
        store = VectorStore(s, llm or FakeLLM())
        store.index_chunks(chunks, progress=None)
        return store
    return _make


def test_hybrid_returns_k_results_with_cosine_similarity(keyword_store):
    store = keyword_store("hybrid")
    res = store.search_raw("XYZZY-77 connector", 3)
    assert len(res) == 3 and "XYZZY-77" in res[0].text
    assert all(-1 <= r.similarity <= 1 for r in res)


def test_bm25_mode_ranks_by_keywords_only(keyword_store):
    store = keyword_store("bm25")
    res = store.search_raw("XYZZY-77 connector", 3)
    assert "XYZZY-77" in res[0].text and all(-1 <= r.similarity <= 1 for r in res)
    assert store.search_raw("zzzz-no-such-term", 3) == []  # no keyword overlap, no results


def test_rerank_reorders_and_reports_usage(keyword_store):
    reply = '{"scores": [' + ", ".join(
        f'{{"n": {i}, "score": {10 if i == 2 else 1}}}' for i in range(1, 7)) + "]}"
    llm = FakeLLM([reply])
    store = keyword_store("hybrid_rerank", llm)
    plain = keyword_store("hybrid").search_raw("Personal Gateway local PC", 3)
    usage: dict = {}
    reranked = store.search_raw("Personal Gateway local PC", 3, usage=usage)
    assert reranked[0].id == plain[1].id  # the reranker's top pick moved to first place
    assert usage == {"prompt_tokens": 100, "completion_tokens": 20}


def test_rerank_tokens_count_toward_chat_metrics(keyword_store):
    from rag_chatbot.chat import RAGChatbot
    llm = FakeLLM(['{"scores": []}', "The Personal Gateway connects local data [1]."])
    store = keyword_store("hybrid_rerank", llm)
    res = RAGChatbot(store.settings, llm, store).ask("What does the Personal Gateway do?")
    assert res.metrics["prompt_tokens"] == 200  # rerank call + answer call


def test_unknown_mode_is_an_error(keyword_store):
    with pytest.raises(ValueError, match="RETRIEVAL"):
        keyword_store("dense").search_raw("gateway", 3, mode="magic")


def test_empty_collection_skips_everything(settings):
    llm = FakeLLM()
    store = VectorStore(settings.with_overrides(retrieval="hybrid_rerank"), llm)
    assert store.search_raw("anything", 3) == [] and llm.embed_calls == 0


def test_eval_retrieval_comparison_offline(keyword_store):
    from rag_chatbot.evaluate import retrieval_comparison
    store = keyword_store("dense", FakeLLM(['{"scores": []}'] * 5))
    items = [{"question": "Personal Gateway local PC", "expected_pages": ["100"]},
             {"question": "XYZZY-77 connector", "expected_pages": ["200"]}]
    rows = retrieval_comparison(store, items, 3, progress=lambda *_: None)
    assert [r["mode"] for r in rows] == ["dense", "bm25", "hybrid", "hybrid_rerank"]
    assert all(0 <= r[m] <= 1 for r in rows for m in ("mrr", "precision_at_k", "recall_at_k",
                                                       "ndcg_at_k"))
    assert rows[0]["rerank_tokens_per_q"] == 0 and rows[3]["rerank_tokens_per_q"] > 0
