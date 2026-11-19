"""Offline retrieval regression: replays the recorded papers index (eval/fixtures) through
the real VectorStore / BM25 / fusion code and fails if any mode gets worse than the
recorded baseline. No API key, no network: the embeddings come from the recording.

Re-record after an intended change to chunking or embeddings:
    python -m rag_chatbot eval --set papers --record-fixture
"""

import json

import pytest

from rag_chatbot.evaluate import FIXTURES, REPLAY_MODES, replay_retrieval

FIXTURE = FIXTURES / "papers_retrieval.json"
METRICS = ("hit_rate", "hit_at_1", "mrr", "precision_at_k", "recall_at_k", "ndcg_at_k")

pytestmark = pytest.mark.skipif(not FIXTURE.exists(), reason="no recorded fixture")


@pytest.fixture(scope="module")
def replayed():
    return {r["mode"]: r for r in replay_retrieval("papers", progress=lambda *a: None)}


@pytest.fixture(scope="module")
def baseline():
    return {r["mode"]: r for r in json.loads(FIXTURE.read_text())["baseline"]}


@pytest.mark.parametrize("mode", REPLAY_MODES)
def test_retrieval_does_not_regress(replayed, baseline, mode):
    for metric in METRICS:
        assert replayed[mode][metric] >= baseline[mode][metric] - 1e-9, (
            f"{mode} {metric}: {replayed[mode][metric]} < baseline {baseline[mode][metric]}")


def test_hybrid_beats_each_retriever_alone(replayed):
    """The reason hybrid is the default: keep it true."""
    for single in ("dense", "bm25"):
        assert replayed["hybrid"]["mrr"] > replayed[single]["mrr"]


def test_replay_needs_no_api_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    rows = replay_retrieval("papers", modes=("bm25",), progress=lambda *a: None)
    assert rows[0]["hit_rate"] > 0
