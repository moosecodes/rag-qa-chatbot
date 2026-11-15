"""End-to-end smoke tests of the eval harness and CLI chat loop with the offline FakeLLM."""

import json

import pytest

import rag_chatbot.__main__ as cli
import rag_chatbot.evaluate as ev
from rag_chatbot.chat import RAGChatbot
from rag_chatbot.vectorstore import VectorStore

from .conftest import HAS_PDF, FakeLLM


@pytest.mark.skipif(not HAS_PDF, reason="PDF not available")
def test_eval_harness_runs_offline(settings, tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "RESULTS_DIR", tmp_path / "results")
    s = settings.with_overrides(top_k=5, min_similarity=0.15)
    llm = FakeLLM()
    store = VectorStore(s, llm)
    store.build(progress=None)
    report = ev.run(RAGChatbot(s, llm, store), use_judge=True, progress=lambda *_: None)

    assert 0 <= report["retrieval"]["hit_rate"] <= 1
    assert report["threshold"]["suggested_min_similarity"] > 0
    e2e = report["end_to_end"]
    assert len(e2e["in_domain"]) == len(ev.load_golden()["in_domain"])
    saved = json.loads((tmp_path / "results" / "latest.json").read_text())
    assert saved["settings"]["top_k"] == 5


def test_cli_chat_loop_keeps_history(settings, sample_chunks, monkeypatch, capsys):
    llm = FakeLLM(["Gateway answer [1].", "How does the Enterprise Gateway differ?",
                   "Enterprise answer [1]."])
    store = VectorStore(settings, llm)
    store.index_chunks(sample_chunks, progress=None)
    bot = RAGChatbot(settings, llm, store)
    monkeypatch.setattr(cli, "build_chatbot", lambda: bot)
    inputs = iter(["What is the Personal Gateway?", "and the enterprise one?", "/quit"])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(inputs))

    cli.main(["chat"])
    out = capsys.readouterr().out
    assert "Gateway answer" in out and "Enterprise answer" in out
    assert "(searched for: How does the Enterprise Gateway differ?)" in out
    assert len(llm.chat_calls) == 3  # answer, condense, answer
