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


def test_cli_add_list_remove(settings, tmp_path, monkeypatch, capsys):
    from .conftest import write_docx, write_xlsx

    s = settings.with_overrides(docs_dir=tmp_path / "library")
    monkeypatch.setattr(cli, "_store", lambda: VectorStore(s, FakeLLM()))
    doc = write_docx(tmp_path / "guide.docx", [("Setup", ["Install the gateway first. " * 8])])
    sheet = write_xlsx(tmp_path / "plans.xlsx", {"Plans": [["Plan", "Price"], ["Pro", 10]]})

    cli.main(["add", str(doc), str(sheet)])
    out = capsys.readouterr().out
    assert "guide.docx: added" in out and "plans.xlsx: added" in out

    cli.main(["list"])
    out = capsys.readouterr().out
    assert "guide.docx" in out and "plans.xlsx" in out

    cli.main(["remove", "guide.docx"])
    cli.main(["list"])
    out = capsys.readouterr().out
    assert "guide.docx: removed" in out and "plans.xlsx" in out.split("removed")[-1]

    with pytest.raises(SystemExit):
        cli.main(["add", str(tmp_path / "missing.pdf")])


def test_cli_eval_needs_benchmark_pdf(tmp_path, monkeypatch, capsys):
    with pytest.raises(SystemExit):
        cli.main(["eval", "--docs", str(tmp_path)])
    assert "No benchmark PDF" in capsys.readouterr().err
