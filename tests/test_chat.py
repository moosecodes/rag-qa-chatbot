import httpx
import openai
import pytest

from rag_chatbot.chat import RAGChatbot
from rag_chatbot.prompts import REFUSAL, SYSTEM_PROMPT
from rag_chatbot.vectorstore import VectorStore

from .conftest import FakeLLM


@pytest.fixture
def make_bot(settings, sample_chunks):
    def _make(llm=None, **overrides):
        llm = llm or FakeLLM()
        s = settings.with_overrides(**overrides) if overrides else settings
        store = VectorStore(s, llm)
        store.index_chunks(sample_chunks, progress=None)
        return RAGChatbot(s, llm, store), llm
    return _make


def test_answer_with_sources_and_metrics(make_bot):
    bot, llm = make_bot(FakeLLM(["The **Personal Gateway** connects local data [1]."]))
    res = bot.ask("What does the Personal Gateway do?")
    assert not res.refused and res.error is None
    assert res.sources and res.sources[0].pages == "100"
    assert res.metrics["total_tokens"] == 120
    assert {"retrieval_s", "generation_s", "latency_s"} <= res.metrics.keys()
    system, user = llm.chat_calls[0][0], llm.chat_calls[0][-1]
    assert system == {"role": "system", "content": SYSTEM_PROMPT}
    assert "[1] (book.pdf · Chapter 1: Intro, p. 100)" in user["content"]  # document + page


def test_off_topic_refuses_without_calling_llm(make_bot):
    bot, llm = make_bot()
    res = bot.ask("purple elephant sandwich quantum banana")
    assert res.refused and res.answer == REFUSAL and res.sources == []
    assert llm.chat_calls == []


def test_llm_failure_does_not_crash(make_bot):
    """v0.0.1 raised NameError on `response.usage` whenever the API call failed."""
    err = openai.APIConnectionError(request=httpx.Request("POST", "https://api.openai.com/v1/chat/completions"))
    bot, _ = make_bot(FakeLLM(fail_chat=err))
    res = bot.ask("What does the Personal Gateway do?")
    assert res.error and "APIConnectionError" in res.error
    assert res.answer.startswith("Sorry")


def test_embedding_failure_does_not_crash(make_bot, settings):
    bot, llm = make_bot()
    llm.fail_embed = RuntimeError("embeddings down")
    res = bot.ask("What does the Personal Gateway do?")
    assert res.error and "embeddings down" in res.error


def test_model_refusal_clears_sources(make_bot):
    bot, _ = make_bot(FakeLLM([REFUSAL]))
    res = bot.ask("What does the Personal Gateway cost?")
    assert res.refused and res.sources == []


def test_followup_is_condensed_using_history(make_bot):
    bot, llm = make_bot(FakeLLM(["How does the Enterprise Gateway differ from the Personal Gateway?",
                                 "It adds monitoring [1]."]))
    history = [{"role": "user", "content": "What is the Personal Gateway?"},
               {"role": "assistant", "content": "It connects local data [1]."}]
    res = bot.ask("And the enterprise one?", history)
    assert res.standalone_question.startswith("How does the Enterprise Gateway")
    assert "Enterprise Gateway" in res.sources[0].text
    final_messages = llm.chat_calls[-1]
    assert final_messages[1:3] == history  # prior turns passed to the model


def test_no_condense_call_without_history(make_bot):
    bot, llm = make_bot()
    bot.ask("What does the Personal Gateway do?")
    assert len(llm.chat_calls) == 1


def test_history_is_trimmed(make_bot):
    bot, llm = make_bot(max_history_turns=1)
    history = []
    for i in range(5):
        history += [{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": f"a{i}"}]
    llm.replies = ["What does the Personal Gateway do?", "answer"]
    bot.ask("follow up", history)
    final = llm.chat_calls[-1]
    assert [m["content"] for m in final[1:-1]] == ["q4", "a4"]


def test_empty_question(make_bot):
    bot, llm = make_bot()
    assert bot.ask("   ").refused and llm.chat_calls == []


# ---------------------------------------------------------------- streaming events

def test_stream_event_order(make_bot):
    bot, _ = make_bot(FakeLLM(["The Personal Gateway connects local data [1]."]))
    events = list(bot.ask_stream("What does the Personal Gateway do?"))
    types = [e["type"] for e in events]
    assert types[0] == "meta" and types[-1] == "done"
    assert set(types[1:-1]) == {"token"} and len(types) > 3  # streamed in pieces
    assert events[0]["sources"][0]["pages"] == "100"
    tokens = "".join(e["text"] for e in events if e["type"] == "token")
    assert tokens == events[-1]["answer"] == "The Personal Gateway connects local data [1]."


def test_stream_refusal_emits_text_without_llm(make_bot):
    bot, llm = make_bot()
    events = list(bot.ask_stream("purple elephant sandwich quantum banana"))
    assert events[0] == {"type": "meta", "standalone_question":
                         "purple elephant sandwich quantum banana", "sources": []}
    assert events[-1]["refused"] and events[-1]["answer"] == REFUSAL
    assert llm.chat_calls == []


def test_midstream_failure_keeps_partial_answer(make_bot):
    err = openai.APIConnectionError(request=httpx.Request("POST", "https://api.openai.com/v1/chat/completions"))
    bot, _ = make_bot(FakeLLM(["one two three four five"], fail_midstream=err))
    done = list(bot.ask_stream("What does the Personal Gateway do?"))[-1]
    assert done["answer"].startswith("one two")
    assert "request failed" in done["answer"] and done["error"]


# --------------------------------------------------------- multi-part questions

from rag_chatbot.chat import looks_multi_part  # noqa: E402


@pytest.mark.parametrize("question, multi", [
    ("What is the LIAR dataset, and which test compares two classifiers?", True),
    ("How do the survey and the metrics paper each describe AUC?", True),
    ("Which metrics are discussed in both papers?", True),
    ("What is X? How is it used?", True),
    ("What is the difference between formal and functional competence?", False),
    ("What does the Personal Gateway do?", False),
    ("Explain precision and recall", False),
])
def test_multi_part_gate(question, multi):
    assert looks_multi_part(question) is multi


SPLIT = '{"queries": ["What does the Personal Gateway do?", "What is row-level security?"]}'


def test_multi_part_question_gives_every_part_its_passages(make_bot):
    bot, llm = make_bot(FakeLLM([SPLIT, "Answer [1][2]."]), top_k=2)
    res = bot.ask("What does the Personal Gateway do, and what is row-level security?")
    texts = " ".join(s.text for s in res.sources)
    assert "Personal Gateway" in texts and "Row-level security" in texts
    assert res.metrics["queries"] == 2 and res.metrics["split_tokens"] == 120
    assert res.metrics["prompt_tokens"] == 200  # split call + answer, both counted
    assert len(llm.chat_calls) == 2


def test_single_part_question_makes_no_split_call(make_bot):
    bot, llm = make_bot(FakeLLM(["Answer [1]."]))
    res = bot.ask("What does the Personal Gateway do?")
    assert res.metrics["queries"] == 1 and "split_tokens" not in res.metrics
    assert len(llm.chat_calls) == 1


@pytest.mark.parametrize("reply", ["not json", '{"queries": []}', '{"wrong": 1}'])
def test_a_bad_split_falls_back_to_one_search(make_bot, reply):
    bot, llm = make_bot(FakeLLM([reply, "Answer [1]."]))
    res = bot.ask("What does the Personal Gateway do, and how?")
    assert not res.error and res.metrics["queries"] == 1 and res.sources


def test_multi_query_off(make_bot):
    bot, llm = make_bot(FakeLLM(["Answer [1]."]), multi_query="off")
    bot.ask("What does the Personal Gateway do, and what is row-level security?")
    assert len(llm.chat_calls) == 1


def test_search_many_round_robin_and_dedupe(make_bot):
    bot, _ = make_bot()
    got = bot.store.search_many(["Personal Gateway local PC", "row-level security roles",
                                 "Personal Gateway local PC"], k=3, min_similarity=0.0)
    assert len({c.id for c in got}) == len(got) == 3
    assert "Personal Gateway" in got[0].text and "Row-level" in got[1].text
