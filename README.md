# Power BI RAG Q&A Chatbot

A retrieval-augmented chatbot that answers questions about Power BI from the book
*Introducing Microsoft Power BI* (Ferrari & Russo, Microsoft Press, 2016). Every answer
cites its sources by chapter and page. When the book doesn't cover a question, the bot
refuses instead of guessing.

The project started as a Johns Hopkins *Generative AI for Practitioners* notebook (tag
[`v0.0.1`](notebooks/), archived in `notebooks/`). It has been rebuilt as a tested Python
package, which will be the engine behind the web app.

## Quick start

```bash
mamba activate AI-ML                           # tested on Python 3.11 (AI-ML) and 3.12
pip install -r requirements-dev.txt

cp .env.example .env                           # then set OPENAI_API_KEY
# put the PDF(s) in powerbi_docs/

pytest                                         # 41 offline tests, no API key needed
python -m rag_chatbot ingest                   # build the vector index (~195 chunks)
python -m rag_chatbot chat                     # interactive chat with memory
python -m rag_chatbot ask "What is DirectQuery?"
python -m rag_chatbot eval                     # quantitative evaluation (add --sweep)
```

## How it works

```text
PDF ─► parse running headers ─► clean text ─► chunk across pages ─► embed ─► Chroma (cosine)
        (chapter, page → metadata)   (rejoin words, drop ads/TOC)   (~400 tok, 60 overlap)

question ─► condense follow-up using chat history ─► top-k search ─► similarity ≥ threshold?
              no  ─► "I don't know" (no LLM call)
              yes ─► gpt-4o-mini with numbered sources ─► answer with [n] citations
```

| Module | Responsibility |
|---|---|
| `rag_chatbot/config.py` | All settings from env / `.env` |
| `rag_chatbot/ingest.py` | PDF loading, header parsing, cleaning, token-aware chunking |
| `rag_chatbot/vectorstore.py` | Idempotent Chroma indexing, thresholded search |
| `rag_chatbot/prompts.py` | The one system prompt, the follow-up rewrite prompt, the judge prompt |
| `rag_chatbot/chat.py` | `RAGChatbot.ask(question, history)` → answer, sources, metrics |
| `rag_chatbot/evaluate.py` | Retrieval, refusal, LLM-judge, and chunk-sweep evaluation |
| `eval/golden_set.json` | 18 labeled questions, 6 out-of-scope questions, 1 multi-turn conversation |

## Findings (corrected from v0.0.1)

1. **Chunk size didn't matter in v0.0.1, but not for the reason given.** Every page is under
   332 tokens and the splitter never crossed page boundaries, so any size of 500 or more gave
   exactly one chunk per page (407). Chunks are now built across pages within a chapter, and
   chunk size changes the output (150 → ~400 chunks, 400 → ~195, 800 → ~90). Its effect on
   retrieval is now measured: `python -m rag_chatbot eval --sweep`.
2. **Retrieval had no relevance cutoff.** A nonsense query still returned 5 chunks, including
   the cover page, and they were all sent to the LLM. Search now uses cosine similarity with a
   minimum threshold that is calibrated from data, and `eval` reports how well in-scope and
   out-of-scope questions separate. When nothing passes the threshold, the bot refuses without
   calling the LLM.
3. **Noise in the source text.** Running headers appeared in almost every chunk, and words
   were broken across lines. Headers are now stripped and turned into metadata (chapter, page),
   which makes real citations possible.
4. **Evaluation now measures quality.** Retrieval hit@k and MRR against labeled pages, refusal
   rate on out-of-scope questions, an LLM-as-judge for faithfulness, correctness and citations,
   and a multi-turn follow-up test.

See [`docs/REVIEW_v0.0.1.md`](docs/REVIEW_v0.0.1.md) for the full baseline review and ratings.

## Roadmap

- [ ] Web app (FastAPI + chat UI) on top of `RAGChatbot`
- [ ] Hybrid BM25 + dense retrieval and a reranker
- [ ] Streaming responses
- [ ] Newer source documentation (Power BI / Fabric)
