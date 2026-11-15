# Power BI RAG Q&A Chatbot

A retrieval-augmented chatbot that answers questions about Power BI from the book
*Introducing Microsoft Power BI* (Ferrari & Russo, Microsoft Press, 2016). Every answer
cites its sources by chapter and page. When the book doesn't cover a question, the bot
refuses instead of guessing.

**Web app:** a React chat UI with streamed answers, clickable `[n]` citations and a sources
panel, served by FastAPI with per-IP rate limiting and a daily spend cap.

**Measured:** retrieval hit@5 100%, all 6 out-of-scope questions refused, judge faithfulness
5.0/5 on an 18-question test set (see [Evaluation](#evaluation)).

The project started as a Johns Hopkins *Generative AI for Practitioners* notebook (tag
`v0.0.1`, archived in `notebooks/`) and was rebuilt as a tested Python package plus web app.

## Quick start

```bash
mamba activate AI-ML                           # tested on Python 3.11 (AI-ML) and 3.12
pip install -r requirements-dev.txt

cp .env.example .env                           # then set OPENAI_API_KEY
# put the PDF(s) in powerbi_docs/

pytest                                         # 58 offline tests, no API key needed
python -m rag_chatbot ingest                   # build the vector index (~195 chunks)
python -m rag_chatbot chat                     # terminal chat with memory
python -m rag_chatbot eval                     # quantitative evaluation (add --sweep)
```

### Web app (development)

```bash
# terminal 1 - API on :8000
uvicorn server.app:app --reload

# terminal 2 - React dev server on :5173 (proxies /api to :8000)
cd frontend && npm install && npm run dev
```

Open http://localhost:5173. For a production-style run, `npm run build` in `frontend/`, then
`uvicorn server.app:app` serves the UI at http://localhost:8000.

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
| `rag_chatbot/chat.py` | `RAGChatbot.ask_stream()` → `meta` / `token` / `done` events (`ask()` collects them) |
| `rag_chatbot/evaluate.py` | Retrieval, refusal, LLM-judge, and chunk-sweep evaluation |
| `eval/golden_set.json` | 18 labeled questions, 6 out-of-scope questions, 1 multi-turn conversation |
| `server/app.py` | FastAPI: `POST /api/chat` (SSE stream), `/api/info`, `/api/health`, serves the UI |
| `server/limits.py` | Per-IP sliding-window rate limiter and a daily USD budget |
| `frontend/` | React + TypeScript (Vite): streaming chat, citation chips, sources panel |

## Evaluation

`python -m rag_chatbot eval` on 18 labeled questions + 6 out-of-scope questions
(gpt-4o-mini, text-embedding-3-small, 400/60 chunks, k=5):

| Metric | Result |
|---|---|
| Retrieval hit@5 / hit@1 / MRR | 100% / 83% / 0.89 |
| In-scope answered / out-of-scope refused | 18/18 / 6/6 |
| Judge: faithfulness / correctness / citations (1–5) | 5.0 / 4.89 / 4.67 |
| Mean latency | ~2–3 s |

The judge was gpt-4o-mini grading its own answers (set `JUDGE_MODEL` for a stronger grader),
and 18 questions is a small set, so treat the scores as indicative.

## Deploy (Docker / Fly.io)

The image builds the UI, installs the API and includes the PDF from your local
`powerbi_docs/` (it is not in git, so deploy from a machine that has it).

```bash
docker build -t rag-qa-chatbot .
docker run -p 8080:8080 --env-file .env rag-qa-chatbot      # http://localhost:8080
```

Fly.io (config in `fly.toml`):

```bash
fly launch --no-deploy --copy-config          # choose a unique app name
fly secrets set OPENAI_API_KEY=sk-...
fly deploy --ha=false --build-secret openai_api_key=$OPENAI_API_KEY
```

`--ha=false` keeps a single machine, because rate limits and the budget live in memory. The
build secret pre-builds the index so cold starts are instant. **Also set a monthly budget on
your OpenAI project.** The in-app cap resets when the machine restarts.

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

- [x] Web app (FastAPI + React) with streaming answers
- [ ] Hybrid BM25 + dense retrieval and a reranker
- [ ] Persistent rate-limit and budget store (Redis) for multi-instance deploys
- [ ] Newer source documentation (Power BI / Fabric)
