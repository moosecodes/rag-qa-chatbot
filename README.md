# RAG Q&A Chatbot for your documents

A retrieval-augmented chatbot that answers questions from documents you upload: PDFs, Word
(.docx, .doc), Excel (.xlsx, .xlsm, .xls), or ZIP archives of them. Every answer cites its
sources by document and page, section or spreadsheet row. When the documents don't cover a
question, the bot refuses instead of guessing.

**Web app:** a React chat UI with streamed answers, clickable `[n]` citations, a sources
panel and an admin-only **Documents** panel (upload, list, remove), served by FastAPI with
per-IP rate limiting and a daily spend cap.

**Measured** on the Power BI benchmark (the book *Introducing Microsoft Power BI*, which the
project was originally built around): retrieval hit@5 100%, all 6 out-of-scope questions
refused, judge faithfulness 5.0/5 on an 18-question test set (see [Evaluation](#evaluation)).

The project started as a Johns Hopkins *Generative AI for Practitioners* notebook (tag
`v0.0.1`, archived in `notebooks/`) and was rebuilt as a tested Python package plus web app.

## Quick start

```bash
mamba activate AI-ML                           # tested on Python 3.11 (AI-ML) and 3.12
pip install -r requirements-dev.txt

cp .env.example .env                           # set OPENAI_API_KEY (and ADMIN_TOKEN for web uploads)

pytest                                         # offline tests, no API key needed
python -m rag_chatbot add report.pdf docs.zip  # add documents (PDF / Word / Excel / ZIP)
python -m rag_chatbot list                     # what is indexed
python -m rag_chatbot chat                     # terminal chat with memory
python -m rag_chatbot remove report.pdf        # take a document out again
python -m rag_chatbot eval                     # Power BI benchmark (needs powerbi_docs/)
```

### Adding documents

| Type | How it is read | Citation |
|---|---|---|
| PDF | Text per page; running chapter headers become metadata when present | `file.pdf · Chapter 2, p. 14` |
| Word `.docx` | One section per Title / Heading 1; tables become `Header: value` rows | `file.docx · Heading` |
| Excel `.xlsx` / `.xlsm` | One line per row, `Header: value; ...`, per sheet | `file.xlsx · Sheet: Q1, rows 2–40` |
| Legacy `.doc` / `.xls` | Converted with LibreOffice (in the Docker image; locally, install it) | as above |
| `.zip` | Unpacked; every supported file inside is added (folders are flattened) | per file |

Documents live in `DOCS_DIR` (default `documents/`), and the index mirrors that folder.
Uploading a file with an existing name replaces it. Each upload is parsed and embedded before
it is saved, so a corrupt file or an API error never replaces a working document. Scanned PDFs
have no text layer and are rejected (run OCR first). Files copied into `DOCS_DIR` by hand are
picked up by `python -m rag_chatbot ingest` or the next server start. Only new or changed
files are re-embedded.

In the web app, **Documents** shows the library to everyone. Uploading and removing need the
`ADMIN_TOKEN` from `.env`. The token is kept in the browser tab only, and wrong tokens lock an
IP out for an hour after `ADMIN_FAILURES_PER_HOUR` attempts. Without `ADMIN_TOKEN`, uploads
are disabled.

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
PDF / Word / Excel ─► extract text + location (page, heading, row) ─► chunk ─► embed ─► Chroma
(.doc/.xls via LibreOffice, ZIPs unpacked)   (~400 tok, 60 overlap, per document)   (cosine)

question ─► condense follow-up using chat history ─► top-k search ─► similarity ≥ threshold?
              no  ─► "I don't know" (no LLM call)
              yes ─► gpt-4o-mini with numbered sources ─► answer with [n] citations
```

| Module | Responsibility |
|---|---|
| `rag_chatbot/config.py` | All settings from env / `.env` |
| `rag_chatbot/ingest.py` | PDF / Word / Excel / legacy loading, ZIP unpacking, cleaning, token-aware chunking |
| `rag_chatbot/vectorstore.py` | Per-document Chroma indexing (only changed files re-embedded), thresholded search |
| `rag_chatbot/library.py` | The document library: safe upload, replace and remove, shared by the API and CLI |
| `rag_chatbot/prompts.py` | The one system prompt, the follow-up rewrite prompt, the judge prompt |
| `rag_chatbot/chat.py` | `RAGChatbot.ask_stream()` → `meta` / `token` / `done` events (`ask()` collects them) |
| `rag_chatbot/evaluate.py` | Retrieval, refusal, LLM-judge, and chunk-sweep evaluation |
| `eval/golden_set.json` | 18 labeled questions, 6 out-of-scope questions, 1 multi-turn conversation |
| `server/app.py` | FastAPI: `POST /api/chat` (SSE stream), `/api/documents` (list; upload / delete with the admin token), `/api/info`, `/api/health`, serves the UI |
| `server/limits.py` | Per-IP sliding-window rate limiter and a daily USD budget |
| `frontend/` | React + TypeScript (Vite): streaming chat, citation chips, sources panel, documents panel |

## Evaluation

The golden set targets the book *Introducing Microsoft Power BI*, so `eval` indexes that PDF
into its own `eval-benchmark` collection (`--docs DIR`, default `powerbi_docs/`, or set
`EVAL_DOCS_DIR`) and never touches your uploaded documents. Results on 18 labeled questions + 6
out-of-scope questions (gpt-4o-mini, text-embedding-3-small, 400/60 chunks, k=5):

| Metric | Result |
|---|---|
| Retrieval hit@5 / hit@1 / MRR | 100% / 83% / 0.89 |
| In-scope answered / out-of-scope refused | 18/18 / 6/6 |
| Judge: faithfulness / correctness / citations (1–5) | 5.0 / 4.89 / 4.67 |
| Mean latency | ~2–3 s |

The judge was gpt-4o-mini grading its own answers (set `JUDGE_MODEL` for a stronger grader),
and 18 questions is a small set, so treat the scores as indicative.

## Deploy (Docker behind a reverse proxy)

The image builds the UI, installs the API and LibreOffice (for `.doc` / `.xls`), and ships with
no documents. Uploaded documents and the index are kept in the `documents` and `index` Docker
volumes, so they survive rebuilds.

```bash
cp .env.example .env                           # set OPENAI_API_KEY and ADMIN_TOKEN
docker compose up -d --build                   # serves on 127.0.0.1:8080
```

Upload through the web app's **Documents** panel, or with curl:

```bash
curl -H "Authorization: Bearer $ADMIN_TOKEN" -F files=@report.pdf -F files=@more.zip \
     https://your-host/api/documents
```

The container trusts `X-Forwarded-For` (`TRUST_PROXY_HEADERS=true`) for per-IP rate
limiting, so it must only be reachable through a reverse proxy that overwrites that header.
`docker-compose.yml` binds to `127.0.0.1` by default; set `BIND_ADDR` / `HOST_PORT` when the
proxy runs in a Docker network. [`deploy/Caddyfile.ats.snippet`](deploy/Caddyfile.ats.snippet)
is a Caddy site block with HTTPS and unbuffered streaming.

Run a single container: rate limits and the daily budget live in memory and reset on
restart. **Also set a monthly budget on your OpenAI project.**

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
- [x] Upload your own documents (PDF, Word, Excel, ZIP)
- [ ] OCR for scanned PDFs
- [ ] Background indexing with progress for very large uploads
