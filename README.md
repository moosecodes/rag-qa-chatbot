# RAG Q&A Chatbot for your documents

[![CI](https://github.com/moosecodes/rag-qa-chatbot/actions/workflows/ci.yml/badge.svg)](https://github.com/moosecodes/rag-qa-chatbot/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Live:** https://rag-chatbot.moosecodes.net

<!-- Demo GIF: record upload -> question -> click a citation, save as docs/demo.gif, then
     replace this comment with: ![Demo](docs/demo.gif) -->

A retrieval-augmented chatbot that answers questions from documents you upload: PDFs, Word
(.docx, .doc), Excel (.xlsx, .xlsm, .xls), or ZIP archives of them. Every answer cites its
sources by document and page, section or spreadsheet row. When the documents don't cover a
question, the bot refuses instead of guessing.

**Web app:** a React chat UI with streamed answers, clickable `[n]` citations, a sources
panel where **View in PDF** opens the original page with the cited passage highlighted, and a
**My documents** panel (upload, list, remove). Users sign in with Google, and each
account's documents are private to it. FastAPI serves it with per-user rate limits and storage
caps and a global daily spend cap.

**Measured** on the Power BI benchmark (the book *Introducing Microsoft Power BI*, which the
project was originally built around): retrieval hit@5 100%, all 6 out-of-scope questions
refused, judge faithfulness 5.0/5 on an 18-question test set (see [Evaluation](#evaluation)).

The project started as a Johns Hopkins *Generative AI for Practitioners* notebook (tag
`v0.0.1`, archived in `notebooks/`) and was rebuilt as a tested Python package plus web app.

## Quick start

```bash
mamba activate AI-ML                           # tested on Python 3.11 (AI-ML) and 3.12
pip install -r requirements-dev.txt

cp .env.example .env                           # set OPENAI_API_KEY (+ Google sign-in vars for the web app)

pytest                                         # offline tests, no API key needed
ruff check . && mypy                            # lint and type check (also run in CI)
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

From the CLI, documents live in `DOCS_DIR` (default `documents/`), and the index mirrors that
folder. In the web app, each user gets their own folder and index (see below).
Uploading a file with an existing name replaces it. Each upload is parsed and embedded before
it is saved, so a corrupt file or an API error never replaces a working document. In the web
app, indexing runs in the background: the upload returns at once and the documents panel shows
a progress bar per file (`GET /api/documents/jobs/{id}`). Scanned PDFs
have no text layer and are rejected (run OCR first). Files copied into `DOCS_DIR` by hand are
picked up by `python -m rag_chatbot ingest` or the next server start. Only new or changed
files are re-embedded.

### Sign-in and private libraries (web app)

Every page and API call except `/api/health` needs a Google sign-in. Access is controlled in
Google Cloud Console: while the OAuth consent screen's publishing status is **Testing**, only
the **test users** listed there can sign in. Everyone else is stopped at Google's page. Do
not publish the OAuth app unless you want any Google account to get in.

| What | Where |
|---|---|
| A user's files | `DOCS_DIR/users/<id>/` (`<id>` is a hash of the Google account id; no emails on disk) |
| A user's index | Chroma collection `user-<id>` |
| Chat history | Never stored on the server; it lives in the browser tab |
| Session | Signed, HttpOnly, SameSite=Lax cookie, valid `SESSION_DAYS` (default 7) |

Users can't list, search or delete each other's documents. Each user is capped at
`MAX_USER_DOCS` documents and `MAX_USER_MB` of storage, and `RATE_LIMIT_PER_MINUTE` /
`RATE_LIMIT_PER_DAY` questions. `DAILY_BUDGET_USD` stays a global cap. Removing someone from
the test users stops new sign-ins; an existing session lasts until it expires (or until you
change `SESSION_SECRET`, which signs everyone out).

### "Try the demo" (no sign-in)

With `DEMO_ENABLED=true`, the sign-in page also offers **Try the demo**. Guests get a short
session (`DEMO_SESSION_HOURS`) on a shared, **read-only** library, so they can't upload or
remove anything, and they never see users' documents. Guest questions are limited per IP
(`DEMO_RATE_PER_MINUTE` / `DEMO_RATE_PER_DAY`), and the global daily budget still applies.
The button only appears once the demo library has documents. To fill it, copy files into
`DOCS_DIR/demo/` and restart. You can also add starter questions, one per line, in
`DOCS_DIR/demo/suggestions.txt`. With Docker:

```bash
sudo docker compose exec app mkdir -p /app/documents/demo
sudo docker compose cp sample.pdf app:/app/documents/demo/
sudo docker compose cp suggestions.txt app:/app/documents/demo/
sudo docker compose restart app
```

**Google OAuth client setup:** in Google Cloud Console, go to APIs & Services, then Credentials,
then Create credentials, then OAuth client ID, and pick Web application. Add the authorized
redirect URI `https://<your host>/api/auth/callback` (and `http://localhost:5173/api/auth/callback`
for local dev), then put the client ID and secret in `.env` as `GOOGLE_CLIENT_ID` /
`GOOGLE_CLIENT_SECRET`. Set `PUBLIC_URL` to the same origin, and `SESSION_SECRET` to a long
random value.

### Web app (development)

```bash
# terminal 1 - API on :8000
uvicorn server.app:app --reload

# terminal 2 - React dev server on :5173 (proxies /api to :8000)
cd frontend && npm install && npm run dev
```

End-to-end tests drive the built UI in Chromium (desktop and phone sizes) against the real
app with an offline fake LLM ([`e2e/app_server.py`](e2e/app_server.py)), so they need no API
key: try the demo, ask a suggested question, check the cited answer, open the highlighted PDF
passage, and fail on any Content-Security-Policy violation. CI runs them on every push.

```bash
cd frontend && npm run build && npx playwright install chromium && npm run e2e
```

Open http://localhost:5173 (with `PUBLIC_URL=http://localhost:5173` in `.env`, so Google
redirects back through the dev server). For a production-style run, `npm run build` in `frontend/`, then
`uvicorn server.app:app` serves the UI at http://localhost:8000.

## How it works

```text
PDF / Word / Excel ─► extract text + location (page, heading, row) ─► chunk ─► embed ─► Chroma
(.doc/.xls via LibreOffice, ZIPs unpacked)   (~400 tok, 60 overlap, per document)   (cosine)

question ─► condense follow-up using chat history ─► top-k search ─► similarity ≥ threshold?
              no  ─► "I don't know" (no LLM call)
              yes ─► gpt-6-luna with numbered sources ─► answer with [n] citations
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
| `server/app.py` | Wires the FastAPI app: middleware (Origin check, security headers), routers, the built UI |
| `server/routes/` | One router per area: `auth.py` (Google sign-in, demo, `/api/me`), `documents.py` (the user's own library), `chat.py` (`POST /api/chat`, SSE stream), `meta.py` (`/api/info`, `/api/health`) |
| `server/context.py`, `settings.py` | Shared limiters, signers and identity helpers; web settings from env |
| `server/auth.py` | Google OpenID Connect (authorization code + PKCE) and signed session cookies |
| `server/users.py` | Per-user workspaces: private document folder + Chroma collection per account |
| `server/limits.py` | Per-IP sliding-window rate limiter and a daily USD budget |
| `server/jobs.py` | Background indexing jobs for uploads, with per-file progress |
| `frontend/` | React + TypeScript (Vite): streaming chat, citation chips, sources panel, documents panel |

## Evaluation

The golden set targets the book *Introducing Microsoft Power BI*, so `eval` indexes that PDF
into its own `eval-benchmark` collection (`--docs DIR`, default `powerbi_docs/`, or set
`EVAL_DOCS_DIR`) and never touches your uploaded documents. Results on 18 labeled questions + 6
out-of-scope questions (measured with gpt-4o-mini, the chat model before gpt-6-luna;
text-embedding-3-small, 400/60 chunks, k=5):

| Metric | Result |
|---|---|
| Retrieval hit@5 / hit@1 / MRR | 100% / 83% / 0.89 |
| In-scope answered / out-of-scope refused | 18/18 / 6/6 |
| Judge: faithfulness / correctness / citations (1–5) | 5.0 / 4.89 / 4.67 |
| Mean latency | ~2–3 s |

The judge was gpt-4o-mini grading its own answers (set `JUDGE_MODEL` for a stronger grader),
and 18 questions is a small set, so treat the scores as indicative.

### Retrieval modes: measured, and not switched on

`RETRIEVAL` can be `dense` (the default), `hybrid` (BM25 keyword search fused with embeddings
by reciprocal rank fusion) or `hybrid_rerank` (hybrid, then the chat model reorders the top 12).
`python -m rag_chatbot eval --compare-retrieval` runs all three on the same index and questions:

| Mode | hit@5 | hit@1 | MRR | Latency / question | Extra tokens / question |
|---|---|---|---|---|---|
| dense | 100% | 83% | 0.894 | 0.22 s | 0 |
| hybrid | 100% | 83% | 0.898 | 0.29 s | 0 |
| hybrid + rerank | 100% | 83% | 0.874 | 2.54 s | ~2,500 |

On this benchmark, dense retrieval is already near the ceiling: the labelled page is ranked
first for 15 of 18 questions, so the modes differ on only 5 questions. Hybrid fixed two of
them and slipped on two (within noise). The reranker moved the labelled page down on three
questions, possibly by preferring an equally good passage on an unlabelled page, while adding
2+ seconds and ~$0.0004 per question. So the default stays `dense`. Hybrid search should matter
more on corpora with many exact identifiers (product codes, function names, error codes),
which this benchmark doesn't exercise. A larger, keyword-heavy test set is the next step
before switching modes.

## Deploy (Docker behind a reverse proxy)

The image builds the UI, installs the API and LibreOffice (for `.doc` / `.xls`), and ships with
no documents. Uploaded documents and the index are kept in the `documents` and `index` Docker
volumes, so they survive rebuilds.

```bash
cp .env.example .env    # OPENAI_API_KEY, GOOGLE_CLIENT_ID/SECRET, PUBLIC_URL, SESSION_SECRET
docker compose up -d --build                   # serves on 127.0.0.1:8080
```

The container trusts `X-Forwarded-For` (`TRUST_PROXY_HEADERS=true`) for the per-IP sign-in
rate limit, so it must only be reachable through a reverse proxy that overwrites that header.
`docker-compose.yml` binds to `127.0.0.1` by default; set `BIND_ADDR` / `HOST_PORT` when the
proxy runs in a Docker network. [`deploy/Caddyfile.rag-chatbot.snippet`](deploy/Caddyfile.rag-chatbot.snippet)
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
- [x] Hybrid BM25 + dense retrieval and an LLM reranker (measured; off by default, see Evaluation)
- [ ] A larger, keyword-heavy benchmark to re-test hybrid retrieval
- [ ] Persistent rate-limit and budget store (Redis) for multi-instance deploys
- [x] Upload your own documents (PDF, Word, Excel, ZIP)
- [ ] OCR for scanned PDFs
- [x] Background indexing with per-file progress for large uploads
