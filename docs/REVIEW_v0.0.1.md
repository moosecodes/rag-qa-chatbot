# Baseline review — v0.0.1 (notebook submission)

Reviewed 2026-11-15 against tag `v0.0.1` (`bf77572`), file
`notebooks/Mustafa_Ishaq_JHU_Project1_RAG_QA_ChatBot_Final.ipynb`.
This is the "before" snapshot used to measure the refactor and the upcoming web app.

**Overall: 5.5 / 10.** A solid course-level RAG pipeline. The core works, but the evaluation
and parts of the analysis can't support the claims made about them.

| # | Feature | v0.0.1 | Main issue | Status after refactor |
|---|---|---|---|---|
| 1 | Setup and configuration | 6 | Colab-only; base URL and models hardcoded in several places | Fixed: `.env` + `config.py`, runs locally |
| 2 | Document loading and EDA | 6 | No text cleaning | Fixed: headers turned into metadata, broken words rejoined, front matter and ads dropped |
| 3 | Chunking experiment | 5 | Misread: every page under 332 tokens, so sizes of 500+ were the same | Fixed: chunks span pages within a chapter; sweep measures retrieval quality |
| 4 | Embeddings and vector store | 7 | Random IDs, so re-runs duplicated data | Fixed: stable IDs, upsert, manifest skips unchanged builds |
| 5 | CRUD demo | 7 | — | Kept in the notebook (archived) |
| 6 | Retrieval | 4 | No relevance threshold, so nonsense queries got 5 chunks | Fixed: cosine similarity + `MIN_SIMILARITY`, refusal without an LLM call |
| 7 | Prompt engineering | 6 | Two diverging prompts; script's prompt contradicts itself | Fixed: one prompt, numbered sources, inline citations |
| 8 | Generation | 7 | — | Kept: temperature 0, plus retries and backoff |
| 9 | `rag-chat.py` "chatbot" | 4 | 5 fixed queries, no history, `NameError` crash on API failure | Fixed: interactive chat with memory, question condensation, safe errors |
| 10 | Evaluation | 2 | Only counts and latency | Fixed: hit@k and MRR, threshold calibration, refusal rates, LLM judge, follow-up test, chunk sweep |
| 11 | Observations and insights | 3 | Insights #1, #2 and #4 misread the outputs | Corrected in README "Findings"; numbers now come from `eval` |
| 12 | Code quality | 5 | Duplication, private attributes, the notebook deleted *all* collections | Fixed: package, 40 offline tests, only this app's collection is ever reset |

## Key evidence from v0.0.1 outputs
- 407 pages → 407 chunks at every size ≥ 500; max page = 332 tokens.
- Nonsense query "purple elephant sandwich quantum banana" returned 5 chunks
  (L2 distance about 1.62–1.71, versus about 0.73 for a real question): cover page,
  copyright page, and others.
- `respond()` read `response.usage` after an `except` block, so any API error crashed it.
- Citations ("Chapter 1") came only from running headers that happened to be in the page text,
  never from metadata.

## Not yet addressed (planned)
- Hybrid search (BM25 + dense) and a cross-encoder reranker.
- Web UI (next milestone).
- The source is a single 2016 book; content is outdated relative to current Power BI / Fabric.

## Measured after the refactor (first live eval, 2026-11-15)

`python -m rag_chatbot eval --sweep`, gpt-4o-mini + text-embedding-3-small, 400/60 chunking,
k=5, MIN_SIMILARITY=0.30. The judge was gpt-4o-mini grading its own answers.

| Metric | Result |
|---|---|
| Retrieval hit@5 / hit@1 / MRR | 100% / 83% / 0.89 |
| In-domain questions answered | 18/18 |
| Out-of-domain refused | 6/6 (4 by the threshold with no LLM call, 2 by the LLM: Tableau, Copilot) |
| Follow-up (multi-turn) retrieval | 1/1 |
| Judge faithfulness / correctness / citations (1–5) | 5.00 / 4.83 / 4.56 |
| Latency mean / p95 | 1.99 s / 2.85 s (v0.0.1: ~4 s) |

Chunk sweep (hit@5 / hit@1): 150 → 0.94/0.72, 250 → 0.89/0.44, **400 → 1.00/0.83**,
600 → 1.00/0.67, 900 → 0.89/0.61. With 18 questions, each one is about 5.6 points, so
differences of one or two questions are noise.

Follow-ups made after this run: citations required on every claim (the weakest score);
the threshold suggestion no longer proposes values above the weakest real question;
`JUDGE_MODEL` setting added.
