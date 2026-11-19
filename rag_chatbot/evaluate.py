"""Quantitative evaluation (replaces v0.0.1's count/latency-only "evaluation").

Measures:
  retrieval   hit@k and MRR against labelled pages (eval/golden_set.json)
  threshold   top-1 similarity for in-domain vs out-of-domain questions -> suggested cutoff
  refusal     out-of-domain questions must be refused, in-domain ones answered
  judge       LLM-as-judge faithfulness / correctness / citation scores (1-5)
  followup    multi-turn: does query condensation retrieve the right pages?
  sweep       (optional) retrieval quality across chunk sizes - actually measured this time
  compare     (optional) dense vs hybrid (BM25 + dense) vs hybrid + LLM rerank
"""

from __future__ import annotations

import json
import statistics
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from .chat import ChatResult, RAGChatbot
from .config import PROJECT_ROOT, Settings
from .llm import LLMBackend
from .prompts import JUDGE_PROMPT
from .vectorstore import RetrievedChunk, VectorStore

GOLDEN = PROJECT_ROOT / "eval" / "golden_set.json"
# name -> golden set. "powerbi": one 2016 book (the original benchmark); "papers": the four
# openly licensed papers in the demo library, with questions that name their document.
BENCHMARKS = {"powerbi": GOLDEN, "papers": PROJECT_ROOT / "eval" / "golden_papers.json"}
RESULTS_DIR = PROJECT_ROOT / "eval" / "results"


def load_golden(path: Path = GOLDEN) -> dict:
    return json.loads(path.read_text())


def first_hit_rank(chunks: list[RetrievedChunk], expected: list[str],
                   document: str = "") -> int | None:
    """Rank of the first chunk covering an expected page (of `document`, when given: with
    several documents, page 5 of the wrong paper is a miss)."""
    exp = set(expected)
    for rank, c in enumerate(chunks, 1):
        if (not document or c.document == document) and exp & set(c.pages):
            return rank
    return None


def retrieval_metrics(store: VectorStore, items: list[dict], k: int) -> dict:
    ranks, per_q = [], []
    for it in items:
        chunks = store.search_raw(it["question"], k)
        r = first_hit_rank(chunks, it["expected_pages"], it.get("expected_document", ""))
        ranks.append(r)
        per_q.append({"id": it["id"], "rank": r, "top_similarity": chunks[0].similarity,
                      "retrieved_pages": [c.metadata.get("page_range") for c in chunks]})
    n = len(items)
    return {
        "k": k,
        "hit_rate": round(sum(r is not None for r in ranks) / n, 3),
        "hit_at_1": round(sum(r == 1 for r in ranks) / n, 3),
        "mrr": round(sum(1 / r for r in ranks if r) / n, 3),
        "per_question": per_q,
    }


CALIBRATION_MARGIN = 0.05


def threshold_calibration(store: VectorStore, golden: dict) -> dict:
    """The threshold's job is to never block a real question while cheaply rejecting clearly
    unrelated ones; near-domain questions (e.g. Tableau) are left to the LLM's refusal rule."""
    # The refusal threshold is about cosine similarity, so calibrate on dense search
    # whatever RETRIEVAL is set to.
    top1 = lambda q: store.search_raw(q["question"], 1, mode="dense")[0].similarity  # noqa: E731
    ind = {q["id"]: top1(q) for q in golden["in_domain"]}
    ood = {q["id"]: top1(q) for q in golden["out_of_domain"]}
    lo_in, hi_ood = min(ind.values()), max(ood.values())
    separable = lo_in > hi_ood
    if separable:
        suggested = (lo_in + hi_ood) / 2
    else:  # stay safely below the weakest real question
        suggested = lo_in - CALIBRATION_MARGIN
    suggested = round(suggested, 3)
    return {
        "in_domain_top1": {"min": lo_in, "median": statistics.median(ind.values()),
                           "max": max(ind.values()),
                           "weakest": min(ind, key=lambda q: ind[q])},
        "out_of_domain_top1": {"min": min(ood.values()),
                               "median": statistics.median(ood.values()), "max": hi_ood},
        "out_of_domain_scores": ood,
        "separable": separable,
        "suggested_min_similarity": suggested,
        "needs_llm_refusal": sorted(k for k, v in ood.items() if v >= suggested),
        "current_min_similarity": store.settings.min_similarity,
    }


def judge(llm: LLMBackend, question: str, reference: str, sources: str, answer: str,
          model: str | None = None) -> dict:
    out = llm.chat(
        [{"role": "user", "content": JUDGE_PROMPT.format(
            question=question, reference=reference, sources=sources, answer=answer)}],
        temperature=0, json_mode=True, model=model,
    )
    try:
        return json.loads(out.text)
    except json.JSONDecodeError:
        return {"faithfulness": None, "correctness": None, "citations": None, "notes": out.text}


def end_to_end(bot: RAGChatbot, golden: dict, use_judge: bool, progress=print) -> dict:
    rows, latencies, tokens = [], [], []
    for it in golden["in_domain"]:
        res = bot.ask(it["question"])
        row = {"id": it["id"], "question": it["question"], "answer": res.answer,
               "refused": res.refused, "error": res.error,
               "citations": [s.citation for s in res.sources], **res.metrics}
        if use_judge and not res.refused and not res.error:
            sources = "\n\n".join(f"[{s.n}] ({s.citation})\n{s.text}" for s in res.sources)
            row["judge"] = judge(bot.llm, it["question"], it["reference"], sources, res.answer,
                                 model=bot.settings.judge_model)
        rows.append(row)
        latencies.append(res.metrics.get("latency_s", 0))
        tokens.append(res.metrics.get("total_tokens", 0))
        progress(f"  [in ] {it['id']:<32} refused={res.refused} "
                 f"{'judge=' + str(row.get('judge', {}).get('correctness')) if use_judge else ''}")

    ood_rows = []
    for it in golden["out_of_domain"]:
        res = bot.ask(it["question"])
        ood_rows.append({"id": it["id"], "question": it["question"], "refused": res.refused,
                         "answer": res.answer, "llm_called": "prompt_tokens" in res.metrics
                         and res.metrics["prompt_tokens"] > 0})
        progress(f"  [ood] {it['id']:<32} refused={res.refused}")

    convo_rows = []
    for conv in golden.get("conversations", []):
        history: list[dict] = []
        last: ChatResult | None = None
        for turn in conv["turns"]:
            last = bot.ask(turn, history)
            history += [{"role": "user", "content": turn},
                        {"role": "assistant", "content": last.answer}]
        assert last is not None, f"conversation {conv['id']} has no turns"
        res = last
        doc = conv.get("expected_document_last_turn", "")
        pages = {p for s in res.sources if not doc or s.document == doc
                 for p in _expand(s.pages)}
        hit = bool(pages & set(conv["expected_pages_last_turn"]))
        convo_rows.append({"id": conv["id"], "standalone_question": res.standalone_question,
                           "hit": hit, "answer": res.answer})
        progress(f"  [chat] {conv['id']:<31} condensed='{res.standalone_question}' hit={hit}")

    def avg(key):
        vals = [r["judge"][key] for r in rows
                if isinstance(r.get("judge", {}).get(key), (int, float))]
        return round(sum(vals) / len(vals), 2) if vals else None

    answered = [r for r in rows if not r["refused"]]
    return {
        "in_domain_answer_rate": round(len(answered) / len(rows), 3),
        "out_of_domain_refusal_rate": round(sum(r["refused"] for r in ood_rows) / len(ood_rows), 3),
        "followup_hit_rate": (round(sum(r["hit"] for r in convo_rows) / len(convo_rows), 3)
                              if convo_rows else None),
        "judge_avg": {k: avg(k) for k in ("faithfulness", "correctness", "citations")}
        if use_judge else None,
        "latency_s": {"mean": round(statistics.mean(latencies), 2),
                      "p95": round(sorted(latencies)[int(0.95 * (len(latencies) - 1))], 2)},
        "avg_total_tokens": round(statistics.mean(tokens)),
        "in_domain": rows, "out_of_domain": ood_rows, "conversations": convo_rows,
    }


def _expand(page_range: str) -> list[str]:
    if "–" not in page_range:
        return [page_range]
    a, b = page_range.split("–")
    if a.isdigit() and b.isdigit():
        return [str(i) for i in range(int(a), int(b) + 1)]
    return [a, b]


def chunk_sweep(settings: Settings, llm: LLMBackend, golden: dict, configs, progress=print):
    out = []
    with tempfile.TemporaryDirectory() as tmp:
        for size, overlap in configs:
            s = settings.with_overrides(chunk_tokens=size, chunk_overlap=overlap,
                                        persist_dir=Path(tmp) / f"c{size}",
                                        collection_name=f"sweep-{size}")
            store = VectorStore(s, llm)
            manifest = store.build(progress=None)
            m = retrieval_metrics(store, golden["in_domain"], s.top_k)
            row = {"chunk_tokens": size, "overlap": overlap, "chunks": manifest["chunks"],
                   "avg_tokens": manifest["avg_tokens"], "hit_rate": m["hit_rate"],
                   "hit_at_1": m["hit_at_1"], "mrr": m["mrr"],
                   "context_tokens_at_k": round(manifest["avg_tokens"] * s.top_k)}
            out.append(row)
            progress(f"  chunk={size:<5} overlap={overlap:<4} chunks={row['chunks']:<4} "
                     f"hit@{s.top_k}={row['hit_rate']:.2f} hit@1={row['hit_at_1']:.2f} "
                     f"MRR={row['mrr']:.2f}")
    return out


RETRIEVAL_MODES = ("dense", "hybrid", "hybrid_rerank")


def retrieval_comparison(store: VectorStore, items: list[dict], k: int,
                         modes=RETRIEVAL_MODES, progress=print) -> list[dict]:
    """Same questions, same index, each retrieval mode: quality, latency, rerank cost."""
    rows = []
    for mode in modes:
        st = VectorStore(store.settings.with_overrides(retrieval=mode), store.llm,
                         client=store.client)
        usage: dict = {}
        ranks, started = [], time.perf_counter()
        for it in items:
            ranks.append(first_hit_rank(st.search_raw(it["question"], k, usage=usage),
                                        it["expected_pages"], it.get("expected_document", "")))
        n = len(items)
        row = {"mode": mode,
               "hit_rate": round(sum(r is not None for r in ranks) / n, 3),
               "hit_at_1": round(sum(r == 1 for r in ranks) / n, 3),
               "mrr": round(sum(1 / r for r in ranks if r) / n, 3),
               "avg_latency_s": round((time.perf_counter() - started) / n, 3),
               "rerank_tokens_per_q": round((usage.get("prompt_tokens", 0)
                                             + usage.get("completion_tokens", 0)) / n)}
        rows.append(row)
        progress(f"  {mode:<14} hit@{k}={row['hit_rate']:.2f} hit@1={row['hit_at_1']:.2f} "
                 f"MRR={row['mrr']:.3f} latency={row['avg_latency_s']:.2f}s "
                 f"rerank_tokens/q={row['rerank_tokens_per_q']}")
    return rows


def run(bot: RAGChatbot, *, use_judge: bool = True, sweep: bool = False,
        compare_retrieval: bool = False, benchmark: str = "powerbi", progress=print) -> dict:
    golden = load_golden(BENCHMARKS[benchmark])
    store, s = bot.store, bot.settings
    started = time.time()

    progress("\n== Retrieval (no threshold) ==")
    retr = retrieval_metrics(store, golden["in_domain"], s.top_k)
    progress(f"  hit@{s.top_k}={retr['hit_rate']:.2f}  hit@1={retr['hit_at_1']:.2f}  "
             f"MRR={retr['mrr']:.2f}")
    for q in retr["per_question"]:
        if q["rank"] is None:
            progress(f"  MISS {q['id']}: got {q['retrieved_pages']}")

    progress("\n== Threshold calibration (cosine similarity of top-1) ==")
    cal = threshold_calibration(store, golden)
    progress(f"  in-domain   min={cal['in_domain_top1']['min']:.3f} "
             f"median={cal['in_domain_top1']['median']:.3f}")
    progress(f"  out-domain  max={cal['out_of_domain_top1']['max']:.3f} "
             f"median={cal['out_of_domain_top1']['median']:.3f}")
    progress(f"  weakest in-domain question: {cal['in_domain_top1']['weakest']}")
    progress(f"  separable={cal['separable']}  suggested MIN_SIMILARITY="
             f"{cal['suggested_min_similarity']} (current {cal['current_min_similarity']})")
    if cal["needs_llm_refusal"]:
        progress(f"  above the threshold, refused by the LLM instead: "
                 f"{', '.join(cal['needs_llm_refusal'])}")

    progress("\n== End-to-end ==")
    e2e = end_to_end(bot, golden, use_judge, progress)

    report: dict[str, Any] = {
        "benchmark": benchmark,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "settings": {"chat_model": s.chat_model, "judge_model": s.judge_model,
                     "retrieval": s.retrieval,
                     "embedding_model": s.embedding_model,
                     "chunk_tokens": s.chunk_tokens, "chunk_overlap": s.chunk_overlap,
                     "top_k": s.top_k, "min_similarity": s.min_similarity},
        "index": store.read_manifest(),
        "retrieval": retr, "threshold": cal, "end_to_end": e2e,
    }
    if compare_retrieval:
        progress("\n== Retrieval modes (same index, same questions) ==")
        report["retrieval_comparison"] = retrieval_comparison(
            store, golden["in_domain"], s.top_k, progress=progress)
    if sweep:
        progress("\n== Chunk-size sweep (retrieval only) ==")
        report["chunk_sweep"] = chunk_sweep(
            s, bot.llm, golden, [(150, 30), (250, 40), (400, 60), (600, 80), (900, 120)], progress)

    report["elapsed_s"] = round(time.time() - started, 1)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    suffix = "" if benchmark == "powerbi" else f"-{benchmark}"
    path = RESULTS_DIR / f"eval{suffix}-{datetime.now():%Y%m%d-%H%M%S}.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    (RESULTS_DIR / f"latest{suffix}.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False))

    progress("\n== Summary ==")
    progress(f"  Retrieval hit@{s.top_k}:        {retr['hit_rate']:.0%}   (MRR {retr['mrr']:.2f})")
    progress(f"  In-domain answered:     {e2e['in_domain_answer_rate']:.0%}")
    progress(f"  Out-of-domain refused:  {e2e['out_of_domain_refusal_rate']:.0%}")
    if e2e["followup_hit_rate"] is not None:
        progress(f"  Follow-up retrieval:    {e2e['followup_hit_rate']:.0%}")
    if e2e["judge_avg"]:
        j = e2e["judge_avg"]
        progress(f"  Judge (1-5):            faithfulness={j['faithfulness']} "
                 f"correctness={j['correctness']} citations={j['citations']}")
    progress(f"  Latency mean/p95:       {e2e['latency_s']['mean']}s / {e2e['latency_s']['p95']}s")
    shown = path.relative_to(PROJECT_ROOT) if path.is_relative_to(PROJECT_ROOT) else path
    progress(f"  Report saved to {shown}")
    return report
