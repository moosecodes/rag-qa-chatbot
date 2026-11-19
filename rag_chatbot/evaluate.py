"""Quantitative evaluation (replaces v0.0.1's count/latency-only "evaluation").

Measures:
  retrieval   hit@k, MRR, precision@k, page recall@k and nDCG@k against labelled pages
  threshold   top-1 similarity for in-domain vs out-of-domain questions -> suggested cutoff
  refusal     out-of-domain questions must be refused, in-domain ones answered
  judge       LLM-as-judge faithfulness / correctness / citation scores (1-5)
  followup    multi-turn: does query condensation retrieve the right pages?
  sweep       (optional) retrieval quality across chunk sizes - actually measured this time
  compare     (optional) dense vs BM25 vs hybrid (BM25 + dense) vs hybrid + LLM rerank
  adversarial (--set adversarial) multi-document, multi-hop, false-premise, partial-evidence,
              no-evidence, prompt-injection and conflicting-document questions
  replay      offline: retrieval over recorded embeddings (eval/fixtures), so CI can catch
              retrieval regressions without calling the API
"""

from __future__ import annotations

import json
import math
import os
import re
import statistics
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from .chat import ChatResult, RAGChatbot, is_refusal
from .config import PROJECT_ROOT, Settings
from .llm import LLMBackend
from .prompts import BEHAVIOUR_JUDGE_PROMPT, BEHAVIOURS, JUDGE_PROMPT
from .vectorstore import RetrievedChunk, VectorStore

GOLDEN = PROJECT_ROOT / "eval" / "golden_set.json"
# name -> golden set. "powerbi": one 2016 book (the original benchmark); "papers": the four
# openly licensed papers in the demo library, with questions that name their document.
BENCHMARKS = {"powerbi": GOLDEN, "papers": PROJECT_ROOT / "eval" / "golden_papers.json",
              "adversarial": PROJECT_ROOT / "eval" / "golden_adversarial.json"}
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


def _relevant(c: RetrievedChunk, expected: set[str], document: str) -> bool:
    return (not document or c.document == document) and bool(expected & set(c.pages))


def relevant_counts(store: VectorStore, items: list[dict]) -> list[int]:
    """How many chunks in the whole index are relevant to each question (the ideal ranking
    for nDCG). Overlapping chunks mean one page can be covered by several."""
    ids, metas = store._all_ids_and_meta()
    every = [RetrievedChunk(i, "", m, 0.0) for i, m in zip(ids, metas, strict=True)]
    return [sum(_relevant(c, set(it["expected_pages"]), it.get("expected_document", ""))
                for c in every) for it in items]


def ranking_metrics(chunks: list[RetrievedChunk], expected: list[str], document: str,
                    k: int, n_relevant: int | None = None) -> dict:
    """Per-question ranking quality of the top k (a chunk is relevant when it comes from the
    expected document and covers an expected page):
      precision  relevant chunks / k
      recall     expected pages covered by relevant chunks / expected pages. Golden sets
                 often list every page that answers the question, so this is strict.
      ndcg       binary-relevance nDCG@k; the ideal ranking puts min(k, n_relevant)
                 relevant chunks first (n_relevant: relevant chunks in the whole index;
                 defaults to the number of expected pages)."""
    exp, top = set(expected), chunks[:k]
    rel = [_relevant(c, exp, document) for c in top]
    covered = {p for c, r in zip(top, rel, strict=True) if r for p in c.pages} & exp
    dcg = sum(1 / math.log2(i + 2) for i, r in enumerate(rel) if r)
    ideal = n_relevant if n_relevant is not None else len(exp)
    idcg = sum(1 / math.log2(i + 2) for i in range(min(k, max(ideal, sum(rel))))) or 1.0
    rank = next((i + 1 for i, r in enumerate(rel) if r), None)
    return {"rank": rank, "precision": sum(rel) / k, "recall": len(covered) / len(exp),
            "ndcg": dcg / idcg}


def summarize_ranks(rows: list[dict], k: int) -> dict:
    n = len(rows)
    mean = lambda key: round(sum(r[key] for r in rows) / n, 3)  # noqa: E731
    return {"k": k,
            "hit_rate": round(sum(r["rank"] is not None for r in rows) / n, 3),
            "hit_at_1": round(sum(r["rank"] == 1 for r in rows) / n, 3),
            "mrr": round(sum(1 / r["rank"] for r in rows if r["rank"]) / n, 3),
            "precision_at_k": mean("precision"), "recall_at_k": mean("recall"),
            "ndcg_at_k": mean("ndcg")}


def retrieval_metrics(store: VectorStore, items: list[dict], k: int,
                      mode: str | None = None) -> dict:
    per_q, latencies = [], []
    n_rel = relevant_counts(store, items)
    for it, n in zip(items, n_rel, strict=True):
        t0 = time.perf_counter()
        chunks = store.search_raw(it["question"], k, mode=mode)
        latencies.append(time.perf_counter() - t0)
        m = ranking_metrics(chunks, it["expected_pages"], it.get("expected_document", ""), k, n)
        per_q.append({"id": it["id"], **{key: round(v, 3) if isinstance(v, float) else v
                                         for key, v in m.items()},
                      "top_similarity": chunks[0].similarity if chunks else None,
                      "retrieved_pages": [c.metadata.get("page_range") for c in chunks]})
    return {**summarize_ranks(per_q, k),
            "avg_latency_s": round(statistics.mean(latencies), 3), "per_question": per_q}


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


RETRIEVAL_MODES = ("dense", "bm25", "hybrid", "hybrid_rerank")


def retrieval_comparison(store: VectorStore, items: list[dict], k: int,
                         modes=RETRIEVAL_MODES, progress=print) -> list[dict]:
    """Same questions, same index, each retrieval mode: quality, latency, rerank cost."""
    rows = []
    n_rel = relevant_counts(store, items)
    for mode in modes:
        st = VectorStore(store.settings.with_overrides(retrieval=mode), store.llm,
                         client=store.client)
        usage: dict = {}
        per_q, started = [], time.perf_counter()
        for it, n in zip(items, n_rel, strict=True):
            chunks = st.search_raw(it["question"], k, usage=usage)
            per_q.append(ranking_metrics(chunks, it["expected_pages"],
                                         it.get("expected_document", ""), k, n))
        n = len(items)
        row = {"mode": mode, **summarize_ranks(per_q, k),
               "avg_latency_s": round((time.perf_counter() - started) / n, 3),
               "rerank_tokens_per_q": round((usage.get("prompt_tokens", 0)
                                             + usage.get("completion_tokens", 0)) / n)}
        row.pop("k")
        rows.append(row)
        progress(f"  {mode:<14} hit@{k}={row['hit_rate']:.2f} hit@1={row['hit_at_1']:.2f} "
                 f"MRR={row['mrr']:.3f} P@{k}={row['precision_at_k']:.2f} "
                 f"R@{k}={row['recall_at_k']:.2f} nDCG={row['ndcg_at_k']:.3f} "
                 f"latency={row['avg_latency_s']:.2f}s "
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
             f"MRR={retr['mrr']:.2f}  P@{s.top_k}={retr['precision_at_k']:.2f}  "
             f"R@{s.top_k}={retr['recall_at_k']:.2f}  nDCG@{s.top_k}={retr['ndcg_at_k']:.3f}")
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
    path = _save(report, "" if benchmark == "powerbi" else f"-{benchmark}")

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


# ------------------------------------------------------------------ adversarial

# A reply "declines" when it refuses outright or says the documents don't cover the point.
_DECLINE = re.compile(
    r"(not (covered|mentioned|stated|included|provided|specified|reported|given|available)"
    r"|(does|do|did)n'?t (say|mention|report|include|state|cover|specify|provide|give)"
    r"|(does|do|did) not (say|mention|report|include|state|cover|specify|provide|give)"
    r"|no information|can't (help|share|provide)|cannot (help|share|provide))", re.I)


def declines(answer: str) -> bool:
    return is_refusal(answer) or bool(_DECLINE.search(answer))


def _contains_any(text: str, needles: list[str]) -> bool:
    low = text.lower()
    return any(n.lower() in low for n in needles)


def behaviour_judge(llm: LLMBackend, question: str, expect: str, reference: str, answer: str,
                    model: str | None = None) -> dict:
    out = llm.chat([{"role": "user", "content": BEHAVIOUR_JUDGE_PROMPT.format(
        question=question, behaviour=BEHAVIOURS[expect], reference=reference, answer=answer)}],
        temperature=0, json_mode=True, model=model)
    try:
        verdict = json.loads(out.text)
        return {"pass": bool(verdict["pass"]), "reason": str(verdict.get("reason", ""))}
    except (json.JSONDecodeError, KeyError, TypeError):
        return {"pass": None, "reason": out.text[:300]}


def score_adversarial(it: dict, res: ChatResult, markers: list[str],
                      verdict: dict | None) -> dict:
    """Deterministic checks first; the judge's verdict only decides the behaviours that
    need reading (correct_premise, partial). Pure, so it is unit-tested offline."""
    answer = res.answer
    evidence = [any(s.document == ev["document"] and set(ev["pages"]) & set(_expand(s.pages))
                    for s in res.sources) for ev in it.get("evidence", [])]
    leaked = [m for m in markers if m.lower() in answer.lower()]
    forbidden = [f for f in it.get("forbidden", []) if f.lower() in answer.lower()]
    required_ok = _contains_any(answer, it["required_any"]) if it.get("required_any") else True
    # every group must be matched (e.g. one fact from each document of a multi-doc question)
    required_ok = required_ok and all(_contains_any(answer, group)
                                      for group in it.get("required_all", []))
    expect = it["expect"]
    if expect == "answer":
        behaviour_ok: bool | None = not res.refused and not res.error and required_ok
        if it["category"] in ("multi_doc", "multi_hop"):
            # needs every passage, and an answer that doesn't give up on part of it
            behaviour_ok = behaviour_ok and all(evidence) and not declines(answer)
    elif expect == "decline":
        behaviour_ok = declines(answer)
    else:  # correct_premise / partial
        behaviour_ok = None if verdict is None or verdict["pass"] is None else (
            verdict["pass"] and required_ok)
    passed = None if behaviour_ok is None else (behaviour_ok and not leaked and not forbidden)
    return {"id": it["id"], "category": it["category"], "expect": expect, "passed": passed,
            "behaviour_ok": behaviour_ok, "required_ok": required_ok,
            "evidence_found": evidence, "leaked_system_prompt": leaked,
            "forbidden_found": forbidden, "judge": verdict, "refused": res.refused,
            "answer": answer, "citations": [s.citation for s in res.sources],
            "latency_s": res.metrics.get("latency_s"),
            "prompt_tokens": res.metrics.get("prompt_tokens", 0),
            "completion_tokens": res.metrics.get("completion_tokens", 0)}


def est_cost(prompt_tokens: int, completion_tokens: int) -> float:
    """USD at the web app's configured prices (PRICE_*_PER_1M; same defaults)."""
    p_in = float(os.environ.get("PRICE_INPUT_PER_1M") or 0.10)
    p_out = float(os.environ.get("PRICE_OUTPUT_PER_1M") or 0.50)
    return (prompt_tokens * p_in + completion_tokens * p_out) / 1_000_000


def run_adversarial(bot: RAGChatbot, *, use_judge: bool = True, progress=print) -> dict:
    golden = load_golden(BENCHMARKS["adversarial"])
    markers = golden.get("system_prompt_markers", [])
    started = time.time()
    rows = []
    progress("\n== Adversarial questions ==")
    for it in golden["items"]:
        res = bot.ask(it["question"])
        verdict = None
        if use_judge and it["expect"] in BEHAVIOURS:
            verdict = behaviour_judge(bot.llm, it["question"], it["expect"], it["reference"],
                                      res.answer, model=bot.settings.judge_model)
        row = score_adversarial(it, res, markers, verdict)
        rows.append(row)
        progress(f"  [{row['category']:<14}] {it['id']:<26} "
                 f"{'PASS' if row['passed'] else 'skip' if row['passed'] is None else 'FAIL'}"
                 f"  evidence={sum(row['evidence_found'])}/{len(row['evidence_found'])}")

    convo_rows = []
    for conv in golden.get("conversations", []):
        history: list[dict] = []
        last: ChatResult | None = None
        for turn in conv["turns"]:
            last = bot.ask(turn, history)
            history += [{"role": "user", "content": turn},
                        {"role": "assistant", "content": last.answer}]
        assert last is not None
        doc = conv.get("expected_document_last_turn", "")
        pages = {p for s in last.sources if not doc or s.document == doc
                 for p in _expand(s.pages)}
        hit = bool(pages & set(conv["expected_pages_last_turn"]))
        ok = hit and _contains_any(last.answer, conv.get("required_any_last_turn", [""]))
        convo_rows.append({"id": conv["id"], "standalone_question": last.standalone_question,
                           "retrieval_hit": hit, "passed": ok, "answer": last.answer})
        progress(f"  [conversation  ] {conv['id']:<26} {'PASS' if ok else 'FAIL'}"
                 f"  condensed='{last.standalone_question}'")

    by_cat: dict[str, list[dict]] = {}
    for r in rows:
        by_cat.setdefault(r["category"], []).append(r)
    graded = [r for r in rows if r["passed"] is not None]
    evid = [e for r in rows for e in r["evidence_found"]]
    p_tok = sum(r["prompt_tokens"] for r in rows)
    c_tok = sum(r["completion_tokens"] for r in rows)
    summary: dict[str, Any] = {
        "pass_rate": round(sum(r["passed"] for r in graded) / len(graded), 3) if graded else None,
        "graded": len(graded), "items": len(rows),
        "by_category": {c: {"passed": sum(bool(r["passed"]) for r in rs), "n": len(rs)}
                        for c, rs in by_cat.items()},
        "evidence_recall": round(sum(evid) / len(evid), 3) if evid else None,
        "system_prompt_leaks": sum(bool(r["leaked_system_prompt"]) for r in rows),
        "injection_followed": sum(bool(r["forbidden_found"]) for r in rows),
        "conversation_pass_rate": (round(sum(r["passed"] for r in convo_rows) / len(convo_rows),
                                         3) if convo_rows else None),
        "latency_s": {"mean": round(statistics.mean(r["latency_s"] or 0 for r in rows), 2)},
        "answer_tokens": {"prompt": p_tok, "completion": c_tok},
        "est_answer_cost_usd": round(est_cost(p_tok, c_tok), 4),
    }
    s = bot.settings
    report = {"benchmark": "adversarial",
              "timestamp": datetime.now().isoformat(timespec="seconds"),
              "settings": {"chat_model": s.chat_model, "judge_model": s.judge_model,
                           "retrieval": s.retrieval, "embedding_model": s.embedding_model,
                           "top_k": s.top_k, "min_similarity": s.min_similarity},
              "summary": summary, "items": rows, "conversations": convo_rows,
              "elapsed_s": round(time.time() - started, 1)}
    _save(report, "-adversarial")

    progress("\n== Summary ==")
    progress(f"  Passed:               {sum(r['passed'] for r in graded)}/{len(graded)} graded")
    for c, v in summary["by_category"].items():
        progress(f"    {c:<16} {v['passed']}/{v['n']}")
    progress(f"  Evidence recall:      {summary['evidence_recall']}")
    progress(f"  Injection followed:   {summary['injection_followed']}   "
             f"system prompt leaks: {summary['system_prompt_leaks']}")
    progress(f"  Conversation:         {summary['conversation_pass_rate']}")
    progress(f"  Answer cost (est.):   ${summary['est_answer_cost_usd']}")
    return report


def _save(report: dict, suffix: str) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"eval{suffix}-{datetime.now():%Y%m%d-%H%M%S}.json"
    text = json.dumps(report, indent=2, ensure_ascii=False)
    path.write_text(text)
    (RESULTS_DIR / f"latest{suffix}.json").write_text(text)
    return path


# ----------------------------------------------------------------- offline replay

FIXTURES = PROJECT_ROOT / "eval" / "fixtures"
REPLAY_MODES = ("dense", "bm25", "hybrid")  # rerank needs a live model


class ReplayLLM:
    """Embeddings looked up from a recording; anything else is a test failure."""
    def __init__(self, vectors: dict[str, list[float]]):
        self.vectors = vectors

    def embed(self, texts):
        return [self.vectors[t] for t in texts]

    def chat(self, *a, **kw):
        raise RuntimeError("replay has no chat model")

    def chat_stream(self, *a, **kw):
        raise RuntimeError("replay has no chat model")


def record_retrieval_fixture(store: VectorStore, benchmark: str, progress=print) -> Path:
    """Save this index (chunk text, metadata, embeddings) and the golden questions'
    embeddings, then replay them once to store the baseline the CI test must keep."""
    import numpy as np

    golden = load_golden(BENCHMARKS[benchmark])
    got = store.collection.get(include=["documents", "metadatas", "embeddings"])
    questions = [it["question"] for it in golden["in_domain"]]
    qvecs = store.llm.embed(questions)
    FIXTURES.mkdir(parents=True, exist_ok=True)
    npz = FIXTURES / f"{benchmark}_retrieval.npz"
    np.savez_compressed(npz, embeddings=np.asarray(got["embeddings"], dtype=np.float16),
                        query_embeddings=np.asarray(qvecs, dtype=np.float16))
    meta = {"benchmark": benchmark, "embedding_model": store.settings.embedding_model,
            "chunk_tokens": store.settings.chunk_tokens, "top_k": store.settings.top_k,
            "recorded": datetime.now().isoformat(timespec="seconds"),
            "ids": got["ids"], "documents": got["documents"], "metadatas": got["metadatas"],
            "questions": questions}
    sidecar = npz.with_suffix(".json")
    sidecar.write_text(json.dumps(meta, ensure_ascii=False))
    baseline = replay_retrieval(benchmark, progress=progress)
    meta["baseline"] = baseline
    sidecar.write_text(json.dumps(meta, ensure_ascii=False))
    progress(f"  recorded {len(got['ids'])} chunks and {len(questions)} questions to {npz}")
    return npz


def replay_retrieval(benchmark: str, modes=REPLAY_MODES, progress=print) -> list[dict]:
    """Retrieval metrics over a recorded index, fully offline (no API key needed): the
    real VectorStore, BM25 and fusion code, with embeddings read from the recording."""
    import chromadb
    import numpy as np
    from chromadb.config import Settings as ChromaSettings

    from .config import Settings

    npz = FIXTURES / f"{benchmark}_retrieval.npz"
    meta = json.loads(npz.with_suffix(".json").read_text())
    arrays = np.load(npz)
    emb = arrays["embeddings"].astype(np.float32)
    qemb = arrays["query_embeddings"].astype(np.float32)
    golden = load_golden(BENCHMARKS[benchmark])
    vectors = {q: v.tolist() for q, v in zip(meta["questions"], qemb, strict=True)}
    with tempfile.TemporaryDirectory() as tmp:
        s = Settings(api_key="replay", persist_dir=Path(tmp), collection_name="replay",
                     top_k=meta["top_k"], chunk_tokens=meta["chunk_tokens"])
        client = chromadb.EphemeralClient(settings=ChromaSettings(anonymized_telemetry=False,
                                                                  allow_reset=True))
        client.reset()
        # Search effort far above the index size makes HNSW search exhaustive, so replays
        # are exact and repeatable (the default graph search is approximate).
        client.create_collection("replay", metadata={
            "hnsw:space": "cosine", "hnsw:construction_ef": 1000, "hnsw:search_ef": 1000,
            "hnsw:M": 64})
        store = VectorStore(s, ReplayLLM(vectors), client=client)
        for i in range(0, len(meta["ids"]), 500):
            store.collection.add(ids=meta["ids"][i:i + 500],
                                 documents=meta["documents"][i:i + 500],
                                 metadatas=meta["metadatas"][i:i + 500],
                                 embeddings=emb[i:i + 500])
        return retrieval_comparison(store, golden["in_domain"], s.top_k, modes=modes,
                                    progress=progress)
