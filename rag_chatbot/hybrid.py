"""Hybrid retrieval helpers: BM25 keyword scoring, reciprocal rank fusion, and an LLM
reranker. No extra dependencies; the vector store wires them together (see
VectorStore.search_raw and the RETRIEVAL setting).

Why hybrid: embeddings capture meaning but can miss exact terms (product names, DAX
functions, error codes); BM25 catches exact terms but not paraphrases. Fusing the two
rankings is a cheap, well-known win, and a reranker that reads the question next to each
candidate can then fix the order. `python -m rag_chatbot eval --compare-retrieval`
measures each step on the golden set.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from collections.abc import Iterable

from .llm import ChatCompletion, LLMBackend

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for", "from", "how",
    "i", "if", "in", "into", "is", "it", "its", "of", "on", "or", "so", "that", "the", "their",
    "then", "there", "these", "this", "to", "was", "what", "when", "where", "which", "who",
    "why", "will", "with", "you", "your",
}


def tokenize(text: str) -> list[str]:
    out = []
    for t in _TOKEN.findall(text.lower()):
        if t in _STOP or len(t) < 2:
            continue
        if len(t) > 4 and t.endswith("ies"):
            t = t[:-3] + "y"
        elif len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
            t = t[:-1]
        out.append(t)
    return out


class BM25:
    """Okapi BM25 over a fixed set of documents."""

    def __init__(self, ids: list[str], texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.ids = ids
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(t)) for t in texts]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg_len = (sum(self.lengths) / len(self.lengths)) if self.lengths else 0.0
        df: Counter = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def top(self, query: str, n: int) -> list[tuple[str, float]]:
        terms = [t for t in set(tokenize(query)) if t in self.idf]
        if not terms or not self.docs:
            return []
        scored = []
        for i, d in enumerate(self.docs):
            s = 0.0
            norm = self.k1 * (1 - self.b + self.b * self.lengths[i] / (self.avg_len or 1))
            for t in terms:
                f = d.get(t)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + norm)
            if s > 0:
                scored.append((self.ids[i], s))
        scored.sort(key=lambda x: -x[1])
        return scored[:n]


def rrf(rankings: Iterable[list[str]], k: int = 60) -> list[str]:
    """Reciprocal rank fusion: ids ordered by sum(1 / (k + rank)) across rankings."""
    score: dict[str, float] = {}
    for ranking in rankings:
        for rank, id_ in enumerate(ranking, 1):
            score[id_] = score.get(id_, 0.0) + 1.0 / (k + rank)
    return sorted(score, key=lambda i: -score[i])


RERANK_PROMPT = """Rate how useful each numbered passage is for answering the question.
10 = directly answers it; 5 = related background; 0 = unrelated.

Question: {question}

Passages:
{passages}

Return JSON: {{"scores": [{{"n": <passage number>, "score": <0-10>}}, ...]}} \
covering every passage."""


def llm_rerank(llm: LLMBackend, question: str, passages: list[str], model: str | None = None,
               max_chars: int = 900) -> tuple[list[int], ChatCompletion | None]:
    """Indexes of `passages` best first, plus the call's usage. Falls back to the input
    order if the model's reply can't be used, so a reranker hiccup never breaks search."""
    if len(passages) < 2:
        return list(range(len(passages))), None
    body = "\n\n".join(f"[{i}] {p[:max_chars]}" for i, p in enumerate(passages, 1))
    try:
        out = llm.chat([{"role": "user", "content": RERANK_PROMPT.format(
            question=question, passages=body)}], temperature=0, json_mode=True, model=model)
        scores = {int(s["n"]): float(s["score"]) for s in json.loads(out.text)["scores"]}
    except Exception:
        return list(range(len(passages))), None
    order = sorted(range(len(passages)),
                   key=lambda i: (-scores.get(i + 1, -1.0), i))  # stable for ties/missing
    return order, out
