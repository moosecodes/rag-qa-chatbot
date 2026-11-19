from types import SimpleNamespace

from rag_chatbot.evaluate import CALIBRATION_MARGIN, threshold_calibration


class StubStore:
    def __init__(self, scores, min_similarity=0.3):
        self.scores = scores
        self.settings = SimpleNamespace(min_similarity=min_similarity)

    def search_raw(self, question, k, mode=None, usage=None):
        return [SimpleNamespace(similarity=self.scores[question])]


def golden(ind, ood):
    return {"in_domain": [{"id": q, "question": q} for q in ind],
            "out_of_domain": [{"id": q, "question": q} for q in ood]}


def test_overlapping_scores_never_block_real_questions():
    # Mirrors the first live run: a near-domain OOD question (Tableau, 0.504) outscored the
    # weakest real question (0.444). The old midpoint rule suggested 0.474 -> 3 false refusals.
    scores = {"real-a": 0.444, "real-b": 0.612, "tableau": 0.504, "recipe": 0.12}
    cal = threshold_calibration(StubStore(scores), golden(["real-a", "real-b"],
                                                           ["tableau", "recipe"]))
    assert not cal["separable"]
    assert cal["suggested_min_similarity"] == round(0.444 - CALIBRATION_MARGIN, 3)
    assert cal["suggested_min_similarity"] < 0.444
    assert cal["needs_llm_refusal"] == ["tableau"]
    assert cal["in_domain_top1"]["weakest"] == "real-a"


def test_separable_scores_use_midpoint():
    scores = {"real": 0.6, "junk": 0.2}
    cal = threshold_calibration(StubStore(scores), golden(["real"], ["junk"]))
    assert cal["separable"] and cal["suggested_min_similarity"] == 0.4
    assert cal["needs_llm_refusal"] == []


def test_hits_must_come_from_the_expected_document():
    from rag_chatbot.evaluate import first_hit_rank
    from rag_chatbot.vectorstore import RetrievedChunk

    def chunk(doc, pages):
        return RetrievedChunk(f"{doc}-{pages}", "text", {"source": doc, "pages": pages}, 0.5)

    ranked = [chunk("other.pdf", "5"), chunk("paper.pdf", "4,5")]
    assert first_hit_rank(ranked, ["5"]) == 1  # single-document sets: pages only
    assert first_hit_rank(ranked, ["5"], "paper.pdf") == 2  # page 5 of the wrong paper misses
    assert first_hit_rank(ranked, ["9"], "paper.pdf") is None


def test_papers_golden_set_is_well_formed():
    from rag_chatbot.evaluate import BENCHMARKS, load_golden

    g = load_golden(BENCHMARKS["papers"])
    ids = [q["id"] for q in g["in_domain"] + g["out_of_domain"]]
    assert len(ids) == len(set(ids)) and len(g["in_domain"]) >= 16
    docs = {q["expected_document"] for q in g["in_domain"]}
    assert len(docs) == 4  # every paper is covered
    for q in g["in_domain"]:
        assert q["expected_pages"] and all(p.isdigit() for p in q["expected_pages"])
        assert q["reference"] and q["question"].endswith("?")
