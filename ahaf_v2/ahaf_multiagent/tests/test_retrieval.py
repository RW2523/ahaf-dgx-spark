"""The retrieval stage of Section IV-A / Fig. 2: chunking, BM25, dense search, rank fusion, reranker, threshold, MMR,
query transformation, and its use as stage 3 of the pipeline."""
import pytest

from ahaf import (AHAFConfig, BM25Index, DenseIndex, Passage, Request, RetrievalGrounding, Retriever, Status,
                  query_transformer, reciprocal_rank_fusion, split_passages)
from ahaf.retrieval import mmr, word_overlap
from ahaf.text_eval import context_text

DOCS = {
    "aspirin": "Aspirin is a nonsteroidal anti-inflammatory drug. The maximum daily dose of aspirin for adults is 4 g.",
    "ibuprofen": "Ibuprofen is a nonsteroidal anti-inflammatory drug. The maximum daily dose of ibuprofen is 3.2 g.",
    "paris": "The Eiffel Tower stands in Paris. It was completed in 1889 for the World's Fair.",
    "rome": "The Colosseum stands in Rome. It was completed in the year 80.",
}
PASSAGES = [Passage(k, k, v) for k, v in DOCS.items()]


def ids(got):
    return [p.pid for p in got.passages]


def test_passages_overlap_and_cover_the_text():
    words = [f"w{i}" for i in range(400)]
    ps = split_passages("d", " ".join(words), size=150, overlap=30)
    assert [p.pid for p in ps] == ["d#0", "d#1", "d#2", "d#3"]
    assert ps[0].text.split()[-30:] == ps[1].text.split()[:30]
    assert {w for p in ps for w in p.text.split()} == set(words)
    assert len(split_passages("d", "one two three")) == 1
    with pytest.raises(ValueError):
        split_passages("d", "x", size=10, overlap=10)


def test_bm25_ranks_the_passage_with_the_rare_words_first():
    idx = BM25Index(PASSAGES)
    assert idx.search("When was the Eiffel Tower completed?", 2)[0][0] == 2
    assert idx.search("maximum daily dose of ibuprofen", 4)[0][0] == 1
    assert idx.search("zebra quantum", 3) == []


def test_dense_search_uses_cosine_similarity():
    vec = {"aspirin": [1, 0], "ibuprofen": [0.9, 0.1], "paris": [0, 1], "rome": [0.1, 0.9]}
    idx = DenseIndex(PASSAGES, embed=lambda texts: [[0, 5]] * len(texts), vectors=[vec[p.pid] for p in PASSAGES])
    assert [i for i, _ in idx.search("anything", 2)] == [2, 3]            # the query vector points at "paris"
    with pytest.raises(ValueError):
        DenseIndex(PASSAGES, embed=None, vectors=[[1, 0]])


def test_rank_fusion_rewards_agreement_between_retrievers():
    fused = reciprocal_rank_fusion([[5, 1, 2], [9, 1, 3]])
    assert fused[0][0] == 1                                               # second in both beats first in one
    assert fused[0][1] == pytest.approx(2 / 62)


def test_hybrid_retrieval_finds_what_the_words_alone_miss():
    """The question shares no informative word with the right passage; the vectors carry the meaning."""
    vec = {"aspirin": [1, 0], "ibuprofen": [1, 0], "paris": [0, 1], "rome": [0.6, 0.8]}
    dense = DenseIndex(PASSAGES, embed=None, embed_query=lambda q: [[0, 1]], vectors=[vec[p.pid] for p in PASSAGES])
    q = "Which landmark in the French capital dates from the nineteenth century?"
    assert "paris" not in ids(Retriever(PASSAGES, k_candidates=4, k_final=1).retrieve(q))
    assert ids(Retriever(PASSAGES, dense=dense, k_candidates=4, k_final=1).retrieve(q)) == ["paris"]


def test_reranker_reorders_and_sees_the_requesters_question():
    seen = []

    def rerank(q, texts):
        seen.append(q)
        return [10.0 if "Colosseum" in t else 0.0 for t in texts]
    r = Retriever(PASSAGES, rerank=rerank, transform=lambda q: ["Eiffel Tower completed"], k_candidates=4, k_final=2)
    got = r.retrieve("When was it completed?")
    assert ids(got)[0] == "rome" and got.scores[0] == 10.0
    assert seen == ["When was it completed?"]                              # not the rewritten query
    assert got.trace["queries"] == ["When was it completed?", "Eiffel Tower completed"] and got.trace["reranked"]


def test_score_threshold_can_leave_nothing():
    r = Retriever(PASSAGES, rerank=lambda q, t: [-5.0] * len(t), min_score=0.0, k_candidates=4, k_final=2)
    got = r.retrieve("maximum daily dose of aspirin")
    assert got.passages == [] and got.trace["after_threshold"] == 0
    with pytest.raises(ValueError):
        Retriever(PASSAGES, min_score=0.0)


def test_reranker_must_score_every_candidate():
    with pytest.raises(ValueError):
        Retriever(PASSAGES, rerank=lambda q, t: [1.0], k_candidates=4, k_final=2).retrieve("daily dose")


def test_mmr_prefers_a_different_passage_over_a_near_copy():
    texts = {0: "the maximum daily dose of aspirin is 4 g", 1: "the maximum daily dose of aspirin is 4 g for adults",
             2: "aspirin is taken by mouth with water"}
    rel = {0: 1.0, 1: 0.95, 2: 0.9}
    sim = lambda a, b: word_overlap(texts[a], texts[b])                    # noqa: E731
    assert mmr([0, 1, 2], rel, sim, k=2, lam=0.5) == [0, 2]
    assert mmr([0, 1, 2], rel, sim, k=2, lam=1.0) == [0, 1]                # relevance only
    assert mmr([], rel, sim, k=2) == []


def test_query_transformation_adds_and_never_replaces():
    calls = []

    def llm(prompt):
        calls.append(prompt)
        if prompt.startswith("Rewrite"):
            return '"Eiffel Tower completion year"\nextra line'
        if prompt.startswith("Write 2"):
            return "1. In which year was the Eiffel Tower finished?\n- When did the Eiffel Tower open?\n3) third"
        return "The Eiffel Tower was\ncompleted in 1889."
    t = query_transformer(llm, rewrite=True, expand=2, hyde=True)
    out = t("When was the Eiffel Tower completed?")
    assert out == ["Eiffel Tower completion year", "In which year was the Eiffel Tower finished?",
                   "When did the Eiffel Tower open?", "The Eiffel Tower was completed in 1889."]
    r = Retriever(PASSAGES, transform=t, k_candidates=4, k_final=1)
    assert r.queries("When was the Eiffel Tower completed?")[0] == "When was the Eiffel Tower completed?"


def test_a_failing_rewriter_changes_nothing():
    def broken(prompt):
        raise TimeoutError("model down")
    r = Retriever(PASSAGES, transform=query_transformer(broken, expand=2, hyde=True), k_candidates=4, k_final=1)
    assert r.queries("maximum daily dose of aspirin") == ["maximum daily dose of aspirin"]
    assert ids(r.retrieve("maximum daily dose of aspirin")) == ["aspirin"]


def test_duplicate_and_blank_queries_are_dropped():
    r = Retriever(PASSAGES, transform=lambda q: [q.upper(), "  ", "dose"], k_candidates=4, k_final=1)
    assert r.queries("aspirin dose") == ["aspirin dose", "dose"]


def test_bad_sizes_are_refused():
    with pytest.raises(ValueError):
        Retriever(PASSAGES, k_candidates=2, k_final=5)


def test_grounding_builds_one_document_per_passage():
    g = RetrievalGrounding(Retriever(PASSAGES, k_candidates=4, k_final=2))
    ctx = g.ground(Request("R1", "What is the maximum daily dose of aspirin?", "test", "test", declared_risk="high"))
    assert ctx.risk_class == "high" and [d.doc_id for d in ctx.documents][0] == "aspirin" and len(ctx.documents) == 2
    assert "4 g" in context_text(ctx) and all(d.trusted and d.source == "retrieval" for d in ctx.documents)


def test_retrieval_as_stage_3_of_the_pipeline():
    """End to end: the gate checks the answer against the passages retrieval returned, and the ledger names them."""
    from ahaf import (AHAFPipeline, CallableGenerator, DecisionModel, Identity, Ledger, PolicyApprover, Registry, Response,
                      Verifier)
    from ahaf.decision import ANSWER, QUESTION
    from ahaf.detectors import QuestionEvaluator
    from ahaf.text_eval import TextEvaluator, claims_from_text
    reg = Registry()

    def ident(name, role):
        i = Identity(name, role)
        reg.register(i)
        return i
    seen = {}

    def answer_risk(c, q, a):
        seen["context"] = c
        return 0.05 if a.split()[-2] + " g" in c else 0.95
    a = "The maximum daily dose of aspirin for adults is 4 g."
    gen = CallableGenerator("m1", lambda r, c: Response("m1", a, claims_from_text(a, "SRC", keep_short=True)))
    evs = [QuestionEvaluator(ident("e-a", "evaluator"), family=ANSWER, scorer=answer_risk),
           QuestionEvaluator(ident("e-q", "evaluator"), family=QUESTION, scorer=lambda c, q, x: 0.1)]
    v = ident("v", "verifier")
    p = AHAFPipeline(RetrievalGrounding(Retriever(PASSAGES, k_candidates=4, k_final=1)), [gen], evs,
                     [PolicyApprover(ident("a", "approver"), max_hrs=100.0)],
                     [Verifier(v, max_hrs=100.0, checker=TextEvaluator(v, family="overlap", overlap_threshold=0.0))],
                     Ledger(reg), config=AHAFConfig(fusion=DecisionModel()))
    d = p.run(Request("R1", "What is the maximum daily dose of aspirin for adults?", "test", "test"))
    assert d.status is Status.RELEASED and seen["context"] == DOCS["aspirin"]
    grounded = [b for b in p.ledger.blocks if "documents" in b.payload]
    assert grounded and [x["doc_id"] for x in grounded[0].payload["documents"]] == ["aspirin"]
