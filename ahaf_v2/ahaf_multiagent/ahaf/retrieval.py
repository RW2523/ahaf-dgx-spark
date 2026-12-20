"""Stage 3 retrieval as the paper describes it (Section IV-A, Fig. 2), which the reference code did not contain:

    question -> rewriting / expansion -> hybrid retrieval (sparse BM25 + dense vectors, merged by reciprocal rank
    fusion, k = 100) -> cross-encoder reranker (top 100 -> top 10) -> score threshold -> MMR diversification -> context

Every model is injected as a plain function, so the stage runs without a GPU in tests:

    embed(texts) -> list of vectors            dense index and queries
    rerank(query, passages) -> list of scores  cross-encoder
    transform(question) -> list of queries     query rewriting, expansion, hypothetical answer (pre-retrieval)

The rewritten queries are used to FIND passages only. The reranker and the stage 5 check always get the requester's
own question, so a rewrite that drifts cannot change what the answer is checked against.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

from .records import Document, GroundedContext, Request

_WORD = re.compile(r"[a-z0-9]+")


def tokens(text: str) -> list[str]:
    return _WORD.findall(text.lower())


@dataclass(frozen=True)
class Passage:
    pid: str
    doc_id: str
    text: str


def split_passages(doc_id: str, text: str, size: int = 150, overlap: int = 30) -> list[Passage]:
    """Fixed windows of `size` words that share `overlap` words, so a sentence cut by one window is whole in the next."""
    if not 0 <= overlap < size:
        raise ValueError("overlap must be smaller than the passage size")
    words = text.split()
    out, step = [], size - overlap
    for k, start in enumerate(range(0, max(1, len(words)), step)):
        chunk = words[start:start + size]
        if chunk and (k == 0 or len(chunk) > overlap):          # a tail that only repeats the overlap adds nothing
            out.append(Passage(f"{doc_id}#{k}", doc_id, " ".join(chunk)))
    return out


class BM25Index:
    """Okapi BM25 over passages (Robertson and Zaragoza), the sparse half of hybrid retrieval."""

    def __init__(self, passages: Sequence[Passage], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.n = len(passages)
        self.length = [0] * self.n
        self.postings: dict[str, list[tuple[int, int]]] = {}
        for i, p in enumerate(passages):
            tf = Counter(tokens(p.text))
            self.length[i] = sum(tf.values())
            for w, c in tf.items():
                self.postings.setdefault(w, []).append((i, c))
        self.avg = sum(self.length) / self.n if self.n else 0.0

    def search(self, query: str, k: int = 100) -> list[tuple[int, float]]:
        score: dict[int, float] = {}
        for w in set(tokens(query)):
            post = self.postings.get(w)
            if not post:
                continue
            idf = math.log(1 + (self.n - len(post) + 0.5) / (len(post) + 0.5))
            for i, c in post:
                score[i] = score.get(i, 0.0) + idf * c * (self.k1 + 1) / (
                    c + self.k1 * (1 - self.b + self.b * self.length[i] / self.avg))
        return sorted(score.items(), key=lambda t: (-t[1], t[0]))[:k]


class DenseIndex:
    """Exact cosine search over passage vectors. `embed_query` defaults to `embed`; models that use different
    prefixes for queries and passages pass both. Vectors are normalised here."""

    def __init__(self, passages: Sequence[Passage], embed: Callable, embed_query: Optional[Callable] = None,
                 vectors=None) -> None:
        import numpy as np
        self._np = np
        self.embed_query = embed_query or embed
        m = np.asarray(vectors if vectors is not None else embed([p.text for p in passages]), dtype="float32")
        if m.ndim != 2 or len(m) != len(passages):
            raise ValueError("one vector per passage is needed")
        self.matrix = m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-12)

    def vector(self, query: str):
        np = self._np
        q = np.asarray(self.embed_query([query]), dtype="float32")[0]
        return q / max(float(np.linalg.norm(q)), 1e-12)

    def search(self, query: str, k: int = 100) -> list[tuple[int, float]]:
        np = self._np
        s = self.matrix @ self.vector(query)
        top = np.argsort(-s, kind="stable")[:k]
        return [(int(i), float(s[i])) for i in top]


def reciprocal_rank_fusion(rankings: Sequence[Sequence[int]], k: int = 60) -> list[tuple[int, float]]:
    """Cormack et al. (2009): a passage scores sum(1 / (k + rank)) over the rankings that contain it. Scores of
    different retrievers are never compared, only ranks."""
    score: dict[int, float] = {}
    for ranking in rankings:
        for rank, i in enumerate(ranking, start=1):
            score[i] = score.get(i, 0.0) + 1.0 / (k + rank)
    return sorted(score.items(), key=lambda t: (-t[1], t[0]))


def mmr(order: Sequence[int], relevance: dict, similarity: Callable[[int, int], float], k: int, lam: float = 0.7) -> list[int]:
    """Maximal marginal relevance (Carbonell and Goldstein): pick the passage with the best mix of relevance and
    difference from those already picked. `relevance` is min-max scaled so `lam` means the same for any scorer."""
    if not order:
        return []
    lo, hi = min(relevance[i] for i in order), max(relevance[i] for i in order)
    rel = {i: (relevance[i] - lo) / (hi - lo) if hi > lo else 1.0 for i in order}
    picked, rest = [order[0]], list(order[1:])
    while rest and len(picked) < k:
        best = max(rest, key=lambda i: (lam * rel[i] - (1 - lam) * max(similarity(i, j) for j in picked), -rest.index(i)))
        picked.append(best)
        rest.remove(best)
    return picked


def word_overlap(a: str, b: str) -> float:
    """Jaccard overlap of the words of two passages: the similarity MMR uses when no vectors are at hand."""
    x, y = set(tokens(a)), set(tokens(b))
    return len(x & y) / len(x | y) if x | y else 0.0


@dataclass
class Retrieved:
    passages: list[Passage]
    scores: list[float]
    trace: dict = field(default_factory=dict)

    def text(self) -> str:
        return "\n\n".join(p.text for p in self.passages)


@dataclass
class Retriever:
    """The retrieval stage. Only `passages` is required; each further part of Fig. 2 is switched on by supplying it."""
    passages: Sequence[Passage]
    dense: Optional[DenseIndex] = None                 # None = sparse retrieval only
    rerank: Optional[Callable[[str, list[str]], list[float]]] = None
    transform: Optional[Callable[[str], list[str]]] = None
    k_candidates: int = 100                            # the paper's k for each retriever and for the reranker's input
    k_final: int = 10                                  # the paper keeps the reranker's top 10
    min_score: Optional[float] = None                  # score threshold filter, on the reranker's score
    mmr_lambda: Optional[float] = None                 # None = no diversification
    rrf_k: int = 60
    sparse: Optional[BM25Index] = None

    def __post_init__(self) -> None:
        if self.k_final < 1 or self.k_candidates < self.k_final:
            raise ValueError("k_candidates must be at least k_final, and k_final at least 1")
        if self.min_score is not None and self.rerank is None:
            raise ValueError("the score threshold applies to the reranker's score: supply a reranker")
        if self.sparse is None:
            self.sparse = BM25Index(self.passages)

    def queries(self, question: str) -> list[str]:
        """The requester's question first, then whatever the transformation adds, without duplicates or blanks."""
        out = [question]
        for q in (self.transform(question) if self.transform else []):
            q = (q or "").strip()
            if q and q.lower() not in {x.lower() for x in out}:
                out.append(q)
        return out

    def candidates(self, question: str) -> tuple[list[int], dict]:
        qs = self.queries(question)
        rankings = []
        for q in qs:
            rankings.append([i for i, _ in self.sparse.search(q, self.k_candidates)])
            if self.dense is not None:
                rankings.append([i for i, _ in self.dense.search(q, self.k_candidates)])
        fused = reciprocal_rank_fusion(rankings, self.rrf_k)[:self.k_candidates]
        return [i for i, _ in fused], {"queries": qs, "rankings": len(rankings), "fused": dict(fused)}

    def retrieve(self, question: str) -> Retrieved:
        order, trace = self.candidates(question)
        fused = trace.pop("fused")
        score = {i: fused[i] for i in order}
        if self.rerank is not None and order:
            s = self.rerank(question, [self.passages[i].text for i in order])     # always the requester's question
            if len(s) != len(order):
                raise ValueError("the reranker must return one score per passage")
            score = {i: float(v) for i, v in zip(order, s)}
            order = sorted(order, key=lambda i: (-score[i], order.index(i)))
            if self.min_score is not None:
                order = [i for i in order if score[i] >= self.min_score]
        trace.update(candidates=len(score), after_threshold=len(order), reranked=self.rerank is not None)
        if self.mmr_lambda is not None and len(order) > 1:
            if self.dense is not None:
                m = self.dense.matrix

                def sim(a, b):
                    return float(m[a] @ m[b])
            else:
                def sim(a, b):
                    return word_overlap(self.passages[a].text, self.passages[b].text)
            order = mmr(order, score, sim, self.k_final, self.mmr_lambda)
        order = order[:self.k_final]
        return Retrieved([self.passages[i] for i in order], [score[i] for i in order], trace)


@dataclass
class RetrievalGrounding:
    """Stage 3 for free-text sources: one grounded context per request, built from the retrieved passages. Each
    passage is one Document, so the ledger records which passages every generator and evaluator saw. With no passage
    left after the threshold the context is empty, and a generator that follows its instructions refuses."""
    retriever: Retriever
    validator: Optional[object] = None                 # a ContextValidator; None keeps the declared risk
    source: str = "retrieval"
    agent_id: str = "grounding-layer"

    def ground(self, req: Request) -> GroundedContext:
        risk = self.validator.classify_risk(req) if self.validator is not None else req.declared_risk
        got = self.retriever.retrieve(req.query)
        return GroundedContext(req.request_id, risk, [Document(p.pid, self.source, True, (), p.text) for p in got.passages])


# ------------------------------------------------------------------------------------------- query transformation
REWRITE_PROMPT = ("Rewrite the question as one short search query made of its key names, terms and numbers. "
                  "Do not answer it. Reply with the query only.\n\nQuestion: {q}")
EXPAND_PROMPT = ("Write {n} different ways to ask the question below, one per line, keeping every name, date and "
                 "condition. Do not answer it.\n\nQuestion: {q}")
HYDE_PROMPT = ("Write one short paragraph, as it might appear in a document, that would answer the question below. "
               "If you do not know the facts, invent plausible wording. Reply with the paragraph only.\n\nQuestion: {q}")


def query_transformer(llm: Callable[[str], str], rewrite: bool = True, expand: int = 0, hyde: bool = False) -> Callable[[str], list[str]]:
    """Pre-retrieval transformation from one text model `llm(prompt) -> text`:

      rewrite  a keyword-style search query
      expand   n paraphrases of the question (multi-query retrieval)
      hyde     a hypothetical answer passage whose wording is closer to a document than a question is (Gao et al.)

    The results are added to the requester's question, never put in its place. A failed call adds nothing."""
    def transform(question: str) -> list[str]:
        out = []

        def call(prompt):
            try:
                return (llm(prompt) or "").strip()
            except Exception:
                return ""
        if rewrite:
            r = call(REWRITE_PROMPT.format(q=question))
            out.append(r.splitlines()[0].strip().strip('"') if r else "")
        if expand:
            lines = [re.sub(r"^\s*(?:[-*\u2022]|\d+[.)])\s*", "", x).strip() for x in call(EXPAND_PROMPT.format(n=expand, q=question)).splitlines()]
            out.extend([x for x in lines if x][:expand])
        if hyde:
            out.append(" ".join(call(HYDE_PROMPT.format(q=question)).split()))
        return [x for x in out if x]
    return transform
