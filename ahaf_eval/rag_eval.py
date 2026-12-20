"""Retrieval test: the system has to find the passages itself in 3,591 documents (29,998 passages), instead of being
handed the right document.

    venv_dec/bin/python rag_eval.py queries <set>              rewritten queries from qwen2.5 7B   -> out/next/rag_queries_<set>.json
    venv_dec/bin/python rag_eval.py retrieval <set>            retrieval quality of every configuration -> out/next/rag_retrieval_<set>.json
    venv_dec/bin/python rag_eval.py contexts <set> <config>    retrieved context per request        -> out/next/rag_ctx_<set>_<config>.json

A request counts as found at k when the top k passages, taken together, hold at least 80% of the distinct words of the
annotators' evidence paragraph (answerable questions only; RepLiQA gives that paragraph as `long_answer`).
"""
import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ahaf_v2" / "ahaf_multiagent"))
from ahaf import DenseIndex, Passage, Retriever, query_transformer            # noqa: E402
from ahaf.retrieval import tokens                                             # noqa: E402
from signals import TAGS                                                      # noqa: E402

OUT = HERE / "out" / "next"
LLM = "qwen2.5:7b-instruct"
KS = (1, 3, 5, 10)
K_CONTEXT = 5                    # passages handed to the generator: about the length of one document (fixed before any result)
CONFIGS = {                      # name -> (dense, rerank, transformation)
    "bm25": (False, False, None),
    "dense": (True, False, None),              # reported through the hybrid machinery with the sparse ranking dropped
    "hybrid": (True, False, None),
    "hybrid+rerank": (True, True, None),
    "hybrid+rerank+rewrite": (True, True, "rewrite"),
    "hybrid+rerank+expand": (True, True, "expand"),
    "hybrid+rerank+hyde": (True, True, "hyde"),
    "hybrid+rerank+all": (True, True, "all"),
    "bm25+rerank": (False, True, None),
}


def items(name):
    return json.loads((HERE / "out" / f"live_items{TAGS[name]}.json").read_text())


def passages():
    return [Passage(**p) for p in json.loads((OUT / "rag_passages.json").read_text())]


def ollama(prompt, num_predict=160):
    body = {"model": LLM, "stream": False, "keep_alive": "10m", "options": {"temperature": 0, "seed": 0, "num_predict": num_predict},
            "messages": [{"role": "user", "content": prompt}]}
    r = urllib.request.Request("http://localhost:11434/api/chat", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=300) as f:
        return json.loads(f.read())["message"]["content"].strip()


def queries(name, limit=None):
    p = OUT / f"rag_queries_{name}.json"
    c = json.loads(p.read_text()) if p.exists() else {}
    t = {"rewrite": query_transformer(ollama, rewrite=True), "expand": query_transformer(ollama, rewrite=False, expand=2),
         "hyde": query_transformer(ollama, rewrite=False, hyde=True)}
    t0 = time.time()
    for k, it in enumerate(items(name)[:int(limit) if limit else None]):       # the first `limit` requests: a sample
        if it["qid"] not in c:
            c[it["qid"]] = {kind: fn(it["question"]) for kind, fn in t.items()}
        if (k + 1) % 25 == 0:
            p.write_text(json.dumps(c, indent=1))
            print(f"  {k + 1} questions, {time.time() - t0:.0f}s", flush=True)
    p.write_text(json.dumps(c, indent=1))
    print("queries", name, len(c))


class Bench:
    def __init__(self, name):
        self.name = name
        self.ps = passages()
        self.items = items(name)
        self.doc_of = {r["text"]: r["doc_id"] for r in json.loads((OUT / "rag_docs.json").read_text())}
        self.vec = np.load(OUT / "rag_vectors.npy")
        qp = OUT / f"rag_queries_{name}.json"
        self.q = json.loads(qp.read_text()) if qp.exists() else {}
        self._embq = self._rr = None
        self.qcache_p, self.rcache_p = OUT / f"rag_qvec_{name}.json", OUT / f"rag_rerank_{name}.json"
        self.qcache = json.loads(self.qcache_p.read_text()) if self.qcache_p.exists() else {}
        self.rcache = json.loads(self.rcache_p.read_text()) if self.rcache_p.exists() else {}
        self.base = Retriever(self.ps)                       # one BM25 index for every configuration
        self.cur = None

    def embed_query(self, texts):
        out = []
        for t in texts:
            if t not in self.qcache:
                if self._embq is None:
                    from rag_models import embedder
                    _, self._embq = embedder()
                self.qcache[t] = [float(x) for x in self._embq([t])[0]]
            out.append(self.qcache[t])
        return out

    def rerank(self, query, texts):
        qid = self.cur
        c = self.rcache.setdefault(qid, {})
        todo = [t for t in texts if self.pid[t] not in c]
        if todo:
            if self._rr is None:
                from rag_models import reranker
                self._rr = reranker()
            for t, s in zip(todo, self._rr(query, todo)):
                c[self.pid[t]] = s
        return [c[self.pid[t]] for t in texts]

    def retriever(self, config, k_final=10):
        dense, rr, tr = CONFIGS[config]
        self.pid = {p.text: p.pid for p in self.ps}

        def transform(question):
            got = self.q[self.cur]
            return [x for kind in (("rewrite", "expand", "hyde") if tr == "all" else (tr,)) for x in got[kind]]
        r = Retriever(self.ps, sparse=self.base.sparse, dense=DenseIndex(self.ps, embed=None, embed_query=self.embed_query, vectors=self.vec) if dense else None,
                      rerank=self.rerank if rr else None, transform=transform if tr else None, k_candidates=100, k_final=k_final)
        if config == "dense":                                # dense only: an index that finds nothing in the sparse half
            class Empty:
                def search(self, q, k):
                    return []
            r.sparse = Empty()
        return r

    def save(self):
        self.qcache_p.write_text(json.dumps(self.qcache))
        self.rcache_p.write_text(json.dumps(self.rcache))


def found(it, got, k):
    ev = set(tokens(it["evidence"]))
    have = set(tokens(" ".join(p.text for p in got.passages[:k])))
    return len(ev & have) / len(ev) >= 0.8 if ev else False


def retrieval(name, only=None, sample=None):
    """`sample` = "queries": only the requests that have rewritten queries, so a transformation and its baseline are
    measured on the same requests (results are stored under "<config> [sample]")."""
    b = Bench(name)
    p = OUT / f"rag_retrieval_{name}.json"
    res = json.loads(p.read_text()) if p.exists() else {}
    its = [it for it in b.items if it["qid"] in b.q] if sample else b.items
    for config in ([only] if only else CONFIGS):
        if CONFIGS[config][2] and not b.q:
            print("no rewritten queries yet: skip", config)
            continue
        r, t0 = b.retriever(config), time.time()
        hit, doc, n = {k: 0 for k in KS}, {k: 0 for k in KS}, 0
        for j, it in enumerate(its):
            if j % 50 == 49:
                b.save()
            b.cur = it["qid"]
            got = r.retrieve(it["question"])
            gold = b.doc_of[it["context"]]
            for k in KS:
                doc[k] += any(x.doc_id == gold for x in got.passages[:k])
            if it["answerable"]:
                n += 1
                for k in KS:
                    hit[k] += found(it, got, k)
        b.save()
        key = config + (" [sample]" if sample else "")
        res[key] = {"evidence_found_at": {k: round(100 * hit[k] / n, 1) for k in KS}, "right_document_at": {k: round(100 * doc[k] / len(its), 1) for k in KS},
                    "answerable": n, "requests": len(its), "seconds": round(time.time() - t0)}
        p.write_text(json.dumps(res, indent=1))
        print(f"{key:34s} evidence found at k {res[key]['evidence_found_at']}  right document {res[key]['right_document_at']}  n={len(its)}  {time.time() - t0:.0f}s", flush=True)


def contexts(name, config):
    b = Bench(name)
    r, out = b.retriever(config, k_final=K_CONTEXT), {}
    for it in b.items:
        b.cur = it["qid"]
        got = r.retrieve(it["question"])
        out[it["qid"]] = {"context": got.text(), "pids": [x.pid for x in got.passages], "found": found(it, got, K_CONTEXT) if it["answerable"] else None,
                          "right_document": any(x.doc_id == b.doc_of[it["context"]] for x in got.passages)}
    b.save()
    (OUT / f"rag_ctx_{name}_{config}.json").write_text(json.dumps(out))
    a = [v["found"] for v in out.values() if v["found"] is not None]
    print(f"{name} {config}: {len(out)} contexts of {K_CONTEXT} passages, evidence found for {100 * sum(a) / len(a):.1f}% of answerable questions")


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
