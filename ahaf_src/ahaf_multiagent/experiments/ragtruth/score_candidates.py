"""Score every RAGTruth answer with a pool of model-free candidate detectors and cache the result.

Candidates (risk in [0, 1], higher = more likely hallucinated):
  number, entity, overlap   AHAF text-evaluator families: HRS / 100 of the answer
  novel_words               share of the answer's content words that do not occur in the source
  novel_numbers             share of the answer's numbers that do not occur in the source
  length                    answer length in words, scaled (a weak baseline)

    python experiments/ragtruth/score_candidates.py --data DIR --out experiments/ragtruth/results/candidate_scores.npz
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ahaf import Document, Identity, Response  # noqa: E402
from ahaf.records import GroundedContext  # noqa: E402
from ahaf.text_eval import TextEvaluator, _content, _numbers, claims_from_text  # noqa: E402
from run_ragtruth import load  # noqa: E402


def text_family(name):
    ev = TextEvaluator(Identity(f"cand-{name}", "evaluator"), family=name)

    def score(answer, context, _cache={}):
        ctx = _cache.get(id(context))
        if ctx is None or ctx[0] is not context:
            ctx = (context, GroundedContext("r", "medium", [Document("SRC", "source", True, (), context)]))
            _cache.clear()
            _cache[id(context)] = ctx
        resp = Response("m", answer, claims_from_text(answer, "SRC"))
        return ev.evaluate(resp, ctx[1]).hrs / 100.0
    return score


def novel_words(answer, context):
    cw = _content(answer)
    if not cw:
        return 0.0
    src = set(_content(context))
    return sum(w not in src for w in cw) / len(cw)


def novel_numbers(answer, context):
    a = _numbers(answer)
    return len(a - _numbers(context)) / len(a) if a else 0.0


def length(answer, context):
    return min(len(answer.split()) / 400.0, 1.0)


CANDIDATES = {"number": text_family("number"), "entity": text_family("entity"), "overlap": text_family("overlap"),
              "novel_words": novel_words, "novel_numbers": novel_numbers, "length": length}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "experiments/ragtruth/results/candidate_scores.npz")
    a = ap.parse_args()
    rows = load(a.data)
    names = list(CANDIDATES)
    S = np.zeros((len(rows), len(names)))
    ms = np.zeros(len(names))
    for j, n in enumerate(names):
        f = CANDIDATES[n]
        t0 = time.perf_counter()
        for i, r in enumerate(rows):
            S[i, j] = f(r["response"], r["context"])
        ms[j] = (time.perf_counter() - t0) / len(rows) * 1000
        print(f"{n:14s} {ms[j]:.3f} ms/answer", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, scores=S, names=np.array(names), ms_per_answer=ms,
                        y=np.array([r["y"] for r in rows]), split=np.array([r["split"] for r in rows]),
                        task=np.array([r["task"] for r in rows]), model=np.array([r["model"] for r in rows]),
                        source_id=np.array([r["source_id"] for r in rows]), id=np.array([r["id"] for r in rows]))
    print("saved", a.out)


if __name__ == "__main__":
    main()
