"""Structured checker on RAGTruth data-to-text. Settings may be looked at on the train split only; test is the result.
    python3 structured_eval.py [train|test]      -> out/structured_<split>.json"""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ahaf_v2" / "ahaf_multiagent"))
from ahaf import Document, Identity, Response, Verdict
from ahaf.records import GroundedContext
from ahaf.structured import StructuredEvaluator
from ahaf.text_eval import TextEvaluator, claims_from_text
from experiments.ragtruth.run_ragtruth import load
split = sys.argv[1] if len(sys.argv) > 1 else "train"
rows = [r for r in load(HERE / "data/RAGTruth/dataset") if r["task"] == "Data2txt" and r["split"] == split]
y = np.array([r["y"] for r in rows])
res = {"split": split, "answers": len(rows), "sources": len({r["source_id"] for r in rows}), "hallucinated_share": float(y.mean())}
for ev in (TextEvaluator(Identity("a", "evaluator"), family="overlap"), TextEvaluator(Identity("a", "evaluator"), family="number"),
           StructuredEvaluator(Identity("b", "evaluator"))):
    frac, anyc, anyu = [], [], []
    for r in rows:
        ctx = GroundedContext(r["id"], "medium", [Document("SRC", "s", True, (), r["context"])])
        v = ev.evaluate(Response(r["model"], r["response"], claims_from_text(r["response"], "SRC")), ctx).verdicts
        bad = [x is not Verdict.SUPPORT for x in v]
        frac.append(np.mean(bad) if bad else 1.0); anyc.append(sum(x is Verdict.CONTRADICT for x in v)); anyu.append(sum(bad) if bad else 1)
    frac, anyc, anyu = map(np.array, (frac, anyc, anyu))
    ok = anyu == 0
    score = anyc * 2 + (anyu - anyc)
    both = np.minimum(anyc, 3) + frac            # contradictions first, unsupported share second
    res[ev.family] = {"auroc_share": round(roc_auc_score(y, frac), 3), "auroc_count": round(roc_auc_score(y, score), 3),
                      "auroc_contradictions_then_share": round(roc_auc_score(y, both), 3),
                      "fully_supported": int(ok.sum()), "hallucinated_among_fully_supported": round(float(y[ok].mean()), 3) if ok.any() else None,
                      "no_contradiction": int((anyc == 0).sum()), "hallucinated_among_no_contradiction": round(float(y[anyc == 0].mean()), 3) if (anyc == 0).any() else None}
    by_src = {}
    for r, o, u in zip(rows, ok, y):
        by_src.setdefault(r["source_id"], []).append((o, u))
    res[ev.family]["sources_with_a_fully_supported_answer"] = sum(any(o for o, _ in v) for v in by_src.values())
(HERE / "out" / f"structured_{split}.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
