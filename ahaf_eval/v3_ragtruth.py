"""Fusion and reliability-based selection on RAGTruth: fitted on the 1,201 train answers with MiniCheck scores, applied
once to the 2,700 test answers (450 sources x 6 models).      python3 v3_ragtruth.py -> out/v3_ragtruth.json"""
import json, statistics, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ahaf_v2" / "ahaf_multiagent"))
from ahaf import Document, Identity, Response, SelectionPolicy, fit_fusion
from ahaf.hrs import hrs
from ahaf.records import GroundedContext
from ahaf.report import at_coverage, paired_bootstrap, risk_coverage
from ahaf.structured import StructuredEvaluator
from ahaf.text_eval import TextEvaluator, claims_from_text
from experiments.ragtruth.run_ragtruth import load
from score_minicheck import key
mc = json.loads((HERE / "out" / "minicheck_cache.json").read_text())
ids = json.loads((HERE / "out" / "ragtruth_subset_ids.json").read_text())
rows = load(HERE / "data" / "RAGTruth" / "dataset")
train = [r for r in rows if r["split"] == "train" and key(r["context"], r["response"]) in mc]
test = [r for r in rows if r["split"] == "test"]
EV = {f: TextEvaluator(Identity(f, "evaluator"), family=f) for f in ("number", "entity", "overlap")}
EV["structured"] = StructuredEvaluator(Identity("s", "evaluator"))
for r in train + test:
    ctx = GroundedContext(r["id"], "medium", [Document("SRC", "s", True, (), r["context"])])
    resp = Response(r["model"], r["response"], claims_from_text(r["response"], "SRC"))
    for f, e in EV.items():
        x = e.evaluate(resp, ctx); bad = (x.components.G + x.components.F) / 100
        # a contradiction outranks any share of unsupported sentences
        r[f] = (0.5 * (x.components.F > 0) + 0.5 * bad) if f == "structured" else bad
        r["hrs_" + f] = x.hrs
    if r["task"] != "Data2txt": r["structured"] = r["overlap"]
    r["minicheck"] = mc[key(r["context"], r["response"])]
    r["lexical_median"] = statistics.median(r["hrs_" + f] for f in ("number", "entity", "overlap"))
FAM = ["number", "entity", "overlap", "minicheck", "structured"]
models = {}
for t in ("QA", "Summary", "Data2txt"):                  # a deployment knows the kind of source it checks
    R = [r for r in train if r["task"] == t]
    models[t] = fit_fusion({f: [r[f] for r in R] for f in FAM}, {}, [r["y"] for r in R])
for r in train + test: r["fused"] = 100 * models[r["task"]].probability({f: r[f] for f in FAM})
y = [r["y"] for r in test]
res = {"train_answers": len(train), "test_answers": len(test), "weights": {t: m.weights for t, m in models.items()}, "auroc": {}}
for name in ("lexical_median", "minicheck", "structured", "fused"):
    res["auroc"][name] = {"all": round(roc_auc_score(y, [r[name] for r in test]), 3),
                          **{t: round(roc_auc_score([r["y"] for r in test if r["task"] == t], [r[name] for r in test if r["task"] == t]), 3) for t in models}}
rel = {m: 1 - float(np.mean([r["y"] for r in train if r["model"] == m])) for m in sorted({r["model"] for r in test})}
res["reliability_train"] = {k: round(v, 3) for k, v in rel.items()}
by = defaultdict(dict)
for r in test: by[r["source_id"]][r["model"]] = r
srcs = sorted(by)
def release(sc, policy, t):
    """policy: 'min' or 'reliable' over six models, or a model name. Returns source -> (score, y) of released answers."""
    out = {}
    for s in srcs:
        c = by[s]
        if policy in c: pick = policy
        elif policy == "min": pick = min(c, key=lambda m: (c[m][sc], m))
        else: pick = SelectionPolicy(rel).choose(sorted(c), {m: c[m][sc] for m in c}, t)
        if c[pick][sc] <= t: out[s] = c[pick]["y"]
    return out
best = max(rel, key=rel.get); res["most_reliable_model"] = best; res["equal_coverage"] = {}
grid = sorted({r["fused"] for r in test} | {r["lexical_median"] for r in test})
def at(sc, policy, n):
    """The limit whose release count is the largest not above n."""
    ts = sorted({r[sc] for r in test}); lo, hi = 0, len(ts) - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if len(release(sc, policy, ts[mid])) <= n: lo = mid
        else: hi = mid - 1
    return release(sc, policy, ts[lo])
for n in (180, 225, 261, 315, 360, 405, 450):
    row = {}
    for name, sc, pol in (("six, lowest lexical score (original)", "lexical_median", "min"), ("six, lowest fused score", "fused", "min"), ("six, fused + reliability", "fused", "reliable"),
                          (f"{best} alone, lexical", "lexical_median", best), (f"{best} alone, fused", "fused", best)):
        o = at(sc, pol, n); row[name] = {"released": len(o), "hallucinated": sum(o.values()), "share": round(100 * sum(o.values()) / max(1, len(o)), 1)}
    res["equal_coverage"][n] = row
(HERE / "out" / "v3_ragtruth.json").write_text(json.dumps(res, indent=1))
print(json.dumps({k: v for k, v in res.items() if k != "equal_coverage"}, indent=1))
for n, r in res["equal_coverage"].items():
    print(n, " | ".join(f"{k}: {v['hallucinated']}/{v['released']} ({v['share']}%)" for k, v in r.items()))
