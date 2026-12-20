"""Analyses made AFTER the one-time test, on the same RepLiQA results. Exploratory: they explain the test, they do not replace it.
  1  four models against one at equal numbers of released answers
  2  how many labelled requests from the new domain are needed to set the limit (calibration sample and evaluation sample never overlap)
  3  sensitivity to answers that are true but incomplete                              venv/bin/python v3_posthoc.py -> out/v3_posthoc.json"""
import json
from collections import defaultdict
import numpy as np
from scipy.optimize import minimize
import v3_eval as V
from ahaf import FusionModel
from ahaf.report import outcome_table
z = json.loads((V.OUT / "v3_frozen.json").read_text()); F, rel = FusionModel(**z["fusion"]), z["reliability"]
qs = V.fe.QSet("repliqa"); T = V.rows("repliqa"); sc = {(r["qid"], r["model"]): V.prob(F, r) for r in T}; by = defaultdict(list)
for r in T: by[r["qid"]].append(r)
ids = [it["qid"] for it in qs.items]; nans = sum(it["answerable"] for it in qs.items)
def forwarded(models, t=None):
    """One forwarded answer per request with its score: the reliable passing one when t is given, else the lowest score."""
    out = {}
    for q in ids:
        c = [r for r in by[q] if r["model"] in models]
        if not c or (len(models) == 4 and c[0]["refused_share"] * 4 >= z["refusal_rule"]): continue
        ok = [r for r in c if t is None or sc[(q, r["model"])] <= t]
        if ok: r = min(ok, key=lambda r: (-rel[r["model"]], sc[(q, r["model"])]) if t is not None else sc[(q, r["model"])]); out[q] = (sc[(q, r["model"])], r["y"])
    return out
res = {"equal_release": {}}
for n in (200, 250, 300, 350, 400):
    row = {}
    for name, ms in [("four models", V.MODELS)] + [(m, [m]) for m in V.MODELS]:
        s = sorted(forwarded(ms).values()); row[name] = None if len(s) < n else {"hallucinated": int(sum(y for _, y in s[:n])), "correct": int(n - sum(y for _, y in s[:n]))}
    res["equal_release"][n] = row; print(n, {k: v and v["hallucinated"] for k, v in row.items()})
# recalibration: refit the two calibration parameters and re-choose the limit on k labelled requests of the new domain
rng = np.random.default_rng(0); L = {k: np.log(np.clip(v, .01, 99.99) / (100 - np.clip(v, .01, 99.99))) for k, v in sc.items()}
def run(qset, score, t):
    rel_ = bad = cor = 0
    for q in qset:
        c = by[q]
        if not c or c[0]["refused_share"] * 4 >= z["refusal_rule"]: continue
        ok = [r for r in c if score[(q, r["model"])] <= t]
        if ok: r = min(ok, key=lambda r: (-rel[r["model"]], score[(q, r["model"])])); rel_ += 1; bad += r["y"]
    return rel_, bad
ansq = {it["qid"]: it["answerable"] for it in qs.items}; res["recalibration"] = {}
docs = sorted({q.rsplit("-q", 1)[0] for q in ids}); dq = defaultdict(list)
for q in ids: dq[q.rsplit("-q", 1)[0]].append(q)
for k in (50, 100, 200, 300):
    out = []
    for _ in range(300):
        p = rng.permutation(len(docs)); cal = [q for i in p[:k // 2] for q in dq[docs[i]]]; ev = [q for i in p[k // 2:] for q in dq[docs[i]]]
        X = np.array([L[(q, r["model"])] for q in cal for r in by[q]]); y = np.array([r["y"] for q in cal for r in by[q]], float)
        f = lambda b: np.mean(np.logaddexp(0, b[0] + b[1] * X) - y * (b[0] + b[1] * X)) + 1e-3 * (b[1] - 1) ** 2
        b = minimize(f, [0, 1], bounds=[(None, None), (0, None)]).x
        s2 = {key: 100 / (1 + np.exp(-(b[0] + b[1] * v))) for key, v in L.items()}
        best = None                                                   # point rule: largest limit whose calibration share is within 10%
        for t in (1, 2, 3, 5, 7.5, 10, 15, 20, 25, 30, 40, 50):
            n_, b_ = run(cal, s2, t)
            if n_ >= 10 and b_ / n_ <= 0.10: best = t
        if best is None: out.append((0, 0, 0, 0)); continue
        n_, b_ = run(ev, s2, best); na = sum(ansq[q] for q in ev); out.append((b_ / max(1, n_), 100 * b_ / len(ev), 100 * (n_ - b_) / na, best))
    o = np.array(out); g = o[:, 2] > 0
    res["recalibration"][k] = {"hallucinated_share_of_released": round(100 * o[g, 0].mean(), 1), "p10_p90": [round(100 * x, 1) for x in np.percentile(o[g, 0], [10, 90])],
                               "hallucinated_per_100": round(o[g, 1].mean(), 1), "correct_per_100_answerable": round(o[g, 2].mean(), 1), "no_limit_found": int((~g).sum())}
    print(k, res["recalibration"][k])
n_, b_ = run(ids, sc, 20); res["frozen_limit"] = {"released": n_, "hallucinated": b_}
part = {(d["qid"], d["answer"]) for d in json.loads((V.OUT / "live_manual_review_repliqa.json").read_text()) if d.get("partial")}
per = json.loads((V.OUT / "v3_test_rows.json").read_text()); big = {json.loads(x)["qid"]: json.loads(x)["answer"] for x in (V.OUT / "big_answers_repliqa.jsonl").read_text().splitlines()}
res["partial_as_hallucinated"] = {}
for k in ("AHAF as published", "stage 5 fix, one refusal", "AHAF v3", "no gate: qwen2.5:7b-instruct", "no gate: qwen2.5vl:32b"):
    rr = [dict(r, outcome="hallucinated" if r["outcome"] == "correct" and (r["qid"], big[r["qid"]] if r["selected"] == "qwen2.5vl:32b" else qs.ans[(r["qid"], r["selected"])]) in part else r["outcome"]) for r in per[k]]
    res["partial_as_hallucinated"][k] = outcome_table(rr)["hallucinated_per_100"]
print(res["partial_as_hallucinated"])
# answering rate on unanswerable requests explains the shift: share of models that answered
for s in ("design", "heldout", "rgb", "repliqa"):
    Q = V.fe.QSet(s); U = [i for i in Q.items if not i["answerable"]]
    a = {m: round(100 * np.mean([not V.DET.is_abstention(Q.ans[(i["qid"], m)]) for i in U]), 1) for m in V.MODELS}
    allp = round(100 * np.mean([all(not V.DET.is_abstention(Q.ans[(i["qid"], m)]) for m in V.MODELS) for i in U]), 1); anyp = round(100 * np.mean([any(not V.DET.is_abstention(Q.ans[(i["qid"], m)]) for m in V.MODELS) for i in U]), 1)
    res.setdefault("answering_rate_unanswerable", {})[s] = {**a, "all four": allp, "at least one": anyp}; print(s, res["answering_rate_unanswerable"][s])
(V.OUT / "v3_posthoc.json").write_text(json.dumps(res, indent=1))
