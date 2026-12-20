"""Do the frozen v4 limits hold on legal, medical and financial documents?   (TODO item 1, 2026-12-20)

Nothing is tuned here. The settings are the ones frozen on 2026-12-19 (out/next/v4_frozen.json, out/v3_frozen.json),
and each domain set (domain_prep.py) is run once: its result file is never overwritten.

    venv/bin/python domain_eval.py protocol            before any answer is graded -> out/domain/domain_protocol.json
    venv/bin/python domain_eval.py test <set>          frozen v3, v4, v4-fast and the baselines on one set, once
    venv/bin/python domain_eval.py pooled              the three sets together
    venv/bin/python domain_eval.py sweep               AFTER the test, for information only: v4-fast at other limits
    venv/bin/python domain_eval.py risk                share of the questions the stage 2 risk classifier calls high risk

sets: legal medical finance
"""
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from sklearn.metrics import roc_auc_score

import fix_eval as fe
import v3_eval as v3
import v4_eval as v4
from v3_features import MODELS, rows
from ahaf import FusionModel
from ahaf.report import outcome_table, paired_bootstrap

HERE = Path(__file__).resolve().parent
OUT, NEXT, DOM = HERE / "out", HERE / "out" / "next", HERE / "out" / "domain"
SETS = ("legal", "medical", "finance")
V3N, V4N, FASTN = "AHAF v3 (frozen 2026-12-14)", "AHAF v4 (v3 + Nemotron verifier)", "AHAF v4-fast (Nemotron only)"
V4H, FASTH = "AHAF v4, high-risk limits", "AHAF v4-fast, high-risk limit"
GRID = (50, 30, 20, 10, 5, 2, 1, 0.5, 0.2, 0.1)


def frozen():
    z = json.loads((NEXT / "v4_frozen.json").read_text())
    assert (z["v4"]["limit"], z["v4"]["limit_high_risk"]) == (v4.VERIFY_LIMIT, v4.VERIFY_LIMIT_HIGH), "limits differ from the freeze"
    assert z["v4-fast"]["decision_model"] == json.loads(v4.model("max", v4.FAST_LIMIT, v4.FAST_LIMIT_HIGH).to_json()), "limits differ from the freeze"
    z3 = {**json.loads((OUT / "v3_frozen.json").read_text()), **z["v3"]}
    return z, z3


def protocol():
    f = DOM / "domain_protocol.json"
    assert not f.exists(), "already written"
    for s in SETS:
        assert not (OUT / f"live_manual_review_{s}.json").exists(), f"{s} is already graded"
    z, _ = frozen()
    p = {"written": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "settings_frozen": z["written"], "tuning_on_these_sets": "none",
         "limits": {"v4": [v4.VERIFY_LIMIT, v4.VERIFY_LIMIT_HIGH], "v4-fast": [v4.FAST_LIMIT, v4.FAST_LIMIT_HIGH]},
         "primary_measure": "hallucinated share of released answers, per set, against the 10% target; then hallucinated per 100 requests and "
                            "correct per 100 answerable",
         "sets": {s: {"items_sha256": hashlib.sha256((OUT / f"live_items_{s}.json").read_bytes()).hexdigest(),
                      "reserve_sha256": hashlib.sha256((OUT / f"live_items_{s}_reserve.json").read_bytes()).hexdigest()} for s in SETS},
         "prep_sha256": hashlib.sha256((HERE / "domain_prep.py").read_bytes()).hexdigest()}
    f.write_text(json.dumps(p, indent=1))
    print(json.dumps(p, indent=1))


def raw(qs, name, ansf):
    out = []
    for it in qs.items:
        g = qs.grade(it, ansf(it))
        out.append({"qid": it["qid"], "answerable": it["answerable"], "status": "RAW", "selected": name, "outcome":
                    "correct" if g == "correct" else "hallucinated" if g in ("wrong", "invented") else ("false refusal" if it["answerable"] else "honest refusal")})
    return out


def test(name):
    assert name in SETS
    f = DOM / f"test_{name}.json"
    assert not f.exists(), "this set has been run: its result file is kept"
    assert (DOM / "domain_protocol.json").exists() and (OUT / f"live_manual_review_{name}.json").exists(), "write the protocol and grade the set first"
    z, z3 = frozen()
    F, rel, ver, R = FusionModel(**z3["fusion"]), z3["reliability"], tuple(z3["verifier"]), z3["refusal_rule"]
    qs = fe.QSet(name)
    res, per = {"set": name, "frozen": z["written"], "run": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "requests": len(qs.items),
                "grading": dict(Counter(qs.review.values()))}, {}
    for m in MODELS:
        per[f"no gate: {m}"] = raw(qs, m, lambda it: qs.ans[(it["qid"], m)])
    C = dict(fe.CONFIGS)
    for nm, key in (("AHAF as published", fe.SHIPPED), ("stage 5 fix, one refusal", fe.FIX)):
        per[nm], res[nm + " meta"] = fe.run(qs, MODELS, **C[key])
    per[V3N], res["AHAF v3 meta"] = v3.run(qs, MODELS, fusion=F, rel=rel, verifier=ver, refusal=R)
    per["AHAF v3, high-risk limit"], _ = v3.run(qs, MODELS, fusion=F, rel=rel, verifier=ver, refusal=R, risk="high")
    new, res["v4 meta"] = v4.configs(qs, z3)
    per.update(new)
    best = max(rel, key=rel.get)
    one, _ = v4.configs(qs, z3, models=[best], refusal="one")
    per[f"AHAF v4, n = 1 ({best})"], per[f"AHAF v4-fast, n = 1 ({best})"] = one[V4N], one[FASTN]
    res["outcomes"] = {k: outcome_table(v) for k, v in per.items()}
    print(f"== {name}")
    for k, t in res["outcomes"].items():
        v3.line(k, t)
    H = {k: [int(r["outcome"] == "hallucinated") for r in v] for k, v in per.items()}
    K = {k: [int(r["outcome"] == "correct") for r in v] for k, v in per.items()}
    best_raw = min((k for k in per if k.startswith("no gate")), key=lambda k: sum(H[k]))
    res["best ungated small model"], res["paired"] = best_raw, {}
    for a in (V4N, FASTN):
        res["paired"][a] = {o: {"hallucinated": paired_bootstrap(H[o], H[a]), "correct": paired_bootstrap(K[o], K[a])}
                            for o in ("AHAF as published", V3N, best_raw, V4N) if o != a}
    judges = [x for x in ("llama3.1", "qwen2.5", "qwen3", "nemotron") if (OUT / f"sig_judge_{x}_{name}.json").exists()]
    T = rows(name, judges=tuple(judges))
    y = [r["y"] for r in T]
    sc = {"fused check of v3 (frozen)": [v3.prob(F, r) for r in T], "minicheck-qa": [r["minicheck-qa"] for r in T], "reader": [r["reader"] for r in T]}
    for x in judges:
        sc[f"{x}: max"] = [max(r[f"judge-{x}"], r[f"judge-{x}-q"]) for r in T]
    res["auroc"] = {k: round(roc_auc_score(y, v), 3) for k, v in sc.items()}
    res["auroc_n"] = {"answers": len(y), "bad": sum(y), "bad_on_answerable": sum(r["y"] for r in T if r["answerable"])}
    by = defaultdict(list)
    for r in T:
        by[r["qid"]].append(r)
    allq = [q for q, v in by.items() if len(v) == len(MODELS) and not v[0]["answerable"]]
    res["all_answered_unanswerable"] = {"requests": len(allq), **{k: sum(next(r for r in per[k] if r["qid"] == q)["outcome"] != "hallucinated" for q in allq)
                                                                  for k in ("AHAF as published", V3N, V4N, FASTN)}}
    res["refusals_by_model_on_unanswerable"] = {m: sum(r["outcome"] == "honest refusal" for r in per[f"no gate: {m}"]) for m in MODELS}
    print(json.dumps({k: res[k] for k in ("auroc", "auroc_n", "all_answered_unanswerable", "refusals_by_model_on_unanswerable", "v4 meta", "grading")}, indent=1))
    for a in (V4N, FASTN):
        print(a, "minus v3:", res["paired"][a][V3N])
    f.write_text(json.dumps(res, indent=1))
    (DOM / f"test_rows_{name}.json").write_text(json.dumps(per))


def pooled():
    per = defaultdict(list)
    for s in SETS:
        for k, v in json.loads((DOM / f"test_rows_{s}.json").read_text()).items():
            per[k.split(" (llama")[0] if ", n = 1" in k else k] += v
    res = {"requests": len(per[V4N]), "outcomes": {k: outcome_table(v) for k, v in per.items()}}
    for k, t in res["outcomes"].items():
        v3.line(k, t)
    H = {k: [int(r["outcome"] == "hallucinated") for r in v] for k, v in per.items()}
    K = {k: [int(r["outcome"] == "correct") for r in v] for k, v in per.items()}
    res["paired"] = {a: {o: {"hallucinated": paired_bootstrap(H[o], H[a]), "correct": paired_bootstrap(K[o], K[a])}
                         for o in ("AHAF as published", V3N, V4N) if o != a} for a in (V4N, FASTN)}
    print(json.dumps(res["paired"], indent=1))
    (DOM / "test_pooled.json").write_text(json.dumps(res, indent=1))


def sweep():
    """For information only, after the test: what v4-fast would have released at other limits. Not a tuned result."""
    _, z3 = frozen()
    rel, R, res = z3["reliability"], z3["refusal_rule"], {}
    for s in SETS:
        assert (DOM / f"test_{s}.json").exists(), "run the frozen test first"
        qs, res[s] = fe.QSet(s), {}
        for L in GRID:
            out, _ = v4.run(qs, MODELS, judge="nemotron", dm=v4.model("max", L, L), rel=rel, verifier=None, refusal=R)
            t = outcome_table(out)
            res[s][str(L)] = {k: t[k] for k in ("hallucinated_per_100", "correct_per_100_answerable", "hallucinated_share_of_released")}
            print(f"  {s:8s} limit {L:5}: halluc {t['hallucinated_per_100']:5.1f}  correct {t['correct_per_100_answerable']:5.1f}  among released {t['hallucinated_share_of_released']}")
    (DOM / "sweep_after_test.json").write_text(json.dumps(res, indent=1))


def risk():
    """Stage 2 as built: the LLM judge at 0.5 or the keyword list. Which limit would each question get?"""
    from risk_compare import HIGH_RISK_TERMS, _tokens, judge
    res = {}
    for s in SETS:
        q = [it["question"] for it in fe.QSet(s).items]
        kw = [bool(_tokens(x) & HIGH_RISK_TERMS) for x in q]
        pj = [judge(x) >= .5 for x in q]
        res[s] = {"questions": len(q), "keyword": sum(kw), "judge": sum(pj), "judge_or_keyword": sum(a or b for a, b in zip(kw, pj))}
        print(s, res[s])
    (DOM / "risk_class.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
