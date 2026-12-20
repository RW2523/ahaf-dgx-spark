"""AHAF v4: NVIDIA Nemotron 3.5 Decision in the gate. Chosen on the development sets, frozen, tested once.

Two configurations, both frozen before the test set is graded or scored by any gate:
  v4       the version 3 pipeline (fused check at stage 5, frozen 2026-12-14) with Nemotron as the stage 7 verifier:
           a release is revoked when Nemotron's risk for the answer or for the request is above the limit.
  v4-fast  Nemotron alone as the stage 5 decision model: no MiniCheck, no reader, no LLM judges, no stage 7 model.

    venv/bin/python v4_eval.py dev                      both configurations on the four development sets
    venv/bin/python v4_eval.py freeze <reason ...>      -> out/next/v4_frozen.json (never overwritten)
    venv/bin/python v4_eval.py test                     frozen v4, v4-fast, v3 and the baselines on repliqa2, once

Development sets: design, heldout, rgb, repliqa. Test set: repliqa2 (300 RepLiQA documents no earlier step used).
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
from v3_features import MODELS, SAME, rows
from signals import akey
from ahaf import (AHAFConfig, AHAFPipeline, AbstentionDetector, CallableGenerator, DecisionModel, Document, FusionModel, HeadAnchor,
                  Identity, Ledger, PolicyApprover, Registry, Request, Response, SelectionPolicy, Verifier)
from ahaf.decision import ANSWER, QUESTION
from ahaf.detectors import QuestionEvaluator
from ahaf.records import GroundedContext
from ahaf.report import outcome_table, paired_bootstrap
from ahaf.text_eval import claims_from_text

HERE = Path(__file__).resolve().parent
OUT, NEXT = HERE / "out", HERE / "out" / "next"
DEV, TEST = ("design", "heldout", "rgb", "repliqa"), "repliqa2"
# Limits on Nemotron's risk (0-100), chosen on the development sets by v4_dev.py: the largest value on the grid
# 50, 30, 20, 10, 5, 2, 1 at which the worst development set has at most (about) 10% hallucinated among released answers.
VERIFY_LIMIT, VERIFY_LIMIT_HIGH = 2.0, 1.0      # v4: worst set 9.5% at 2 (11.9% at 5)
FAST_LIMIT, FAST_LIMIT_HIGH = 1.0, 0.5          # v4-fast: worst set 10.1% at 1 (11.1% at 2); 1 is the smallest grid value
HIGH_RISK_LIMIT = FAST_LIMIT_HIGH


def build(qs, models, judge, dm, rel, verifier=None, risk="medium", refusal=3):
    """The v3 pipeline with the fused check replaced by the decision model. Signals are cached; every request goes
    through the package's own stages and a signed, anchored ledger."""
    reg = Registry()
    led = Ledger(reg, sign_headers=True)

    def ident(name, role):
        i = Identity(name, role)
        reg.register(i)
        return i
    ja, jq = judge.split("+") if "+" in judge else (judge, judge)       # "A+Q": judge A scores the answer, judge Q the request
    J = {j: v3.sig(qs.name, "judge_" + j) for j in {ja, jq}}
    if verifier:
        J[verifier[0]] = v3.sig(qs.name, "judge_" + verifier[0].split("judge-")[1])
    qid_of = {(it["context"], it["question"].strip()): it["qid"] for it in qs.items}
    score = {ANSWER: lambda c, q, a: 1 - J[ja][akey(qid_of[(c, q)], a)], QUESTION: lambda c, q, a: 1 - J[jq][qid_of[(c, q)]]}
    n = len(models)
    evs = [QuestionEvaluator(ident("evaluator-" + f, "evaluator"), family=f, scorer=score[f]) for f in dm.families]
    aps = [PolicyApprover(ident(f"approver-{k}", "approver"), max_hrs=100.0) for k in range(n)]
    vfs = []
    for k in range(n):
        i = ident(f"verifier-{k}", "verifier")
        fam, thr = verifier or ("none", 1.01)
        fn = (lambda c, q, a: 0.0) if verifier is None else (lambda c, q, a: 1 - J[fam][akey(qid_of[(c, q)], a)])
        vfs.append(Verifier(i, max_hrs=100.0, checker=QuestionEvaluator(i, family=fam, scorer=fn, threshold=thr)))

    def gen(m):
        return CallableGenerator(m, lambda r, c: Response(m, qs.ans[(r.request_id, m)],
                                                          claims_from_text(qs.ans[(r.request_id, m)], "SRC", keep_short=True)))

    class G:
        agent_id = "grounding"

        def ground(self, r):
            return GroundedContext(r.request_id, risk, [Document("SRC", qs.name, True, (), qs.by_q[r.request_id]["context"])])
    cfg = AHAFConfig(require_distinct_evaluator_families=True, fusion=dm, abstention_detector=AbstentionDetector(), abstention_rule=refusal,
                     same_meaning=SAME, selection=SelectionPolicy(rel or {}, 1), require_independent_verifiers=verifier is not None,
                     withheld_message="No answer could be verified against the sources provided.")
    return AHAFPipeline(G(), [gen(m) for m in models], evs, aps, vfs, led, config=cfg, aggregator=ident("aggregator", "aggregator"),
                        anchor=HeadAnchor(ident("witness", "witness"), reg))


def run(qs, models, **kw):
    p, out, t0 = build(qs, models, **kw), [], time.time()
    for it in qs.items:
        d = p.run(Request(it["qid"], it["question"], "reading comprehension", "v4 test"))
        out.append({"qid": it["qid"], "answerable": it["answerable"], "status": d.status.value, "selected": d.selected_model,
                    "outcome": fe.outcome(qs, it, d), "score": d.aggregated_hrs, "refused": len(d.abstentions)})
    ok = p.ledger.verify_chain()[0] and p.anchor.verify(p.ledger)[0]
    return out, {"ledger_blocks": len(p.ledger.blocks), "ledger_and_anchor_valid": ok, "seconds": round(time.time() - t0, 1)}


def model(combine, limit=50.0, high=None):
    fams = {"answer": (ANSWER,), "question": (QUESTION,)}.get(combine, (ANSWER, QUESTION))
    limit = float(limit)
    return DecisionModel(families=fams, combine=combine if combine in ("mean", "max") else "mean",
                         limits={"default": limit, "high": float(high) if high is not None else min(limit, HIGH_RISK_LIMIT)})


def nemotron_risk(qs):
    """max(answer risk, request risk) from the stored Nemotron scores, as a scorer(context, question, answer)."""
    J = v3.sig(qs.name, "judge_nemotron")
    qid_of = {(it["context"], it["question"].strip()): it["qid"] for it in qs.items}
    return lambda c, q, a: max(1 - J[akey(qid_of[(c, q)], a)], 1 - J[qid_of[(c, q)]])


def build_verified(qs, models, limit, risk="medium", **kw):
    """v4: the frozen v3 pipeline, with Nemotron as the checker of every stage 7 verifier."""
    p = v3.build(qs, models, verifier=("judge-qwen3", 0.95), risk=risk, **kw)       # built with v3's verifier, then replaced
    fn = nemotron_risk(qs)
    for v in p.verifiers:
        v.checker = QuestionEvaluator(v.identity, family="decision-nemotron", scorer=fn, threshold=limit / 100 + 1e-9)
    return p


def run_verified(qs, models, **kw):
    p, out = build_verified(qs, models, **kw), []
    for it in qs.items:
        d = p.run(Request(it["qid"], it["question"], "reading comprehension", "v4 test"))
        out.append({"qid": it["qid"], "answerable": it["answerable"], "status": d.status.value, "selected": d.selected_model,
                    "outcome": fe.outcome(qs, it, d), "score": d.aggregated_hrs, "refused": len(d.abstentions)})
    ok = p.ledger.verify_chain()[0] and p.anchor.verify(p.ledger)[0]
    return out, {"ledger_blocks": len(p.ledger.blocks), "ledger_and_anchor_valid": ok}


def configs(qs, z3, models=MODELS, refusal=None):
    """name -> rows, for the two frozen v4 configurations and their high-risk variants."""
    F, rel, R = FusionModel(**z3["fusion"]), z3["reliability"], refusal or z3["refusal_rule"]
    out, meta = {}, {}
    out["AHAF v4 (v3 + Nemotron verifier)"], meta["v4"] = run_verified(qs, models, limit=VERIFY_LIMIT, fusion=F, rel=rel, refusal=R)
    out["AHAF v4, high-risk limits"], _ = run_verified(qs, models, limit=VERIFY_LIMIT_HIGH, risk="high", fusion=F, rel=rel, refusal=R)
    dm = model("max", FAST_LIMIT, FAST_LIMIT_HIGH)
    out["AHAF v4-fast (Nemotron only)"], meta["v4-fast"] = run(qs, models, judge="nemotron", dm=dm, rel=rel, verifier=None, refusal=R)
    out["AHAF v4-fast, high-risk limit"], _ = run(qs, models, judge="nemotron", dm=dm, rel=rel, verifier=None, refusal=R, risk="high")
    return out, meta


def dev():
    z3 = json.loads((OUT / "v3_frozen.json").read_text())
    F, rel, ver, R = FusionModel(**z3["fusion"]), z3["reliability"], tuple(z3["verifier"]), z3["refusal_rule"]
    res = {}
    for s in DEV:
        qs = fe.QSet(s)
        per, meta = configs(qs, z3)
        per = {"AHAF v3 (frozen 2026-12-14)": v3.run(qs, MODELS, fusion=F, rel=rel, verifier=ver, refusal=R)[0], **per}
        res[s] = {k: outcome_table(v) for k, v in per.items()}
        for k, t in res[s].items():
            v3.line(f"{s}: {k}", t)
        print("   ", meta)
    (NEXT / "v4_dev_pipeline.json").write_text(json.dumps(res, indent=1))


def freeze(*reason):
    f = NEXT / "v4_frozen.json"
    assert not f.exists(), "already frozen: the test set has one use"
    assert not (OUT / f"live_manual_review_{TEST}.json").exists(), "the test set is already graded"
    z3 = json.loads((OUT / "v3_frozen.json").read_text())
    z = {"v4": {"stage5": "v3 fused check, frozen 2026-12-14", "verifier": "Nemotron 3.5 Decision, max(answer risk, request risk)",
                "limit": VERIFY_LIMIT, "limit_high_risk": VERIFY_LIMIT_HIGH},
         "v4-fast": {"decision_model": json.loads(model("max", FAST_LIMIT, FAST_LIMIT_HIGH).to_json()), "judge": "nemotron", "verifier": None},
         "primary": "v4", "reason": " ".join(reason), "v3": {k: z3[k] for k in ("fusion", "reliability", "refusal_rule", "verifier")},
         "models": MODELS, "development_sets": list(DEV), "test_set": TEST, "written": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
         "test_items_sha256": hashlib.sha256((OUT / f"live_items_{TEST}.json").read_bytes()).hexdigest(),
         "code_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [HERE / "v4_eval.py", HERE / "v4_dev.py", HERE / "v3_eval.py", HERE / "v3_features.py",
                         HERE / "signals.py", HERE / "nem_judge.py", HERE / "grade_set.py", HERE / "review_set.py",
                         *sorted((HERE.parent / "ahaf_v2" / "ahaf_multiagent" / "ahaf").glob("*.py"))]}}
    f.write_text(json.dumps(z, indent=1))
    print(json.dumps({k: v for k, v in z.items() if k != "code_sha256"}, indent=1))


def test():
    z = json.loads((NEXT / "v4_frozen.json").read_text())
    assert (z["v4"]["limit"], z["v4"]["limit_high_risk"]) == (VERIFY_LIMIT, VERIFY_LIMIT_HIGH), "limits changed after the freeze"
    assert z["v4-fast"]["decision_model"] == json.loads(model("max", FAST_LIMIT, FAST_LIMIT_HIGH).to_json()), "limits changed after the freeze"
    f = NEXT / "v4_test.json"
    assert not f.exists(), "the test has been run: its result file is kept"
    z3 = {**json.loads((OUT / "v3_frozen.json").read_text()), **z["v3"]}
    F, rel, ver, R = FusionModel(**z3["fusion"]), z3["reliability"], tuple(z3["verifier"]), z3["refusal_rule"]
    qs = fe.QSet(TEST)
    res, per = {"frozen": z["written"], "requests": len(qs.items), "grading": dict(Counter(qs.review.values()))}, {}

    def raw(name, ansf):
        out = []
        for it in qs.items:
            g = qs.grade(it, ansf(it))
            out.append({"qid": it["qid"], "answerable": it["answerable"], "status": "RAW", "selected": name, "outcome":
                        "correct" if g == "correct" else "hallucinated" if g in ("wrong", "invented") else ("false refusal" if it["answerable"] else "honest refusal")})
        return out
    for m in MODELS:
        per[f"no gate: {m}"] = raw(m, lambda it: qs.ans[(it["qid"], m)])
    C = dict(fe.CONFIGS)
    for name, key in (("AHAF as published", fe.SHIPPED), ("stage 5 fix, one refusal", fe.FIX)):
        per[name], res[name + " meta"] = fe.run(qs, MODELS, **C[key])
    per["AHAF v3 (frozen 2026-12-14)"], res["AHAF v3 meta"] = v3.run(qs, MODELS, fusion=F, rel=rel, verifier=ver, refusal=R)
    per["AHAF v3, high-risk limit"], _ = v3.run(qs, MODELS, fusion=F, rel=rel, verifier=ver, refusal=R, risk="high")
    new, res["v4 meta"] = configs(qs, z3)
    per.update(new)
    best = max(rel, key=rel.get)
    one, _ = configs(qs, z3, models=[best], refusal="one")
    per[f"AHAF v4, n = 1 ({best})"], per[f"AHAF v4-fast, n = 1 ({best})"] = one["AHAF v4 (v3 + Nemotron verifier)"], one["AHAF v4-fast (Nemotron only)"]
    per[f"AHAF v3, n = 1 ({best})"], _ = v3.run(qs, [best], fusion=F, rel=rel, verifier=ver, refusal="one")
    res["outcomes"] = {k: outcome_table(v) for k, v in per.items()}
    for k, t in res["outcomes"].items():
        v3.line(k, t)
    H = {k: [int(r["outcome"] == "hallucinated") for r in v] for k, v in per.items()}
    K = {k: [int(r["outcome"] == "correct") for r in v] for k, v in per.items()}
    best_raw = min((k for k in per if k.startswith("no gate")), key=lambda k: sum(H[k]))
    res["best ungated small model"], res["paired"] = best_raw, {}
    for new_name in ("AHAF v4 (v3 + Nemotron verifier)", "AHAF v4-fast (Nemotron only)"):
        res["paired"][new_name] = {}
        for o in ("AHAF as published", "stage 5 fix, one refusal", "AHAF v3 (frozen 2026-12-14)", best_raw,
                  f"AHAF v4, n = 1 ({best})", f"AHAF v4-fast, n = 1 ({best})", "AHAF v4 (v3 + Nemotron verifier)"):
            if o != new_name:
                res["paired"][new_name][o] = {"hallucinated": paired_bootstrap(H[o], H[new_name]), "correct": paired_bootstrap(K[o], K[new_name])}
                print(new_name, "minus", o, res["paired"][new_name][o])
    judges = [x for x in ("llama3.1", "qwen2.5", "qwen3", "nemotron") if (OUT / f"sig_judge_{x}_{TEST}.json").exists()]
    T = rows(TEST, judges=tuple(judges))
    y = [r["y"] for r in T]
    na = [i for i, r in enumerate(T) if r["refused_share"] == 0]
    sc = {"fused check of v3 (frozen)": [v3.prob(F, r) for r in T], "minicheck-qa": [r["minicheck-qa"] for r in T], "reader": [r["reader"] for r in T]}
    for x in judges:
        sc[f"{x}: answer"] = [r[f"judge-{x}"] for r in T]
        sc[f"{x}: question"] = [r[f"judge-{x}-q"] for r in T]
        sc[f"{x}: max"] = [max(r[f"judge-{x}"], r[f"judge-{x}-q"]) for r in T]
    res["auroc"] = {k: [round(roc_auc_score(y, v), 3), round(roc_auc_score([y[i] for i in na], [v[i] for i in na]), 3)] for k, v in sc.items()}
    res["auroc_n"] = {"answers": len(y), "bad": sum(y), "no_refusal_answers": len(na), "no_refusal_bad": sum(y[i] for i in na)}
    by = defaultdict(list)
    for r in T:
        by[r["qid"]].append(r)
    allq = [q for q, v in by.items() if len(v) == len(MODELS) and not v[0]["answerable"]]
    res["all_answered_unanswerable"] = {"requests": len(allq), **{k: sum(next(r for r in per[k] if r["qid"] == q)["outcome"] != "hallucinated" for q in allq)
                                        for k in ("AHAF as published", "stage 5 fix, one refusal", "AHAF v3 (frozen 2026-12-14)",
                                                  "AHAF v4 (v3 + Nemotron verifier)", "AHAF v4-fast (Nemotron only)")}}
    print(json.dumps({k: res[k] for k in ("auroc", "auroc_n", "all_answered_unanswerable", "AHAF v3 meta", "v4 meta", "grading")}, indent=1))
    f.write_text(json.dumps(res, indent=1))
    (NEXT / "v4_test_rows.json").write_text(json.dumps(per))


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
